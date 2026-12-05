"""电机 Hub：从 ``config.json`` 加载各轴、建驱动、跑周期调度环。

职责边界
--------
Hub 只做**编排**：读配置 → 建驱动 → 每拍收集申报 → 交给 :class:`BusScheduler`
限流 → 真正 ``bus.send``。它**不解析任何电机协议**、**不注册总线 listener**
（收帧→驱动的分发由界面/测试自己做）、**不自己开 QTimer**。

线程归属（第二代重写要点）
--------------------------
======================  ==========================================================
东西                     归谁
======================  ==========================================================
周期一拍（控制环）          ``MotorHub-control`` daemon 线程，每 ``start_lock_timer``
                         一条，靠 ``threading.Event.wait(1/lock_hz)`` 睡眠；也允许
                         GUI/测试线程同步调 :meth:`MotorHub.tick_once`（界面现在
                         不用它）。**绝不占 Qt 主线程**——否则达妙使能/速度帧会被
                         USB 传输堵住，表现成"点了没反应"。
总线收发                    ``CanBus`` 自己的线程，不属 Hub。
``bus_hint`` / ``_drivers`` 控制线程写、UI 每 50ms 读；单赋值，够用。
======================  ==========================================================

模块内分层（重写时把"编配置"和"跑调度"拆开，Hub 只做编排）
----------------------------------------------------------
- 配置加载/校验：:func:`load_axis_configs` + ``_require_key`` / ``_as_int`` /
  ``_as_float`` / ``_as_str`` / ``_parse_axis``（纯函数，可单独测）；
- 驱动构造：``_create_driver``；
- 总线健康：:class:`_BusHealth`（静默 / 掉线判定 + 提示文案，纯编排外部鸭子类型接口）；
- 每拍调度：:meth:`MotorHub._tick_control_loop` → ``_collect_tick_wants`` /
  ``_dispatch_tick_frames``（收集与发送分开，发送路径上的复核语义一眼可见）。

依赖说明：本模块**不在顶层 import** ``wormcontrol.bus.can_bus``（它顶层 import python-can）。
诊断日志走 ``wormcontrol.core.diag.diag_log``，它不依赖任何第三方库。
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Union

from wormcontrol import paths
from wormcontrol.bus.contracts import PlannedTx, TickWant
from wormcontrol.hub.scheduler import MAX_TX_PER_TICK, BusScheduler
from wormcontrol.drivers.base import MotorDriver
from wormcontrol.drivers.damiao import DamiaoDriver
from wormcontrol.drivers.xinxieji import XinXieJiDriver
from wormcontrol.id_check import IdConflictError, check_axis_ids
from wormcontrol.models import AnchorConfig, AxisConfig, Vendor

logger = logging.getLogger(__name__)

# 适配器 USB 连接丢失时给用户看的话（要能直接照做）
# 措辞从 slcan 时代的"USB/串口连接丢失 / 重选串口"改成了 gs_usb 的说法：
# 现在适配器不是串口，用户要重新选的是**适配器条目**。
_LINK_DEAD_HINT = (
    "适配器已掉线（USB 连接丢失）——请拔插 CANable，点「刷新」重选适配器，再点「连接」"
)

__all__ = [
    "MotorHub",
    "MotorHubConfigError",
    "IdConflictError",
    "default_config_path",
    "load_axis_configs",
]
"""``load_axis_configs`` 虽不在第一代的 ``__all__`` 里，但 ``host2/axis_map.py`` 与
测试都直接 ``from wormcontrol.hub.hub import load_axis_configs``，所以一并显式导出。"""


class _CanSender(Protocol):
    """与驱动构造约定一致：同一条 CanBus（或 Fake）注入各 driver。

    只需 ``send``；其它成员（``link_dead`` / ``snapshot_stats`` / …）全部按
    鸭子类型用 ``getattr`` 探测，缺一个也不许崩（``test_hub_scheduler.FakeBus``
    连一个都没有）。
    """

    def send(
        self,
        arbitration_id: int,
        data: bytes,
        is_extended: bool = False,
        *,
        priority: str = "control",
    ) -> None: ...


class MotorHubConfigError(ValueError):
    """config.json / 轴配置缺字段、类型非法或 ID 冲突时的可读错误。"""


def default_config_path() -> Path:
    """默认配置：**程序根目录**的 ``config.json``（``wormControl/config.json``）。

    与第二代的差别：配置不再跟着包走，而是跟着程序目录走 —— 便携、可见、好备份，
    也不会因为包改目录就找不到。``paths.config_path()`` 是唯一出处。
    """
    return paths.config_path()


# --------------------------------------------------------------------------
# config.json 加载与校验（纯函数层，可脱离 Hub 单独调用/测试）
# --------------------------------------------------------------------------


def _require_key(obj: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in obj:
        raise MotorHubConfigError(f"{where} 缺少必填字段「{key}」")
    return obj[key]


def _as_int(value: Any, where: str, key: str) -> int:
    # bool 是 int 的子类：JSON 里的 true/false 不能当 ID 用，必须显式排除。
    if isinstance(value, bool) or not isinstance(value, int):
        raise MotorHubConfigError(
            f"{where} 字段「{key}」须为整数，实际为 {type(value).__name__}: {value!r}"
        )
    return value


def _as_float(value: Any, where: str, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MotorHubConfigError(
            f"{where} 字段「{key}」须为数字，实际为 {type(value).__name__}: {value!r}"
        )
    return float(value)


def _as_str(value: Any, where: str, key: str) -> str:
    if not isinstance(value, str) or not value:
        raise MotorHubConfigError(
            f"{where} 字段「{key}」须为非空字符串，实际为 {type(value).__name__}: {value!r}"
        )
    return value


def _parse_axis(raw: Any, index: int) -> AxisConfig:
    """解析 ``axes[index]`` 一项；错误文案带轴名/下标，指向具体是哪一行。"""
    where = f"axes[{index}]"
    if not isinstance(raw, dict):
        raise MotorHubConfigError(f"{where} 须为对象，实际为 {type(raw).__name__}")

    name = _as_str(_require_key(raw, "name", where), where, "name")
    vendor_raw = _as_str(_require_key(raw, "vendor", where), where, "vendor")
    if vendor_raw not in ("xinxieji", "damiao"):
        raise MotorHubConfigError(
            f"{where}（轴 {name}）字段「vendor」仅允许 "
            f"'xinxieji' / 'damiao'，实际为 {vendor_raw!r}"
        )
    vendor: Vendor = vendor_raw  # type: ignore[assignment]
    motor_id = _as_int(_require_key(raw, "motor_id", where), where, "motor_id")

    mst_id: Optional[int] = None
    p_max: Optional[float] = None
    v_max: Optional[float] = None
    t_max: Optional[float] = None

    if vendor == "damiao":
        # 达妙驱动构造需要 mst_id / p_max / v_max / t_max（对照 config §9）。
        mst_id = _as_int(_require_key(raw, "mst_id", where), where, "mst_id")
        p_max = _as_float(_require_key(raw, "p_max", where), where, "p_max")
        v_max = _as_float(_require_key(raw, "v_max", where), where, "v_max")
        t_max = _as_float(_require_key(raw, "t_max", where), where, "t_max")
    else:
        # 鑫械技这四个键可缺省、也可给；只有给了且非 None 才解析。
        # 注意：加载期**不校验**"鑫械技不该带 mst_id"——那是 axis_map._validate_ids
        # 的规则（写入/映射路径），在这里加会改变既有加载行为。
        if "mst_id" in raw and raw["mst_id"] is not None:
            mst_id = _as_int(raw["mst_id"], where, "mst_id")
        if "p_max" in raw and raw["p_max"] is not None:
            p_max = _as_float(raw["p_max"], where, "p_max")
        if "v_max" in raw and raw["v_max"] is not None:
            v_max = _as_float(raw["v_max"], where, "v_max")
        if "t_max" in raw and raw["t_max"] is not None:
            t_max = _as_float(raw["t_max"], where, "t_max")

    # —— 第三代新增字段（缺省即"与第二代完全一致"）——
    role = str(raw.get("role", "joint"))
    if role not in ("joint", "anchor"):
        raise MotorHubConfigError(
            f"{where}（轴 {name}）字段「role」仅允许 'joint' / 'anchor'，实际为 {role!r}"
        )
    desc = str(raw.get("desc") or "")
    dir_raw = raw.get("dir", 1)
    if isinstance(dir_raw, bool) or not isinstance(dir_raw, int) or dir_raw not in (-1, 1):
        raise MotorHubConfigError(
            f"{where}（轴 {name}）字段「dir」仅允许 1 / -1，实际为 {dir_raw!r}"
        )
    axis_dir = int(dir_raw)
    zero_deg = _as_float(raw.get("zero_deg", 0.0), where, "zero_deg")
    limit_deg = _parse_limit(raw.get("limit_deg"), where)
    anchor = _parse_anchor(raw.get("anchor"), where)
    if role == "anchor" and anchor is None:
        anchor = AnchorConfig()

    return AxisConfig(
        name=name,
        vendor=vendor,
        motor_id=motor_id,
        mst_id=mst_id,
        p_max=p_max,
        v_max=v_max,
        t_max=t_max,
        role=role,  # type: ignore[arg-type]
        desc=desc,
        dir=axis_dir,
        zero_deg=zero_deg,
        limit_deg=limit_deg,
        jog_deg_s=_opt_float(raw.get("jog_deg_s")),
        v_cap_deg_s=_opt_float(raw.get("v_cap_deg_s")),
        a_cap_deg_s2=_opt_float(raw.get("a_cap_deg_s2")),
        anchor=anchor,
    )


def _opt_float(value: Any) -> Optional[float]:
    """JSON 可选数字：``None``/bool/非数 → ``None``（不抛）。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_limit(raw: Any, where: str) -> Optional[tuple[float, float]]:
    """``limit_deg``：``[min, max]`` 两元数组；缺省/坏值 → ``None``（不限位）。"""
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise MotorHubConfigError(
            f"{where} 字段「limit_deg」须为 [min, max] 两元数组，实际为 {raw!r}"
        )
    lo = _as_float(raw[0], where, "limit_deg[0]")
    hi = _as_float(raw[1], where, "limit_deg[1]")
    if lo > hi:
        raise MotorHubConfigError(f"{where} 字段「limit_deg」下限大于上限：{raw!r}")
    return (lo, hi)


def _parse_anchor(raw: Any, where: str) -> Optional[AnchorConfig]:
    try:
        return AnchorConfig.from_json(raw)
    except ValueError as exc:
        raise MotorHubConfigError(f"{where} 的 anchor 配置非法：{exc}") from exc


def load_axis_configs(
    config_path: Union[str, Path],
) -> tuple[list[AxisConfig], int, float]:
    """读 JSON，返回 ``(axes, bitrate, lock_hz)``；任何问题抛可读的中文错误。

    顺序（不可调换）：读盘 → 类型校验 → 轴名去重 → **CAN ID 冲突校验**。
    最后一步很关键：真机上 ID 撞了只会看到"两轴一起动/都不答"，从报错里根本
    查不出来，所以必须在建驱动之前拦住。

    已知边界：加载路径**不做 ID 区间校验**（``motor_id=99`` 的鑫械技只要不撞 arb
    就能加载）——区间校验只在 ``axis_map._validate_ids``（写入路径）做。
    """
    path = Path(config_path)
    if not path.is_file():
        raise MotorHubConfigError(f"找不到配置文件：{path}")

    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise MotorHubConfigError(f"配置文件 JSON 无效（{path}）：{e}") from e
    except OSError as e:
        raise MotorHubConfigError(f"无法读取配置文件（{path}）：{e}") from e

    if not isinstance(data, dict):
        raise MotorHubConfigError(f"配置根须为对象（{path}）")

    # 根级 ``bitrate`` / ``lock_hz`` 是第二代的写法，继续支持（测试也在用）；
    # 第三代把它俩收进了 ``bus`` 小节（tick_hz 才是主名），两处都给时**根级优先**，
    # 这样"老配置原样可用"和"新配置可读"同时成立。
    bus_raw = data.get("bus")
    if not isinstance(bus_raw, dict):
        bus_raw = {}
    bitrate = _as_int(
        data.get("bitrate", bus_raw.get("bitrate", 1_000_000)),
        "config 根",
        "bitrate",
    )
    lock_hz = _as_float(
        data.get("lock_hz", bus_raw.get("tick_hz", 30.0)),
        "config 根",
        "lock_hz（或 bus.tick_hz）",
    )
    if lock_hz <= 0:
        raise MotorHubConfigError(f"lock_hz / bus.tick_hz 须为正数，实际为 {lock_hz!r}")
    axes_raw = _require_key(data, "axes", "config 根")
    if not isinstance(axes_raw, list):
        raise MotorHubConfigError(
            f"config 根字段「axes」须为数组，实际为 {type(axes_raw).__name__}"
        )
    if not axes_raw:
        raise MotorHubConfigError("config 根字段「axes」为空，至少需要一根轴")

    axes = [_parse_axis(item, i) for i, item in enumerate(axes_raw)]
    names = [a.name for a in axes]
    if len(names) != len(set(names)):
        raise MotorHubConfigError(f"轴 name 重复：{names}")

    # 鑫械技 TX/RX 与达妙 MIT/VEL/POS_VEL/MST 不得重叠（id_check 里写死了公式）。
    try:
        check_axis_ids(axes)
    except IdConflictError as e:
        raise MotorHubConfigError(str(e)) from e

    return axes, bitrate, lock_hz


def _create_driver(bus: _CanSender, axis: AxisConfig) -> MotorDriver:
    """按 vendor 建驱动（config 顺序建，``dict`` 保序 = 调度遍历顺序）。"""
    if axis.vendor == "xinxieji":
        return XinXieJiDriver(bus, axis.motor_id)
    if axis.vendor == "damiao":
        # 加载阶段已校验达妙这四个量程/ID 字段必填。
        assert axis.mst_id is not None
        assert axis.p_max is not None
        assert axis.v_max is not None
        assert axis.t_max is not None
        return DamiaoDriver(
            bus,
            axis.motor_id,
            axis.mst_id,
            axis.p_max,
            axis.v_max,
            axis.t_max,
        )
    raise MotorHubConfigError(f"轴 {axis.name} 未知 vendor：{axis.vendor!r}")


def _diag(message: str, *args: object) -> None:
    """写一行诊断日志（``host2/can_diag.log``）；任何异常都吞掉。

    为什么走 ``wormcontrol.core.diag`` 而不是第一代的 ``host.can_bus.diag_log``：
    诊断日志**不应该**连带拉进 python-can。而且延迟 import 也保证了
    "没装 python-can 也能跑 Hub 单测"这条既有性质。
    """
    try:
        from wormcontrol.core.diag import diag_log

        diag_log(message, *args)
    except Exception:  # pragma: no cover - 日志绝不能反过来影响收发
        pass


class _BusHealth:
    """整线健康：静默 / 掉线判定与 ``bus_hint`` 文案（Hub 只把结果读出去）。

    行为红线（README §3.0 / §3.1）：静默和掉线时**只提示 + 记日志 + 继续探活**；
    绝不 ``recover()``、绝不 ``pause_periodic()``、绝不 ``halt_motion()`` / 失能、
    绝不断周期探活。自动"恢复"在最坏情况下会掉臂/掉使能，代价远大于多提示一句。
    """

    RX_STALL_S = 1.5
    """整线无 RX 超过这个秒数算"静默"（还没到掉线）。"""

    E_DUMP_COOLDOWN_S = 5.0
    """静默期间重复向适配器查错误寄存器的最短间隔，防止把总线问满。"""

    STALL_HINT = "适配器报错/总线上没应答"
    """静默时的底栏文案（可后缀 ``（<错误线索>）``，线索来自 gs_usb 错误帧）。"""

    def __init__(self, bus: object, drivers: Mapping[str, MotorDriver]) -> None:
        self._bus = bus
        self._drivers = drivers
        self._stall_paused = False
        self._last_e_dump_mono: Optional[float] = None
        self._last_hint: Optional[str] = None

    # ---- 对外 ----
    @property
    def stall_paused(self) -> bool:
        """当前是否处于"已提示过静默"的状态。"""
        return self._stall_paused

    def reset(self) -> None:
        """换总线 / 重载配置后清干净（提示、冷却都归零）。"""
        self._stall_paused = False
        self._last_e_dump_mono = None
        self._last_hint = None

    def link_dead(self) -> bool:
        """适配器的 USB/串口连接是否已经丢了。"""
        return bool(getattr(self._bus, "link_dead", False))

    def poll(self) -> Optional[str]:
        """跑一次健康检查；返回当前应显示的 ``bus_hint``（``None`` = 无告警）。"""
        stats = self._snapshot_stats()

        # ① 掉线优先于静默：掉线时"静默时长"可能是 None（从没收到过包），
        #    旧实现先判 silence is None 就 return，于是永远发现不了适配器已经不在
        #    ——真机上就是"连上了但全都不动"。
        if self.link_dead():
            if not self._stall_paused or self._last_hint != _LINK_DEAD_HINT:
                self._stall_paused = True
                self._last_hint = _LINK_DEAD_HINT
                logger.error("适配器掉线：%s", _LINK_DEAD_HINT)
                _diag("HUB_LINK_DEAD stats=%s", stats)
            return _LINK_DEAD_HINT

        silence = self._silence_s()
        # ② 不静默（或未知）：若之前提示过静默，清提示。
        if silence is None or silence < self.RX_STALL_S:
            if self._stall_paused:
                self._stall_paused = False
                self._last_hint = None
                _diag("HUB_STALL_CLEAR silence=%s stats=%s", silence, stats)
            return None

        # ③ 静默中（首次或持续）：先问适配器错误寄存器，再据此拼提示——这是
        #    "连上了但没人应答"唯一能区分「线/电阻/波特率不对」和「电机没上电」的线索。
        #    冷却窗口内的重复拍只读缓存值，不重复发查询帧（避免把总线问满）。
        self._ensure_error_dump()
        err = self._error_register_hint()
        hint = self.STALL_HINT if not err else f"{self.STALL_HINT}（{err}）"

        if not self._stall_paused:
            self._stall_paused = True
            logger.warning(
                "整线 RX 静默 %.1fs，继续探活（不重绑、不失能、不停发） stats=%s",
                silence,
                stats,
            )
            _diag("HUB_STALL silence=%.2f stats=%s", silence, stats)
            _diag("HUB_STALL_AXES %s", self._diag_axes_snapshot())
        self._last_hint = hint
        return hint

    # ---- 内部 ----
    def _ensure_error_dump(self) -> None:
        """按 ``E_DUMP_COOLDOWN_S`` 限频调用 ``bus.request_error_dump()``。"""
        now = time.monotonic()
        if (
            self._last_e_dump_mono is None
            or (now - self._last_e_dump_mono) >= self.E_DUMP_COOLDOWN_S
        ):
            self._request_e_dump()

    def _snapshot_stats(self) -> object:
        snap = getattr(self._bus, "snapshot_stats", None)
        if not callable(snap):
            return {}
        try:
            return snap()
        except Exception:
            logger.exception("snapshot_stats 失败")
            return {}

    def _silence_s(self) -> Optional[float]:
        """整线无 RX 时长。

        优先级：``seconds_since_rx`` → ``seconds_since_open``（从未收包时用它兜底）
        → 扫各驱动 ``last_rx_monotonic()`` 取最新 → ``None``（未知）。
        未知时**不当作静默**（交由掉线分支处理），但也绝不因为未知就跳过掉线判定。
        """
        bus_silence = getattr(self._bus, "seconds_since_rx", None)
        if callable(bus_silence):
            try:
                sil = bus_silence()
            except Exception:
                logger.exception("seconds_since_rx 失败")
                sil = None
            if sil is not None:
                return float(sil)
        since_open = getattr(self._bus, "seconds_since_open", None)
        if callable(since_open):
            try:
                opened = since_open()
            except Exception:
                logger.exception("seconds_since_open 失败")
                opened = None
            if opened is not None:
                return float(opened)
        now = time.monotonic()
        latest: Optional[float] = None
        for driver in self._drivers.values():
            ts = driver.last_rx_monotonic()
            if ts is None:
                continue
            latest = ts if latest is None else max(latest, ts)
        if latest is not None:
            return now - latest
        return None

    def _request_e_dump(self) -> None:
        dump = getattr(self._bus, "request_error_dump", None)
        if not callable(dump):
            return
        try:
            dump()
        except Exception:
            logger.exception("request_error_dump 失败")
            return
        # 只有确实发出去了才记冷却时间，否则失败后会被冷却挡住 5 秒。
        self._last_e_dump_mono = time.monotonic()

    def _error_register_hint(self) -> Optional[str]:
        """适配器自己报的总线错（``E`` 查询回包），没有则 ``None``。"""
        getter = getattr(self._bus, "last_error_register", None)
        if not callable(getter):
            return None
        try:
            text = getter()
        except Exception:
            return None
        if not text:
            return None
        return str(text)

    def _diag_axes_snapshot(self) -> list[dict[str, object]]:
        """诊断用：各轴 mode/online/距上次 RX（只在静默首次出现时写一次）。"""
        now = time.monotonic()
        rows: list[dict[str, object]] = []
        for name, driver in self._drivers.items():
            row: dict[str, object] = {"axis": name}
            try:
                st = driver.get_state()
                row["mode"] = st.mode
                row["online"] = st.online
            except Exception as exc:
                row["state_err"] = repr(exc)
            try:
                ts = driver.last_rx_monotonic()
                row["since_rx_s"] = None if ts is None else round(now - ts, 3)
            except Exception as exc:
                row["rx_err"] = repr(exc)
            rows.append(row)
        return rows


class MotorHub:
    """读 config，按 vendor 建 driver，共用同一条 CanBus，跑周期调度环。

    访问（界面/测试直接调）：
    - ``axes`` / ``bitrate`` / ``lock_hz`` / ``config_path``
    - ``get_driver(name)``：**返回真实驱动实例**，不包壳不代理——主窗会在它上面调
      ``begin_multi_read`` / ``prepare_velocity_mode`` / ``read_abs_position`` 等
      超出基类的方法，代理会把它们吃掉。
    - ``bus_hint``：普通属性，``None`` 或中文告警串；可被界面/连接流程复位为 None。
    - ``bind_bus`` / ``reload_from_config`` / ``emergency_stop_all``
    - ``start_lock_timer`` / ``stop_lock_timer`` / ``lock_timer_running`` /
      ``disconnect``
    - ``tick_once()``：同步跑一拍（测试/单线程 GUI 用；界面现在不用）
    """

    def __init__(
        self,
        bus: _CanSender,
        config_path: Union[str, Path, None] = None,
        *,
        max_tx_per_tick: Optional[int] = None,
    ) -> None:
        # 先读盘校验、再建对象：配置坏了就直接抛，不留半成品给界面。
        path = default_config_path() if config_path is None else Path(config_path)
        axes, bitrate, lock_hz = load_axis_configs(path)

        self._bus = bus
        self._config_path = path
        self._bitrate = bitrate
        self._lock_hz = lock_hz
        self._axes: list[AxisConfig] = list(axes)
        self._drivers: dict[str, MotorDriver] = {
            axis.name: _create_driver(bus, axis) for axis in self._axes
        }

        # 周期 TX：独立 daemon 线程按 lock_hz 睡眠循环（比 Timer 链更不易断，
        # 且 Timer 链一旦某拍抛异常就永久停摆）。Hub **不拥有** QTimer。
        self._lock_timer_lock = threading.Lock()
        self._lock_timer_active = False
        self._lock_timer: Optional[threading.Timer] = None  # 兼容旧字段名；恒为 None
        self._control_thread: Optional[threading.Thread] = None
        self._control_stop = threading.Event()
        # 第三代：每拍预算由配置给（``bus.max_tx_per_tick``）；9 轴 × 30 Hz 需要 ≥9，
        # 否则每轴拿不到额定刷新率。默认值仍是第二代的 1（测试/旧调用不受影响）。
        self._scheduler = BusScheduler(
            MAX_TX_PER_TICK if max_tx_per_tick is None else int(max_tx_per_tick)
        )
        self._health = _BusHealth(bus, self._drivers)
        self.bus_hint: Optional[str] = None  # 公开属性，UI 每 50ms 读一次

    # ---- 只读属性 ----

    @property
    def config_path(self) -> Path:
        return self._config_path

    @property
    def bitrate(self) -> int:
        return self._bitrate

    @property
    def lock_hz(self) -> float:
        return self._lock_hz

    @property
    def axes(self) -> list[AxisConfig]:
        """轴配置**副本**列表（顺序 = config 顺序；调用方改动不影响 Hub）。"""
        return list(self._axes)

    @property
    def lock_timer_running(self) -> bool:
        """锁定时钟是否已 start 且未 stop（不代表线程此刻正在跑某一拍）。"""
        with self._lock_timer_lock:
            return self._lock_timer_active

    # ---- 驱动访问 ----

    def get_driver(self, name: str) -> MotorDriver:
        """按轴名取驱动；不存在则抛可读 ``KeyError``。"""
        try:
            return self._drivers[name]
        except KeyError as e:
            known = ", ".join(a.name for a in self._axes) or "(无)"
            raise KeyError(f"未知轴名 {name!r}；已加载：{known}") from e

    # ---- 生命周期 ----

    def bind_bus(self, bus: _CanSender) -> None:
        """换总线并重建全部 driver（仿真/真机切换用）。

        顺序不能变：先停时钟（否则旧驱动会被已换掉的总线继续 tick），再清告警状态，
        最后换 bus + 重建 driver。**不**自动 start——连接态由调用方决定。
        轴表 / config 路径 / 调度器游标都保留。
        """
        self.stop_lock_timer()
        self._bus = bus
        self.bus_hint = None
        self._drivers = {axis.name: _create_driver(bus, axis) for axis in self._axes}
        self._health = _BusHealth(bus, self._drivers)

    def reload_from_config(
        self,
        config_path: Union[str, Path, None] = None,
    ) -> None:
        """按新 config 重建轴表与 drivers（ID 映射保存后调用）。

        先加载、后生效：新配置有任何问题（JSON/缺字段/ID 冲突）就抛
        :class:`MotorHubConfigError`，**整个对象保持原样**（含正在跑的时钟）。
        接口上不换总线；不自动重启时钟——调用方在 ``finally`` 里自己决定。
        """
        path = self._config_path if config_path is None else Path(config_path)
        axes, bitrate, lock_hz = load_axis_configs(path)  # 失败则下面一行都不会执行

        self.stop_lock_timer()

        self._config_path = path
        self._bitrate = bitrate
        self._lock_hz = lock_hz
        self._axes = list(axes)
        self.bus_hint = None
        self._drivers = {
            axis.name: _create_driver(self._bus, axis) for axis in self._axes
        }
        self._health = _BusHealth(self._bus, self._drivers)

    def close(self) -> None:
        """停控制线程。可重复调用；不关总线、不失能电机（总线归 UI 的 CanBus）。"""
        self.stop_lock_timer()

    def disconnect(self) -> None:
        """同 :meth:`close`：UI 断开时停时钟。"""
        self.close()

    # ---- 急停 / 保持 / 松手 ----

    def emergency_stop_all(self) -> None:
        """**强制卸载**：逐轴 ``emergency_stop()``（刹停→松力矩/失能）。

        ⚠️ 第三代把它的用途改了：这**不再是**急停按钮的行为。一台重力负载的臂
        一旦松力矩就会砸下来，所以急停走 :meth:`hold_all`（刹停并保持），
        只有"卡死 / 过温 / 必须脱力"时才用本方法（界面上是长按 2 秒的红色按钮）。
        """
        for name, driver in self._drivers.items():
            try:
                driver.emergency_stop()
            except Exception:
                logger.exception("轴 %s emergency_stop 失败", name)

    def hold_all(self) -> None:
        """全部轴刹停并**保持**（急停 / 松开手指 / 掉线 / 退出的安全态）。

        单轴失败不影响其余轴；失败的轴由 :meth:`hold_report` 汇总给界面提示。
        """
        for name, driver in self._drivers.items():
            try:
                driver.hold()
            except Exception:
                logger.exception("轴 %s hold 失败", name)

    def release_all(self) -> list[str]:
        """全部轴松力矩（示教用，**危险**）；返回松手失败的轴名列表。"""
        failed: list[str] = []
        for name, driver in self._drivers.items():
            try:
                driver.release()
            except Exception:
                logger.exception("轴 %s release 失败", name)
                failed.append(name)
        return failed

    def hold_report(self) -> dict[str, str]:
        """各轴当前是否"真的在保持"（给就绪检查/状态栏用）。

        返回 ``{轴名: 说明}``，只包含**有问题**的轴（空字典 = 全部正常）。
        """
        problems: dict[str, str] = {}
        for name, driver in self._drivers.items():
            try:
                state = driver.get_state()
            except Exception as exc:
                problems[name] = f"状态读取失败：{exc}"
                continue
            if state.mode in ("released", "disabled"):
                problems[name] = "处于松力矩/失能状态（未保持）"
            elif not state.online:
                problems[name] = "离线（没有反馈，可能没保持住）"
        return problems

    # ---- 锁定时钟（后台线程；非 QTimer） ----

    def start_lock_timer(self) -> None:
        """按 ``lock_hz`` 启动控制线程（幂等：已在跑就直接返回）。"""
        if self._lock_hz <= 0:
            # 先校验再抢锁：lock_hz 非法是配置错误，不该被"已在跑"掩盖掉。
            raise ValueError(f"lock_hz 须为正数，实际为 {self._lock_hz}")
        with self._lock_timer_lock:
            if self._lock_timer_active:
                return
            self._lock_timer_active = True
            self._control_stop.clear()
            thread = threading.Thread(
                target=self._control_thread_main,
                name="MotorHub-control",
                daemon=True,
            )
            self._control_thread = thread
            thread.start()

    def stop_lock_timer(self) -> None:
        """停控制线程并等它退出（幂等；stop 后到返回前**不会再发帧**）。

        界面在"ID 映射向导 / 读姿态 / 播放"等路径上靠它让出总线——写 ID 时被周期
        帧挤掉会直接导致写失败，所以这里必须真的 join，不能只置个标志就走。
        """
        with self._lock_timer_lock:
            self._lock_timer_active = False
            self._control_stop.set()
            thread = self._control_thread
            self._control_thread = None
            timer = self._lock_timer
            self._lock_timer = None
        if timer is not None:  # 兼容占位：历史字段，实际恒为 None
            timer.cancel()
        if thread is not None and thread is not threading.current_thread():
            # 在控制线程内部调用 stop（例如今后加的自停逻辑）时不能自 join，会死锁。
            thread.join(timeout=2.0)

    def _lock_interval_s(self) -> float:
        return 1.0 / float(self._lock_hz)

    def _control_thread_main(self) -> None:
        """周期跑控制环；退出靠 ``_control_stop``。

        ``Event.wait`` 返回 True 表示被 stop 置位 → 本拍不跑、直接退出；tick 抛异常
        只记日志、**不退出循环**（一次瞬时错误不该让周期流量永久停摆）。
        """
        interval = self._lock_interval_s()
        while not self._control_stop.wait(timeout=interval):
            if not self._lock_timer_active:
                break
            try:
                self.tick_once()
            except Exception:
                logger.exception("控制线程 tick 异常")

    def tick_once(self) -> None:
        """同步跑一拍控制循环（供单测/单线程 GUI 调用）。"""
        self._tick_control_loop()

    # ---- 系统级诊断（不在线状态只提示，不做故障处置） ----

    @property
    def _stall_paused(self) -> bool:
        """兼容第一代字段名：当前是否已判定静默/掉线并提示过。"""
        return self._health.stall_paused

    def _bus_link_dead(self) -> bool:
        return self._health.link_dead()

    def _silence_s(self) -> Optional[float]:
        return self._health._silence_s()

    def _diag_axes_snapshot(self) -> list[dict[str, object]]:
        return self._health._diag_axes_snapshot()

    def _maybe_handle_silence(self) -> None:
        """刷新 ``bus_hint``；掉线时返回前**不改**任何驱动状态。"""
        self.bus_hint = self._health.poll()

    # 第一代这几个私有名（``_bus_link_dead`` / ``_silence_s`` / ``_diag_axes_snapshot``）
    # 留在这里只为排障可读（Hub 自己不用）；新代码请直接用 ``_health``。

    # ---- 每拍调度 ----

    def _tick_control_loop(self) -> None:
        """一拍的核心流程（顺序不可改）：

        ① 先做静默/掉线诊断，拿到本拍该显示的 ``bus_hint``；
        ② 逐轴 ``on_tick_begin()``（刷新 online / failsafe），**每轴每拍都调**，
           即使本拍拿不到发送权——否则离线轴永远不会被判超时；
        ③ 取 ``get_state().online`` 组出 ``offline`` 集合（**必须在 plan_tick 之前**，
           本拍刚灭灯的轴也要算离线，交调度器给它探活让路）；
        ④ 逐轴 ``plan_tick()`` 收集申报（每轴 0..2 条，只是"想发"，不代表能发）；
        ⑤ ``BusScheduler.select`` 限流：预算 1 帧/拍，control（用户真要的保持/速度）
           优先于 keep（探活）——九轴里只要有一半没接，探活会每拍恰好占满唯一名额，
           在线电机就永远拿不到帧（"连上了但全都不动"的真机事故）；
        ⑥ 只对选中的帧做 ``plan_still_wants(kind)`` 复核：申报到真正发出之间用户
           可能已松手/切模式，过期 control 帧必须丢弃（丢帧**不** ``notify_tx``，
           相位不推进，下一拍会按新状态重新申报）。
        """
        self._maybe_handle_silence()

        if self._health.link_dead():
            # 掉线：停发。适配器已经没了，继续把帧灌进一个不存在的设备只会拖慢恢复、
            # 还可能把 TX 队列堆爆；界面由 bus_hint 明确要求拔插重连。
            return

        candidates, offline = self._collect_tick_wants()
        selected = self._scheduler.select(candidates, offline)
        self._dispatch_tick_frames(selected)

    def _collect_tick_wants(self) -> tuple[list[PlannedTx], set[str]]:
        """逐轴 ``on_tick_begin`` → 算 offline → ``plan_tick`` 申报（config 顺序）。"""
        candidates: list[PlannedTx] = []
        offline: set[str] = set()
        drivers_by_name = self._drivers

        for name, driver in drivers_by_name.items():
            try:
                driver.on_tick_begin()
            except Exception:
                logger.exception("轴 %s on_tick_begin 失败", name)
            try:
                st = driver.get_state()
                if not st.online:
                    offline.add(name)
            except Exception:
                # 状态取不到 = 这轴不可信，按离线处理（至少还能拿到一次探活）。
                offline.add(name)
            try:
                for want in driver.plan_tick():
                    candidates.append(_planned_from_want(name, want))
            except Exception:
                logger.exception("轴 %s plan_tick 失败", name)
        return candidates, offline

    def _dispatch_tick_frames(self, selected: list[PlannedTx]) -> None:
        """发送选中的帧：复核 → ``bus.send`` → ``notify_tx`` → 累计诊断。"""
        drivers_by_name = self._drivers
        sent: list[tuple[str, str, int, bytes]] = []

        for tx in selected:
            driver = drivers_by_name.get(tx.axis)
            if driver is None:  # reload 与调度之间的竞态兜底
                continue
            if not self._frame_still_wanted(driver, tx):
                continue
            if not self._send_frame(tx):
                continue
            sent.append((tx.axis, tx.kind, tx.arb_id, bytes(tx.data)))
            try:
                # 只有真发出去了才推进相位计数器（``plan_tick`` 的错开申报靠它）。
                driver.notify_tx(tx.kind)
            except Exception:
                logger.exception("轴 %s notify_tx 失败", tx.axis)

        note = getattr(self._bus, "note_hub_burst", None)
        if callable(note) and sent:
            try:
                note(sent)
            except Exception:
                logger.exception("note_hub_burst 失败")

    def _frame_still_wanted(self, driver: MotorDriver, tx: PlannedTx) -> bool:
        """发出前复核；返回 False 表示丢弃这条过期帧。"""
        try:
            if driver.plan_still_wants(tx.kind):
                return True
        except Exception:
            logger.exception("轴 %s plan_still_wants 失败", tx.axis)
            return True  # 复核本身坏了不当作"用户已松手"，宁可多发一帧保持
        _diag("DROP_STALE axis=%s kind=%s arb=0x%X", tx.axis, tx.kind, tx.arb_id)
        return False

    def _send_frame(self, tx: PlannedTx) -> bool:
        """真正 ``bus.send``；成功返回 True。

        ``priority`` 让 CanBus 把 control（保持/速度）排在 keep（探活）前面；
        旧 FakeBus 没有这个关键字，``TypeError`` 时退回三参调用。
        """
        prio = "control" if tx.kind == "control" else "keep"
        try:
            self._bus.send(tx.arb_id, tx.data, False, priority=prio)
            return True
        except TypeError:
            try:
                self._bus.send(tx.arb_id, tx.data, False)
                return True
            except Exception:
                logger.exception("轴 %s 周期 TX 失败 arb=0x%X", tx.axis, tx.arb_id)
                return False
        except Exception:
            logger.exception("轴 %s 周期 TX 失败 arb=0x%X", tx.axis, tx.arb_id)
            return False


def _planned_from_want(axis_name: str, want: TickWant) -> PlannedTx:
    """驱动申报 → 带轴名的待发帧（两个 dataclass 之间只差轴名）。"""
    return PlannedTx(
        axis=axis_name,
        kind=want.kind,
        arb_id=want.arb_id,
        data=want.data,
    )
