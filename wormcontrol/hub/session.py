"""``RigSession``：界面唯一要打交道的那一层（总线 + Hub + 轴门面 + 安全状态机）。

为什么要有它
------------

界面不该知道"谁管总线、谁开线程、急停该发什么帧"。它只需要：

    session = RigSession(config)
    session.connect(adapter="gs_usb#0 …")     # 或 connect(sim=True)
    session.jog_axis("J1", 5.0)               # 逻辑角速度 °/s
    pose = session.capture_pose()             # {轴: 逻辑角°}
    session.estop()                           # 刹停并**保持**（不松力矩）
    snapshot = session.poll()                 # 每 20~50 ms 调一次，拿状态

安全语义（第三代核心，见 docs/PLAN.md §1）
------------------------------------------

- ``estop()`` = 停一切运动 + **全部保持**（鑫械技 0x81 / 达妙 POS_VEL），**不松力矩**。
  一台重力负载的臂松力矩会砸下来，所以"急停=保持"才是安全态。
- 松力矩只发生在三处：显式 :meth:`force_release_all`（界面长按 2 秒的"强制卸载"）、
  示教流程里的按住松手（``release_axis`` / ``release_all_for_teach``），以及
  **下电前放松**（``begin_stress_release`` / ``release_group``；每组很短，
  随后必须 :meth:`lock_group_at_current` 用 ``0x81`` 回锁）。
- 进入连接态后自动尝试"全部保持"；没有反馈的轴会记进 ``_hold_pending``，
  每拍重试一次，直到它真的报出位置为止（见 :meth:`poll`）。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Mapping, Optional, Sequence

from wormcontrol import config as config_module
from wormcontrol.config import AppConfig
from wormcontrol.core.clamp import ClampStatus
from wormcontrol.hub.axes import AxisRuntime, JogResult
from wormcontrol.hub.hub import MotorHub
from wormcontrol.models import AxisConfig, MotorState
from wormcontrol.safety.dropguard import DropEvent, DropGuard
from wormcontrol.safety.readiness import (
    ReadinessReport,
    check_readiness,
    limits_from_axes,
)


class Phase(str, Enum):
    """整机相位。**同一时刻只允许一个运动相位**，切换必须经过安全态。"""

    DISCONNECTED = "disconnected"
    READY = "ready"
    """已连接、全部保持（或已就绪），可以点动/播放/示教。"""

    JOG = "jog"
    """正在手动点动（收到摇杆/滑条指令）。"""

    TEACH = "teach"
    """示教中（有轴处于松力矩）。"""

    PLAYBACK = "playback"
    STRESS_RELEASE = "stress_release"
    """下电前放松：分组短暂松力矩，结束后全部回锁。"""

    CLAMP = "clamp"
    """锚点正在按扭矩夹紧/回缩（控制线程在跑，界面只读状态）。"""

    ESTOP = "estop"
    """急停：已全部保持，等待用户确认恢复。"""

    @property
    def is_motion(self) -> bool:
        return self in (Phase.JOG, Phase.TEACH, Phase.PLAYBACK, Phase.CLAMP)


@dataclass(frozen=True)
class AxisSnapshot:
    """一轴的界面快照（已换算成逻辑角，界面不用再碰单位）。"""

    name: str
    role: str
    vendor: str
    label: str
    position: Optional[float] = None
    """逻辑角 °（无反馈为 None）。"""

    speed: Optional[float] = None
    """逻辑角速度 °/s。"""

    temp: Optional[float] = None
    iq: Optional[float] = None
    torque: Optional[float] = None
    online: bool = False
    mode: str = "unknown"
    errors: tuple[str, ...] = ()
    limit: Optional[tuple[float, float]] = None
    jog_deg_s: float = 5.0
    clamp: Optional[ClampStatus] = None
    """锚点扭矩夹紧的最近状态（位置式锚点/关节为 None）。"""

    @property
    def at_limit(self) -> bool:
        if self.limit is None or self.position is None:
            return False
        lo, hi = self.limit
        return self.position <= lo + 0.5 or self.position >= hi - 0.5


@dataclass(frozen=True)
class SessionSnapshot:
    """一次 ``poll()`` 的结果（界面照这个刷）。"""

    phase: Phase
    connected: bool
    status: str = ""
    warnings: tuple[str, ...] = ()
    axes: tuple[AxisSnapshot, ...] = ()
    link_dead: bool = False
    hottest: Optional[tuple[str, float]] = None
    max_current: Optional[tuple[str, float]] = None
    tx_drops: int = 0
    bus_stats: dict[str, object] = field(default_factory=dict)
    """总线时序快照（``CanBus.snapshot_stats()``）：写耗时、超时、急停延迟等。

    诊断页直接显示它；不在这里做解释，解释在 ``CanBus.tx_backpressure()`` 里。
    """

    def axis(self, name: str) -> Optional[AxisSnapshot]:
        for item in self.axes:
            if item.name == name:
                return item
        return None

    def pose(self) -> dict[str, float]:
        """当前姿态（只含有反馈的轴）。"""
        return {
            item.name: float(item.position)
            for item in self.axes
            if item.position is not None
        }


class NotConnectedError(RuntimeError):
    """未连接（或已掉线）时尝试运动。"""


class OperationRefusedError(RuntimeError):
    """当前相位不允许这个操作（回放/示教/放松进行中）。"""


class RigSession:
    """九轴整机的应用层门面。界面只依赖它。"""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or config_module.load_app_config_or_default()
        self._bus: object | None = None
        self._hub: Optional[MotorHub] = None
        self._runtimes: dict[str, AxisRuntime] = {}
        self._phase = Phase.DISCONNECTED
        self._sim = False
        self._adapter = ""
        self._status = "未连接"
        self._warnings: list[str] = []
        self._hold_pending: set[str] = set()
        self._lock = threading.RLock()
        self._log_listeners: list[Callable[[str, int, bytes], None]] = []
        self._last_poll_mono = 0.0
        # 防坠守卫：只在示教松手期间 armed（见 safety/dropguard.py）
        self._guard = DropGuard(
            speed_limit=float(self._config.motion.drop_guard_deg_s),
            jump_limit=float(self._config.motion.drop_guard_jump_deg),
        )
        self._drop_events: list[DropEvent] = []
        self._alert_listeners: list[Callable[[str, str], None]] = []
        # 示教松手的硬超时（防止触摸事件丢失后一直松着力矩）；None = 没在松手
        self._release_deadline: Optional[float] = None
        # 扭矩夹紧：记录上次看到的阶段（用于"完成/失败"只提示一次）与大扭矩去抖
        self._last_clamp_phase: dict[str, str] = {}
        self._clamp_high_since: dict[str, float] = {}

    # ------------------------------------------------------------------
    # 只读
    # ------------------------------------------------------------------
    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def is_connected(self) -> bool:
        return self._bus is not None and bool(getattr(self._bus, "is_open", False))

    @property
    def is_sim(self) -> bool:
        return self._sim

    @property
    def release_seconds_left(self) -> Optional[float]:
        """离"松手自动回锁"还有多少秒；没在松手返回 ``None``。"""
        if self._release_deadline is None:
            return None
        return max(0.0, self._release_deadline - time.monotonic())

    @property
    def adapter(self) -> str:
        return self._adapter

    @property
    def hub(self) -> Optional[MotorHub]:
        return self._hub

    @property
    def bus(self) -> object | None:
        """底层总线（真机 ``CanBus`` / 仿真 ``SimCanBus``）。

        只给诊断页做"听总线 / 点名 / 盘点"用；**运动与安全一律走 session 的方法**，
        别在界面里直接 ``bus.send``。
        """
        return self._bus

    @property
    def runtimes(self) -> dict[str, AxisRuntime]:
        return dict(self._runtimes)

    def runtime(self, name: str) -> AxisRuntime:
        try:
            return self._runtimes[name]
        except KeyError:
            raise KeyError(f"未知轴 {name!r}（还没连接或配置里没有）") from None

    @property
    def link_dead(self) -> bool:
        return bool(getattr(self._bus, "link_dead", False)) if self._bus else False

    def bus_usable(self) -> bool:
        """总线开着、且没掉线，才允许下发。"""
        return self.is_connected and not self.link_dead

    # ------------------------------------------------------------------
    # 连接 / 断开
    # ------------------------------------------------------------------
    def connect(
        self,
        adapter: Optional[str] = None,
        *,
        sim: bool = False,
    ) -> None:
        """打开总线并进入 READY（全部保持）。失败时抛异常，状态保持 DISCONNECTED。"""
        self.disconnect()
        axes: Sequence[AxisConfig] = self._config.axes
        if not axes:
            raise NotConnectedError("配置里没有任何轴：请先在「设置」里配好轴表")

        bus: object
        if sim:
            from wormcontrol.sim.bus import SimCanBus

            sim_bus = SimCanBus()
            sim_bus.set_axes(axes)
            sim_bus.open("sim", self._config.bus.bitrate)
            bus = sim_bus
            label = "仿真九轴"
        else:
            from wormcontrol.bus.can_bus import CanBus

            if not adapter:
                raise NotConnectedError("没有选择适配器：请先点「刷新」再选一项")
            real_bus = CanBus(tx_min_interval_s=self._config.bus.tx_min_interval_s)
            real_bus.open(adapter, self._config.bus.bitrate)
            bus = real_bus
            label = str(adapter)

        self._bus = bus
        self._sim = bool(sim)
        self._adapter = label
        bus.add_listener(self._on_frame)  # type: ignore[attr-defined]
        try:
            bus.add_log_listener(self._on_log_frame)  # type: ignore[attr-defined]
        except Exception:
            pass

        hub = MotorHub(
            bus,  # type: ignore[arg-type]
            self._config.path,
            max_tx_per_tick=self._config.bus.max_tx_per_tick,
        )
        self._hub = hub
        self._runtimes = {
            axis.name: AxisRuntime(axis, hub.get_driver(axis.name))
            for axis in hub.axes
        }
        hub.start_lock_timer()
        self._phase = Phase.READY
        self._status = f"已连接：{label}"
        self._warnings = []
        self._hold_pending = set()
        self.hold_all("进入安全态")
        self.enter_safe_state()
        self._last_poll_mono = time.monotonic()

    def disconnect(self) -> None:
        """全轴保持 → 停控制线程 → 关总线（顺序固定，别改）。"""
        bus, hub = self._bus, self._hub
        self._bus = None
        self._hub = None
        self._runtimes = {}
        self._phase = Phase.DISCONNECTED
        self._status = "未连接"
        self._warnings = []
        self._hold_pending = set()
        self._release_deadline = None

        if hub is not None:
            try:
                hub.hold_all()
            except Exception:
                pass
            try:
                hub.stop_lock_timer()
            except Exception:
                pass
        if bus is not None:
            try:
                bus.remove_listener(self._on_frame)  # type: ignore[attr-defined]
            except Exception:
                pass
            try:
                bus.remove_log_listener(self._on_log_frame)  # type: ignore[attr-defined]
            except Exception:
                pass
            try:
                bus.close()  # type: ignore[attr-defined]
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 帧分发
    # ------------------------------------------------------------------
    def _on_frame(self, arb_id: int, data: bytes) -> None:
        """状态 listener（RX 线程）：把帧交给每轴驱动自行过滤。"""
        hub = self._hub
        if hub is None:
            return
        for axis in hub.axes:
            try:
                hub.get_driver(axis.name).on_frame(arb_id, data)
            except Exception:
                continue

    def _on_log_frame(self, direction: str, arb_id: int, data: bytes) -> None:
        for listener in list(self._log_listeners):
            try:
                listener(direction, arb_id, data)
            except Exception:
                continue

    def add_log_listener(self, callback: Callable[[str, int, bytes], None]) -> None:
        self._log_listeners.append(callback)

    def remove_log_listener(self, callback: Callable[[str, int, bytes], None]) -> None:
        try:
            self._log_listeners.remove(callback)
        except ValueError:
            pass

    # ------------------------------------------------------------------
    # 安全动作
    # ------------------------------------------------------------------
    def estop(self, reason: str = "手动急停") -> None:
        """急停：停一切运动 + **全部保持**（不松力矩）。"""
        with self._lock:
            self._guard.disarm()
            self._release_deadline = None
            self._phase = Phase.ESTOP
            self._status = f"已急停（{reason}）——全部轴保持中，确认安全后点「恢复」"
            self.hold_all()
            self._warnings = [
                f"{name}：{text}" for name, text in self._hold_report().items()
            ]
            self._notify_alert("estop", reason)

    def confirm_recover(self) -> None:
        """确认恢复：只在 ESTOP 相位下有意义；恢复后会再保持一次。"""
        if self._phase is not Phase.ESTOP:
            return
        self._phase = Phase.READY
        self._status = "已恢复（保持中）"
        self._warnings = []
        self._release_deadline = None
        self.hold_all()

    def hold_all(self, reason: str = "保持") -> None:
        """全部轴刹停并保持；没有反馈的轴记进待重试集合。"""
        hub = self._hub
        if hub is None:
            return
        hub.hold_all()
        # 没有位置的轴（例如刚上电还没收到反馈）hold 不出去，记下来每拍重试。
        # 锚点也要重试：达妙的保持帧必须带目标位置，没反馈时驱动会**故意不发**
        # （见 DamiaoDriver.hold 的注释），不重试的话它会一直停在 idle。
        for name, runtime in self._runtimes.items():
            if runtime.state().position is None:
                self._hold_pending.add(name)
            else:
                self._hold_pending.discard(name)
        _ = reason

    def enter_safe_state(self) -> None:
        """进入安全态：**全部轴原地保持，不自动动锚点**。

        连接后、退出播放/示教后都走这里。第三代原本会"把锚点开回学习夹紧位"，
        但扭矩夹紧上真机后，这个自动动作会在没人看着的时候把锚点顶到 3 N·m；
        按现场决定改成只保持：锚点要用就先点「夹紧」，就绪检查会核对状态。
        """
        hub = self._hub
        if hub is None:
            return
        for _name, runtime in self._runtimes.items():
            runtime.hold()
        self._hold_pending = {
            name for name, runtime in self._runtimes.items() if runtime.state().position is None
        }

    def hold_axis(self, name: str) -> None:
        runtime = self._runtimes.get(name)
        if runtime is None:
            return
        runtime.hold()
        self._hold_pending.discard(name)
        # 单轴回锁 → 该轴不再需要防坠监视
        self._guard.disarm()
        if not self._guard.armed:
            self._release_deadline = None
        if self._phase is Phase.TEACH and not self._guard.armed:
            self._phase = Phase.READY
        elif self._phase is Phase.JOG and not self._any_axis_jogging():
            # 松杆后不该一直显示"点动中"：所有轴都不在速度环了才回就绪
            self._phase = Phase.READY

    def _any_axis_jogging(self) -> bool:
        for runtime in self._runtimes.values():
            if runtime.state().mode == "velocity":
                return True
        return False

    def _arm_release_deadline(self, seconds: Optional[float] = None) -> None:
        """松力矩后开始计时；``seconds`` 为空时用 ``motion.max_release_s``。

        放松按“组”松手，传一个更短的组级超时（松手停留 + 3 秒），
        这样流程线程卡住时 GUI 的 :meth:`poll` 能很快兜底回锁。
        """
        if seconds is None:
            seconds = float(getattr(self._config.motion, "max_release_s", 0.0) or 0.0)
        seconds = float(seconds)
        self._release_deadline = (
            time.monotonic() + seconds if seconds > 0 else None
        )

    def release_axis(self, name: str) -> bool:
        """松**一个**轴（单轴示教）。成功返回 ``True``。

        松手即启动防坠守卫（只盯这一轴）；松开按钮/调用 :meth:`hold_axis` 会关掉。
        """
        runtime = self._runtimes.get(name)
        if runtime is None:
            return False
        if not self.bus_usable():
            raise NotConnectedError("未连接，无法松手")
        self._refuse_during_stress("单轴松手")
        self._phase = Phase.TEACH
        self._hold_pending.discard(name)
        self._guard.arm()
        self._guard.bind_axes({name})
        try:
            ok = runtime.release()
        except BaseException:
            # 驱动抛异常时不知道它到底发没发出去：立刻退出示教相位并关守卫，
            # 上层会重新保持；绝不能停在"以为在示教、其实没人管"的状态。
            self._guard.disarm()
            self._release_deadline = None
            if self._phase is Phase.TEACH:
                self._phase = Phase.READY
            raise
        if ok:
            self._arm_release_deadline()
        return ok

    def release_all_for_teach(self) -> list[str]:
        """全部松手（全松示教）。返回松手失败的轴名。**重力负载会掉臂**。"""
        if not self.bus_usable():
            raise NotConnectedError("未连接，无法松手")
        self._refuse_during_stress("全部松手")
        hub = self._hub
        if hub is None:
            return []
        self._phase = Phase.TEACH
        self._hold_pending = set()
        self._guard.arm()
        self._guard.bind_axes({axis.name for axis in self._config.joints})
        try:
            failed = hub.release_all()
        except BaseException:
            self._guard.disarm()
            self._release_deadline = None
            if self._phase is Phase.TEACH:
                self._phase = Phase.READY
            raise
        self._arm_release_deadline()
        return failed

    def force_release_all(self) -> list[str]:
        """强制卸载（过温/卡死时才用）：全部轴松力矩/失能。"""
        failed = self.release_all_for_teach()
        self._phase = Phase.READY
        self._status = "已强制卸载（松力矩）——注意：臂可能掉落"
        return failed

    def leave_teach(self) -> None:
        """退出示教：全部回锁到**当前位置**，并关掉防坠守卫。

        注意这里用 :meth:`hold_all` 而不是 :meth:`enter_safe_state`：后者会把锚点
        驱动回"夹紧位"，而退出示教这个动作**不应该带着锚点移动**——用户只是松开了
        按钮。锚点回夹紧位只发生在连接/回放结束这类明确的"进入安全态"时机。
        """
        self._guard.disarm()
        self._release_deadline = None
        self.hold_all("退出示教")
        if self._phase is Phase.TEACH:
            self._phase = Phase.READY
            self._status = "已回锁"

    # ------------------------------------------------------------------
    # 下电前放松（只对鑫械技关节）
    # ------------------------------------------------------------------
    def _refuse_during_stress(self, action: str) -> None:
        if self._phase is Phase.STRESS_RELEASE:
            raise OperationRefusedError(
                f"放松进行中：先停止并全轴保持（{action}被拒绝）"
            )

    def begin_stress_release(self) -> None:
        """进入放松相位：先全轴保持，再允许分组松手。

        只允许从 READY / JOG 进入。示教、回放、急停、未连接都必须先退出；
        这里**不**做 ``enter_safe_state``，避免顺势把锚点开去夹紧位。
        """
        with self._lock:
            if not self.bus_usable():
                raise NotConnectedError("未连接，无法放松")
            if self._phase is Phase.ESTOP:
                raise NotConnectedError("急停中：请先点「恢复」，再放松")
            if self._phase is Phase.STRESS_RELEASE:
                raise OperationRefusedError("放松已经在进行")
            if self._phase not in (Phase.READY, Phase.JOG):
                raise OperationRefusedError(
                    "当前相位不能开始放松：先结束示教/回放并回到保持态"
                )
            self._guard.disarm()
            self._release_deadline = None
            self.hold_all("放松前保持")
            self._phase = Phase.STRESS_RELEASE
            self._status = "放松：准备开始"

    def release_group(
        self,
        names: Sequence[str],
        *,
        timeout_s: Optional[float] = None,
    ) -> list[str]:
        """松开一组鑫械技关节（``0x80`` 连发两次/轴），返回实际松开的轴名。

        任一轴松手失败：立刻全轴回锁、退出放松相位并抛
        :class:`OperationRefusedError`。绝不留下“以为松了、其实有的没松”的组。
        防坠守卫只绑定这一组；松手截止时间用 ``timeout_s``（组级，短），
        默认才退回 ``motion.max_release_s``。
        """
        released: list[str] = []
        failures: list[str] = []
        with self._lock:
            if self._phase is not Phase.STRESS_RELEASE:
                raise OperationRefusedError("当前不在放松相位，拒绝松手")
            for name in names:
                runtime = self._runtimes.get(name)
                if runtime is None:
                    failures.append(f"{name}：不在运行中的轴表里")
                    continue
                if not runtime.config.is_xinxieji:
                    failures.append(f"{name}：不是鑫械技轴")
                    continue
                if runtime.release():
                    released.append(name)
                else:
                    failures.append(f"{name}：松力矩下发失败")
        if failures or not released:
            reason = "；".join(failures) or "没有可松开的轴"
            self.abort_stress_release(f"松手失败：{reason}")
            raise OperationRefusedError(f"松手失败，已全轴回锁：{reason}")
        with self._lock:
            self._guard.arm()
            self._guard.bind_axes(set(released))
            self._arm_release_deadline(timeout_s)
        return released

    def lock_group_at_current(self, names: Sequence[str]) -> list[str]:
        """把一组轴锁回**当前位置**（鑫械技 ``0x81`` 刹停保持），返回失败轴。

        为什么用 ``0x81`` 而不是 ``0xA4``：现场验证过的保持路径就是 ``0x81``，
        它不需要位置目标、就是在当前位置顶住；放松只要求“锁回当前位置”，
        不引入新的位置环语义。失败时防坠守卫保持武装，由调用方立即中止。
        """
        failed: list[str] = []
        with self._lock:
            if self._phase is not Phase.STRESS_RELEASE:
                raise OperationRefusedError("当前不在放松相位，拒绝回锁")
            for name in names:
                runtime = self._runtimes.get(name)
                if runtime is None or not runtime.config.is_xinxieji:
                    failed.append(name)
                    continue
                if runtime.hold_checked():
                    self._hold_pending.discard(name)
                else:
                    failed.append(name)
            if not failed:
                self._guard.disarm()
                self._release_deadline = None
        return failed

    def measure_iq(
        self,
        names: Sequence[str],
        *,
        timeout_s: float = 0.4,
    ) -> dict[str, Optional[float]]:
        """逐轴读转矩电流 iq（0x9C），返回 ``{轴: A|None}``。

        非鑫械技轴直接跳过（结果里不出现）。单轴超时会再试一次，仍失败记
        ``None`` —— 上层必须把“无回包”与“0 A”区分开。
        """
        result: dict[str, Optional[float]] = {}
        for name in names:
            runtime = self._runtimes.get(name)
            if runtime is None or not runtime.config.is_xinxieji:
                continue
            getter = getattr(runtime.driver, "read_iq", None)
            if not callable(getter):
                result[name] = None
                continue
            value: Optional[float] = None
            for _attempt in range(2):
                try:
                    value = getter(float(timeout_s))
                except Exception:
                    value = None
                if value is not None:
                    break
            result[name] = None if value is None else float(value)
        return result

    def end_stress_release(self, message: str = "放松完成") -> None:
        """正常结束：关守卫、全轴回锁、相位回 READY。"""
        with self._lock:
            self._guard.disarm()
            self._release_deadline = None
            self.hold_all("放松结束")
            if self._phase is Phase.STRESS_RELEASE:
                self._phase = Phase.READY
            self._status = str(message)

    def abort_stress_release(self, reason: str) -> None:
        """中止：全轴回锁；急停中不覆盖 ESTOP，断开中不回 READY。"""
        with self._lock:
            self._guard.disarm()
            self._release_deadline = None
            self.hold_all("放松中止")
            if self._phase is Phase.STRESS_RELEASE:
                self._phase = Phase.READY
            if self._phase not in (Phase.ESTOP, Phase.DISCONNECTED):
                self._status = f"放松中止：{reason}（已全轴保持）"

    # ------------------------------------------------------------------
    # 运动
    # ------------------------------------------------------------------
    def jog_axis(self, name: str, logical_dps: float) -> JogResult:
        """点动一轴（逻辑角速度 °/s；0 = 松杆 → 保持）。"""
        if not self.bus_usable():
            raise NotConnectedError("未连接，无法点动")
        self._refuse_during_stress("点动")
        runtime = self.runtime(name)
        if self._phase is Phase.ESTOP:
            raise NotConnectedError("急停中：请先点「恢复」")
        result = runtime.jog(logical_dps)
        if result.sent:
            self._phase = Phase.JOG
        return result

    def move_anchor(self, name: str, clamp: bool) -> tuple[bool, str]:
        """锚点「夹紧 / 松开」；返回 ``(是否接受, 给用户看的说明)``。

        ``clamp=True`` 且该锚点 ``clamp_style == "torque"`` 时走扭矩序列
        （快走→慢爬→到力矩停→回缩），否则走原来的“固定位置”动作。
        扭矩序列是异步的：这里只负责启动，进度由 :meth:`poll` 里的
        ``AxisSnapshot.clamp`` 带回界面。
        """
        runtime = self._runtimes.get(name)
        if runtime is None:
            return False, f"未知轴 {name!r}（还没连接或配置里没有）"
        if not self.bus_usable():
            return False, "还没连接总线：请先连接或勾「仿真模式」"
        axis = runtime.config
        anchor = axis.anchor
        if not axis.is_anchor or anchor is None:
            return False, f"{name} 不是锚点轴"
        if anchor.mode != "clamp":
            return False, f"{name} 是点动型锚点，请直接用点动控制"
        if self._phase is Phase.ESTOP:
            return False, "急停中：请先点「恢复」"
        if self._phase in (Phase.PLAYBACK, Phase.TEACH, Phase.STRESS_RELEASE):
            return False, f"{name}：回放/示教/放松中不能动锚点"

        if not clamp:
            if anchor.release_deg is None:
                return False, (
                    f"{name} 还没学习松开位：请先到「设置」页记录为松开位"
                )
            ok, clamped = runtime.move_to(
                float(anchor.release_deg), anchor.speed_deg_s
            )
            if not ok:
                return False, f"{name} 锚点动作下发失败"
            if self._phase is Phase.CLAMP:
                self._phase = Phase.READY
            return True, (
                f"{name} 正在松开 → {anchor.release_deg:.1f}°"
                + ("（已到软限位，被夹取）" if clamped else "")
            )

        if anchor.clamp_deg is None:
            return False, (
                f"{name} 还没学习夹紧位：请先到「设置」页记录为夹紧位"
            )

        # ---- 位置式：保持第二代行为 ----
        if anchor.clamp_style != "torque":
            ok, clamped = runtime.move_to(
                float(anchor.clamp_deg), anchor.speed_deg_s
            )
            if not ok:
                return False, f"{name} 锚点动作下发失败"
            return True, (
                f"{name} 正在夹紧 → {anchor.clamp_deg:.1f}°"
                + ("（已到软限位，被夹取）" if clamped else "")
            )

        # ---- 扭矩式 ----
        status = runtime.clamp_status()
        if status is not None and status.active:
            return False, f"{name} 正在夹紧/回缩中，先等它结束或点「松开」"
        if anchor.release_deg is None:
            return False, (
                f"{name} 扭矩夹紧要两个位置：请先到「设置」页记录松开位"
            )
        if abs(float(anchor.clamp_deg) - float(anchor.release_deg)) < 1e-6:
            return False, f"{name} 的夹紧位与松开位相同，无法判断夹紧方向"
        if axis.vendor != "damiao" or axis.t_max is None:
            return False, f"{name} 不是达妙（没有 t_max），不能按扭矩夹紧"
        settings = self._config.clamp
        if float(settings.torque_abort_nm) >= float(axis.t_max):
            return False, (
                f"{name} 的安全上限 {settings.torque_abort_nm:.1f} N·m 必须小于 "
                f"t_max {float(axis.t_max):.1f} N·m（先核对 config 的 t_max）"
            )
        state = runtime.state()
        if not state.online or state.position is None or state.torque is None:
            return False, f"{name} 没有位置/扭矩反馈，等 1 秒再试"

        ok, message = runtime.start_torque_clamp(settings)
        if not ok:
            return False, f"{name} 无法开始扭矩夹紧：{message}"
        self._phase = Phase.CLAMP
        self._status = (
            f"{name}：扭矩夹紧开始（{settings.torque_stop_nm:.1f} N·m 停 → "
            f"回缩到 {settings.torque_hold_lo_nm:.1f}–"
            f"{settings.torque_hold_hi_nm:.1f} N·m）"
        )
        return True, self._status

    def stop_jog(self) -> None:
        """松开摇杆：全部保持。放松中则转成“中止并回锁”。"""
        if self._phase is Phase.STRESS_RELEASE:
            self.abort_stress_release("收到全轴保持请求")
            return
        if self._phase is Phase.JOG:
            self._phase = Phase.READY
        if self._guard.armed:
            self._guard.disarm()
        self._release_deadline = None
        self.hold_all()

    def move_to_pose(
        self,
        pose: Mapping[str, float],
        *,
        speed_deg_s: Optional[float] = None,
    ) -> list[str]:
        """逐轴走到目标逻辑角（简单版；平滑回放在 record.player）。返回失败轴。"""
        if not self.bus_usable():
            raise NotConnectedError("未连接，无法运动")
        self._refuse_during_stress("运动")
        if self._phase is Phase.ESTOP:
            raise NotConnectedError("急停中：请先点「恢复」")
        failed: list[str] = []
        for name, target in pose.items():
            runtime = self._runtimes.get(name)
            if runtime is None:
                continue
            speed = speed_deg_s or runtime.config.jog_speed(self._config.motion.jog_deg_s)
            ok, _clamped = runtime.move_to(float(target), speed)
            if not ok:
                failed.append(name)
        return failed

    def capture_pose(self) -> dict[str, float]:
        """读当前姿态（逻辑角 °）。用缓存值，**不阻塞、不打断保持**。"""
        pose: dict[str, float] = {}
        for name, runtime in self._runtimes.items():
            value = runtime.logical_position()
            if value is not None:
                pose[name] = value
        return pose

    def stream_pose(
        self,
        pose: Mapping[str, float],
        speeds: Optional[Mapping[str, float]] = None,
    ) -> list[str]:
        """回放专用：按帧下发目标位置（**不做就绪检查**，由播放器开播前查一次）。

        与 :meth:`move_to_pose` 的差别：这个每 1/30 秒会被调一次，所以不做任何
        "慢操作"，也不改相位（相位由播放器负责）；失败只记进返回值，不抛。
        """
        if not self.bus_usable():
            return list(pose.keys())
        failed: list[str] = []
        for name, target in pose.items():
            runtime = self._runtimes.get(name)
            if runtime is None:
                failed.append(name)
                continue
            speed = None
            if speeds is not None:
                speed = abs(float(speeds.get(name, 0.0))) or None
            if speed is None:
                speed = runtime.config.v_cap(self._config.motion.jog_deg_s * 2.0)
            ok, _clamped = runtime.move_to(float(target), float(speed))
            if not ok:
                failed.append(name)
        return failed

    def begin_playback(self) -> None:
        """进入回放相位（播放器启动前调用）。"""
        self._refuse_during_stress("回放")
        if self._phase is Phase.ESTOP:
            raise NotConnectedError("急停中：请先点「恢复」")
        self._release_deadline = None
        self._phase = Phase.PLAYBACK
        self._status = "回放中"

    def leave_playback(self, message: str = "回放结束") -> None:
        """退出回放：回锁 + 回就绪相位。"""
        self.enter_safe_state()
        if self._phase is Phase.PLAYBACK:
            self._phase = Phase.READY
        self._status = message

    # ------------------------------------------------------------------
    # 每拍状态刷新
    # ------------------------------------------------------------------
    def _update_clamp_view(
        self,
        axes: Sequence[AxisSnapshot],
        warnings: list[str],
        now: float,
    ) -> None:
        """把各锚点的夹紧状态并进相位/告警（只读，不发帧）。

        - 有活动夹紧 → ``Phase.CLAMP``；全部结束 → 回 ``READY``。
        - 完成/失败只在阶段变化的那一拍更新一次状态栏；失败继续留在告警栏。
        - ``done`` 之后只盯“扭矩变大”：``> 上限 + 0.2`` 持续 0.5 s 才提示；
          扭矩变小不报警、不自动补（现场明确要求）。
        """
        active = False
        seen: set[str] = set()
        settings = self._config.clamp
        for item in axes:
            status = item.clamp
            if status is None:
                self._last_clamp_phase.pop(item.name, None)
                self._clamp_high_since.pop(item.name, None)
                continue
            seen.add(item.name)
            previous = self._last_clamp_phase.get(item.name)
            self._last_clamp_phase[item.name] = status.phase
            if status.active:
                active = True
            if previous != status.phase:
                if status.clamped or status.phase == "cancelled":
                    self._status = f"{item.name}：{status.describe()}"
                elif status.phase == "failed":
                    self._status = f"{item.name}：{status.describe()}"
                    self._notify_alert("warn", f"{item.name}：{status.describe()}")
            if status.phase == "failed":
                # 失败状态持续显示，直到下一次夹紧/松开把状态清掉
                warnings.append(f"{item.name}：{status.describe()}")

            if not status.clamped or item.torque is None:
                self._clamp_high_since.pop(item.name, None)
                continue
            torque = abs(float(item.torque))
            if torque > float(settings.torque_hold_hi_nm) + 0.2:
                since = self._clamp_high_since.setdefault(item.name, now)
                if now - since >= 0.5:
                    if torque > float(settings.torque_abort_nm):
                        warnings.append(
                            f"{item.name}：夹紧扭矩 {torque:.2f} N·m 已超过安全上限 "
                            f"{settings.torque_abort_nm:.1f} N·m"
                            "（保持位置没动）——检查机械/点「松开」"
                        )
                    else:
                        warnings.append(
                            f"{item.name}：夹紧扭矩偏大 {torque:.2f} N·m"
                            f"（目标 ≤{settings.torque_hold_hi_nm:.1f}），"
                            "检查是否顶到异物"
                        )
            else:
                self._clamp_high_since.pop(item.name, None)

        # 轴表里已经没有的旧状态，清掉，免得重连后误判“阶段没变”
        for name in list(self._last_clamp_phase):
            if name not in seen and name not in self._runtimes:
                self._last_clamp_phase.pop(name, None)
                self._clamp_high_since.pop(name, None)

        if active:
            if self._phase in (Phase.READY, Phase.JOG, Phase.CLAMP):
                self._phase = Phase.CLAMP
        elif self._phase is Phase.CLAMP:
            # 夹紧结束：如果还有关节在点动，不要误报“就绪”
            self._phase = Phase.JOG if self._any_axis_jogging() else Phase.READY

    def poll(self) -> SessionSnapshot:
        """界面定时调用（20~50 ms）。**只读 + 少量补发**，不做重活。"""
        now = time.monotonic()
        self._last_poll_mono = now
        hub = self._hub
        axes: list[AxisSnapshot] = []
        warnings: list[str] = []

        if self.link_dead:
            self._warnings = ["适配器已掉线（USB 连接丢失）——请拔插 → 刷新 → 重连"]

        # 待重试的"进入安全态"：现在有反馈了就补一次保持
        if (
            self._hold_pending
            and hub is not None
            and self._phase not in (Phase.ESTOP, Phase.STRESS_RELEASE)
        ):
            for name in list(self._hold_pending):
                runtime = self._runtimes.get(name)
                if runtime is None:
                    self._hold_pending.discard(name)
                    continue
                if runtime.state().position is not None:
                    runtime.hold()
                    self._hold_pending.discard(name)

        hottest: Optional[tuple[str, float]] = None
        max_current: Optional[tuple[str, float]] = None

        for axes_cfg in (hub.axes if hub is not None else []):
            runtime = self._runtimes.get(axes_cfg.name)
            if runtime is None:
                continue
            state: MotorState = runtime.state()
            position = runtime.logical_position_of(state)
            snapshot = AxisSnapshot(
                name=axes_cfg.name,
                role=axes_cfg.role,
                vendor=axes_cfg.vendor,
                label=axes_cfg.label,
                position=position,
                speed=runtime.logical_speed_of(state),
                temp=state.temp,
                iq=state.iq,
                torque=state.torque,
                online=bool(state.online),
                mode=str(state.mode),
                errors=tuple(state.errors),
                limit=axes_cfg.limit_deg,
                jog_deg_s=axes_cfg.jog_speed(self._config.motion.jog_deg_s),
                clamp=runtime.clamp_status(),
            )
            axes.append(snapshot)
            if state.temp is not None and (hottest is None or state.temp > hottest[1]):
                hottest = (axes_cfg.name, float(state.temp))
            if state.iq is not None and (max_current is None or abs(state.iq) > max_current[1]):
                max_current = (axes_cfg.name, abs(float(state.iq)))
            if not state.online:
                warnings.append(f"{axes_cfg.name} 离线（没有反馈）")
            for text in state.errors:
                warnings.append(f"{axes_cfg.name}：{text}")

        self._update_clamp_view(axes, warnings, now)

        hint = getattr(hub, "bus_hint", None) if hub is not None else None
        if hint:
            warnings.append(str(hint))

        # —— 防坠守卫：松手示教期间唯一能拦住"砸下来"的东西 ——
        if self._guard.armed and hub is not None:
            poses = {
                item.name: item.position
                for item in axes
                if item.position is not None
            }
            events = self._guard.update(poses, now)
            if events:
                self._drop_events.extend(events)
                texts = "；".join(event.text() for event in events)
                self._notify_alert("drop", texts)
                self._status = f"检测到下坠（{texts}）——已回锁"
                self.estop(f"防坠守卫：{events[0].axis}")
                warnings.append(f"防坠守卫触发：{texts}")
            blind = self._guard.blind_axes
            if blind:
                warnings.append(
                    "松手期间这些轴没有反馈、无法监测：" + "、".join(blind) + "（请扶稳）"
                )

        # —— 松手硬超时：按住式按钮丢了松开事件 / 放松线程卡住时的最后一道网 ——
        active_release = self._phase in (Phase.TEACH, Phase.STRESS_RELEASE)
        if self._release_deadline is not None:
            remaining = self._release_deadline - now
            if remaining <= 0 and active_release:
                self._release_deadline = None
                if self._phase is Phase.STRESS_RELEASE:
                    self.abort_stress_release("松手超时")
                    self._status = "放松松手超时：已自动回锁"
                    warnings.append(
                        "放松松手超时，已自动回锁；请确认机械臂已扶稳"
                    )
                    self._notify_alert("warn", "放松松手超时，已自动回锁")
                else:
                    self.leave_teach()
                    self._status = "示教松手超时：已自动回锁（可能丢失了松开事件）"
                    warnings.append(
                        "示教松手超时，已自动回锁；请重新按住并确认已扶稳机械臂"
                    )
                    self._notify_alert("warn", "示教松手超时，已自动回锁")
            elif remaining > 0 and active_release and remaining <= 30:
                warnings.append(f"松手将在 {remaining:.0f} 秒后自动回锁")
            elif not active_release:
                self._release_deadline = None

        if self._phase is Phase.ESTOP and not warnings:
            warnings.append("急停中：全部轴保持，确认安全后点「恢复」")

        tx_drops = 0
        stats: dict[str, object] = {}
        stats_getter = getattr(self._bus, "snapshot_stats", None)
        if callable(stats_getter):
            try:
                stats = dict(stats_getter())
                tx_drops = int(stats.get("tx_q_drops", 0) or 0)
            except Exception:
                stats = {}
                tx_drops = 0
        if tx_drops and self._config.bus.bandwidth_guard:
            warnings.append(
                f"发送队列有 {tx_drops} 帧被丢：总线跟不上，把「设置」里的周期频率调低一档"
            )
        backpressure = stats.get("backpressure")
        if backpressure:
            # 设备回压：这是"总线很难发出去"的最直接证据（写超时/写慢）
            warnings.append(str(backpressure))
        estop_late = int(stats.get("estop_late", 0) or 0)
        if estop_late:
            warnings.append(
                f"急停曾延迟 >200 ms（{estop_late} 次，最长 "
                f"{float(stats.get('estop_latency_ms_max', 0.0) or 0):.0f} ms）："
                "说明发帧被卡住了，先查总线是否有人应答"
            )

        self._warnings = warnings
        return SessionSnapshot(
            phase=self._phase,
            connected=self.is_connected,
            status=self._status,
            warnings=tuple(warnings),
            axes=tuple(axes),
            link_dead=self.link_dead,
            hottest=hottest,
            max_current=max_current,
            tx_drops=tx_drops,
            bus_stats=stats,
        )

    def _hold_report(self) -> dict[str, str]:
        hub = self._hub
        return {} if hub is None else hub.hold_report()

    # ------------------------------------------------------------------
    # 就绪检查 / 告警
    # ------------------------------------------------------------------
    def readiness(
        self,
        targets: Optional[Sequence[Mapping[str, float]]] = None,
        *,
        require_anchors: bool = True,
    ) -> ReadinessReport:
        """现在能不能动？（见 :mod:`wormcontrol.safety.readiness`）"""
        snapshot = self.poll()
        online = {item.name: item.online for item in snapshot.axes}
        errors = {item.name: item.errors for item in snapshot.axes}
        modes = {item.name: item.mode for item in snapshot.axes}
        return check_readiness(
            connected=snapshot.connected,
            estop=snapshot.phase is Phase.ESTOP,
            busy=snapshot.phase is Phase.STRESS_RELEASE,
            axes=self._config.axes,
            online=online,
            errors=errors,
            pose=snapshot.pose(),
            modes=modes,
            limits=limits_from_axes(self._config.axes),
            targets=targets,
            require_anchors=require_anchors,
            clamps={
                item.name: item.clamp
                for item in snapshot.axes
                if item.clamp is not None
            },
        )

    def add_alert_listener(self, callback: Callable[[str, str], None]) -> None:
        """告警回调：``(kind, text)``，kind ∈ {"estop","drop","warn"}。

        界面用它在急停/下坠时闪红条 + 手柄长震；**回调在调用方线程**里跑。
        """
        self._alert_listeners.append(callback)

    def remove_alert_listener(self, callback: Callable[[str, str], None]) -> None:
        try:
            self._alert_listeners.remove(callback)
        except ValueError:
            pass

    def _notify_alert(self, kind: str, text: str) -> None:
        for listener in list(self._alert_listeners):
            try:
                listener(kind, text)
            except Exception:
                continue

    @property
    def drop_events(self) -> tuple[DropEvent, ...]:
        return tuple(self._drop_events)

    def set_status(self, text: str) -> None:
        self._status = str(text)

    def apply_config(self, config: AppConfig) -> None:
        """热更新配置（不重建驱动、不重连）。

        只用于**不影响驱动身份**的改动：软限位、点动速度、锚点夹紧位、运动/示教参数。
        改 ID、增删轴必须重连——那些是驱动身份，换不了运行期。
        """
        self._config = config
        for axis in config.axes:
            runtime = self._runtimes.get(axis.name)
            if runtime is not None:
                runtime.config = axis


__all__ = [
    "AxisSnapshot",
    "NotConnectedError",
    "OperationRefusedError",
    "Phase",
    "RigSession",
    "SessionSnapshot",
]
