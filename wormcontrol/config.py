"""``config.json`` 的完整读/写（轴表 + 总线 + 运动 + 示教 + 手柄映射引用）。

与 :mod:`wormcontrol.hub.hub` 的分工
--------------------------------

``hub.load_axis_configs`` 只关心"建驱动需要的那些字段"（第二代契约，测试也用它）。
本模块**复用**它做校验，再把第三代新增的几个小节（``bus`` / ``motion`` /
``teaching``）解析成不可变 dataclass，供界面与安全层读取。

这样"配置合法性"仍然只有一处真相（hub 的校验器），新小节不会各写一套解析。

所有写入都走"同目录临时文件 + ``os.replace``"的原子替换（掉电不会留半截 JSON），
行尾固定 ``\\n``（与平台无关，git diff 稳定）。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from wormcontrol import paths
from wormcontrol.models import AxisConfig


class ConfigError(ValueError):
    """配置文件读写/校验失败（消息都是可直接给用户看的中文）。"""


# --------------------------------------------------------------------------
# 小节
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class BusSettings:
    """总线节拍与节流。"""

    tick_hz: float = 30.0
    """控制环每拍频率（原来叫 ``lock_hz``）。9 轴 × 30 Hz ≈ 270 帧/秒。"""

    max_tx_per_tick: int = 9
    """每拍最多发几帧。要 ≥ 轴数，否则每轴拿不到 30 Hz。"""

    tx_min_interval_s: float = 0.002
    """帧间最小间隔（≈500 帧/秒上限）。gs_usb 下比 slcan 时代的 25 ms 快得多。"""

    bitrate: int = 1_000_000
    link_probe_s: float = 0.5
    bandwidth_guard: bool = True
    """队列开始丢帧时自动暗示降档（界面给黄条建议，不偷偷改配置）。"""


@dataclass(frozen=True)
class MotionSettings:
    """点动与回放的默认参数。"""

    jog_deg_s: float = 5.0
    playback_stream_hz: float = 30.0
    hold_strategy: str = "brake"
    """锁定方式：``brake``（鑫械技 0x81 刹停保持，现场验证过）/ ``position``（0xA4）。

    重力负载的臂若发现 ``brake`` 会缓慢下沉，可切 ``position`` 让位置环顶住。
    """

    drop_guard_deg_s: float = 90.0
    """防坠守卫：松力矩状态下角速度超过它 → 立即回锁。"""

    drop_guard_jump_deg: float = 8.0
    """单拍跳变阈值（编码器异常/指令异常也会触发回锁）。"""

    max_release_s: float = 120.0
    """示教松手最长持续时间（秒）；到点自动回锁。``0`` = 关闭（不建议）。

    这是防"触摸事件丢失导致一直松着力矩"的最后一道网：按住式按钮已经处理了
    触摸取消/失焦，但操作系统仍可能吞掉事件，所以会话层再加一个硬上限。
    """


@dataclass(frozen=True)
class ClampSettings:
    """锚点扭矩夹紧的全局参数（只对 ``anchor.clamp_style == "torque"`` 的锚点有意义）。

    单位约定：扭矩 N·m，角度 °，速度 °/s。行程全部**从学习到的松开位起算**：
    前 ``free_travel_deg`` 是“自由行程”（可以用快速度），超过它才允许慢爬；
    总行程到 ``max_travel_deg`` 还没见到停止扭矩就判“空夹”。

    为什么这些是全局而不是每轴一份：两个锚点的机械结构相同，现场只需要一套
    手感；``clamp_style`` 仍按轴单独选，位置式锚点完全不受这些参数影响。
    """

    torque_stop_nm: float = 3.0
    """到多少 N·m 停止夹紧。"""

    torque_hold_hi_nm: float = 2.0
    """回缩到 ≤ 这个值就算进入保持区间。"""

    torque_hold_lo_nm: float = 1.0
    """保持区间下限；回缩跳过它就要补夹。"""

    torque_abort_nm: float = 5.0
    """安全上限：夹紧过程中超过它立即停并保持（必须 < 电机 t_max）。"""

    fast_speed_deg_s: float = 10.0
    """自由行程内的快走速度。"""

    slow_speed_deg_s: float = 1.0
    """接近末段 / 回缩 / 补夹的慢速度。"""

    free_travel_deg: float = 40.0
    """从松开位算的自由行程；< 这段就到停止扭矩 → 判“异常锁紧”。"""

    max_travel_deg: float = 120.0
    """从松开位算的最大行程；到这儿还没扭矩 → 判“空夹”并退回。"""

    timeout_s: float = 180.0
    """整个夹紧流程的超时（秒）。"""

    def __post_init__(self) -> None:
        if not (
            0.0
            < self.torque_hold_lo_nm
            < self.torque_hold_hi_nm
            < self.torque_stop_nm
            < self.torque_abort_nm
        ):
            raise ValueError(
                "clamp 扭矩参数顺序不对：应满足 "
                "0 < 回缩下限 < 回缩上限 < 停止扭矩 < 安全上限"
            )
        if self.fast_speed_deg_s <= 0.0 or self.slow_speed_deg_s <= 0.0:
            raise ValueError("clamp 的快/慢速度必须大于 0")
        if not (0.0 < self.free_travel_deg < self.max_travel_deg):
            raise ValueError(
                "clamp 行程参数不对：应满足 0 < 自由行程 < 最大行程"
            )
        if self.timeout_s <= 0.0:
            raise ValueError("clamp.timeout_s 必须大于 0")


@dataclass(frozen=True)
class UiSettings:
    """界面档：触屏/桌面、额外缩放、是否全屏启动。

    ``touch`` 取 ``auto`` / ``on`` / ``off``；``auto`` 由屏幕尺寸 + 触摸数字化仪
    决定（见 :mod:`wormcontrol.ui.theme`）。命令行 ``--touch`` 优先级最高。
    """

    touch: str = "auto"
    scale: float = 1.0
    """在系统 DPI 之外的额外缩放（0.75–1.5），默认 1.0。"""

    fullscreen: bool = False
    """触屏档是否全屏启动；默认最大化（保留标题栏，方便关窗）。"""


@dataclass(frozen=True)
class StressReleaseSettings:
    """下电前释放应力（只对鑫械技关节）。

    配置里 ``order`` 存**轴名**（例如 ``[["J1","J2","J3"],["J4"],...]``），
    这样轴名/轴表变化时不会悄悄把顺序改错。界面只让人输入数字和空格
    （例如 ``123 4 567``），数字 → 轴名的换算由界面/计划层完成。
    """

    rounds: int = 3
    """走几轮；默认 3。"""

    order: tuple[tuple[str, ...], ...] = ()
    """分组顺序；空 = 按轴表里的鑫械技关节自动分成“前 3 / 第 4 / 剩余”。"""

    release_settle_s: float = 0.6
    """每组松开后等多久再锁（秒）。"""

    lock_settle_s: float = 0.6
    """每组锁回后等多久再读转矩电流（秒）。"""

    order_error: str = ""
    """``order`` 结构不合法时的中文原因（只在运行期用，不写回文件）。

    结构坏了**不静默改成默认顺序**：界面会显示这条原因并禁止开始，
    避免用户以为顺序改了、实际跑的是另一套。
    """


@dataclass(frozen=True)
class TeachingSettings:
    """拖动示教策略。"""

    xinxieji_release: str = "off"
    """鑫械技松手方式：目前只有 ``off``（0x80 关输出）。"""

    damiao_release: str = "mit"
    """达妙松手方式：``mit``（零刚度，带反馈）/ ``disable``（失能，通常无反馈）。"""

    all_axes_confirm_s: float = 1.0
    """全松示教时"双键同时按住多久"才进入倒计时。"""


@dataclass(frozen=True)
class AppConfig:
    """一整份配置（不可变；改配置用 :func:`save_app_config` 重建）。"""

    axes: tuple[AxisConfig, ...]
    bus: BusSettings = BusSettings()
    motion: MotionSettings = MotionSettings()
    teaching: TeachingSettings = TeachingSettings()
    stress_release: StressReleaseSettings = StressReleaseSettings()
    clamp: ClampSettings = ClampSettings()
    ui: UiSettings = UiSettings()
    path: Optional[Path] = None

    def axis(self, name: str) -> AxisConfig:
        for axis in self.axes:
            if axis.name == name:
                return axis
        known = "、".join(a.name for a in self.axes)
        raise KeyError(f"未知轴名 {name!r}；已配置：{known}")

    @property
    def joints(self) -> tuple[AxisConfig, ...]:
        return tuple(a for a in self.axes if a.is_joint)

    @property
    def anchors(self) -> tuple[AxisConfig, ...]:
        return tuple(a for a in self.axes if a.is_anchor)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.joints)


# --------------------------------------------------------------------------
# 解析
# --------------------------------------------------------------------------


def _section(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = data.get(key)
    return value if isinstance(value, dict) else {}


def _num(section: Mapping[str, Any], key: str, default: float) -> float:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float(default)
    return float(value)


def _int(section: Mapping[str, Any], key: str, default: int) -> int:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        return int(default)
    return int(value)


def _bool(section: Mapping[str, Any], key: str, default: bool) -> bool:
    value = section.get(key, default)
    return bool(value) if isinstance(value, bool) else bool(default)


def _str(section: Mapping[str, Any], key: str, default: str) -> str:
    value = section.get(key, default)
    return str(value) if isinstance(value, str) and value else default


def _parse_stress_order(
    raw: Any,
) -> tuple[tuple[tuple[str, ...], ...], str]:
    """解析 ``stress_release.order``；返回 ``(分组, 错误文案)``。

    只做**结构**校验（二维数组、非空字符串）；“名字是不是鑫械技关节、有没有漏”
    属于计划层（``wormcontrol.safety.stress_release``），这里不掺进去。
    """
    if raw is None or raw == []:
        return (), ""
    if not isinstance(raw, list):
        return (), "stress_release.order 须为二维数组，例如 [[\"J1\",\"J2\",\"J3\"],[\"J4\"]]"
    groups: list[tuple[str, ...]] = []
    for index, group in enumerate(raw, 1):
        if not isinstance(group, list) or not group:
            return (), f"stress_release.order 第 {index} 组须为非空数组"
        names: list[str] = []
        for name in group:
            if not isinstance(name, str) or not name.strip():
                return (), f"stress_release.order 第 {index} 组里有非字符串或空轴名"
            names.append(name.strip())
        groups.append(tuple(names))
    return tuple(groups), ""


def parse_app_config(data: Mapping[str, Any], path: Optional[Path] = None) -> AppConfig:
    """从已解析的 JSON 字典建 :class:`AppConfig`（轴表校验交给 hub）。"""
    from wormcontrol.hub.hub import load_axis_configs

    if path is None:
        raise ConfigError("parse_app_config 需要 config 路径（用于复用 hub 的校验）")
    axes, bitrate, tick_hz = load_axis_configs(path)

    bus_raw = _section(data, "bus")
    motion_raw = _section(data, "motion")
    teach_raw = _section(data, "teaching")
    stress_raw = _section(data, "stress_release")
    clamp_raw = _section(data, "clamp")
    ui_raw = _section(data, "ui")

    bus = BusSettings(
        tick_hz=float(tick_hz),
        max_tx_per_tick=max(1, _int(bus_raw, "max_tx_per_tick", 9)),
        tx_min_interval_s=max(0.0005, _num(bus_raw, "tx_min_interval_s", 0.002)),
        bitrate=int(bitrate),
        link_probe_s=max(0.1, _num(bus_raw, "link_probe_s", 0.5)),
        bandwidth_guard=_bool(bus_raw, "bandwidth_guard", True),
    )
    release_s = max(0.0, _num(motion_raw, "max_release_s", 120.0))
    if 0.0 < release_s < 15.0:
        release_s = 15.0
    release_s = min(600.0, release_s)
    motion = MotionSettings(
        jog_deg_s=max(0.1, _num(motion_raw, "jog_deg_s", 5.0)),
        playback_stream_hz=max(5.0, _num(motion_raw, "playback_stream_hz", 30.0)),
        hold_strategy=_str(motion_raw, "hold_strategy", "brake"),
        drop_guard_deg_s=max(10.0, _num(motion_raw, "drop_guard_deg_s", 90.0)),
        drop_guard_jump_deg=max(1.0, _num(motion_raw, "drop_guard_jump_deg", 8.0)),
        max_release_s=release_s,
    )
    teaching = TeachingSettings(
        xinxieji_release=_str(teach_raw, "xinxieji_release", "off"),
        damiao_release=_str(teach_raw, "damiao_release", "mit"),
        all_axes_confirm_s=max(0.2, _num(teach_raw, "all_axes_confirm_s", 1.0)),
    )
    stress_order, stress_order_error = _parse_stress_order(
        stress_raw.get("order")
    )
    stress_release = StressReleaseSettings(
        rounds=min(20, max(1, _int(stress_raw, "rounds", 3))),
        order=stress_order,
        release_settle_s=min(10.0, max(0.1, _num(stress_raw, "release_settle_s", 0.6))),
        lock_settle_s=min(10.0, max(0.1, _num(stress_raw, "lock_settle_s", 0.6))),
        order_error=stress_order_error,
    )
    touch = _str(ui_raw, "touch", "auto").strip().lower()
    if touch not in ("auto", "on", "off"):
        touch = "auto"
    ui = UiSettings(
        touch=touch,
        scale=min(1.5, max(0.75, _num(ui_raw, "scale", 1.0))),
        fullscreen=_bool(ui_raw, "fullscreen", False),
    )
    try:
        clamp = ClampSettings(
            torque_stop_nm=_num(clamp_raw, "torque_stop_nm", 3.0),
            torque_hold_hi_nm=_num(clamp_raw, "torque_hold_hi_nm", 2.0),
            torque_hold_lo_nm=_num(clamp_raw, "torque_hold_lo_nm", 1.0),
            torque_abort_nm=_num(clamp_raw, "torque_abort_nm", 5.0),
            fast_speed_deg_s=_num(clamp_raw, "fast_speed_deg_s", 10.0),
            slow_speed_deg_s=_num(clamp_raw, "slow_speed_deg_s", 1.0),
            free_travel_deg=_num(clamp_raw, "free_travel_deg", 40.0),
            max_travel_deg=_num(clamp_raw, "max_travel_deg", 120.0),
            timeout_s=_num(clamp_raw, "timeout_s", 180.0),
        )
    except ValueError as exc:
        raise ConfigError(f"配置里的 clamp 小节不合法：{exc}") from exc
    return AppConfig(
        axes=tuple(axes),
        bus=bus,
        motion=motion,
        teaching=teaching,
        stress_release=stress_release,
        clamp=clamp,
        ui=ui,
        path=path,
    )


def load_app_config(path: Optional[Path] = None) -> AppConfig:
    """读整份配置；任何问题抛 :class:`ConfigError`（中文、可直接显示）。"""
    from wormcontrol.hub.hub import MotorHubConfigError

    target = Path(path) if path is not None else paths.config_path()
    if not target.is_file():
        raise ConfigError(f"找不到配置文件：{target}")
    try:
        text = target.read_text(encoding="utf-8")
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"配置文件 JSON 有语法错误（{target}）：{exc}") from exc
    except OSError as exc:
        raise ConfigError(f"读不了配置文件（{target}）：{exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"配置根必须是对象，实际是 {type(data).__name__}")
    try:
        return parse_app_config(data, target)
    except MotorHubConfigError as exc:
        raise ConfigError(str(exc)) from exc


def load_app_config_or_default(path: Optional[Path] = None) -> AppConfig:
    """读配置，失败时**尽力**返回一个空轴表的默认配置（界面启动用，绝不崩）。

    启动时配置坏了也要能开窗、能进诊断页看到"配置文件有错"——否则用户面对的是
    一个双击就消失的黑窗口。
    """
    try:
        return load_app_config(path)
    except ConfigError:
        return AppConfig(axes=(), path=Path(path) if path else paths.config_path())


# --------------------------------------------------------------------------
# 写回
# --------------------------------------------------------------------------


def app_config_to_json(config: AppConfig) -> dict[str, Any]:
    """把 :class:`AppConfig` 还原成 ``config.json`` 的完整字典。"""
    return {
        "config_version": 2,
        "bitrate": int(config.bus.bitrate),
        "bus": {
            "tick_hz": float(config.bus.tick_hz),
            "max_tx_per_tick": int(config.bus.max_tx_per_tick),
            "tx_min_interval_s": float(config.bus.tx_min_interval_s),
            "link_probe_s": float(config.bus.link_probe_s),
            "bandwidth_guard": bool(config.bus.bandwidth_guard),
        },
        "motion": {
            "jog_deg_s": float(config.motion.jog_deg_s),
            "playback_stream_hz": float(config.motion.playback_stream_hz),
            "hold_strategy": config.motion.hold_strategy,
            "drop_guard_deg_s": float(config.motion.drop_guard_deg_s),
            "drop_guard_jump_deg": float(config.motion.drop_guard_jump_deg),
            "max_release_s": float(config.motion.max_release_s),
        },
        "ui": {
            "touch": config.ui.touch,
            "scale": float(config.ui.scale),
            "fullscreen": bool(config.ui.fullscreen),
        },
        "teaching": {
            "xinxieji_release": config.teaching.xinxieji_release,
            "damiao_release": config.teaching.damiao_release,
            "all_axes_confirm_s": float(config.teaching.all_axes_confirm_s),
        },
        "stress_release": {
            "rounds": int(config.stress_release.rounds),
            "order": [
                [str(name) for name in group] for group in config.stress_release.order
            ],
            "release_settle_s": float(config.stress_release.release_settle_s),
            "lock_settle_s": float(config.stress_release.lock_settle_s),
        },
        "clamp": {
            "torque_stop_nm": float(config.clamp.torque_stop_nm),
            "torque_hold_hi_nm": float(config.clamp.torque_hold_hi_nm),
            "torque_hold_lo_nm": float(config.clamp.torque_hold_lo_nm),
            "torque_abort_nm": float(config.clamp.torque_abort_nm),
            "fast_speed_deg_s": float(config.clamp.fast_speed_deg_s),
            "slow_speed_deg_s": float(config.clamp.slow_speed_deg_s),
            "free_travel_deg": float(config.clamp.free_travel_deg),
            "max_travel_deg": float(config.clamp.max_travel_deg),
            "timeout_s": float(config.clamp.timeout_s),
        },
        "axes": [axis.to_json() for axis in config.axes],
    }


def save_app_config(config: AppConfig, path: Optional[Path] = None) -> Path:
    """原子写回配置文件；返回实际写入的路径。"""
    target = Path(path) if path is not None else (config.path or paths.config_path())
    payload = app_config_to_json(config)
    write_json_atomic(target, payload)
    return target


def with_axes(config: AppConfig, axes: Sequence[AxisConfig]) -> AppConfig:
    """换掉轴表，其余小节不变（设置页保存用）。"""
    return replace(config, axes=tuple(axes))


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """UTF-8 + ``indent=2`` + 尾部换行，同目录临时文件 + 原子替换。

    为什么手写临时名而不用 ``tempfile.mkstemp``：受限环境下 ``mkstemp`` 可能**挂住**
    几十秒（详见第二代 ``motion_program`` 的注释），而确定性的 ``<name>.tmp`` 在
    同目录里失败就是立刻的 ``PermissionError``。
    """
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


__all__ = [
    "AppConfig",
    "BusSettings",
    "ClampSettings",
    "ConfigError",
    "MotionSettings",
    "StressReleaseSettings",
    "TeachingSettings",
    "UiSettings",
    "app_config_to_json",
    "load_app_config",
    "load_app_config_or_default",
    "parse_app_config",
    "save_app_config",
    "with_axes",
    "write_json_atomic",
]
