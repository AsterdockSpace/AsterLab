"""``AxisRuntime``：把"驱动 + 轴配置"合成界面/录制/示教用的**统一逻辑角 API**。

为什么要有这一层
----------------

两家电机的原生长度单位不一样（鑫械技 °，达妙 rad），装配还可能把某个关节**装反**
或**零点不在 0**。如果让界面、录制、示教、回放各自去做换算，很快就出现"界面上是
正的、录下来是反的、回放撞限位"这类事故。

所以全工程只在这里做一次转换：

::

    驱动原生值  --vendor-->  原始角（°）  --dir/zero-->  逻辑角（°）
    逻辑角（°）  --dir/zero-->  原始角（°）  --vendor-->  驱动原生值

约定（与 :mod:`wormcontrol.models` 的 docstring 一致）：

- 逻辑角一律**度**，是界面上、存盘里、规划器里唯一存在的角度；
- 软限位 ``limit_deg`` 判的是逻辑角；
- ``dir`` / ``zero_deg`` / ``limit_deg`` 的默认值让逻辑角 == 原始角 == 第二代行为。

本层不持有总线、不发帧（发帧交给驱动），也不 import 任何界面库 —— 可以单独单测。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from wormcontrol.core.units import deg_to_rad, rad_to_deg
from wormcontrol.drivers.base import MotorDriver
from wormcontrol.models import AxisConfig, MotorState

if TYPE_CHECKING:  # pragma: no cover - 只为类型检查，避免 hub→config 的循环导入
    from wormcontrol.config import ClampSettings
    from wormcontrol.core.clamp import ClampStatus


def native_to_deg(vendor: str, value: float) -> float:
    """驱动原生位置 → 度。鑫械技本来就是度，达妙是弧度。"""
    return float(value) if vendor == "xinxieji" else rad_to_deg(float(value))


def deg_to_native(vendor: str, deg: float) -> float:
    """度 → 驱动原生位置。"""
    return float(deg) if vendor == "xinxieji" else deg_to_rad(float(deg))


def native_speed_to_dps(vendor: str, value: float) -> float:
    """驱动原生速度 → °/s。"""
    return float(value) if vendor == "xinxieji" else rad_to_deg(float(value))


def dps_to_native_speed(vendor: str, dps: float) -> float:
    """°/s → 驱动原生速度。"""
    return float(dps) if vendor == "xinxieji" else deg_to_rad(float(dps))


@dataclass
class JogResult:
    """一次点动请求的结果（界面据此提示"被限位拦住了"）。"""

    sent: bool
    clamped: bool = False
    speed_deg_s: float = 0.0
    reason: str = ""


class AxisRuntime:
    """单轴的运行期门面（配置 + 驱动 + 换算 + 限位）。

    线程模型：与驱动一致 —— ``get_state`` / ``jog`` / ``hold`` 由界面线程调用，
    驱动内部自己保证"只做单字段赋值 + 事件唤醒"。
    """

    def __init__(self, config: AxisConfig, driver: MotorDriver) -> None:
        self.config = config
        self.driver = driver

    # ---- 身份 ----
    @property
    def name(self) -> str:
        return self.config.name

    @property
    def is_anchor(self) -> bool:
        return self.config.is_anchor

    # ---- 状态 ----
    def state(self) -> MotorState:
        try:
            return self.driver.get_state()
        except Exception:  # pragma: no cover - 驱动异常不该打穿界面刷新
            return MotorState()

    def logical_position(self) -> Optional[float]:
        """当前逻辑角（°）；没有反馈返回 ``None``。"""
        return self.logical_position_of(self.state())

    def logical_speed(self) -> Optional[float]:
        """当前逻辑角速度（°/s）。"""
        return self.logical_speed_of(self.state())

    def logical_position_of(self, state: MotorState) -> Optional[float]:
        """用**已经取到的**状态算逻辑角（界面每拍刷新时省掉重复的 get_state）。"""
        if state.position is None:
            return None
        raw_deg = native_to_deg(self.config.vendor, float(state.position))
        return self.config.to_logical(raw_deg)

    def logical_speed_of(self, state: MotorState) -> Optional[float]:
        """用已经取到的状态算逻辑角速度。"""
        if state.velocity is None:
            return None
        return native_speed_to_dps(self.config.vendor, float(state.velocity))

    # ---- 换算 ----
    def native_position_for(self, logical_deg: float) -> float:
        """逻辑角 → 驱动 ``go_to_position`` 要的原生值。"""
        return deg_to_native(self.config.vendor, self.config.to_raw(logical_deg))

    def native_speed_for(self, deg_s: float) -> float:
        """逻辑角速度 → 驱动原生速度。"""
        return dps_to_native_speed(self.config.vendor, deg_s)

    # ---- 运动 ----
    def jog(self, logical_dps: float) -> JogResult:
        """按逻辑角速度点动；越限位则**夹住并停**（不硬怼）。

        ``logical_dps`` 为 0 表示"松杆"：这里不发 0 速度，而是**直接保持**，
        因为对达妙"速度=0"是电流顶住（发热），保持才是省力的正确姿势。
        """
        speed = float(logical_dps)
        if abs(speed) < 1e-9:
            self.hold()
            return JogResult(sent=False, speed_deg_s=0.0, reason="松杆，转保持")

        speed, blocked = self._limit_jog_speed(speed)
        if blocked:
            self.hold()
            return JogResult(
                sent=False, clamped=True, speed_deg_s=0.0, reason="已到软限位，拒绝继续"
            )

        try:
            self.driver.set_speed(self.native_speed_for(speed))
            return JogResult(sent=True, speed_deg_s=speed)
        except Exception as exc:  # pragma: no cover - 驱动异常
            return JogResult(sent=False, reason=f"点动失败：{exc}")

    def _limit_jog_speed(self, speed: float) -> tuple[float, bool]:
        """按"当前位置 + 速度方向"判断是否已经顶到软限位。"""
        config = self.config
        if config.limit_deg is None:
            return speed, False
        current = self.logical_position()
        if current is None:
            # 没有反馈就没法判断限位。此时**不阻止**（否则没反馈的轴永远动不了），
            # 但把速度压到很小，给用户反应时间。
            return speed * 0.5, False
        lo = float(min(config.limit_deg))
        hi = float(max(config.limit_deg))
        if speed > 0 and current >= hi:
            return 0.0, True
        if speed < 0 and current <= lo:
            return 0.0, True
        # 距限位 2° 内：按比例减速，避免"顶到才停"的顿挫
        margin = 2.0
        if speed > 0 and current > hi - margin:
            scale = max(0.15, (hi - current) / margin)
            return speed * scale, False
        if speed < 0 and current < lo + margin:
            scale = max(0.15, (current - lo) / margin)
            return speed * scale, False
        return speed, False

    def hold(self) -> None:
        """原地保持（安全态）。失败不抛 —— 界面要能继续刷新。"""
        try:
            self.driver.hold()
        except Exception:
            pass

    def hold_checked(self) -> bool:
        """原地保持，并返回是否**下发成功**（释放应力回锁用它汇总失败轴）。

        与 :meth:`hold` 的差别只在返回值：``hold`` 吞异常是为了界面刷新不被打断；
        释放应力流程需要知道“哪一轴没锁上”，所以额外提供这个带结果的方法。
        """
        try:
            self.driver.hold()
            return True
        except Exception:
            return False

    def release(self) -> bool:
        """松力矩（示教）。成功返回 ``True``。**重力负载会掉臂，调用方负责安全流程**。"""
        try:
            self.driver.release()
            return True
        except Exception:
            return False

    def move_to(self, logical_deg: float, speed_deg_s: float) -> tuple[bool, bool]:
        """走到逻辑角；返回 ``(是否下发, 是否被限位夹取)``。"""
        target, clamped = self.config.clamp_logical(logical_deg)
        speed = max(0.1, abs(float(speed_deg_s)))
        try:
            self.driver.go_to_position(
                self.native_position_for(target), self.native_speed_for(speed)
            )
            return True, clamped
        except Exception:
            return False, clamped

    # ---- 扭矩夹紧（达妙锚点） ----
    def start_torque_clamp(self, clamp: "ClampSettings") -> tuple[bool, str]:
        """按扭矩夹紧；返回 ``(是否开始, 说明)``。

        这里负责把**逻辑角**换算成**原始角**（``dir`` / ``zero_deg``）并算出
        夹紧方向；驱动只认原始角。没学过位置 / 不是达妙 / 没有 t_max 都拒绝。
        """
        axis = self.config
        anchor = axis.anchor
        if anchor is None or anchor.mode != "clamp":
            return False, f"{self.name} 不是两态夹紧锚点"
        if anchor.clamp_deg is None or anchor.release_deg is None:
            return False, (
                f"{self.name} 还没学习夹紧位/松开位："
                "请先到「设置」页记录两个位置"
            )
        if abs(float(anchor.clamp_deg) - float(anchor.release_deg)) < 1e-6:
            return False, f"{self.name} 的夹紧位与松开位相同，无法判断夹紧方向"
        if axis.t_max is None:
            return False, f"{self.name} 没有 t_max，无法按扭矩夹紧（仅达妙支持）"
        starter = getattr(self.driver, "start_torque_clamp", None)
        if not callable(starter):
            return False, f"{self.name} 的驱动不支持扭矩夹紧（仅达妙支持）"

        raw_clamp = axis.to_raw(float(anchor.clamp_deg))
        raw_release = axis.to_raw(float(anchor.release_deg))
        direction = 1 if raw_clamp >= raw_release else -1
        try:
            return starter(
                direction=direction,
                fast_deg_s=float(clamp.fast_speed_deg_s),
                slow_deg_s=float(clamp.slow_speed_deg_s),
                stop_nm=float(clamp.torque_stop_nm),
                hold_hi_nm=float(clamp.torque_hold_hi_nm),
                hold_lo_nm=float(clamp.torque_hold_lo_nm),
                abort_nm=float(clamp.torque_abort_nm),
                free_travel_deg=float(clamp.free_travel_deg),
                max_travel_deg=float(clamp.max_travel_deg),
                timeout_s=float(clamp.timeout_s),
                release_deg=raw_release,
                clamp_deg=raw_clamp,
                tol_deg=abs(float(anchor.tol_deg)),
            )
        except Exception as exc:  # 驱动异常不能打穿界面
            return False, f"{self.name} 扭矩夹紧启动失败：{exc}"

    def clamp_status(self) -> Optional["ClampStatus"]:
        """最近一次扭矩夹紧状态；没夹过/不支持返回 ``None``。"""
        getter = getattr(self.driver, "clamp_status", None)
        if not callable(getter):
            return None
        try:
            return getter()
        except Exception:
            return None

    def clear_fault(self) -> None:
        try:
            self.driver.clear_fault()
        except Exception:
            pass

    def enable(self) -> None:
        try:
            self.driver.enable()
        except Exception:
            pass


__all__ = [
    "AxisRuntime",
    "JogResult",
    "deg_to_native",
    "dps_to_native_speed",
    "native_speed_to_dps",
    "native_to_deg",
]
