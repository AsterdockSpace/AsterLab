"""锚点「扭矩夹紧」的纯控制状态机（不碰总线、驱动、界面）。

为什么单独成模块
----------------
夹紧是**有先后顺序、有超时、有回退**的一组动作，把它塞进驱动或界面都会让两边
都难以测试。这里只做一件事：给定"当前角度 + 当前扭矩 + 时间"，回答"下一步把
目标角放到哪、用多快、还是原地保持"。

单位
----
位置/目标/行程一律是**原始角度（°）**（达妙驱动进出处用 ``rad_to_deg`` 换算），
速度是 ``°/s``，扭矩是 **N·m**。扭矩一律取绝对值判断，不依赖正负号。

安全语义（与 docs/锚点扭矩夹紧.md 一致）
----------------------------------------
- 快走只在"自由行程内 + 扭矩 < 回缩下限"时允许；否则 1°/s 慢爬。
- 自由行程内就到停止扭矩 → 判**异常锁紧**，退到学习松开位并报警。
- 总行程到最大行程仍没到停止扭矩 → 判**空夹**，退到学习松开位并报警。
- 回缩到 1–2 N·m 停；跳过下限就补夹，最多补 2 次，之后接受 <2 N·m。
- 扭矩到安全上限、反馈中断、电机报错、超时 → 立即停并保持（不松力矩）。
- 停止/失败后都只"保持当前位置"，是否松开由调用方决定。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

ClampPhase = str
"""阶段名（用字符串而不是 Enum：要直接进日志/界面，少一层转换）。"""

ACTIVE_PHASES: tuple[str, ...] = (
    "fast",
    "slow",
    "settle_stop",
    "backoff",
    "settle_ok",
    "reengage",
    "retract",
)
"""还在动作中的阶段；其余（done/done_loose/failed/cancelled）都是终态。"""

_SETTLE_S = 0.2
"""接触/回缩后等扭矩稳定的时间（秒）。"""

_LOOKAHEAD_DEG = 2.0
"""目标角始终放在当前位置前面这么多度。

必须大于达妙驱动的 ``_ARRIVE_EPS_RAD``（≈1.15°）：否则目标会被驱动当成"已到位"，
每拍把 v_des 清零，表现为走走停停。控制线程就算停一拍，最多也只多走约 2°。
"""

_ARRIVE_TOL_DEG = 0.5
"""回退到松开位的到位容差。"""

_MAX_REENGAGES = 2
"""补夹最多重试几次；之后按 <回缩上限 接受（现场定的规则）。"""

_MAX_CORRECTIONS = 6
"""回缩/补夹来回修正的硬上限，防止窄区间里无限找。"""


@dataclass(frozen=True)
class ClampTuning:
    """一次夹紧的全部输入（由驱动/运行期换算好单位后传入）。"""

    direction: int
    """夹紧方向：+1 = 朝角度增大方向；-1 = 相反。"""

    fast_speed_deg_s: float
    slow_speed_deg_s: float
    stop_nm: float
    hold_hi_nm: float
    hold_lo_nm: float
    abort_nm: float
    free_travel_deg: float
    max_travel_deg: float
    timeout_s: float
    release_deg: float
    """学习到的松开位（原始角度 °）。行程、回退终点都从它算。"""

    clamp_deg: float
    """学习到的夹紧位（原始角度 °）：只用于判断"是不是已经夹着"。"""

    tol_deg: float = 3.0
    """判断"已到夹紧位附近"的容差。"""

    settle_s: float = _SETTLE_S
    lookahead_deg: float = _LOOKAHEAD_DEG
    arrive_tol_deg: float = _ARRIVE_TOL_DEG
    max_reengages: int = _MAX_REENGAGES
    max_corrections: int = _MAX_CORRECTIONS


@dataclass(frozen=True)
class ClampStep:
    """控制器输出：把目标角放到 ``target_deg``，速度 ``speed_deg_s``；或原地保持。"""

    target_deg: Optional[float] = None
    speed_deg_s: float = 0.0
    hold: bool = False


@dataclass(frozen=True)
class ClampStatus:
    """给界面/就绪检查看的一份只读快照。"""

    phase: ClampPhase
    reason: str = ""
    torque_nm: Optional[float] = None
    final_torque_nm: Optional[float] = None
    travel_deg: float = 0.0
    reengages: int = 0
    corrections: int = 0

    @property
    def active(self) -> bool:
        return self.phase in ACTIVE_PHASES

    @property
    def clamped(self) -> bool:
        return self.phase in ("done", "done_loose")

    @property
    def failed(self) -> bool:
        return self.phase in ("failed", "cancelled")

    def describe(self) -> str:
        """一句中文（界面直接显示；失败时带原因）。"""
        torque = "—" if self.torque_nm is None else f"{self.torque_nm:.2f} N·m"
        if self.phase == "fast":
            return f"快走接近中（{torque}）"
        if self.phase == "slow":
            return f"慢爬接触中（{torque}）"
        if self.phase == "settle_stop":
            return f"已到停止扭矩，等稳定…（{torque}）"
        if self.phase == "backoff":
            return f"回缩中（{torque}，目标 1–2 N·m）"
        if self.phase == "settle_ok":
            return f"等扭矩稳定…（{torque}）"
        if self.phase == "reengage":
            return f"扭矩偏低，补夹中（{torque}）"
        if self.phase == "retract":
            return f"退回松开位…（{torque}）"
        if self.phase == "done":
            return f"已夹紧（{torque}）"
        if self.phase == "done_loose":
            return f"已夹紧（扭矩偏低 {torque}）"
        if self.phase == "failed":
            return (
                f"夹紧失败：{self.reason}（{torque}）"
                if self.reason
                else f"夹紧失败（{torque}）"
            )
        if self.phase == "cancelled":
            return f"已取消：{self.reason}" if self.reason else "已取消"
        return f"{self.phase}（{torque}）"


class ClampController:
    """单轴一次夹紧流程的状态机。

    调用约定：
    1. ``begin(now, position, torque)`` 开始并拿到第一拍；
    2. 之后每拍 ``update(...)``；``status().active`` 为 False 即结束；
    3. 外部动作（保持/松开/急停/点动）调用 ``cancel(reason)``。
    """

    def __init__(self, tuning: ClampTuning) -> None:
        self.tuning = tuning
        self._phase: ClampPhase = "failed"
        self._reason = ""
        self._torque: Optional[float] = None
        self._final_torque: Optional[float] = None
        self._travel = 0.0
        self._trigger_travel = 0.0
        self._deadline = 0.0
        self._settle_until = 0.0
        self._reengages = 0
        self._corrections = 0
        self._retract_kind = ""
        self._done = False

    # ------------------------------------------------------------------
    # 只读
    # ------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self._phase in ACTIVE_PHASES

    @property
    def finished(self) -> bool:
        return self._done

    def status(self) -> ClampStatus:
        return ClampStatus(
            phase=self._phase,
            reason=self._reason,
            torque_nm=self._torque,
            final_torque_nm=self._final_torque,
            travel_deg=self._travel,
            reengages=self._reengages,
            corrections=self._corrections,
        )

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def begin(
        self,
        now: float,
        position_deg: float,
        torque_nm: Optional[float],
        *,
        online: bool = True,
        errors: Sequence[str] = (),
    ) -> ClampStep:
        """开始一次夹紧；按起点状态决定第一拍。"""
        self._deadline = float(now) + float(self.tuning.timeout_s)
        self._settle_until = 0.0
        self._reengages = 0
        self._corrections = 0
        self._done = False
        self._torque = None if torque_nm is None else abs(float(torque_nm))
        self._travel = self._travel_of(position_deg)

        if not online:
            return self._fail("没有位置/扭矩反馈，无法夹紧")
        if errors:
            return self._fail(f"电机报错：{errors[0]}")
        if self._torque is None:
            return self._fail("没有扭矩反馈，无法夹紧")
        if self._torque >= self.tuning.abort_nm:
            return self._fail(self._abort_reason())

        if self._torque >= self.tuning.stop_nm:
            if self._travel < self.tuning.free_travel_deg:
                return self._enter_retract(now, "abnormal", position_deg)
            return self._enter_backoff(now, position_deg)

        if (
            self._near_clamp(position_deg)
            and self.tuning.hold_lo_nm <= self._torque <= self.tuning.hold_hi_nm
        ):
            return self._finish_done(loose=False)

        if (
            self._travel < self.tuning.free_travel_deg
            and self._torque < self.tuning.hold_lo_nm
        ):
            return self._enter_fast(now, position_deg)
        return self._enter_slow(now, position_deg)

    def update(
        self,
        now: float,
        position_deg: float,
        torque_nm: Optional[float],
        *,
        online: bool = True,
        errors: Sequence[str] = (),
    ) -> ClampStep:
        """推进一拍；终态之后重复调用只会返回“保持”。"""
        if self._done:
            return self._hold_step()

        self._travel = self._travel_of(position_deg)
        self._torque = None if torque_nm is None else abs(float(torque_nm))

        if not online:
            return self._fail("位置/扭矩反馈中断，已停止并保持")
        if errors:
            return self._fail(f"电机报错：{errors[0]}")
        if self._torque is None:
            return self._fail("没有扭矩反馈，已停止并保持")
        if self._torque >= self.tuning.abort_nm:
            return self._fail(self._abort_reason())
        if now > self._deadline:
            if self._phase in ("fast", "slow"):
                return self._enter_retract(now, "timeout", position_deg)
            return self._fail("夹紧超时，已停止并保持")

        if self._phase == "fast":
            if self._torque >= self.tuning.stop_nm:
                if self._travel < self.tuning.free_travel_deg:
                    return self._enter_retract(now, "abnormal", position_deg)
                return self._enter_settle(now, "settle_stop")
            if self._travel >= self.tuning.max_travel_deg:
                return self._enter_retract(now, "no_contact", position_deg)
            if (
                self._travel >= self.tuning.free_travel_deg
                or self._torque >= self.tuning.hold_lo_nm
            ):
                return self._enter_slow(now, position_deg)
            return self._move(
                position_deg, self.tuning.direction * self.tuning.fast_speed_deg_s
            )

        if self._phase == "slow":
            if self._torque >= self.tuning.stop_nm:
                if self._travel < self.tuning.free_travel_deg:
                    return self._enter_retract(now, "abnormal", position_deg)
                return self._enter_settle(now, "settle_stop")
            if self._travel >= self.tuning.max_travel_deg:
                return self._enter_retract(now, "no_contact", position_deg)
            return self._move(
                position_deg, self.tuning.direction * self.tuning.slow_speed_deg_s
            )

        if self._phase == "settle_stop":
            if now < self._settle_until:
                return self._hold_step()
            if self._torque > self.tuning.hold_hi_nm:
                return self._enter_backoff(now, position_deg)
            if self._torque >= self.tuning.hold_lo_nm:
                return self._finish_done(loose=False)
            return self._resolve_low(now, position_deg)

        if self._phase == "backoff":
            if self._torque <= self.tuning.hold_hi_nm:
                return self._enter_settle(now, "settle_ok")
            if self._travel <= 0.0:
                return self._fail(
                    f"回缩到松开位扭矩仍为 {self._torque:.2f} N·m"
                    f"（目标 ≤{self.tuning.hold_hi_nm:.1f}）"
                )
            return self._move(
                position_deg,
                -self.tuning.direction * self.tuning.slow_speed_deg_s,
                backoff=True,
            )

        if self._phase == "settle_ok":
            if now < self._settle_until:
                return self._hold_step()
            if self._torque > self.tuning.hold_hi_nm:
                return self._enter_backoff(now, position_deg)
            if self._torque >= self.tuning.hold_lo_nm:
                return self._finish_done(loose=False)
            return self._resolve_low(now, position_deg)

        if self._phase == "reengage":
            if self._torque >= self.tuning.stop_nm:
                if self._travel < self.tuning.free_travel_deg:
                    return self._enter_retract(now, "abnormal", position_deg)
                return self._enter_backoff(now, position_deg)
            if self._torque >= self._reengage_target_nm():
                return self._enter_settle(now, "settle_ok")
            if self._travel >= self.tuning.max_travel_deg:
                return self._finish_done(loose=True)
            return self._move(
                position_deg, self.tuning.direction * self.tuning.slow_speed_deg_s
            )

        if self._phase == "retract":
            if self._at_release(position_deg):
                return self._finish_retract()
            return self._retract_step(position_deg)

        return self._hold_step()

    def cancel(self, reason: str = "手动取消") -> ClampStatus:
        """外部动作要求停止：原地保持并标记取消（已终态则不动）。"""
        if self._done:
            return self.status()
        self._done = True
        self._phase = "cancelled"
        self._reason = str(reason)
        return self.status()

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _travel_of(self, position_deg: float) -> float:
        return self.tuning.direction * (float(position_deg) - self.tuning.release_deg)

    def _near_clamp(self, position_deg: float) -> bool:
        offset = self.tuning.direction * (
            float(position_deg) - self.tuning.clamp_deg
        )
        return offset >= -abs(self.tuning.tol_deg)

    def _at_release(self, position_deg: float) -> bool:
        offset = self.tuning.direction * (
            float(position_deg) - self.tuning.release_deg
        )
        return offset <= abs(self.tuning.arrive_tol_deg)

    def _reengage_target_nm(self) -> float:
        lo = self.tuning.hold_lo_nm
        hi = self.tuning.hold_hi_nm
        return lo + 0.5 * (hi - lo)

    def _abort_reason(self) -> str:
        torque = 0.0 if self._torque is None else self._torque
        return (
            f"扭矩超过安全上限 {self.tuning.abort_nm:.1f} N·m"
            f"（实测 {torque:.2f}），已停止并保持"
        )

    def _enter_fast(self, now: float, position_deg: float) -> ClampStep:
        _ = now
        self._phase = "fast"
        self._reason = ""
        return self._move(
            position_deg, self.tuning.direction * self.tuning.fast_speed_deg_s
        )

    def _enter_slow(self, now: float, position_deg: float) -> ClampStep:
        _ = now
        self._phase = "slow"
        self._reason = ""
        return self._move(
            position_deg, self.tuning.direction * self.tuning.slow_speed_deg_s
        )

    def _enter_settle(self, now: float, phase: str) -> ClampStep:
        self._phase = phase
        self._reason = ""
        self._settle_until = float(now) + max(0.0, self.tuning.settle_s)
        return self._hold_step()

    def _enter_backoff(self, now: float, position_deg: float) -> ClampStep:
        _ = now
        self._corrections += 1
        if self._corrections > self.tuning.max_corrections:
            return self._resolve_stuck()
        self._phase = "backoff"
        self._reason = ""
        return self._move(
            position_deg,
            -self.tuning.direction * self.tuning.slow_speed_deg_s,
            backoff=True,
        )

    def _enter_reengage(self, now: float, position_deg: float) -> ClampStep:
        _ = now
        self._reengages += 1
        self._corrections += 1
        if self._corrections > self.tuning.max_corrections:
            return self._resolve_stuck()
        self._phase = "reengage"
        self._reason = ""
        return self._move(
            position_deg, self.tuning.direction * self.tuning.slow_speed_deg_s
        )

    def _resolve_low(self, now: float, position_deg: float) -> ClampStep:
        """扭矩低于下限：还能补夹就补，补够了按 <上限 接受。"""
        if self._reengages >= self.tuning.max_reengages:
            return self._finish_done(loose=True)
        return self._enter_reengage(now, position_deg)

    def _resolve_stuck(self) -> ClampStep:
        """来回修正太多：按当前位置收尾，<上限接受、否则报警。"""
        torque = 0.0 if self._torque is None else self._torque
        if torque < self.tuning.hold_hi_nm:
            self._done = True
            self._phase = "done_loose"
            self._reason = "来回修正次数已达上限，按当前扭矩接受"
            self._final_torque = torque
            return self._hold_step()
        return self._fail(
            f"在 {self.tuning.hold_lo_nm:.1f}–{self.tuning.hold_hi_nm:.1f} N·m"
            " 之间来回修正次数过多，已停止并保持"
        )

    def _enter_retract(
        self, now: float, kind: str, position_deg: float
    ) -> ClampStep:
        _ = now
        self._retract_kind = kind
        self._trigger_travel = self._travel
        self._phase = "retract"
        self._reason = ""
        return self._retract_step(position_deg)

    def _retract_step(self, position_deg: float) -> ClampStep:
        # 异常锁紧：慢退（有负载，稳一点）；空夹/超时：快退（没夹住东西）
        speed = (
            self.tuning.slow_speed_deg_s
            if self._retract_kind == "abnormal"
            else self.tuning.fast_speed_deg_s
        )
        return self._move_to(position_deg, self.tuning.release_deg, speed)

    def _finish_retract(self) -> ClampStep:
        if self._retract_kind == "abnormal":
            reason = (
                f"异常锁紧：从松开位只转了 {max(0.0, self._trigger_travel):.0f}°"
                f"（<{self.tuning.free_travel_deg:.0f}°）就到 "
                f"{self.tuning.stop_nm:.1f} N·m，已退回松开位"
            )
        elif self._retract_kind == "no_contact":
            reason = (
                f"没有夹到：从松开位转了 {max(0.0, self._trigger_travel):.0f}°"
                f"（上限 {self.tuning.max_travel_deg:.0f}°）仍未到 "
                f"{self.tuning.stop_nm:.1f} N·m，已退回松开位"
            )
        else:
            reason = "夹紧超时，已退回松开位"
        return self._fail(reason)

    def _finish_done(self, *, loose: bool) -> ClampStep:
        self._done = True
        self._phase = "done_loose" if loose else "done"
        self._reason = "扭矩偏低，按当前值接受" if loose else ""
        self._final_torque = 0.0 if self._torque is None else self._torque
        return self._hold_step()

    def _fail(self, reason: str) -> ClampStep:
        self._done = True
        self._phase = "failed"
        self._reason = str(reason)
        return self._hold_step()

    def _clamp_target(self, target_deg: float, *, backoff: bool = False) -> float:
        """把目标限制在 [松开位, 松开位 + 最大行程] 之间。"""
        t = self.tuning
        if backoff:
            if t.direction * (target_deg - t.release_deg) < 0.0:
                return t.release_deg
            return target_deg
        cap = t.release_deg + t.direction * t.max_travel_deg
        if t.direction * (target_deg - cap) > 0.0:
            return cap
        return target_deg

    def _move(
        self,
        position_deg: float,
        signed_speed_deg_s: float,
        *,
        backoff: bool = False,
    ) -> ClampStep:
        """朝 ``signed_speed`` 的方向把目标放到前面 ``lookahead`` 度。

        ``backoff`` 是**相对夹紧方向**的语义：回缩时目标不能越过松开位；
        不能拿"位置朝负方向"来判断，因为 ``direction=-1`` 时回缩是朝正方向。
        """
        move_dir = 1 if signed_speed_deg_s >= 0 else -1
        target = float(position_deg) + move_dir * abs(self.tuning.lookahead_deg)
        target = self._clamp_target(target, backoff=backoff)
        return ClampStep(
            target_deg=target,
            speed_deg_s=abs(float(signed_speed_deg_s)),
            hold=False,
        )

    def _move_to(
        self, position_deg: float, target_deg: float, speed_deg_s: float
    ) -> ClampStep:
        _ = position_deg
        return ClampStep(
            target_deg=self._clamp_target(target_deg),
            speed_deg_s=abs(float(speed_deg_s)),
            hold=False,
        )

    def _hold_step(self) -> ClampStep:
        return ClampStep(target_deg=None, speed_deg_s=0.0, hold=True)


__all__ = [
    "ACTIVE_PHASES",
    "ClampController",
    "ClampPhase",
    "ClampStatus",
    "ClampStep",
    "ClampTuning",
]
