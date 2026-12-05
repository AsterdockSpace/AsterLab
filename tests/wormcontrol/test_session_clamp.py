"""``RigSession.move_anchor`` 与夹紧状态并进相位/告警的测试。

用假 runtime / 假总线：不连仿真九轴，也不让电机真的动。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.config import AppConfig  # noqa: E402
from wormcontrol.core.clamp import ClampStatus  # noqa: E402
from wormcontrol.hub.session import AxisSnapshot, Phase, RigSession  # noqa: E402
from wormcontrol.models import AnchorConfig, AxisConfig, MotorState  # noqa: E402


class _Bus:
    is_open = True
    link_dead = False


class _Runtime:
    def __init__(
        self,
        axis: AxisConfig,
        *,
        position: Optional[float] = 150.0,
        torque: Optional[float] = 0.5,
        status: Optional[ClampStatus] = None,
    ) -> None:
        self.config = axis
        self.position = position
        self.torque = torque
        self.status = status
        self.calls: list[tuple[str, object]] = []

    def state(self) -> MotorState:
        return MotorState(
            position=self.position,
            torque=self.torque,
            online=self.position is not None and self.torque is not None,
            mode="lock",
        )

    def start_torque_clamp(self, clamp: object) -> tuple[bool, str]:
        self.calls.append(("start_torque_clamp", clamp))
        return True, ""

    def move_to(self, logical_deg: float, speed: float) -> tuple[bool, bool]:
        self.calls.append(("move_to", (logical_deg, speed)))
        return True, False

    def clamp_status(self) -> Optional[ClampStatus]:
        return self.status

    def hold(self) -> None:
        self.calls.append(("hold", None))


def _anchor(
    *,
    style: str = "torque",
    vendor: str = "damiao",
    t_max: Optional[float] = 10.0,
    clamp_deg: Optional[float] = 200.0,
    release_deg: Optional[float] = 140.0,
) -> AxisConfig:
    return AxisConfig(
        "L0",
        vendor,  # type: ignore[arg-type]
        8,
        mst_id=24 if vendor == "damiao" else None,
        p_max=12.5 if vendor == "damiao" else None,
        v_max=30.0 if vendor == "damiao" else None,
        t_max=t_max,
        role="anchor",
        anchor=AnchorConfig(
            mode="clamp",
            clamp_style=style,  # type: ignore[arg-type]
            clamp_deg=clamp_deg,
            release_deg=release_deg,
            tol_deg=3.0,
        ),
    )


def _session(axis: AxisConfig, runtime: Optional[_Runtime] = None) -> RigSession:
    session = RigSession(AppConfig(axes=(axis,), path=Path("config.json")))
    session._bus = _Bus()  # type: ignore[assignment]  # noqa: SLF001
    session._phase = Phase.READY  # noqa: SLF001
    session._runtimes = {axis.name: runtime or _Runtime(axis)}  # noqa: SLF001
    return session


class MoveAnchorTest(unittest.TestCase):
    def test_torque_style_starts_torque_clamp(self) -> None:
        axis = _anchor()
        runtime = _Runtime(axis)
        session = _session(axis, runtime)
        ok, message = session.move_anchor("L0", True)
        self.assertTrue(ok, message)
        self.assertEqual([call[0] for call in runtime.calls], ["start_torque_clamp"])
        self.assertIs(session.phase, Phase.CLAMP)

    def test_position_style_uses_fixed_position(self) -> None:
        axis = _anchor(style="position")
        runtime = _Runtime(axis)
        session = _session(axis, runtime)
        ok, _message = session.move_anchor("L0", True)
        self.assertTrue(ok)
        self.assertEqual(runtime.calls[0][0], "move_to")
        self.assertAlmostEqual(runtime.calls[0][1][0], 200.0)  # type: ignore[index]

    def test_release_uses_fixed_release_position(self) -> None:
        axis = _anchor()
        runtime = _Runtime(axis)
        session = _session(axis, runtime)
        ok, _message = session.move_anchor("L0", False)
        self.assertTrue(ok)
        self.assertEqual(runtime.calls[0][0], "move_to")
        self.assertAlmostEqual(runtime.calls[0][1][0], 140.0)  # type: ignore[index]

    def test_missing_clamp_position_explains(self) -> None:
        axis = _anchor(clamp_deg=None)
        session = _session(axis)
        ok, message = session.move_anchor("L0", True)
        self.assertFalse(ok)
        self.assertIn("学习", message)

    def test_missing_release_position_explains(self) -> None:
        axis = _anchor(release_deg=None)
        session = _session(axis)
        ok, message = session.move_anchor("L0", True)
        self.assertFalse(ok)
        self.assertIn("松开", message)

    def test_xinxieji_anchor_cannot_use_torque(self) -> None:
        axis = _anchor(vendor="xinxieji", t_max=None)
        session = _session(axis)
        ok, message = session.move_anchor("L0", True)
        self.assertFalse(ok)
        self.assertIn("t_max", message)

    def test_abort_at_or_above_tmax_rejected(self) -> None:
        axis = _anchor(t_max=3.0)
        session = _session(axis)
        ok, message = session.move_anchor("L0", True)
        self.assertFalse(ok)
        self.assertIn("t_max", message)

    def test_no_feedback_rejected(self) -> None:
        axis = _anchor()
        runtime = _Runtime(axis, position=None, torque=None)
        session = _session(axis, runtime)
        ok, message = session.move_anchor("L0", True)
        self.assertFalse(ok)
        self.assertIn("反馈", message)

    def test_active_clamp_is_not_restarted(self) -> None:
        axis = _anchor()
        status = ClampStatus(phase="fast", torque_nm=0.2)
        runtime = _Runtime(axis, status=status)
        session = _session(axis, runtime)
        ok, message = session.move_anchor("L0", True)
        self.assertFalse(ok)
        self.assertIn("正在", message)

    def test_estop_and_playback_refuse(self) -> None:
        axis = _anchor()
        for phase in (Phase.ESTOP, Phase.PLAYBACK, Phase.TEACH, Phase.STRESS_RELEASE):
            session = _session(axis)
            session._phase = phase  # noqa: SLF001
            ok, _message = session.move_anchor("L0", True)
            self.assertFalse(ok, phase)

    def test_not_anchor_refused(self) -> None:
        joint = AxisConfig("J1", "xinxieji", 1)
        session = _session(joint)
        ok, _message = session.move_anchor("J1", True)
        self.assertFalse(ok)


class SafeStateTest(unittest.TestCase):
    def test_enter_safe_state_holds_and_never_moves_anchor(self) -> None:
        """连接/回放结束不再自动把锚点开去夹紧位。"""
        axis = _anchor()
        runtime = _Runtime(axis)
        session = _session(axis, runtime)
        session._hub = object()  # type: ignore[assignment]  # noqa: SLF001
        session.enter_safe_state()
        self.assertEqual([call[0] for call in runtime.calls], ["hold"])


class ClampViewTest(unittest.TestCase):
    def _snapshot(
        self,
        status: Optional[ClampStatus],
        *,
        torque: Optional[float] = 1.7,
        name: str = "L0",
    ) -> AxisSnapshot:
        return AxisSnapshot(
            name=name,
            role="anchor",
            vendor="damiao",
            label=name,
            position=150.0,
            torque=torque,
            online=True,
            mode="lock",
            clamp=status,
        )

    def test_active_clamp_sets_phase_and_finished_returns_ready(self) -> None:
        axis = _anchor()
        session = _session(axis)
        warnings: list[str] = []
        session._update_clamp_view(  # noqa: SLF001
            [self._snapshot(ClampStatus(phase="fast", torque_nm=0.2))], warnings, 1.0
        )
        self.assertIs(session.phase, Phase.CLAMP)
        self.assertEqual(warnings, [])
        session._update_clamp_view(  # noqa: SLF001
            [self._snapshot(ClampStatus(phase="done", torque_nm=1.7))], warnings, 1.2
        )
        self.assertIs(session.phase, Phase.READY)

    def test_failed_clamp_adds_warning_and_status(self) -> None:
        axis = _anchor()
        session = _session(axis)
        warnings: list[str] = []
        session._update_clamp_view(  # noqa: SLF001
            [
                self._snapshot(
                    ClampStatus(
                        phase="failed",
                        reason="异常锁紧",
                        torque_nm=3.1,
                    )
                )
            ],
            warnings,
            1.0,
        )
        self.assertTrue(any("异常锁紧" in text for text in warnings))
        self.assertIn("L0", session._status)  # noqa: SLF001

    def test_high_torque_after_done_warns_only_after_half_second(self) -> None:
        axis = _anchor()
        session = _session(axis)
        warnings: list[str] = []
        done = ClampStatus(phase="done", torque_nm=1.7)
        session._update_clamp_view(  # noqa: SLF001
            [self._snapshot(done, torque=2.6)], warnings, 10.0
        )
        self.assertEqual(warnings, [])
        session._update_clamp_view(  # noqa: SLF001
            [self._snapshot(done, torque=2.6)], warnings, 10.6
        )
        self.assertTrue(any("扭矩偏大" in text for text in warnings))

    def test_low_torque_after_done_never_warns(self) -> None:
        axis = _anchor()
        session = _session(axis)
        warnings: list[str] = []
        done = ClampStatus(phase="done", torque_nm=0.2)
        for now in (10.0, 10.6, 20.0):
            session._update_clamp_view(  # noqa: SLF001
                [self._snapshot(done, torque=0.2)], warnings, now
            )
        self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
