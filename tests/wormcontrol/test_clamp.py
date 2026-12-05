"""锚点扭矩夹紧的纯状态机测试（不碰总线、不碰 Qt）。

用一根"弹簧"模拟接触：位置越过接触点后扭矩线性上升。时间是自己推进的，
所以 0.2 s 稳定等待不会让测试真的睡 20 秒。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Callable, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.core.clamp import ClampController, ClampStatus, ClampTuning  # noqa: E402


def _tuning(**overrides: object) -> ClampTuning:
    base = dict(
        direction=1,
        fast_speed_deg_s=10.0,
        slow_speed_deg_s=1.0,
        stop_nm=3.0,
        hold_hi_nm=2.0,
        hold_lo_nm=1.0,
        abort_nm=5.0,
        free_travel_deg=40.0,
        max_travel_deg=120.0,
        timeout_s=180.0,
        release_deg=0.0,
        clamp_deg=60.0,
        tol_deg=3.0,
    )
    base.update(overrides)
    return ClampTuning(**base)  # type: ignore[arg-type]


def _run(
    torque_at: Callable[[float], float],
    *,
    tuning: Optional[ClampTuning] = None,
    start: float = 0.0,
    speed_scale: float = 1.0,
    max_steps: int = 30000,
    fail_online_after: Optional[int] = None,
    errors_after: Optional[int] = None,
) -> tuple[ClampStatus, float, list[tuple[str, float, float, float]]]:
    """跑完一次夹紧；返回 (状态, 最终位置, 每拍记录的 (阶段, 位置, 速度, 行程))。"""
    tune = tuning or _tuning()
    controller = ClampController(tune)
    position = float(start)
    now = 0.0
    dt = 1.0 / 30.0
    step = controller.begin(now, position, torque_at(position))
    trace: list[tuple[str, float, float, float]] = []
    for index in range(max_steps):
        now += dt
        status = controller.status()
        trace.append((status.phase, position, step.speed_deg_s, status.travel_deg))
        if not status.active:
            break
        if not step.hold and step.target_deg is not None:
            error = step.target_deg - position
            step_size = step.speed_deg_s * dt * speed_scale
            if abs(error) <= step_size:
                position = step.target_deg
            else:
                position += step_size if error > 0 else -step_size
        online = True
        if fail_online_after is not None and index >= fail_online_after:
            online = False
        errors = ("过载",) if errors_after is not None and index >= errors_after else ()
        step = controller.update(
            now, position, torque_at(position), online=online, errors=errors
        )
    return controller.status(), position, trace


def _spring(contact: float, stiffness: float) -> Callable[[float], float]:
    return lambda p: max(0.0, (p - contact) * stiffness)


class ClampControllerTest(unittest.TestCase):
    def test_normal_contact_stops_and_backs_off_into_band(self) -> None:
        status, position, _trace = _run(_spring(60.0, 0.5))
        self.assertFalse(status.active)
        self.assertEqual(status.phase, "done")
        self.assertIsNotNone(status.final_torque_nm)
        assert status.final_torque_nm is not None
        self.assertGreaterEqual(status.final_torque_nm, 1.0 - 0.15)
        self.assertLessEqual(status.final_torque_nm, 2.0 + 0.15)
        self.assertLess(position, 66.0)

    def test_fast_only_in_free_travel_and_low_torque(self) -> None:
        _status, _position, trace = _run(_spring(60.0, 0.5))
        fast_rows = [row for row in trace if row[0] == "fast"]
        self.assertTrue(fast_rows)
        self.assertTrue(all(row[2] == 10.0 for row in fast_rows))
        self.assertTrue(all(row[3] < 40.0 + 0.2 for row in fast_rows))
        slow_rows = [row for row in trace if row[0] == "slow"]
        self.assertTrue(slow_rows)
        self.assertTrue(all(row[2] == 1.0 for row in slow_rows))

    def test_torque_reaching_lower_band_switches_to_slow_early(self) -> None:
        # 接触开始得早：1 N·m 在 20° 处，3 N·m 要到 60° —— 快走应在 20° 就降速，
        # 而不是死等到自由行程 40°
        status, _position, trace = _run(_spring(0.0, 0.05))
        self.assertEqual(status.phase, "done")
        fast_rows = [row for row in trace if row[0] == "fast"]
        self.assertTrue(fast_rows)
        self.assertTrue(all(row[3] < 21.0 for row in fast_rows))

    def test_abnormal_lock_inside_free_travel_retracts_and_fails(self) -> None:
        status, position, _trace = _run(_spring(20.0, 0.5))
        self.assertEqual(status.phase, "failed")
        self.assertIn("异常锁紧", status.reason)
        self.assertLessEqual(abs(position), 1.0)

    def test_no_contact_reaches_max_travel_and_retracts(self) -> None:
        status, position, trace = _run(lambda _p: 0.0)
        self.assertEqual(status.phase, "failed")
        self.assertIn("没有夹到", status.reason)
        max_travel = max(row[3] for row in trace)
        self.assertGreaterEqual(max_travel, 119.0)
        self.assertLessEqual(abs(position), 1.0)

    def test_abort_torque_holds_immediately(self) -> None:
        status, position, _trace = _run(lambda _p: 5.5)
        self.assertEqual(status.phase, "failed")
        self.assertIn("安全上限", status.reason)
        self.assertAlmostEqual(position, 0.0)

    def test_feedback_loss_fails_and_holds(self) -> None:
        status, _position, _trace = _run(_spring(60.0, 0.5), fail_online_after=30)
        self.assertEqual(status.phase, "failed")
        self.assertIn("中断", status.reason)

    def test_motor_error_fails_and_holds(self) -> None:
        status, _position, _trace = _run(_spring(60.0, 0.5), errors_after=30)
        self.assertEqual(status.phase, "failed")
        self.assertIn("电机报错", status.reason)

    def test_skip_below_lower_band_reengages_then_accepts_below_hi(self) -> None:
        # 越过接触点扭矩 3.5，一退回来立刻掉到 0.5：1–2 区间根本停不住
        def torque(p: float) -> float:
            return 3.5 if p >= 60.0 else 0.5

        status, _position, _trace = _run(torque)
        self.assertEqual(status.phase, "done_loose")
        assert status.final_torque_nm is not None
        self.assertLess(status.final_torque_nm, 2.0)
        self.assertGreaterEqual(status.reengages, 1)

    def test_backoff_never_crosses_release(self) -> None:
        # 已经在 60°、扭矩一直 3.5 降不下来：只能退回松开位并报失败
        tuning = _tuning(release_deg=0.0, clamp_deg=60.0)
        status, position, _trace = _run(lambda _p: 3.5, tuning=tuning, start=60.0)
        self.assertEqual(status.phase, "failed")
        self.assertIn("回缩", status.reason)
        self.assertLessEqual(abs(position), 1.0)

    def test_negative_direction_mirrors(self) -> None:
        tuning = _tuning(
            direction=-1,
            release_deg=0.0,
            clamp_deg=-60.0,
        )
        status, _position, _trace = _run(
            lambda p: max(0.0, (-p - 60.0) * 0.5),
            tuning=tuning,
        )
        self.assertEqual(status.phase, "done")

    def test_cancel_holds_and_marks_cancelled(self) -> None:
        controller = ClampController(_tuning())
        controller.begin(0.0, 0.0, 0.0)
        status = controller.cancel("手动保持")
        self.assertEqual(status.phase, "cancelled")
        self.assertFalse(status.active)
        step = controller.update(1.0, 5.0, 0.0)
        self.assertTrue(step.hold)

    def test_target_never_exceeds_max_travel(self) -> None:
        tune = _tuning()
        controller = ClampController(tune)
        step = controller.begin(0.0, 0.0, 0.0)
        now = 0.0
        position = 0.0
        for _index in range(5000):
            if step.target_deg is not None:
                self.assertLessEqual(step.target_deg, tune.max_travel_deg + 1e-6)
                position = step.target_deg
            now += 1.0 / 30.0
            step = controller.update(now, position, 0.0)
            if not controller.status().active:
                break
        self.assertEqual(controller.status().phase, "failed")


if __name__ == "__main__":
    unittest.main()
