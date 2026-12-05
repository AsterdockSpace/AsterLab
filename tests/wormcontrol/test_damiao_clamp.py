"""达妙驱动的扭矩夹紧接入测试（假总线 + 假反馈，不碰 USB）。

时间用假时钟推进：否则一次完整的 3 N·m→回缩要真等二三十秒。
"""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.core.units import deg_to_rad, rad_to_deg  # noqa: E402
from wormcontrol.drivers.damiao import DamiaoDriver, pos_vel_tx_id  # noqa: E402
from wormcontrol.sim.frames import pack_damiao_feedback  # noqa: E402

_MST = 24
_ESC = 8


class _FakeBus:
    def __init__(self) -> None:
        self.sent: list[tuple[int, bytes, str]] = []

    def send(
        self,
        arbitration_id: int,
        data: bytes,
        is_extended: bool = False,
        *,
        priority: str = "control",
    ) -> None:
        self.sent.append((int(arbitration_id), bytes(data), priority))


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class DamiaoClampTest(unittest.TestCase):
    def setUp(self) -> None:
        self.bus = _FakeBus()
        self.driver = DamiaoDriver(self.bus, _ESC, _MST, 12.5, 30.0, 10.0)
        self.clock = _Clock()
        self._patch = patch("wormcontrol.drivers.damiao.time.monotonic", self.clock)
        self._patch.start()

    def tearDown(self) -> None:
        self._patch.stop()

    # ------------------------------------------------------------------
    def _feedback(self, position_deg: float, torque_nm: float, status: int = 1) -> None:
        self.driver.on_frame(
            _MST,
            pack_damiao_feedback(
                esc_id=_ESC,
                status=status,
                position=deg_to_rad(position_deg),
                velocity=0.0,
                torque=torque_nm,
                p_max=12.5,
                v_max=30.0,
                t_max=10.0,
            ),
        )

    def _start(self, **overrides: object) -> tuple[bool, str]:
        params = dict(
            direction=1,
            fast_deg_s=10.0,
            slow_deg_s=1.0,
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
        params.update(overrides)
        return self.driver.start_torque_clamp(**params)  # type: ignore[arg-type]

    def _tick(
        self,
        position_deg: float,
        torque_nm: float,
        *,
        status: int = 1,
    ) -> tuple[float, float]:
        """推进一拍：注入反馈 → plan_tick → 返回 (目标°, 速度°/s)。"""
        self.clock.advance(1.0 / 30.0)
        self._feedback(position_deg, torque_nm, status=status)
        self.driver.on_tick_begin()
        target = position_deg
        speed = 0.0
        for want in self.driver.plan_tick():
            if want.arb_id == pos_vel_tx_id(_ESC) and len(want.data) >= 8:
                target, v_rad = struct.unpack_from("<ff", want.data, 0)
                target = rad_to_deg(target)
                speed = rad_to_deg(abs(v_rad))
        return target, speed

    def _run_to_end(self, contact: float, stiffness: float) -> None:
        position = 0.0

        def torque(p: float) -> float:
            return max(0.0, (p - contact) * stiffness)

        self._feedback(position, torque(position))
        self._start()
        for _index in range(8000):
            target, speed = self._tick(position, torque(position))
            error = target - position
            step = min(abs(error), speed / 30.0)
            position += step if error >= 0 else -step
            status = self.driver.clamp_status()
            if status is None or not status.active:
                return
        self.fail("夹紧没有在 8000 拍内结束")

    # ------------------------------------------------------------------
    def test_start_requires_position_and_torque_feedback(self) -> None:
        ok, message = self._start()
        self.assertFalse(ok)
        self.assertIn("反馈", message)

    def test_start_rejects_abort_at_or_above_tmax(self) -> None:
        self._feedback(0.0, 0.0)
        ok, message = self._start(abort_nm=10.0)
        self.assertFalse(ok)
        self.assertIn("t_max", message)

    def test_start_enters_fast_phase(self) -> None:
        self._feedback(0.0, 0.0)
        ok, _message = self._start()
        self.assertTrue(ok)
        status = self.driver.clamp_status()
        assert status is not None
        self.assertEqual(status.phase, "fast")
        self.assertTrue(status.active)

    def test_normal_clamp_stops_and_backs_off_to_band(self) -> None:
        self._run_to_end(60.0, 0.5)
        status = self.driver.clamp_status()
        assert status is not None
        self.assertEqual(status.phase, "done")
        assert status.final_torque_nm is not None
        self.assertGreaterEqual(status.final_torque_nm, 0.9)
        self.assertLessEqual(status.final_torque_nm, 2.2)

    def test_hold_cancels_in_progress_clamp(self) -> None:
        self._feedback(0.0, 0.0)
        self._start()
        self.driver.hold()
        status = self.driver.clamp_status()
        assert status is not None
        self.assertEqual(status.phase, "cancelled")
        self.assertFalse(status.active)

    def test_hold_preserves_completed_status(self) -> None:
        # 起点就在夹紧位附近、扭矩 1.7：begin 直接判 done，不需要走完整流程
        self._feedback(60.0, 1.7)
        ok, _message = self._start()
        self.assertTrue(ok)
        status = self.driver.clamp_status()
        assert status is not None
        self.assertEqual(status.phase, "done")
        self.driver.hold()
        status = self.driver.clamp_status()
        assert status is not None
        self.assertEqual(status.phase, "done")

    def test_go_to_position_clears_clamp_status(self) -> None:
        self._feedback(0.0, 0.0)
        self._start()
        self.driver.go_to_position(deg_to_rad(10.0), deg_to_rad(5.0))
        self.assertIsNone(self.driver.clamp_status())

    def test_set_speed_clears_clamp_status(self) -> None:
        self._feedback(0.0, 0.0)
        self._start()
        self.driver.set_speed(deg_to_rad(1.0))
        self.assertIsNone(self.driver.clamp_status())

    def test_feedback_loss_fails_and_holds(self) -> None:
        self._feedback(0.0, 0.0)
        self._start()
        # 不给新反馈：超过 0.3 s 后必须判"中断"
        self.clock.advance(0.4)
        self.driver.on_tick_begin()
        self.driver.plan_tick()
        status = self.driver.clamp_status()
        assert status is not None
        self.assertEqual(status.phase, "failed")
        self.assertIn("中断", status.reason)
        self.assertFalse(status.active)

    def test_motor_error_fails(self) -> None:
        self._feedback(0.0, 0.0)
        self._start()
        self._tick(0.1, 0.0, status=0xE)  # 0xE = 过载
        status = self.driver.clamp_status()
        assert status is not None
        self.assertEqual(status.phase, "failed")
        self.assertIn("电机报错", status.reason)

    def test_abnormal_lock_retracts(self) -> None:
        self._run_to_end(20.0, 0.5)
        status = self.driver.clamp_status()
        assert status is not None
        self.assertEqual(status.phase, "failed")
        self.assertIn("异常锁紧", status.reason)

    def test_no_contact_retracts(self) -> None:
        self._run_to_end(1000.0, 0.5)
        status = self.driver.clamp_status()
        assert status is not None
        self.assertEqual(status.phase, "failed")
        self.assertIn("没有夹到", status.reason)


if __name__ == "__main__":
    unittest.main()
