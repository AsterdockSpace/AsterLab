"""整机安全语义（仿真总线）：**急停必须保持、不许松力矩**。

这是本次重构里最要紧的一条不变量：
一台重力负载的臂一旦松力矩就会砸下来，所以 ``estop()`` 只能是"刹停 + 保持"。
本文件把这条写成可执行的断言 —— 以后谁把 ``estop`` 改回 ``emergency_stop_all``，
测试立刻红。

（用仿真总线：真机不在时也能跑，且能精确看到我们把什么字节发上了总线。）
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.hub.session import (  # noqa: E402
    NotConnectedError,
    OperationRefusedError,
    Phase,
    RigSession,
)


def _xxj_off_frames(frames: list[tuple[int, bytes]]) -> list[tuple[int, bytes]]:
    """鑫械技"关输出"帧（0x80 打头、其余 0）。"""
    return [
        (arb, data)
        for arb, data in frames
        if data and data[0] == 0x80 and not any(data[1:])
    ]


def _damiao_disable_frames(frames: list[tuple[int, bytes]]) -> list[tuple[int, bytes]]:
    """达妙失能帧：前 7 字节 0xFF，末字节 0xFD。"""
    return [
        (arb, data)
        for arb, data in frames
        if len(data) == 8 and data[:7] == b"\xff" * 7 and data[7] == 0xFD
    ]


class SessionSafetyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = config_module.load_app_config()
        self.session = RigSession(self.config)
        self.frames: list[tuple[int, bytes]] = []
        self.session.add_log_listener(self._on_frame)
        self.session.connect(sim=True)
        self._settle(0.5)
        self.frames.clear()

    def tearDown(self) -> None:
        self.session.remove_log_listener(self._on_frame)
        self.session.disconnect()

    def _on_frame(self, direction: str, arb_id: int, data: bytes) -> None:
        if direction == "TX":
            self.frames.append((int(arb_id), bytes(data)))

    def _settle(self, seconds: float) -> None:
        time.sleep(seconds)

    # ------------------------------------------------------------------
    def test_release_timeout_holds_without_release_frames(self) -> None:
        """松手超时必须回锁，且只能发保持帧，绝不发松力矩帧。"""
        ok = self.session.release_axis("J1")
        self.assertTrue(ok)
        self.assertIs(self.session.phase, Phase.TEACH)
        self.assertIsNotNone(self.session.release_seconds_left)
        self.frames.clear()
        # 直接把截止时间拨到过去，避免测试真的等 120 秒
        self.session._release_deadline = time.monotonic() - 1.0  # noqa: SLF001
        snapshot = self.session.poll()
        self.assertIs(snapshot.phase, Phase.READY)
        self.assertIn("超时", snapshot.status)
        self.assertFalse(_xxj_off_frames(self.frames), "超时回锁不许出现 0x80 关输出帧")
        self.assertFalse(_damiao_disable_frames(self.frames), "超时回锁不许失能达妙")

    def test_connect_reaches_ready_and_all_axes_online(self) -> None:
        snapshot = self.session.poll()
        self.assertIs(snapshot.phase, Phase.READY)
        self.assertEqual(len(snapshot.axes), 9)
        online = [a.name for a in snapshot.axes if a.online]
        self.assertEqual(len(online), 9, f"仿真九轴应全部在线，实际 {online}")

    def test_estop_holds_and_never_releases(self) -> None:
        """急停：要发 0x81（鑫械技刹停）与 POS_VEL（达妙保持），**不许**发松力矩帧。"""
        self.session.estop("单元测试")
        self._settle(0.4)
        self.assertIs(self.session.phase, Phase.ESTOP)
        self.assertEqual(_xxj_off_frames(self.frames), [], "急停不该发 0x80 松力矩")
        self.assertEqual(
            _damiao_disable_frames(self.frames), [], "急停不该发达妙失能帧"
        )
        brakes = [f for f in self.frames if f[1][:1] == b"\x81"]
        self.assertTrue(brakes, "急停至少应发出 0x81 刹停帧")

    def test_estop_keeps_holding_continuously(self) -> None:
        """急停的"保持"必须是**持续**的，不是只发一帧就完事。

        真机语义：鑫械技靠周期重发 `0x81` 才一直顶住；达妙靠周期 `POS_VEL(当前,0)`。
        如果哪天有人把"保持"改成一次性发送，臂会在几十毫秒后开始下沉 —— 这个用例
        就是防这个的。
        """
        import struct

        self.session.estop("持续保持测试")
        self._settle(0.8)
        brakes = [f for f in self.frames if f[1][:1] == b"\x81"]
        self.assertGreaterEqual(len(brakes), 2, f"0.8 秒内应重发多次 0x81，实际 {len(brakes)}")

        damiao_hold: list[tuple[int, bytes]] = []
        for arb, data in self.frames:
            if arb in (0x108, 0x109) and len(data) == 8:  # L0/L8 的 POS_VEL
                position, velocity = struct.unpack("<ff", data)
                if abs(velocity) < 1e-6:
                    damiao_hold.append((arb, data))
        self.assertTrue(damiao_hold, "达妙应持续发 POS_VEL 保持帧（v=0）")

    def test_estop_from_jog_still_holds(self) -> None:
        self.session.jog_axis("J1", 5.0)
        self._settle(0.2)
        self.frames.clear()
        self.session.estop("点动中急停")
        self._settle(0.4)
        self.assertEqual(_xxj_off_frames(self.frames), [])

    def test_recover_returns_to_ready_and_keeps_holding(self) -> None:
        self.session.estop()
        self.session.confirm_recover()
        self.assertIs(self.session.phase, Phase.READY)
        self.frames.clear()
        self._settle(0.3)
        self.assertEqual(_xxj_off_frames(self.frames), [])

    def test_force_release_does_release(self) -> None:
        """"强制卸载"是唯一会松力矩的路径 —— 它必须真的松。"""
        failed = self.session.force_release_all()
        self.assertEqual(failed, [])
        self._settle(0.4)
        self.assertTrue(_xxj_off_frames(self.frames), "强制卸载应发 0x80")
        self.assertTrue(
            _damiao_disable_frames(self.frames), "强制卸载应发达妙失能帧"
        )

    # ------------------------------------------------------------------
    # 下电前释放应力
    # ------------------------------------------------------------------
    def test_stress_release_only_touches_target_group(self) -> None:
        self.session.begin_stress_release()
        self.assertIs(self.session.phase, Phase.STRESS_RELEASE)
        released = self.session.release_group(["J1", "J2", "J3"], timeout_s=2.0)
        self.assertEqual(released, ["J1", "J2", "J3"])
        off_frames = _xxj_off_frames(self.frames)
        self.assertEqual(
            {arb for arb, _data in off_frames},
            {0x141, 0x142, 0x143},
            "只允许松目标组，不能松别的轴",
        )
        self.assertEqual(_damiao_disable_frames(self.frames), [])
        self.assertEqual(
            self.session.lock_group_at_current(["J1", "J2", "J3"]), []
        )
        self.assertIs(self.session.phase, Phase.STRESS_RELEASE)
        self.session.end_stress_release("测试结束")
        self.assertIs(self.session.phase, Phase.READY)

    def test_stress_release_refuses_jog_and_playback(self) -> None:
        self.session.begin_stress_release()
        try:
            with self.assertRaises(OperationRefusedError):
                self.session.jog_axis("J1", 5.0)
            with self.assertRaises(OperationRefusedError):
                self.session.begin_playback()
            with self.assertRaises(OperationRefusedError):
                self.session.release_axis("J1")
            with self.assertRaises(OperationRefusedError):
                self.session.release_all_for_teach()
        finally:
            self.session.end_stress_release("测试结束")

    def test_stress_release_timeout_holds_without_new_release_frames(self) -> None:
        self.session.begin_stress_release()
        self.assertTrue(self.session.release_group(["J1"], timeout_s=2.0))
        self.frames.clear()
        # 把组级截止时间拨到过去，模拟执行器卡住
        self.session._release_deadline = time.monotonic() - 1.0  # noqa: SLF001
        snapshot = self.session.poll()
        self.assertIs(snapshot.phase, Phase.READY)
        self.assertIn("超时", snapshot.status)
        self.assertFalse(_xxj_off_frames(self.frames), "超时回锁不许再发 0x80")
        self.assertTrue(
            any(data[:1] == b"\x81" for _arb, data in self.frames),
            "超时应该发 0x81 回锁",
        )

    def test_stress_release_measure_iq_reads_control_reply(self) -> None:
        self.session.begin_stress_release()
        self.session.release_group(["J1"], timeout_s=2.0)
        self.assertEqual(self.session.lock_group_at_current(["J1"]), [])
        iq = self.session.measure_iq(["J1"], timeout_s=0.2)
        self.assertIn("J1", iq)
        self.assertIsNotNone(iq["J1"], "仿真 0x9C 应该回包")
        self.session.end_stress_release("测试结束")

    def test_stress_release_refused_during_estop(self) -> None:
        self.session.estop("测试")
        with self.assertRaises(NotConnectedError):
            self.session.begin_stress_release()

    def test_jog_refused_before_connect(self) -> None:
        session = RigSession(self.config)
        with self.assertRaises(NotConnectedError):
            session.jog_axis("J1", 5.0)

    def test_jog_refused_during_estop(self) -> None:
        self.session.estop()
        with self.assertRaises(NotConnectedError):
            self.session.jog_axis("J1", 5.0)

    def test_capture_pose_returns_logical_degrees(self) -> None:
        pose = self.session.capture_pose()
        self.assertEqual(set(pose.keys()), {a.name for a in self.config.axes})
        for value in pose.values():
            self.assertIsInstance(value, float)

    def test_poll_snapshot_has_no_warnings_when_healthy(self) -> None:
        snapshot = self.session.poll()
        self.assertEqual(snapshot.warnings, ())
        self.assertFalse(snapshot.link_dead)

    def test_disconnect_resets_phase(self) -> None:
        self.session.disconnect()
        self.assertIs(self.session.phase, Phase.DISCONNECTED)
        self.assertFalse(self.session.is_connected)


if __name__ == "__main__":
    unittest.main()
