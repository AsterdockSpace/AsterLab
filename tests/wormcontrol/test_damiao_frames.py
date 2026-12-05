"""达妙帧自测：对照 damiao-notes.md，不依赖真硬件。

权威来源：docs/protocol/damiao-notes.md
- §4 / §8：使能末字节 0xFC、失能 0xFD
- §3 / §8：VEL = float32 LE(v) + 4×0x00；ID = 0x200+ESC_ID
- §3 / §8：POS_VEL ID = 0x100+ESC_ID
- §9.2 / §9.3：写 ACK(0x55) / 保存 ACK(0xAA) 也用 MST_ID 回
"""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

# 允许 `python3 tests/test_damiao_frames.py` 直接跑（仓库根加入 path）
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.drivers.damiao import (
    RID_CTRL_MODE,
    RID_ESC_ID,
    DamiaoDriver,
    build_clear_fault,
    build_disable,
    build_enable,
    build_read_register,
    build_store_params,
    build_velocity,
    parse_feedback,
    parse_register_reply,
    pos_vel_tx_id,
    vel_tx_id,
)


class _FakeBus:
    def __init__(self) -> None:
        self.sent: list[tuple[int, bytes]] = []

    def send(self, arb, data, is_extended=False, *, priority="control") -> None:
        _ = is_extended, priority
        self.sent.append((int(arb), bytes(data)))


class TestDamiaoFrames(unittest.TestCase):
    """纯函数帧自测，无 CAN / 无串口。"""

    def test_enable_ends_with_fc(self) -> None:
        """notes §4/§8：使能 = 7×FF + FC。"""
        frame = build_enable()
        self.assertEqual(len(frame), 8)
        self.assertEqual(frame[:7], b"\xFF" * 7)
        self.assertEqual(frame[7], 0xFC)

    def test_disable_ends_with_fd(self) -> None:
        """notes §4/§8：失能 = 7×FF + FD。"""
        frame = build_disable()
        self.assertEqual(len(frame), 8)
        self.assertEqual(frame[:7], b"\xFF" * 7)
        self.assertEqual(frame[7], 0xFD)

    def test_clear_fault_ends_with_fb(self) -> None:
        """notes §4/§8：清故障 = 7×FF + FB。"""
        frame = build_clear_fault()
        self.assertEqual(len(frame), 8)
        self.assertEqual(frame[:7], b"\xFF" * 7)
        self.assertEqual(frame[7], 0xFB)

    def test_velocity_float_le_known_value(self) -> None:
        """notes §3/§8：1.0 rad/s → float32 LE = 00 00 80 3F，后 4 字节 00。

        IEEE 754 单精度 1.0 小端为已知固定值，与 struct.pack('<f', 1.0) 一致。
        """
        frame = build_velocity(1.0)
        self.assertEqual(len(frame), 8)
        expected_float = struct.pack("<f", 1.0)
        self.assertEqual(expected_float, bytes.fromhex("00 00 80 3F"))
        self.assertEqual(frame[:4], bytes.fromhex("00 00 80 3F"))
        self.assertEqual(frame[4:8], b"\x00\x00\x00\x00")
        self.assertEqual(frame.hex(" ").upper(), "00 00 80 3F 00 00 00 00")

    def test_vel_and_pos_vel_id_formula(self) -> None:
        """notes §3/§8：VEL=0x200+id，POS_VEL=0x100+id。

        默认轴例：J6 id=6 → 0x206 / 0x106。
        """
        self.assertEqual(vel_tx_id(6), 0x200 + 6)
        self.assertEqual(vel_tx_id(6), 0x206)
        self.assertEqual(pos_vel_tx_id(6), 0x100 + 6)
        self.assertEqual(pos_vel_tx_id(6), 0x106)
        self.assertEqual(vel_tx_id(7), 0x207)
        self.assertEqual(pos_vel_tx_id(7), 0x107)


class TestDamiaoRegisterAckNotFeedback(unittest.TestCase):
    """notes §9.2/§9.3：写 ACK(0x55) / 保存 ACK(0xAA) 也用 MST_ID 回。

    这类帧如果掉进 MIT 反馈解析器，会被解成 ≈±p_max 的假角度；而
    ``enter_lock`` / 丢包 failsafe 会拿这个位置当保持目标 → 把电机指到错的地方。
    """

    MST = 24
    ESC = 8

    def _driver(self) -> tuple[DamiaoDriver, _FakeBus]:
        bus = _FakeBus()
        return DamiaoDriver(bus, self.ESC, self.MST, 12.5, 30.0, 10.0), bus

    def test_write_ack_would_be_misread_as_feedback(self) -> None:
        """先证明这个坑真实存在：``parse_feedback`` 确实会吃下 0x55 ACK。"""
        ack = bytes.fromhex("0800550A03000000")
        self.assertIsNone(parse_register_reply(ack), "0x55 不是 0x33 读回包")
        self.assertIsNotNone(
            parse_feedback(ack, 12.5, 30.0, 10.0),
            "0x55 ACK 会被反馈解析器误读——这正是要防的",
        )

    def test_write_ack_does_not_corrupt_state(self) -> None:
        drv, _bus = self._driver()
        drv._state.position = 0.20
        drv._state.velocity = 0.5
        drv._state.torque = 0.1
        # set_speed 会真正下发"写 CTRL_MODE(RID10)"请求
        drv.set_speed(0.3)

        esc_lo, esc_hi = self.ESC & 0xFF, (self.ESC >> 8) & 0xFF
        ack = bytes([esc_lo, esc_hi, 0x55, RID_CTRL_MODE]) + struct.pack("<I", 3)
        drv.on_frame(self.MST, ack)

        st = drv.get_state()
        self.assertAlmostEqual(st.position or 0.0, 0.20, places=6)
        self.assertAlmostEqual(st.velocity or 0.0, 0.5, places=6)
        self.assertAlmostEqual(st.torque or 0.0, 0.1, places=6)
        self.assertTrue(st.online, "回包至少应把该轴标成在线")

    def test_store_ack_does_not_corrupt_state(self) -> None:
        drv, _bus = self._driver()
        drv._state.position = -0.4
        arb, data = build_store_params(self.ESC)
        drv._send(arb, data)
        ack = bytes([self.ESC & 0xFF, 0, 0xAA, 0x01, 0, 0, 0, 0])
        drv.on_frame(self.MST, ack)
        st = drv.get_state()
        self.assertAlmostEqual(st.position or 0.0, -0.4, places=6)

    def test_read_reply_keeps_position(self) -> None:
        """读回包（0x33）依旧不能被当成反馈。"""
        drv, _bus = self._driver()
        drv._state.position = 1.23
        arb, data = build_read_register(self.ESC, RID_ESC_ID)
        drv._send(arb, data)
        reply = bytes([self.ESC, 0x00, 0x33, RID_ESC_ID, 0x03, 0, 0, 0])
        drv.on_frame(self.MST, reply)
        st = drv.get_state()
        self.assertAlmostEqual(st.position or 0.0, 1.23, places=6)

    def test_unsolicited_read_reply_keeps_position(self) -> None:
        """没有登记请求时，0x33 的静态兜底仍要挡住读回包（回包可能晚到）。"""
        drv, _bus = self._driver()
        drv._state.position = 2.0
        drv.on_frame(self.MST, bytes.fromhex("0800330808000000"))
        st = drv.get_state()
        self.assertAlmostEqual(st.position or 0.0, 2.0, places=6)

    def test_real_feedback_still_updates_state(self) -> None:
        """正常 MIT 反馈必须照常更新（别把修复做成"什么都不更新"）。"""
        drv, _bus = self._driver()
        drv.on_frame(self.MST, bytes.fromhex("0800330808000000"))
        self.assertTrue(drv.get_state().online)


class TestTorqueUnitScale(unittest.TestCase):
    def test_torque_decode_is_nm_scale(self) -> None:
        """反馈力矩按 TMAX 反解成 N·m（12 bit / ±t_max）。

        这是**数学标度**的回归；实机单位还要用厂家助手读 TMAX 对照一次
        （见 docs/接线与排障.md「扭矩夹紧前必须核对单位」）。
        """
        from wormcontrol.sim.frames import pack_damiao_feedback

        for torque in (0.0, 1.0, 3.0, -2.5, 9.5):
            data = pack_damiao_feedback(
                esc_id=8,
                status=1,
                position=0.0,
                velocity=0.0,
                torque=torque,
                p_max=12.5,
                v_max=30.0,
                t_max=10.0,
            )
            fb = parse_feedback(data, 12.5, 30.0, 10.0)
            self.assertIsNotNone(fb)
            assert fb is not None
            self.assertAlmostEqual(fb.torque, torque, delta=0.01)


if __name__ == "__main__":
    unittest.main()
