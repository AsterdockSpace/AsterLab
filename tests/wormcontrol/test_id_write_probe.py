"""M19：写探测 mock 自测（write_xinxieji_id / write_damiao_ids，无硬件）。

覆盖：
- 写成功：mock 写后注入正确读回 → ok，带实读 ID
- 读回不一致：注入错误读回 → 失败，message 含「写后读回不一致」，不带假 ID

复用 M16 MockProbeBus 风格。不改 id_probe.py / id_map_wizard.py。
"""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

# 允许 `python3 tests/test_id_write_probe.py` 直接跑（仓库根 + tests 目录）
_ROOT = Path(__file__).resolve().parents[2]
_TESTS = Path(__file__).resolve().parent
for _p in (str(_ROOT), str(_TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wormcontrol.drivers.damiao import REG_CMD_ARB, RID_ESC_ID, RID_MST_ID
from wormcontrol.drivers.xinxieji import CAN_ID_CFG_ARB
from wormcontrol.id_probe import write_damiao_ids, write_xinxieji_id
from test_id_probe import MockProbeBus, _assert_failure_no_fake_ids

# 短超时：读回失败路径尽快结束
_SHORT_TIMEOUT_S = 0.05


def _xxj_read_reply(motor_id: int) -> bytes:
    """组鑫械技读 CAN ID 合法回复（DATA[6..7]=0x240+ID 小端）。"""
    raw = 0x240 + int(motor_id)
    return bytes([0x79, 0x00, 0x01, 0x00, 0x00, 0x00]) + struct.pack("<H", raw)


def _dm_reg_reply(esc_echo: int, rid: int, value: int) -> bytes:
    """组达妙寄存器读回复（D[2]=0x33，值小端）。"""
    return (
        bytes([esc_echo & 0xFF, (esc_echo >> 8) & 0xFF, 0x33, int(rid) & 0xFF])
        + struct.pack("<I", int(value))
    )


class TestWriteXinxiejiId(unittest.TestCase):
    """鑫械技写 ID：读回正确成功 / 读回不一致失败。"""

    def test_success_readback_matches(self) -> None:
        """写后注入与目标一致的读回 → 成功，motor_id 为实读值。"""
        new_id = 3
        bus = MockProbeBus()

        def on_send(b: MockProbeBus, arb: int, data: bytes) -> None:
            if arb != CAN_ID_CFG_ARB or len(data) < 3:
                return
            if data[0] != 0x79:
                return
            if data[2] == 0x00:
                # 电机写确认：与发送帧相同（TX 回灌算第 1 帧，本注入为第 2 帧）
                b.inject(CAN_ID_CFG_ARB, bytes(data))
            elif data[2] == 0x01:
                b.inject(CAN_ID_CFG_ARB, _xxj_read_reply(new_id))

        bus.set_on_send(on_send)
        result = write_xinxieji_id(bus, new_id, timeout_s=1.0)

        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.vendor, "xinxieji")
        self.assertEqual(result.motor_id, new_id)
        self.assertIsNone(result.mst_id)
        # 至少发了写 + 读
        self.assertGreaterEqual(len(bus.sent), 2)
        self.assertEqual(bus.sent[0][0], CAN_ID_CFG_ARB)
        self.assertEqual(bus.sent[0][1][2], 0x00)  # 写标志
        self.assertEqual(bus.sent[0][1][7], new_id)
        # 探测用完必须把 listener 摘干净（旧实现每次挂一个永久的）
        self.assertEqual(bus.listeners, [], "探测后不应残留 listener")

    def test_success_without_tx_echo(self) -> None:
        """真机 CanBus 不回灌 TX：只靠电机那一帧 ACK 也必须成功。

        旧实现硬等"第 2 帧"（把本机 TX 回灌算成第 1 帧），真机上永远凑不满，
        于是**写 ID 必然报失败**——但电机其实已经被改名了，状态就此不一致。
        """
        new_id = 3
        bus = MockProbeBus()
        self.assertFalse(bus.echo_tx, "默认就应模拟真机：不回灌 TX")

        def on_send(b: MockProbeBus, arb: int, data: bytes) -> None:
            if arb != CAN_ID_CFG_ARB or len(data) < 3:
                return
            if data[0] != 0x79:
                return
            if data[2] == 0x00:
                b.inject(CAN_ID_CFG_ARB, bytes(data))  # 电机写确认（唯一一帧）
            elif data[2] == 0x01:
                b.inject(CAN_ID_CFG_ARB, _xxj_read_reply(new_id))

        bus.set_on_send(on_send)
        result = write_xinxieji_id(bus, new_id, timeout_s=1.0)
        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.motor_id, new_id)

    def test_readback_mismatch_fails_no_fake_id(self) -> None:
        """写后读回错误 ID → 失败，含「写后读回不一致」，不带假 motor_id。"""
        new_id = 3
        wrong_id = 5
        bus = MockProbeBus()

        def on_send(b: MockProbeBus, arb: int, data: bytes) -> None:
            if arb != CAN_ID_CFG_ARB or len(data) < 3:
                return
            if data[0] != 0x79:
                return
            if data[2] == 0x00:
                b.inject(CAN_ID_CFG_ARB, bytes(data))  # 写确认第 2 帧
            elif data[2] == 0x01:
                b.inject(CAN_ID_CFG_ARB, _xxj_read_reply(wrong_id))

        bus.set_on_send(on_send)
        result = write_xinxieji_id(bus, new_id, timeout_s=1.0)

        _assert_failure_no_fake_ids(self, result)
        self.assertIn("写后读回不一致", result.message)


class TestWriteDamiaoIds(unittest.TestCase):
    """达妙写 ESC/MST：读回正确成功 / 读回不一致失败。"""

    def test_success_readback_matches(self) -> None:
        """写 RID7/8 + 保存后注入正确读回 → 成功。"""
        current_esc = 1
        target_esc = 6
        target_mst = 22
        bus = MockProbeBus()

        def on_send(b: MockProbeBus, arb: int, data: bytes) -> None:
            if arb != REG_CMD_ARB or len(data) < 4:
                return
            if data[2] != 0x33:
                return
            rid = data[3]
            if rid == RID_ESC_ID:
                b.inject(target_mst, _dm_reg_reply(target_esc, RID_ESC_ID, target_esc))
            elif rid == RID_MST_ID:
                b.inject(target_mst, _dm_reg_reply(target_esc, RID_MST_ID, target_mst))

        bus.set_on_send(on_send)
        result = write_damiao_ids(
            bus,
            esc_id=target_esc,
            mst_id=target_mst,
            current_esc_for_addr=current_esc,
            timeout_s=1.0,
        )

        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.vendor, "damiao")
        self.assertEqual(result.motor_id, target_esc)
        self.assertEqual(result.mst_id, target_mst)
        # 写 MST、写 ESC、失能、保存、读 ESC、读 MST
        self.assertGreaterEqual(len(bus.sent), 6)
        self.assertEqual(bus.sent[0][1][2], 0x55)
        self.assertEqual(bus.sent[0][1][3], RID_MST_ID)
        self.assertEqual(bus.sent[1][1][2], 0x55)
        self.assertEqual(bus.sent[1][1][3], RID_ESC_ID)

        kinds = [data[2] for _arb, data, _ext in bus.sent]
        # 手册 §9.3 注 1：Save 只在失能模式下有效 → 保存前必须先发失能
        disable_frames = [
            i
            for i, (_arb, data, _ext) in enumerate(bus.sent)
            if data[:7] == b"\xFF" * 7 and data[7] == 0xFD
        ]
        self.assertTrue(disable_frames, "保存前必须发失能帧")
        store_idx = kinds.index(0xAA)
        self.assertLess(
            max(disable_frames), store_idx, "失能帧必须排在保存之前"
        )

    def test_readback_mismatch_fails_no_fake_id(self) -> None:
        """读回 ESC 与目标不一致 → 失败，含「写后读回不一致」，不带假 ID。"""
        current_esc = 1
        target_esc = 6
        target_mst = 22
        wrong_esc = 7
        bus = MockProbeBus()

        def on_send(b: MockProbeBus, arb: int, data: bytes) -> None:
            if arb != REG_CMD_ARB or len(data) < 4:
                return
            if data[2] != 0x33:
                return
            rid = data[3]
            if rid == RID_ESC_ID:
                # 故意回错误 ESC
                b.inject(target_mst, _dm_reg_reply(wrong_esc, RID_ESC_ID, wrong_esc))
            elif rid == RID_MST_ID:
                b.inject(target_mst, _dm_reg_reply(wrong_esc, RID_MST_ID, target_mst))

        bus.set_on_send(on_send)
        result = write_damiao_ids(
            bus,
            esc_id=target_esc,
            mst_id=target_mst,
            current_esc_for_addr=current_esc,
            timeout_s=1.0,
        )

        _assert_failure_no_fake_ids(self, result)
        self.assertIn("写后读回不一致", result.message)

    def test_readback_timeout_fails_no_fake_id(self) -> None:
        """写后无读回包 → 失败，不得带假 motor_id / mst_id。"""
        bus = MockProbeBus()
        # 不注入任何读回
        result = write_damiao_ids(
            bus,
            esc_id=6,
            mst_id=22,
            current_esc_for_addr=1,
            timeout_s=_SHORT_TIMEOUT_S,
        )
        _assert_failure_no_fake_ids(self, result)
        self.assertIn("写后读回失败", result.message)


if __name__ == "__main__":
    unittest.main()
