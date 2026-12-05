"""M11：达妙写寄存器 / 保存组帧自测（纯函数，无硬件、不发总线）。

对照 damiao-notes.md §9（写 ``0x55`` / 保存 ``0xAA``）与 M10 实现：
- 写 ESC=6（RID8）→ arb=0x7FF，D[2]=0x55，小端含 6
- build_store_params → D[2]=0xAA
- RID7/8 可用；非法参数抛 ValueError
"""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

# 允许 `python3 tests/test_id_write_damiao.py` 直接跑（仓库根加入 path）
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.drivers.damiao import (
    REG_CMD_ARB,
    RID_ESC_ID,
    RID_MST_ID,
    build_store_params,
    build_write_register,
)


class TestDamiaoWriteRegister(unittest.TestCase):
    """写寄存器 / 保存参数组帧，不依赖 CAN / 串口。"""

    def test_build_write_esc_id_6(self) -> None:
        """写 ESC=6（RID8）：arb=0x7FF，D[2]=0x55，小端含 6。"""
        # notes §9 组帧速查：… 55 08 06 00 00 00（当前 ESC 寻址用 esc_id=6）
        arb, data = build_write_register(esc_id=6, rid=RID_ESC_ID, value_u32=6)
        self.assertEqual(arb, 0x7FF)
        self.assertEqual(arb, REG_CMD_ARB)
        self.assertEqual(len(data), 8)
        self.assertEqual(data[2], 0x55)
        self.assertEqual(data[3], RID_ESC_ID)
        self.assertEqual(data[3], 8)
        self.assertEqual(data[0], 6)  # CANID_L
        self.assertEqual(data[1], 0)  # CANID_H
        self.assertEqual(data[4:8], struct.pack("<I", 6))
        self.assertEqual(data[4], 0x06)
        self.assertEqual(data[5:8], b"\x00\x00\x00")
        self.assertEqual(data, bytes.fromhex("06 00 55 08 06 00 00 00"))

    def test_build_store_params_0xaa(self) -> None:
        """保存帧：arb=0x7FF，D[2]=0xAA，D[3]=0x01。"""
        arb, data = build_store_params(esc_id=6)
        self.assertEqual(arb, 0x7FF)
        self.assertEqual(arb, REG_CMD_ARB)
        self.assertEqual(len(data), 8)
        self.assertEqual(data[2], 0xAA)
        self.assertEqual(data[3], 0x01)
        self.assertEqual(data[0], 6)
        self.assertEqual(data[1], 0)
        self.assertEqual(data[4:8], b"\x00\x00\x00\x00")
        self.assertEqual(data, bytes.fromhex("06 00 AA 01 00 00 00 00"))

    def test_rid7_and_rid8_usable(self) -> None:
        """RID7（MST）与 RID8（ESC）均可组写帧。"""
        self.assertEqual(RID_MST_ID, 7)
        self.assertEqual(RID_ESC_ID, 8)

        arb7, d7 = build_write_register(esc_id=6, rid=RID_MST_ID, value_u32=22)
        self.assertEqual(arb7, 0x7FF)
        self.assertEqual(d7[2], 0x55)
        self.assertEqual(d7[3], 7)
        self.assertEqual(d7[4:8], struct.pack("<I", 22))

        arb8, d8 = build_write_register(esc_id=6, rid=RID_ESC_ID, value_u32=7)
        self.assertEqual(arb8, 0x7FF)
        self.assertEqual(d8[2], 0x55)
        self.assertEqual(d8[3], 8)
        self.assertEqual(d8[4:8], struct.pack("<I", 7))

    def test_illegal_rid_raises(self) -> None:
        """RID 超出字节范围 → ValueError。"""
        for bad in (-1, 256, 0x100):
            with self.subTest(rid=bad):
                with self.assertRaises(ValueError):
                    build_write_register(esc_id=6, rid=bad, value_u32=1)

    def test_illegal_value_u32_raises(self) -> None:
        """value_u32 越界 → ValueError。"""
        with self.assertRaises(ValueError):
            build_write_register(esc_id=6, rid=1, value_u32=-1)
        with self.assertRaises(ValueError):
            build_write_register(esc_id=6, rid=1, value_u32=0x1_0000_0000)

    def test_illegal_rid7_rid8_id_range_raises(self) -> None:
        """RID7/8 值须在 [0, 0x7FF]，超范围 → ValueError。"""
        for rid in (RID_MST_ID, RID_ESC_ID):
            for bad in (-1, 0x800, 0x1000):
                with self.subTest(rid=rid, value=bad):
                    with self.assertRaises(ValueError):
                        build_write_register(esc_id=6, rid=rid, value_u32=bad)

        # 边界合法：0 与 0x7FF
        for rid in (RID_MST_ID, RID_ESC_ID):
            for ok in (0, 0x7FF):
                arb, data = build_write_register(esc_id=1, rid=rid, value_u32=ok)
                self.assertEqual(arb, 0x7FF)
                self.assertEqual(data[2], 0x55)
                self.assertEqual(data[4:8], struct.pack("<I", ok))


if __name__ == "__main__":
    unittest.main()
