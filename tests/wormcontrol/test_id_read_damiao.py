"""M09：达妙读 ID 相关自测（纯函数，无硬件、不发总线）。

覆盖 M06–M08：
- mst_id_from_feedback_arb 恒等
- build_read_register：RID8 时 data[3]==8，arb=0x7FF，D[2]=0x33
- parse_register_reply：RID=8 value=6 → (8, 6)；短帧/非法 → None
"""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

# 允许 `python3 tests/test_id_read_damiao.py` 直接跑（仓库根加入 path）
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.drivers.damiao import (
    REG_CMD_ARB,
    RID_ESC_ID,
    build_read_register,
    mst_id_from_feedback_arb,
    parse_register_reply,
)


class TestDamiaoReadId(unittest.TestCase):
    """达妙读寄存器 / mst 辅助，不依赖 CAN / 串口。"""

    def test_mst_id_from_feedback_arb_identity(self) -> None:
        """反馈 arb 就是 MST_ID：恒等映射。"""
        for arb in (0, 1, 22, 23, 0x7FF):
            self.assertEqual(mst_id_from_feedback_arb(arb), arb)
            self.assertEqual(mst_id_from_feedback_arb(arb), int(arb))

    def test_build_read_register_rid8(self) -> None:
        """RID8（ESC_ID）读帧：arb=0x7FF，D[2]=0x33，data[3]==8。"""
        arb, data = build_read_register(esc_id=6, rid=RID_ESC_ID)
        self.assertEqual(arb, 0x7FF)
        self.assertEqual(arb, REG_CMD_ARB)
        self.assertEqual(len(data), 8)
        self.assertEqual(data[2], 0x33)
        self.assertEqual(data[3], 8)
        self.assertEqual(data[0], 6)  # CANID_L
        self.assertEqual(data[1], 0)  # CANID_H

    def test_parse_register_reply_rid8_value6(self) -> None:
        """构造 RID=8、value=6 的回复 → (8, 6)。"""
        # D[0..1]=esc 回显；D[2]=0x33；D[3]=RID；D[4..7]=uint32 LE
        data = bytes([0x06, 0x00, 0x33, 0x08]) + struct.pack("<I", 6)
        self.assertEqual(len(data), 8)
        self.assertEqual(parse_register_reply(data), (8, 6))

    def test_parse_short_frame_returns_none(self) -> None:
        """短于 8 字节 → None。"""
        self.assertIsNone(parse_register_reply(b""))
        self.assertIsNone(parse_register_reply(b"\x06\x00\x33\x08"))
        self.assertIsNone(parse_register_reply(b"\x06\x00\x33\x08\x06\x00\x00"))

    def test_parse_illegal_returns_none(self) -> None:
        """非 0x33 命令字节等非法回复 → None（不当读成功）。"""
        # D[2] 不是 0x33（例如普通反馈/写命令）
        bad_cmd = bytes([0x06, 0x00, 0x00, 0x08]) + struct.pack("<I", 6)
        self.assertIsNone(parse_register_reply(bad_cmd))
        write_like = bytes([0x06, 0x00, 0x55, 0x08]) + struct.pack("<I", 6)
        self.assertIsNone(parse_register_reply(write_like))
        # None 输入
        self.assertIsNone(parse_register_reply(None))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
