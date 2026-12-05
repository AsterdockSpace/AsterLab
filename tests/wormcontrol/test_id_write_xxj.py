"""M05：鑫械技写 CAN ID 自测（纯函数，无硬件、不发总线）。

对照 PDF「CANID设置指令（0x79）」写通讯示例：
设为 2 → 发 ``0x300`` / ``79 00 00 00 00 00 00 02``。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

# 允许 `python3 tests/test_id_write_xxj.py` 直接跑（仓库根加入 path）
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.drivers.xinxieji import CAN_ID_CFG_ARB, build_write_can_id


class TestXinXieJiWriteCanId(unittest.TestCase):
    """写 CAN ID 组帧，不依赖 CAN / 串口。"""

    def test_build_write_can_id_2_matches_pdf(self) -> None:
        """PDF 写示例：设为 2 → DATA ``79 00 00 00 00 00 00 02``。"""
        frame = build_write_can_id(2)
        self.assertEqual(len(frame), 8)
        self.assertEqual(frame[0], 0x79)
        self.assertEqual(frame[2], 0)
        self.assertEqual(frame[7], 0x02)
        self.assertEqual(frame, bytes.fromhex("79 00 00 00 00 00 00 02"))
        # 仲裁 ID 常量仍为广播 0x300（本函数只组 DATA，不发总线）
        self.assertEqual(CAN_ID_CFG_ARB, 0x300)

    def test_build_write_can_id_boundary_ids(self) -> None:
        """合法边界 1 / 32：末字节正确，写标志为 0。"""
        f1 = build_write_can_id(1)
        self.assertEqual(f1[0], 0x79)
        self.assertEqual(f1[2], 0)
        self.assertEqual(f1[7], 0x01)

        f32 = build_write_can_id(32)
        self.assertEqual(f32[0], 0x79)
        self.assertEqual(f32[2], 0)
        self.assertEqual(f32[7], 0x20)

    def test_illegal_id_raises_value_error(self) -> None:
        """非法 id（0、33、负数等）抛 ValueError。"""
        for bad in (0, 33, -1, 100, 64):
            with self.subTest(new_id=bad):
                with self.assertRaises(ValueError):
                    build_write_can_id(bad)


if __name__ == "__main__":
    unittest.main()
