"""M03：鑫械技读 CAN ID 自测（纯函数，无硬件、不发总线）。

对照 PDF「CANID设置指令（0x79）」读示例：
回复 ``79 00 01 00 00 00 42 02`` → 电机 ID = 2。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

# 允许 `python3 tests/test_id_read_xxj.py` 直接跑（仓库根加入 path）
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.drivers.xinxieji import build_read_can_id, parse_read_can_id_reply


class TestXinXieJiReadCanId(unittest.TestCase):
    """读 CAN ID 组帧 / 解析，不依赖 CAN / 串口。"""

    def test_build_read_can_id_cmd_and_flag(self) -> None:
        """读帧：DATA[0]=0x79，DATA[2]=1（读），DLC=8。"""
        frame = build_read_can_id()
        self.assertEqual(len(frame), 8)
        self.assertEqual(frame[0], 0x79)
        self.assertEqual(frame[2], 1)
        self.assertTrue(frame[0] == 0x79 and frame[2] == 1)

    def test_parse_pdf_read_example_returns_2(self) -> None:
        """PDF 读通讯示例回复 → 电机 ID 2。"""
        raw = bytes.fromhex("79 00 01 00 00 00 42 02")
        self.assertEqual(parse_read_can_id_reply(raw), 2)

    def test_parse_short_frame_returns_none(self) -> None:
        """短于 8 字节 → None。"""
        self.assertIsNone(parse_read_can_id_reply(b"\x79\x00\x01"))
        self.assertIsNone(parse_read_can_id_reply(b""))

    def test_parse_illegal_returns_none(self) -> None:
        """命令不符 / 非读标志 / ID 越界 → None。"""
        # 命令字节不对
        self.assertIsNone(
            parse_read_can_id_reply(bytes.fromhex("00 00 01 00 00 00 42 02"))
        )
        # 写标志（DATA[2]=0）不当读回复
        self.assertIsNone(
            parse_read_can_id_reply(bytes.fromhex("79 00 00 00 00 00 42 02"))
        )
        # raw=0x240 → motor_id=0，越界
        self.assertIsNone(
            parse_read_can_id_reply(bytes.fromhex("79 00 01 00 00 00 40 02"))
        )
        # raw=0x240+33 → motor_id=33，越界
        self.assertIsNone(
            parse_read_can_id_reply(bytes.fromhex("79 00 01 00 00 00 61 02"))
        )


if __name__ == "__main__":
    unittest.main()
