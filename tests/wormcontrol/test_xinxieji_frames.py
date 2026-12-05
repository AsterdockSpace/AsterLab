"""鑫械技帧自测：对照 PDF V3.8 示例，不依赖真硬件。

权威来源：电机文档/鑫械技伺服电机控制协议V3.8(1)(1).pdf
- 100 dps → speedControl=10000 → 小端 ``10 27 00 00``（§2.20）
- 控制回复布局（§2.20.3）：cmd/temp/iq/speed/angle
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

# 允许 `python3 tests/test_xinxieji_frames.py` 直接跑（仓库根加入 path）
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.drivers.xinxieji import (
    XinXieJiDriver,
    build_abs_position,
    build_brake_release,
    build_query_92,
    build_query_94,
    build_query_9c,
    build_speed,
    build_system_reset,
    parse_92,
    parse_94,
    parse_control_reply,
    tx_id,
    rx_id,
)


class TestXinXieJiFrames(unittest.TestCase):
    """纯函数帧自测，无 CAN / 无串口。"""

    def test_build_speed_100_dps_matches_pdf(self) -> None:
        """PDF 例：100 dps → DATA[4..7] = 10 27 00 00（小端 int32=10000）。"""
        frame = build_speed(100.0)
        self.assertEqual(len(frame), 8)
        self.assertEqual(frame[0], 0xA2)
        self.assertEqual(frame[1:4], b"\x00\x00\x00")
        # 与 PDF 一致的小端四字节
        self.assertEqual(frame[4:8], bytes.fromhex("10 27 00 00"))
        self.assertEqual(frame.hex(" ").upper(), "A2 00 00 00 10 27 00 00")

    def test_build_write_accel_speed_plan(self) -> None:
        """PDF §2.5：index=0x02、Accel=10000 → 43 02 00 00 10 27 00 00。"""
        from wormcontrol.drivers.xinxieji import build_write_accel

        frame = build_write_accel(0x02, 10000)
        self.assertEqual(frame.hex(" ").upper(), "43 02 00 00 10 27 00 00")

    def test_parse_control_reply_pdf_example(self) -> None:
        """手工构造 8 字节（PDF 控制回复布局例）：A2 32 64 00 F4 01 2D 00。

        - temp=0x32 → 50℃
        - iq=0x0064 → 100 → 1.00 A（0.01A/LSB）
        - speed=0x01F4 → 500 dps
        - angle=0x002D → 45°
        """
        raw = bytes.fromhex("A2 32 64 00 F4 01 2D 00")
        reply = parse_control_reply(raw)
        self.assertIsNotNone(reply)
        assert reply is not None  # 收窄类型给类型检查器
        self.assertEqual(reply.cmd, 0xA2)
        self.assertEqual(reply.temp, 50)
        self.assertAlmostEqual(reply.iq, 1.0)
        self.assertEqual(reply.speed, 500)
        self.assertEqual(reply.angle, 45)

    def test_tx_rx_id_formula(self) -> None:
        """TX=0x140+id，RX=0x240+id（PDF §1.1.2）。"""
        self.assertEqual(tx_id(1), 0x141)
        self.assertEqual(rx_id(1), 0x241)

    def test_brake_release_and_system_reset_cmds(self) -> None:
        """PDF §3.6 / §3.5：抱闸释放 0x77、系统复位 0x76。"""
        br = build_brake_release()
        self.assertEqual(br[0], 0x77)
        self.assertEqual(br[1:], bytes(7))
        rs = build_system_reset()
        self.assertEqual(rs[0], 0x76)
        self.assertEqual(rs[1:], bytes(7))

    def test_parse_short_frame_returns_none(self) -> None:
        """长度不足时返回 None，不炸。"""
        self.assertIsNone(parse_control_reply(b"\xA2\x00"))

    def test_build_query_94(self) -> None:
        """PDF §2.13：读单圈角度发 0x94 + 7×NULL。"""
        frame = build_query_94()
        self.assertEqual(frame.hex(" ").upper(), "94 00 00 00 00 00 00 00")

    def test_parse_94_pdf_example_100_deg(self) -> None:
        """PDF 例：94 … 10 27 → 0x2710=10000 → 100.00°（0.01°/LSB）。"""
        raw = bytes.fromhex("94 00 00 00 00 00 10 27")
        self.assertAlmostEqual(parse_94(raw), 100.0)
        self.assertIsNone(parse_94(b"\x94\x00"))
        self.assertIsNone(parse_94(bytes.fromhex("A2 00 00 00 00 00 10 27")))

    def test_build_query_92(self) -> None:
        """PDF §2.12：读多圈角度发 0x92 + 7×NULL。"""
        self.assertEqual(build_query_92().hex(" ").upper(), "92 00 00 00 00 00 00 00")

    def test_parse_92_pdf_example_360_deg(self) -> None:
        """PDF 例：92 … A0 8C 00 00 → 36000 → 360.00°。"""
        raw = bytes.fromhex("92 00 00 00 A0 8C 00 00")
        self.assertAlmostEqual(parse_92(raw), 360.0)
        self.assertIsNone(parse_92(b"\x92\x00"))

    def test_build_abs_position_pdf_example(self) -> None:
        """PDF 例：500 dps + 360° → A4 00 F4 01 A0 8C 00 00。"""
        frame = build_abs_position(500.0, 360.0)
        self.assertEqual(frame.hex(" ").upper(), "A4 00 F4 01 A0 8C 00 00")
        neg = build_abs_position(500.0, -360.0)
        self.assertEqual(neg.hex(" ").upper(), "A4 00 F4 01 60 73 FF FF")


class _IqBus:
    """收到 0x9C 就同步回一帧控制回复（iq=1.23A）。"""

    def __init__(self) -> None:
        self.sent: list[tuple[int, bytes]] = []
        self.driver: XinXieJiDriver | None = None

    def send(
        self,
        arbitration_id: int,
        data: bytes,
        is_extended: bool = False,
        *,
        priority: str = "control",
    ) -> None:
        _ = is_extended
        _ = priority
        self.sent.append((int(arbitration_id), bytes(data)))
        if data and data[0] == 0x9C and self.driver is not None:
            # 9C: temp=50, iq=123 (1.23A), speed=0, angle=0
            self.driver.on_frame(
                rx_id(1), bytes.fromhex("9C 32 7B 00 00 00 00 00")
            )


class TestReadIq(unittest.TestCase):
    def test_begin_query_and_poll(self) -> None:
        bus = _IqBus()
        driver = XinXieJiDriver(bus, 1)  # type: ignore[arg-type]
        bus.driver = driver
        driver.begin_iq_read()
        self.assertEqual(bus.sent[-1][0], tx_id(1))
        self.assertEqual(bus.sent[-1][1][0], 0x9C)
        self.assertAlmostEqual(driver.poll_iq() or 0.0, 1.23)

    def test_read_iq_returns_none_on_timeout(self) -> None:
        class _SilentBus:
            def __init__(self) -> None:
                self.sent: list[tuple[int, bytes]] = []

            def send(self, arbitration_id: int, data: bytes, is_extended: bool = False, *, priority: str = "control") -> None:
                self.sent.append((int(arbitration_id), bytes(data)))

        driver = XinXieJiDriver(_SilentBus(), 1)  # type: ignore[arg-type]
        self.assertIsNone(driver.read_iq(0.02))

    def test_read_iq_ignores_non_9c_control_reply(self) -> None:
        bus = _IqBus()
        driver = XinXieJiDriver(bus, 1)  # type: ignore[arg-type]
        bus.driver = None
        driver.begin_iq_read()
        # 先塞一帧 A2 回复：它不是本次 0x9C 查询的答案
        driver.on_frame(rx_id(1), bytes.fromhex("A2 32 64 00 00 00 00 00"))
        self.assertIsNone(driver.poll_iq())
        # 真正的 9C 回复才唤醒
        driver.on_frame(rx_id(1), bytes.fromhex("9C 32 7B 00 00 00 00 00"))
        self.assertAlmostEqual(driver.poll_iq() or 0.0, 1.23)


if __name__ == "__main__":
    unittest.main()
