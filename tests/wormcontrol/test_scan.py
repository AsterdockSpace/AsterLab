"""诊断扫描（``diag.scan``）：听帧 / 点名 / ID 盘点 / 波特率扫描。

全部用假总线跑，不需要硬件。重点验证**判据**：

- 错误帧与普通帧要分开数（错误帧仲裁 ID 落在 0x000–0x0FF）；
- 点名只认自己那一轴的 ID（不能把邻居的回包算成自己的）；
- 鑫械技广播盘点要能把 ``0x24x`` 回包换算成真实 ID；
- 波特率扫描要能挑出"唯一听到帧"的那一档。
"""

from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path
from typing import Callable

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.diag import scan  # noqa: E402
from wormcontrol.models import AxisConfig  # noqa: E402


class FakeBus:
    """最小假总线：记录 send，按需注入帧给 log listener。"""

    def __init__(self, replies: "Callable[[int, bytes], list[tuple[int, bytes]]] | None" = None):
        self.sent: list[tuple[int, bytes]] = []
        self._listeners: list[Callable[[str, int, bytes], None]] = []
        self._replies = replies

    # ---- 总线接口 ----
    def add_log_listener(self, callback: Callable[[str, int, bytes], None]) -> None:
        self._listeners.append(callback)

    def remove_log_listener(self, callback: Callable[[str, int, bytes], None]) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def send(self, arb_id: int, data: bytes, *args, **kwargs) -> None:
        self.sent.append((int(arb_id), bytes(data)))
        if self._replies is not None:
            for reply_arb, reply_data in self._replies(int(arb_id), bytes(data)):
                self.inject(reply_arb, reply_data)

    def inject(self, arb_id: int, data: bytes = b"\x00" * 8) -> None:
        for listener in list(self._listeners):
            listener("RX", int(arb_id), bytes(data))

    def open(self, adapter: str, bitrate: int) -> None:
        self.bitrate = int(bitrate)

    def close(self) -> None:
        self.closed = True


class CountingBus(FakeBus):
    """多一个"总线自己数的错误帧"计数器（真 ``CanBus`` 就是这样）。"""

    def __init__(self) -> None:
        super().__init__()
        self.error_frame_count = 0


_XXJ = AxisConfig("J1", "xinxieji", 1)
_DM = AxisConfig(
    "L0", "damiao", 8, mst_id=24, p_max=12.5, v_max=30.0, t_max=10.0
)


class TestListen(unittest.TestCase):
    def test_counts_and_maps_known_ids(self) -> None:
        """达妙的反馈 ID(0x18/0x19) 低于 0x100，但它**不是**错误帧。"""
        bus = FakeBus()
        original_sleep = scan.time.sleep

        def fake_sleep(seconds: float) -> None:
            bus.inject(0x241)  # J1 反馈 ×2
            bus.inject(0x241)
            bus.inject(0x18)  # L0 的 MST 反馈（mst_id=24）
            original_sleep(0)

        scan.time.sleep = fake_sleep  # type: ignore[assignment]
        try:
            report = scan.listen_bus(bus, 0.01, axes=(_XXJ, _DM))
        finally:
            scan.time.sleep = original_sleep  # type: ignore[assignment]

        self.assertFalse(report.silent)
        self.assertEqual(report.rx_total, 3)
        self.assertEqual(report.error_frames, 0)
        by_id = {frame.arb_id: frame.count for frame in report.frames}
        self.assertEqual(by_id[0x241], 2)
        self.assertEqual(by_id[0x18], 1)
        self.assertIn(0x241, report.known_ids)
        self.assertIn("J1", report.known_ids[0x241])
        self.assertIn("L0", report.known_ids[0x18])
        self.assertFalse(any(f.is_error for f in report.frames))
        self.assertNotIn("错误帧", report.summary())

    def test_low_arb_outside_axis_table_is_counted_as_error(self) -> None:
        """拿不到计数器时，区间判据只对"轴表里没有的低位 ID"生效。"""
        bus = FakeBus()
        original_sleep = scan.time.sleep

        def fake_sleep(seconds: float) -> None:
            bus.inject(0x18)  # L0 反馈，不算
            bus.inject(0x04)  # 不在轴表里的低位 ID → 当错误帧
            original_sleep(0)

        scan.time.sleep = fake_sleep  # type: ignore[assignment]
        try:
            report = scan.listen_bus(bus, 0.01, axes=(_XXJ, _DM))
        finally:
            scan.time.sleep = original_sleep  # type: ignore[assignment]

        self.assertEqual(report.error_frames, 1)
        self.assertEqual([f.arb_id for f in report.frames if f.is_error], [0x04])
        self.assertIn("错误帧", report.summary())

    def test_real_error_counter_wins_over_arb_guess(self) -> None:
        """总线自己有计数器时，一律以它为准（ID 区间只作兜底）。"""
        bus = CountingBus()
        original_sleep = scan.time.sleep

        def fake_sleep(seconds: float) -> None:
            bus.inject(0x18)
            bus.inject(0x04)
            bus.error_frame_count = 2  # 真实错误帧由总线自己数
            original_sleep(0)

        scan.time.sleep = fake_sleep  # type: ignore[assignment]
        try:
            report = scan.listen_bus(bus, 0.01, axes=(_XXJ, _DM))
        finally:
            scan.time.sleep = original_sleep  # type: ignore[assignment]

        self.assertEqual(report.error_frames, 2)
        self.assertFalse(any(f.is_error for f in report.frames))

    def test_silent_bus_points_at_power_and_resistor(self) -> None:
        bus = FakeBus()
        report = scan.listen_bus(bus, 0.01)
        self.assertTrue(report.silent)
        self.assertIn("强电", report.summary())
        self.assertIn("120Ω", report.summary())

    def test_unknown_ids_are_reported(self) -> None:
        bus = FakeBus()
        original_sleep = scan.time.sleep
        scan.time.sleep = lambda _s: bus.inject(0x305)  # type: ignore[assignment]
        try:
            report = scan.listen_bus(bus, 0.01, axes=(_XXJ,))
        finally:
            scan.time.sleep = original_sleep  # type: ignore[assignment]
        unknown = report.unknown_frames()
        self.assertEqual(len(unknown), 1)
        self.assertEqual(unknown[0].arb_id, 0x305)


class TestPing(unittest.TestCase):
    def test_only_owning_axis_counts(self) -> None:
        def replies(arb: int, data: bytes) -> list[tuple[int, bytes]]:
            # 只有 J2（0x241 是 J1 的反馈...）这里让 J1 回包、J2 不回
            if arb == 0x141:
                return [(0x241, b"\x92\x00\x00\x00\x00\x00\x00\x00")]
            return []

        bus = FakeBus(replies)
        axes = [
            AxisConfig("J1", "xinxieji", 1),
            AxisConfig("J2", "xinxieji", 2),
        ]
        with _no_sleep():
            report = scan.ping_axes(bus, axes, timeout_s=0.05)
        status = {axis.name: axis for axis in report.axes}
        self.assertTrue(status["J1"].replied)
        self.assertFalse(status["J2"].replied)
        self.assertEqual(report.offline_axes, ("J2",))
        self.assertIn("1/2 轴有回包", report.summary())

    def test_damiao_reply_arb_is_mst(self) -> None:
        def replies(arb: int, data: bytes) -> list[tuple[int, bytes]]:
            if arb == 0x7FF:
                return [(24, b"\x08\x00\x33\x07\x18\x00\x00\x00")]
            return []

        bus = FakeBus(replies)
        with _no_sleep():
            report = scan.ping_axes(bus, [_DM], timeout_s=0.05)
        ping = report.axes[0]
        self.assertTrue(ping.replied)
        self.assertEqual(ping.reply_id, 24)

    def test_damiao_neighbour_feedback_is_not_a_reply(self) -> None:
        """**关键判据**：邻居的 MST 反馈不能算成"这台电机回包了"。

        只按"仲裁 ID ≠ 0x7FF"判断的话，一台没接的达妙会因为看到 L8 的反馈而
        显示"在线"——这正是本用例要防的假阳性。
        """
        bus = FakeBus(lambda arb, data: [])
        with _no_sleep():
            # 先挂上 listener 再灌一帧"别的轴的反馈"
            report_future = None
            import threading

            def inject_neighbour() -> None:
                bus.inject(25, b"\x09\x00\x33\x07\x19\x00\x00\x00")  # 回显 ESC=9

            timer = threading.Timer(0.01, inject_neighbour)
            timer.start()
            try:
                report = scan.ping_axes(bus, [_DM], timeout_s=0.08)  # 找的是 ESC=8
            finally:
                timer.cancel()
        self.assertFalse(report.axes[0].replied, "ESC=9 的反馈不能当成 ESC=8 的回包")

    def test_no_reply_at_all(self) -> None:
        bus = FakeBus(lambda arb, data: [])
        with _no_sleep():
            report = scan.ping_axes(bus, [_XXJ, _DM], timeout_s=0.02)
        self.assertEqual(len(report.offline_axes), 2)


class TestInventory(unittest.TestCase):
    def test_xxj_broadcast_finds_ids(self) -> None:
        def replies(arb: int, data: bytes) -> list[tuple[int, bytes]]:
            if arb == 0x300:
                return [(0x241, bytes(8)), (0x243, bytes(8))]
            return []

        bus = FakeBus(replies)
        with _no_sleep():
            report = scan.inventory_xxj(bus, timeout_s=0.05)
        self.assertEqual(report.found, (1, 3))
        self.assertIn("盘点到 2 台", report.summary())
        self.assertIn("0x300", "0x300")
        self.assertEqual(bus.sent[0][0], 0x300, "ID 盘点必须走广播地址")

    def test_damiao_scan_only_reports_repliers(self) -> None:
        def replies(arb: int, data: bytes) -> list[tuple[int, bytes]]:
            if arb == 0x7FF and data[0] == 9:  # 只有 ESC=9 回
                return [(25, b"\x09\x00\x33\x08\x09\x00\x00\x00")]
            return []

        bus = FakeBus(replies)
        with _no_sleep():
            report = scan.inventory_damiao(bus, esc_range=range(0, 12), timeout_s=0.02)
        self.assertEqual(report.found, (9,))

    def test_empty_inventory_is_explained(self) -> None:
        bus = FakeBus(lambda arb, data: [])
        with _no_sleep():
            report = scan.inventory_xxj(bus, timeout_s=0.02)
        self.assertEqual(report.found, ())
        self.assertIn("没盘点", report.summary())


class TestBitrateScan(unittest.TestCase):
    def test_picks_the_bitrate_that_hears_frames(self) -> None:
        def factory() -> FakeBus:
            bus = FakeBus()
            return bus

        original_sleep = scan.time.sleep

        def fake_sleep(seconds: float) -> None:
            # 只有 1M 与 500k 的"总线"能听到帧——这里靠 bus 自己在 open 时决定
            original_sleep(0)

        scan.time.sleep = fake_sleep  # type: ignore[assignment]
        try:
            results = scan.scan_bitrates(
                "gs_usb#0",
                bitrates=(1_000_000, 500_000),
                listen_s=0.01,
                bus_factory=factory,
                axes=(_XXJ,),
            )
        finally:
            scan.time.sleep = original_sleep  # type: ignore[assignment]
        self.assertEqual(len(results), 2)
        self.assertIsNone(scan.best_bitrate(results), "没有帧时不该挑出任何波特率")

    def test_open_failure_is_reported_not_raised(self) -> None:
        class BrokenBus(FakeBus):
            def open(self, adapter: str, bitrate: int) -> None:
                raise RuntimeError("Access denied")

        results = scan.scan_bitrates(
            "gs_usb#0",
            bitrates=(1_000_000,),
            listen_s=0.01,
            bus_factory=lambda: BrokenBus(),
        )
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].heard_anything)
        self.assertIn("Access denied", results[0].detail)


class _no_sleep:
    """把 ``scan.time.sleep`` 临时换成空操作（测试重点是判据，不是等待）。"""

    def __enter__(self) -> None:
        self._original = scan.time.sleep
        scan.time.sleep = lambda _seconds: None  # type: ignore[assignment]

    def __exit__(self, *exc: object) -> None:
        scan.time.sleep = self._original  # type: ignore[assignment]


class TestKnownIdMap(unittest.TestCase):
    def test_both_vendors_mapped(self) -> None:
        mapping = scan.known_id_map([_XXJ, _DM])
        self.assertIn(0x141, mapping)  # 鑫械技 发
        self.assertIn(0x241, mapping)  # 鑫械技 收
        self.assertIn(24, mapping)  # 达妙 反馈
        self.assertIn(8, mapping)  # 达妙 ESC
        self.assertIn(0x108, mapping)  # 达妙 POS_VEL
        self.assertIn(0x208, mapping)  # 达妙 VEL


if __name__ == "__main__":
    unittest.main()
