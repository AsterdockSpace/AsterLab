"""CanBus 匀速 TX 管道单测（mock ``can.Bus``，不碰真硬件）。

这里验的是**与固件无关**的总线编排：匀速节流、优先级（estop > control > keep）、
同槽合并、`recover` 不重开、flush_tx 真等到在途帧写完。

gs_usb 特有的线上行为（打开参数、错误帧、发送回执、探活）在
``test_gs_usb_wire.py``；本文件只用一个最薄的假总线把 ``CanBus`` 的编排逻辑隔出来。
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import can

_TESTS = Path(__file__).resolve().parent
_ROOT = _TESTS.parent
for _p in (str(_ROOT), str(_TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wormcontrol.bus.can_bus import TX_MIN_INTERVAL_S, CanBus  # noqa: E402


class FakePycanBus:
    """假 python-can gs_usb 总线：记下打开参数、send 的 Message、recv 队列。"""

    constructions: list["FakePycanBus"] = []

    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = dict(kwargs)
        self.sent: list[can.Message] = []
        self.send_times: list[float] = []
        self._rx: list[can.Message] = []
        self.channel_info = str(kwargs.get("index", ""))
        self.shutdown_calls = 0
        FakePycanBus.constructions.append(self)

    def recv(self, timeout=None):
        _ = timeout
        if self._rx:
            return self._rx.pop(0)
        return None

    def send(self, msg, timeout=None) -> None:
        _ = timeout
        self.sent.append(msg)
        self.send_times.append(time.monotonic())

    def shutdown(self) -> None:
        self.shutdown_calls += 1


class _PatchedBus:
    """假总线 + 关掉启动前的设备枚举，两者一起进出。

    为什么要一起：``CanBus.open()`` 开之前会调 ``list_gs_usb_devices()`` 做一次
    友好的存在性检查，而它会去碰真的 ``usb``。单测必须完全离线，所以把
    ``gs_usb_available`` 也换成 ``False``（该函数一旦返回 False，存在性检查直接放过）。
    """

    def __enter__(self):
        self._bus_patch = patch("wormcontrol.bus.can_bus.can.Bus", FakePycanBus)
        self._avail_patch = patch("wormcontrol.bus.can_bus.gs_usb_available", lambda: False)
        FakePycanBus.constructions.clear()
        self._bus_patch.start()
        self._avail_patch.start()
        return self

    def __exit__(self, *exc) -> None:
        self._avail_patch.stop()
        self._bus_patch.stop()


def _fake_of(bus: CanBus) -> FakePycanBus:
    raw = bus._bus  # noqa: SLF001
    assert isinstance(raw, FakePycanBus), f"内部总线不是假总线：{type(raw)!r}"
    return raw


class TestOpenParams(unittest.TestCase):
    def test_open_uses_gs_usb_and_has_no_slcan_kwargs(self) -> None:
        with _PatchedBus():
            bus = CanBus(tx_min_interval_s=0.05)
            t0 = time.monotonic()
            bus.open("gs_usb#0 FAKE", 1_000_000)
            try:
                # gs_usb 没有 CDC 枚举：打开应该**立刻**返回，不再等 slcan 的 2 秒
                self.assertLess(time.monotonic() - t0, 0.8)
                self.assertEqual(len(FakePycanBus.constructions), 1)
                fake = _fake_of(bus)
                self.assertEqual(fake.kwargs.get("interface"), "gs_usb")
                self.assertEqual(fake.kwargs.get("index"), 0)
                self.assertEqual(fake.kwargs.get("bitrate"), 1_000_000)
                # slcan 时代的参数一个都不该带过来
                self.assertNotIn("sleep_after_open", fake.kwargs)
                self.assertIsNone(fake.kwargs.get("bus"))
                self.assertIsNone(fake.kwargs.get("address"))
                # channel 必传（python-can 4.6.1 里它是第一个位置参数）
                self.assertIn("channel", fake.kwargs)
                bus.send(0x141, bytes([0x9C]) + bytes(7), priority="keep")
                bus.flush_tx(timeout_s=0.5)
                self.assertEqual(len(FakePycanBus.constructions), 1)
                self.assertEqual(len(fake.sent), 1)
                self.assertEqual(fake.sent[0].arbitration_id, 0x141)
                self.assertFalse(fake.sent[0].is_extended_id)
            finally:
                bus.close()


class TestTxPipeline(unittest.TestCase):
    def test_one_frame_per_beat_25ms(self) -> None:
        with _PatchedBus():
            bus = CanBus()
            self.assertAlmostEqual(bus._tx_min_interval, 0.025, places=3)  # noqa: SLF001
            bus.open("gs_usb#0", 1_000_000)
            try:
                fake = _fake_of(bus)
                bus.send(0x141, bytes([0x9C]) + bytes(7), priority="keep")
                bus.send(0x142, bytes([0x9C]) + bytes(7), priority="keep")
                bus.send(0x143, bytes([0x9C]) + bytes(7), priority="keep")
                bus.flush_tx(timeout_s=1.0)
                self.assertEqual(len(fake.send_times), 3)
                self.assertGreaterEqual(fake.send_times[1] - fake.send_times[0], 0.02)
                self.assertGreaterEqual(fake.send_times[2] - fake.send_times[1], 0.02)
            finally:
                bus.close()

    def test_paced_send_and_priority(self) -> None:
        with _PatchedBus():
            bus = CanBus(tx_min_interval_s=0.02)
            bus.open("gs_usb#0", 1_000_000)
            try:
                fake = _fake_of(bus)
                bus.send(0x141, bytes([0x9C]) + bytes(7), priority="keep")
                bus.send(0x142, bytes([0xA2]) + bytes(7), priority="control")
                bus.send(0x143, bytes([0x81]) + bytes(7), priority="estop")
                bus.flush_tx(timeout_s=1.0)
                self.assertGreaterEqual(len(fake.sent), 3)
                self.assertEqual(fake.sent[0].arbitration_id, 0x143)
            finally:
                bus.close()

    def test_coalesce_same_arb(self) -> None:
        with _PatchedBus():
            bus = CanBus(tx_min_interval_s=0.01)
            bus.open("gs_usb#0", 1_000_000)
            try:
                fake = _fake_of(bus)
                bus._tx_pause.set()  # noqa: SLF001
                for i in range(20):
                    bus.send(
                        0x141,
                        bytes([0xA2, i & 0xFF]) + bytes(6),
                        priority="control",
                    )
                with bus._tx_wake:  # noqa: SLF001
                    qlen = len(bus._tx_heap)  # noqa: SLF001
                self.assertEqual(qlen, 1)
                bus._tx_pause.clear()  # noqa: SLF001
                with bus._tx_wake:  # noqa: SLF001
                    bus._tx_wake.notify_all()  # noqa: SLF001
                bus.flush_tx(timeout_s=0.5)
                sent_141 = [m for m in fake.sent if m.arbitration_id == 0x141]
                self.assertEqual(len(sent_141), 1)
                self.assertEqual(bytes(sent_141[0].data)[:2], bytes([0xA2, 19]))
            finally:
                bus.close()

    def test_coalesce_7ff_keeps_different_esc(self) -> None:
        with _PatchedBus():
            bus = CanBus(tx_min_interval_s=0.01)
            bus.open("gs_usb#0", 1_000_000)
            try:
                bus._tx_pause.set()  # noqa: SLF001
                bus.send(0x7FF, bytes([8, 0, 0x33, 8, 0, 0, 0, 0]), priority="keep")
                bus.send(0x7FF, bytes([9, 0, 0x33, 8, 0, 0, 0, 0]), priority="keep")
                with bus._tx_wake:  # noqa: SLF001
                    qlen = len(bus._tx_heap)  # noqa: SLF001
                self.assertEqual(qlen, 2)
            finally:
                bus.close()

    def test_estop_not_replaced_by_control(self) -> None:
        """解锁 0x80(estop) 不得被后来的周期 0x81(control) 挤掉。"""
        with _PatchedBus():
            bus = CanBus(tx_min_interval_s=0.01)
            bus.open("gs_usb#0", 1_000_000)
            try:
                bus._tx_pause.set()  # noqa: SLF001
                bus.send(0x141, bytes([0x80]) + bytes(7), priority="estop")
                bus.send(0x141, bytes([0x81]) + bytes(7), priority="control")
                with bus._tx_wake:  # noqa: SLF001
                    heap = list(bus._tx_heap)  # noqa: SLF001
                self.assertEqual(len(heap), 1)
                self.assertEqual(heap[0].data[0], 0x80)
                self.assertEqual(heap[0].priority, "estop")
            finally:
                bus.close()

    def test_recover_does_not_reopen(self) -> None:
        with _PatchedBus():
            bus = CanBus(tx_min_interval_s=0.05)
            bus.open("gs_usb#0", 1_000_000)
            try:
                fake = _fake_of(bus)
                before_sent = list(fake.sent)
                before_shutdown = fake.shutdown_calls
                self.assertFalse(bus.recover())
                self.assertIs(bus._bus, fake)  # noqa: SLF001
                self.assertEqual(len(FakePycanBus.constructions), 1)
                self.assertEqual(len(fake.sent), len(before_sent))
                self.assertEqual(fake.shutdown_calls, before_shutdown)
            finally:
                bus.close()

    def test_rx_dispatches_listener(self) -> None:
        with _PatchedBus():
            bus = CanBus(tx_min_interval_s=0.05)
            bus.open("gs_usb#0", 1_000_000)
            got: list[tuple[int, bytes]] = []
            bus.add_listener(lambda arb, data: got.append((arb, data)))
            try:
                fake = _fake_of(bus)
                fake._rx.append(
                    can.Message(
                        arbitration_id=0x241,
                        data=bytes([0x9C]) + bytes(7),
                        is_extended_id=False,
                        is_rx=True,
                    )
                )
                deadline = time.monotonic() + 0.4
                while time.monotonic() < deadline and not got:
                    time.sleep(0.02)
                self.assertEqual(len(got), 1)
                self.assertEqual(got[0][0], 0x241)
                self.assertEqual(got[0][1][0], 0x9C)
            finally:
                bus.close()

    def test_error_dump_is_a_noop_for_gs_usb(self) -> None:
        """gs_usb 没有 slcan 的 ``E`` 查询：调用必须安全、且不产生任何帧。"""
        with _PatchedBus():
            bus = CanBus(tx_min_interval_s=0.05)
            bus.open("gs_usb#0", 1_000_000)
            try:
                fake = _fake_of(bus)
                bus.request_error_dump()
                time.sleep(0.1)
                self.assertEqual(fake.sent, [])
                self.assertIsNone(bus.last_error_register())
            finally:
                bus.close()

    def test_interval_constant(self) -> None:
        self.assertAlmostEqual(TX_MIN_INTERVAL_S, 0.025, places=3)


if __name__ == "__main__":
    unittest.main()
