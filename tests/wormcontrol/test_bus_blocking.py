"""总线级阻塞与 USB 写时序（candleLight 是**我们自己**控制收发的）。

这一组用例盯的是"真机上最难查的一类卡顿"：

- pyusb 的单次写默认超时 **1000 ms**，python-can 不传 timeout，于是一帧写不上就能把
  TX 线程按在 write 里整一秒 —— 排在后面的急停也一起被拖住；
- ``_io_lock`` 如果无限等，RX 线程会被写阻塞饿死（看不到反馈、看不到掉线）；
- 一帧写出多久、急停排了多久，这些**必须能观测**，否则用户只会说"它卡了"。

每条用例都对应一个具体的保护措施，防止以后有人"顺手简化"掉。
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
_ROOT = _TESTS.parent
for _p in (str(_ROOT), str(_TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import can  # noqa: E402

from wormcontrol.bus import can_bus as can_bus_mod  # noqa: E402
from wormcontrol.bus.can_bus import (  # noqa: E402
    TX_SLOW_MS,
    USB_WRITE_TIMEOUT_MS,
    CanBus,
)

XXJ_SPEED = bytes([0xA2, 0, 0, 0, 0x10, 0x27, 0, 0])


def _patch_bus():
    """复用 ``test_gs_usb_wire`` 里的假总线补丁（``can.Bus`` + USB 前置检查）。"""
    from test_gs_usb_wire import _patch_bus as patch

    return patch()


def _fake_bus(bus: CanBus):
    from test_gs_usb_wire import fake_bus

    return fake_bus(bus)


class BusBlockingTest(unittest.TestCase):
    def setUp(self) -> None:
        self._patch = _patch_bus()
        self._patch.__enter__()
        self.bus = CanBus(tx_min_interval_s=0.002)
        self.bus.open("gs_usb#0 FAKE", 1_000_000)
        self.fake = _fake_bus(self.bus)
        time.sleep(0.05)

    def tearDown(self) -> None:
        try:
            self.bus.close()
        finally:
            self._patch.__exit__(None, None, None)

    # ------------------------------------------------------------------
    def test_usb_write_timeout_is_downgraded_from_1000ms(self) -> None:
        """打开设备后必须把 pyusb 的 1 秒默认写超时压到 250 ms。

        这是"一帧写不上就卡死一秒"的唯一根治点：python-can 不传 timeout，
        只能改设备对象的默认值。
        """
        raw = self.fake._raw  # noqa: SLF001 - 测试检查内部替身属性
        self.assertEqual(
            getattr(raw, "default_timeout", None),
            USB_WRITE_TIMEOUT_MS,
            "打开后应把 pyusb 设备写超时改成 USB_WRITE_TIMEOUT_MS",
        )
        self.assertLess(USB_WRITE_TIMEOUT_MS, 1000, "必须小于 pyusb 的默认 1 秒")

    def test_slow_write_is_observable(self) -> None:
        """写慢（设备回压）要能被统计出来，并在快照里给出一句人话。"""
        original = self.fake.send
        delay_s = (TX_SLOW_MS * 2) / 1000.0

        def slow_send(msg, timeout=None):
            time.sleep(delay_s)
            return original(msg, timeout)

        self.fake.send = slow_send  # type: ignore[assignment]
        self.bus.send(0x141, XXJ_SPEED, priority="control")
        self.bus.flush_tx(timeout_s=2.0)
        stats = self.bus.snapshot_stats()
        self.assertGreaterEqual(int(stats["tx_slow"]), 1, "慢写应该被计数")
        self.assertGreater( float(stats["tx_ms_max"]), TX_SLOW_MS)
        hint = self.bus.tx_backpressure()
        self.assertIsNotNone(hint)
        self.assertIn("发送", hint)

    def test_fast_write_has_no_backpressure_hint(self) -> None:
        for _ in range(3):
            self.bus.send(0x141, XXJ_SPEED, priority="control")
        self.bus.flush_tx(timeout_s=2.0)
        self.assertIsNone(self.bus.tx_backpressure())
        self.assertEqual(int(self.bus.snapshot_stats()["tx_slow"]), 0)

    def test_estop_latency_is_recorded(self) -> None:
        """急停从入队到写出的延迟要能统计（真机上"急停慢半拍"就靠这个查）。"""
        # 故意把节流拉长，制造"急停要排队"的情形
        self.bus._tx_min_interval = 0.2  # noqa: SLF001 - 有意制造排队
        self.bus.send(0x141, XXJ_SPEED, priority="control")
        self.bus.send(0x141, XXJ_SPEED, priority="estop")
        self.bus.flush_tx(timeout_s=3.0)
        stats = self.bus.snapshot_stats()
        self.assertGreaterEqual(int(stats["estop_count"]), 1)
        self.assertIn("estop_latency_ms_max", stats)

    def test_probe_is_tristate_when_no_device_handle(self) -> None:
        """没有 pyusb 设备对象时探活必须返回 None（"不知道"），不能谎报"活着"。"""
        self.assertEqual(self.bus._probe_alive(), True)  # noqa: SLF001 - 有替身设备
        saved = self.fake.gs_usb
        try:
            self.fake.gs_usb = None  # type: ignore[assignment]
            self.assertIsNone(self.bus._probe_alive())  # noqa: SLF001
        finally:
            self.fake.gs_usb = saved  # type: ignore[assignment]

    def test_write_failure_still_counts_toward_link_dead(self) -> None:
        """写失败即使探活还能通，也要计入掉线连击（否则永远判不出"发送通路坏了"）。"""
        self.fake.send_error = can.CanOperationError("The message could not be sent")
        for _ in range(3):
            self.bus.send(0x141, XXJ_SPEED, priority="control")
            self.bus.flush_tx(timeout_s=0.5)
            time.sleep(0.05)
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and not self.bus.link_dead:
            time.sleep(0.02)
        self.assertTrue(self.bus.link_dead, "连续 3 次写失败应判掉线")
        # 同时必须留下"发送通路受阻"的观测数据
        stats = self.bus.snapshot_stats()
        self.assertGreaterEqual(int(stats["tx_timeouts"]), 1)

    def test_stats_expose_timing_fields(self) -> None:
        stats = self.bus.snapshot_stats()
        for key in (
            "tx_ms_avg",
            "tx_ms_max",
            "tx_slow",
            "tx_stall",
            "tx_timeouts",
            "tx_lock_timeouts",
            "usb_write_timeout_ms",
            "estop_count",
            "estop_latency_ms_max",
            "backpressure",
        ):
            self.assertIn(key, stats, f"快照里应有 {key}")

    def test_lock_timeout_does_not_block_forever(self) -> None:
        """`_io_lock` 被别人占住时，写帧必须**在有限时间内失败**，不能无限等。"""
        self.bus._io_lock.acquire()  # noqa: SLF001 - 故意占住
        try:
            started = time.monotonic()
            ok = self.bus._wire_send(0x141, XXJ_SPEED, False)  # noqa: SLF001
            elapsed = time.monotonic() - started
        finally:
            self.bus._io_lock.release()  # noqa: SLF001
        self.assertFalse(ok)
        self.assertLess(elapsed, can_bus_mod._IO_LOCK_TIMEOUT_S + 0.3)
        self.assertGreaterEqual(int(self.bus.snapshot_stats()["tx_lock_timeouts"]), 1)


if __name__ == "__main__":
    unittest.main()
