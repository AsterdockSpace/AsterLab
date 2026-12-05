"""**真库契约**测试：假到 pyusb 设备为止，其余走真 python-can + 真 gs_usb 代码。

与 ``test_gs_usb_wire.py`` 的分工：

| 文件 | 假掉的东西 | 能验什么 |
|---|---|---|
| ``test_gs_usb_wire.py`` | 整个 ``can.Bus`` | 我们的线程/锁/listener/探活逻辑（快、稳） |
| **本文件** | 只假 pyusb 设备 | **我们传给 python-can 的参数对不对、python-can 怎么解释它们**（帧怎么打包、BTR 怎么算、谁进 listener） |

**为什么必须有这一层**：施工时按官方文档写成
``can.Bus(interface="gs_usb", index=0, bitrate=…)``，而 python-can **4.6.1** 的
``GsUsbBus.__init__`` 把 ``channel`` 当第一个必填位置参数 —— 真机上直接
``TypeError``。假 ``can.Bus``（``*args, **kwargs`` 兜底）让这个错误一路"全绿"。
所以这里坚持用真库跑，且假设备的签名/结构按真库的 ``struct`` 格式写。
"""

from __future__ import annotations

import struct
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import can
from gs_usb.gs_usb_frame import GsUsbFrame

_TESTS = Path(__file__).resolve().parent
_ROOT = _TESTS.parent
for _p in (str(_ROOT), str(_TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fake_usb_backend import FakeUsbBackend, FakeUsbDevice  # noqa: E402
from wormcontrol.bus.can_bus import CanBus  # noqa: E402
from wormcontrol.link.gs_usb import (  # noqa: E402
    CAN_ERR_ACK,
    format_device_label,
    list_gs_usb_devices,
)

XXJ_SPEED = bytes([0xA2, 0x10, 0x27, 0x00, 0x00, 0x00, 0x00, 0x00])
_EP_OUT = 0x02


def _wait_for(predicate, timeout_s: float = 1.5) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _decode_tx(raw: bytes) -> GsUsbFrame:
    """把 bulk OUT 的原始字节按真 gs_usb 结构解开（验"我们到底发出去了什么"）。"""
    frame = GsUsbFrame()
    GsUsbFrame.unpack_into(frame, raw, len(raw) > 20)
    return frame


class RealLibraryCase(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = FakeUsbBackend()
        self._ctx = self.backend.install()
        self._ctx.__enter__()
        self.addCleanup(lambda: self._ctx.__exit__(None, None, None))

    def _open(self, bus: CanBus, label: str = "gs_usb#0 CANable", bitrate: int = 1_000_000):
        bus.open(label, bitrate)
        self.addCleanup(bus.close)
        return bus


class TestOpenAgainstRealBackend(RealLibraryCase):
    def test_open_real_gs_usb_with_channel_and_index(self) -> None:
        """真库下 open 必须成功（不能因为漏传 channel 抛 TypeError）。"""
        bus = self._open(CanBus())
        self.assertTrue(bus.is_open)
        fake = self.backend.device
        # BTR 被真的算出来并下发：1 Mbps @48MHz 采样点 87.5% → brp=3
        self.assertEqual(fake.bitrate_brp, 3, "1 Mbps 的 brp 应为 3（fclk 48 MHz）")
        self.assertIsNotNone(fake.mode_flags, "START 必须下发")
        self.assertGreaterEqual(fake.reset_calls, 1, "gs_usb 启动前要 reset")
        # 真库把 channel 放进 channel_info（诊断日志读它）
        self.assertIn("gs_usb#0", str(bus._bus.channel_info))  # noqa: SLF001

    def test_open_second_adapter_uses_matching_device(self) -> None:
        """多设备：条目里的序号必须落到**对应那一台**（不能总是第一台）。"""
        self.backend.devices = [
            FakeUsbDevice(product="CANable-A", serial="SN-A", address=5),
            FakeUsbDevice(product="CANable-B", serial="SN-B", address=6),
        ]
        labels = [format_device_label(d) for d in list_gs_usb_devices()]
        self.assertEqual(len(labels), 2)

        bus = CanBus()
        self._open(bus, labels[1])
        # 第二台被真的 set_timing/start 过
        self.assertEqual(self.backend.devices[1].bitrate_brp, 3)
        self.assertEqual(self.backend.devices[0].bitrate_brp, None, "不该碰第一台")
        diag = bus._link_diag()  # noqa: SLF001
        self.assertEqual(diag["usb_address"], 6)
        self.assertEqual(diag["serial_number"], "SN-B")

    def test_bitrate_500k_computes_expected_brp(self) -> None:
        """换位率必须真的换 BTR（500 kbps @48 MHz → brp=6）。"""
        bus = self._open(CanBus(), bitrate=500_000)
        self.assertEqual(self.backend.device.bitrate_brp, 6)
        _ = bus

    def test_label_without_devices_gives_readable_error(self) -> None:
        """没有设备时不能抛 TypeError 那类"看不懂"的错，要能落到 UI 的中文提示。"""
        self.backend.devices = []
        bus = CanBus()
        with self.assertRaises(Exception) as ctx:
            bus.open("gs_usb#0 CANable", 1_000_000)
        self.assertFalse(bus.is_open)
        self.assertNotIsInstance(ctx.exception, TypeError)


class TestWireAgainstRealBackend(RealLibraryCase):
    def test_tx_frame_is_correctly_packed_on_usb(self) -> None:
        bus = self._open(CanBus())
        bus.send(0x141, XXJ_SPEED, priority="control")
        self.assertTrue(bus.flush_tx(1.0))
        fake = self.backend.device
        self.assertEqual(len(fake.tx_frames), 1)
        frame = _decode_tx(fake.tx_frames[0])
        self.assertEqual(frame.arbitration_id, 0x141)
        self.assertFalse(frame.is_extended_id)
        self.assertEqual(frame.can_dlc, 8)
        self.assertEqual(bytes(frame.data)[:8], XXJ_SPEED)
        self.assertEqual(fake.control_calls[-1][0] & 0x80, 0, "最后应是 OUT 方向的控制请求")

    def test_rx_from_usb_reaches_state_listener(self) -> None:
        bus = self._open(CanBus())
        got: list[tuple[int, bytes]] = []
        bus.add_listener(lambda arb, data: got.append((arb, data)))
        self.backend.device.inject_frame(0x241, XXJ_SPEED)
        self.assertTrue(_wait_for(lambda: bool(got)), "电机回包没进 listener")
        self.assertEqual(got[0][0], 0x241)
        self.assertEqual(got[0][1], XXJ_SPEED)

    def test_tx_echo_from_usb_does_not_reach_listener(self) -> None:
        """🔴 真库下再验一次：发送失败回执（is_rx=False）不能进状态 listener。"""
        bus = self._open(CanBus())
        got: list[tuple[int, bytes]] = []
        bus.add_listener(lambda arb, data: got.append((arb, data)))
        self.backend.device.inject_tx_echo(0x141, XXJ_SPEED)
        time.sleep(0.3)
        self.assertEqual(got, [], "发送回执被当成电机应答了（写 ID 会假成功）")

    def test_error_frame_from_usb_does_not_reach_listener(self) -> None:
        """🔴 真库下再验一次：错误帧不能进状态 listener，但要留下可读线索。"""
        bus = self._open(CanBus())
        got: list[tuple[int, bytes]] = []
        bus.add_listener(lambda arb, data: got.append((arb, data)))
        self.backend.device.inject_frame(CAN_ERR_ACK, bytes(8), is_error=True)
        self.assertTrue(
            _wait_for(lambda: bus.last_error_register() is not None),
            "错误帧没被识别（真库下 is_error_frame 的取值方式可能与预期不同）",
        )
        time.sleep(0.2)
        self.assertEqual(got, [], "错误帧被派发给状态 listener 了（达妙会解出假角度）")

    def test_plain_frame_is_not_mistaken_for_error(self) -> None:
        """反向确认：普通帧不能被当错误帧吞掉（判据写宽了就会这样）。"""
        bus = self._open(CanBus())
        got: list[tuple[int, bytes]] = []
        bus.add_listener(lambda arb, data: got.append((arb, data)))
        self.backend.device.inject_frame(0x241, XXJ_SPEED)
        self.assertTrue(_wait_for(lambda: bool(got)))
        self.assertIsNone(bus.last_error_register())


class TestProbeAgainstRealBackend(RealLibraryCase):
    def test_probe_succeeds_while_device_present(self) -> None:
        bus = self._open(CanBus())
        self.assertTrue(bus._probe_alive())  # noqa: SLF001
        fake = self.backend.device
        # 探活用的控制请求是 IN 方向、BT_CONST、带短 timeout
        req = fake.control_calls[-1]
        self.assertEqual(req[1], 0x04, "探活应发 GS_USB_BREQ_BT_CONST（只读）")
        self.assertTrue(req[0] & 0x80, "探活应是 IN 方向")
        self.assertLessEqual(req[5] or 0, 100, "探活的 timeout 必须短")

    def test_probe_fails_after_unplug_and_marks_link_dead(self) -> None:
        """🔴 拔掉设备：真库下 recv 只会"没消息"，全靠探活发现。"""
        bus = self._open(CanBus())
        self.backend.device.unplug()
        for _ in range(3):
            self.assertFalse(bus._probe_alive())  # noqa: SLF001
            bus._note_io_error(  # noqa: SLF001
                can.CanOperationError("USB adapter disappeared (probe failed)"),
                "PROBE",
            )
        self.assertTrue(bus.link_dead)
        self.assertIn("PROBE", bus.link_dead_reason() or "")
        self.assertTrue(bus._tx_pause.is_set())  # noqa: SLF001

    def test_close_after_unplug_does_not_hang(self) -> None:
        """设备已经没了的时候 close() 也必须收干净（真机上就是拔线后点「断开」）。"""
        bus = CanBus()
        self._open(bus)
        self.backend.device.unplug()
        t0 = time.monotonic()
        bus.close()
        self.assertLess(time.monotonic() - t0, 3.0, "close 卡住了")
        self.assertFalse(bus.is_open)

    def test_stats_and_diag_readable_under_real_backend(self) -> None:
        bus = self._open(CanBus())
        stats = bus.snapshot_stats()
        self.assertEqual(stats["backend"], "gs_usb")
        self.assertTrue(stats["serial"]["ok"])  # type: ignore[index]
        self.assertEqual(stats["serial"]["fclk_can"], 48_000_000)  # type: ignore[index]

    def test_rx_loop_auto_probes_and_declares_link_dead(self) -> None:
        """🔴 **自动**探活路径：不是手工调 `_probe_alive()`，而是让收包线程自己发现。

        这是真机上"拔掉 USB 之后界面必须自己报警"的唯一路径：gs_usb 后端的
        `recv()` 只会一直返回 None，`LinkHealth` 等不到异常，全靠 `_rx_loop` 在
        静默超过 `_PROBE_AFTER_S` 后周期性探活。
        """
        with (
            patch("wormcontrol.bus.can_bus._PROBE_AFTER_S", 0.05),
            patch("wormcontrol.bus.can_bus._PROBE_INTERVAL_S", 0.02),
        ):
            bus = self._open(CanBus())
            self.backend.device.unplug()
            self.assertTrue(
                _wait_for(lambda: bus.link_dead, timeout_s=3.0),
                "拔掉设备后收包线程没有自动判掉线（界面会一直显示已连接）",
            )
            self.assertIn("PROBE", bus.link_dead_reason() or "")
            self.assertTrue(bus._tx_pause.is_set())  # noqa: SLF001

    def test_rx_loop_does_not_probe_while_frames_keep_coming(self) -> None:
        """反向：总线有流量时不该探活（省 USB 与锁，也避免误判）。"""
        with (
            patch("wormcontrol.bus.can_bus._PROBE_AFTER_S", 0.05),
            patch("wormcontrol.bus.can_bus._PROBE_INTERVAL_S", 0.02),
        ):
            bus = self._open(CanBus())
            deadline = time.monotonic() + 0.6
            while time.monotonic() < deadline:
                self.backend.device.inject_frame(0x241, XXJ_SPEED)
                time.sleep(0.01)
            self.assertFalse(bus.link_dead)
            self.assertFalse(bus._tx_pause.is_set())  # noqa: SLF001


class TestEnumerationAgainstRealBackend(RealLibraryCase):
    def test_enumeration_uses_real_usb_module(self) -> None:
        """`list_gs_usb_devices` 在真 pyusb 下也要走通（不是只在假 usb 模块下能跑）。"""
        self.backend.devices = [
            FakeUsbDevice(product="CANable-A", serial="SN-A"),
            FakeUsbDevice(product="CANable-B", serial="SN-B", address=6),
        ]
        found = list_gs_usb_devices()
        self.assertEqual(len(found), 2)
        self.assertEqual([d.index for d in found], [0, 1])
        self.assertEqual([d.serial for d in found], ["SN-A", "SN-B"])
        self.assertEqual(found[1].address, 6)


if __name__ == "__main__":
    unittest.main()
