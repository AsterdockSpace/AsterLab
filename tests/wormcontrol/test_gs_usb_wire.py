"""gs_usb 线上/红线回归：打开参数、错误帧、发送回执、探活掉线。

这个文件取代了 slcan 时代的 ``test_slcan_wire.py``。它专门守住四条**静默坏掉**
的路径（不报错但功能不对），每一条都对应一次真机事故或一次"上了总线才发现"的坑：

1. 打开必须用 ``interface="gs_usb"`` + ``index``，且**不能再传** slcan 的
   ``sleep_after_open``（带了会 TypeError 或被忽略，2 秒等待也白等）；
2. **错误帧不能进状态 listener** —— 它的 arb 是 0，达妙 MIT 解析器会当"角度"；
3. **发送失败回执（is_rx=False）不能进状态 listener** —— 否则写 ID 会"假成功"；
4. **探活失败要判掉线** —— gs_usb 后端吞掉 USBError，不探活就永远显示"已连接"。

第 2/3 条与"写 ID 只能等电机那一帧"是同一条红线，所以这里连 TX 也不进 listener
一起验。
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

from fake_gs_usb import FakeGsUsbBus  # noqa: E402
from wormcontrol.bus import can_bus as can_bus_mod  # noqa: E402
from wormcontrol.bus.can_bus import CanBus, CanBusNotOpenError  # noqa: E402
from wormcontrol.link.gs_usb import (  # noqa: E402
    CAN_ERR_ACK,
    CAN_ERR_BUSOFF,
    CAN_ERR_FLAG,
    GsUsbSelectionError,
    describe_error_frame,
    format_device_label,
    parse_gs_usb_index,
)

# 鑫械技 0xA2 速度帧（100 dps -> 10000 -> 0x2710 小端）
XXJ_SPEED = bytes([0xA2, 0x10, 0x27, 0x00, 0x00, 0x00, 0x00, 0x00])


def _patch_bus():
    """假 ``can.Bus`` + 关掉"开之前先看设备在不在"的 USB 前置检查（两个都要）。

    单测必须完全离线：`CanBus.open()` 会调 `gs_usb_available()` / `list_gs_usb_devices()`
    去碰真的 USB（装了 pyusb 就会真的枚举，没装 libusb 还会抛 NoBackendError）。
    把 `gs_usb_available` 换成 False，前置检查直接放过，交给假 `can.Bus`。
    真库契约（含真的前置检查）由 ``test_gs_usb_real_lib.py`` 覆盖。
    """
    return _Both(
        patch("wormcontrol.bus.can_bus.can.Bus", FakeGsUsbBus.factory()),
        patch("wormcontrol.bus.can_bus.gs_usb_available", lambda: False),
    )


class _Both:
    """把两个 patch 合成一个上下文管理器（``with _patch_bus():`` 照旧好用）。"""

    def __init__(self, *patches) -> None:
        self._patches = patches
        self._started: list = []

    def __enter__(self):
        for p in self._patches:
            self._started.append(p)
            p.start()
        return self

    def __exit__(self, *exc) -> None:
        while self._started:
            self._started.pop().stop()


def _wait_for(predicate, timeout_s: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class TestOpenParams(unittest.TestCase):
    def test_open_uses_gs_usb_index_without_slcan_kwargs(self) -> None:
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0 FAKE (bus1 addr5)", 1_000_000)
            try:
                self.assertTrue(bus.is_open)
                self.assertEqual(len(FakeGsUsbBus.constructions), 1)
                fake = fake_bus(bus)
                self.assertEqual(fake.kwargs.get("interface"), "gs_usb")
                self.assertEqual(fake.kwargs.get("index"), 0)
                self.assertEqual(fake.kwargs.get("bitrate"), 1_000_000)
                # ⚠️ channel 必传：python-can 4.6.1 的 GsUsbBus 把它当第一个位置参数
                # （官方文档那个 `index=0` 省略 channel 的例子只适用于更新版本）。
                # 漏了它会 TypeError，所以这里钉死。
                self.assertEqual(fake.kwargs.get("channel"), "gs_usb#0 FAKE (bus1 addr5)")
                # slcan 的 2 秒等待与 bus/address 都不该再出现
                self.assertNotIn("sleep_after_open", fake.kwargs)
                self.assertIsNone(fake.kwargs.get("bus"))
                self.assertIsNone(fake.kwargs.get("address"))
            finally:
                bus.close()

    def test_bare_index_is_accepted(self) -> None:
        with _patch_bus():
            bus = CanBus()
            bus.open("0", 1_000_000)
            try:
                self.assertEqual(fake_bus(bus).kwargs.get("index"), 0)
            finally:
                bus.close()

    def test_bad_adapter_label_rejected_before_opening(self) -> None:
        # ``constructions`` 是 FakeGsUsbBus 的**类级**记录，只有走 ``_patch_bus()``
        # （即 factory()）时才会被清空。本用例故意不走 patch —— 它要验的是"坏标签
        # 在碰 can.Bus 之前就被拒" —— 所以得自己先清一遍，否则整包一起跑时
        # 会看到上一个用例留下的构造记录而假失败。
        FakeGsUsbBus.constructions.clear()
        bus = CanBus()
        with self.assertRaises(GsUsbSelectionError):
            bus.open("/dev/cu.usbmodem21201", 1_000_000)
        self.assertFalse(bus.is_open)
        self.assertEqual(FakeGsUsbBus.constructions, [])

    def test_close_calls_shutdown_and_is_idempotent(self) -> None:
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            fake = fake_bus(bus)
            bus.close()
            self.assertEqual(fake.shutdown_calls, 1)
            self.assertFalse(bus.is_open)
            bus.close()  # 再关一次不能抛
            self.assertEqual(fake.shutdown_calls, 1)


class TestTxOnWire(unittest.TestCase):
    def test_tx_frame_fields(self) -> None:
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            try:
                bus.send(0x141, XXJ_SPEED, priority="keep")
                self.assertTrue(bus.flush_tx(timeout_s=1.0))
                fake = fake_bus(bus)
                self.assertEqual(len(fake.sent), 1)
                msg = fake.sent[0]
                self.assertEqual(msg.arbitration_id, 0x141)
                self.assertFalse(msg.is_extended_id)
                # 前 N 字节必须原样（gs_usb 后端会把 data 原地 pad 到 8 字节）
                self.assertEqual(bytes(msg.data)[: len(XXJ_SPEED)], XXJ_SPEED)
            finally:
                bus.close()

    def test_tx_does_not_reach_state_listener(self) -> None:
        """写 ID 只能等电机那一帧 ACK：本机 TX 绝不能进状态 listener。"""
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            got: list[tuple[int, bytes]] = []
            bus.add_listener(lambda arb, data: got.append((arb, data)))
            try:
                bus.send(0x141, XXJ_SPEED, priority="keep")
                self.assertTrue(bus.flush_tx(timeout_s=1.0))
                time.sleep(0.15)
                self.assertEqual(got, [])
            finally:
                bus.close()

    def test_send_error_marks_link_dead_after_streak(self) -> None:
        """send 抛 CanOperationError 要进掉线判定（连击 3 次）。"""
        with _patch_bus():
            bus = CanBus(tx_min_interval_s=0.01)
            bus.open("gs_usb#0", 1_000_000)
            fake = fake_bus(bus)
            fake.send_error = can.CanOperationError("The message could not be sent")
            try:
                for _ in range(3):
                    bus.send(0x141, XXJ_SPEED, priority="control")
                    bus.flush_tx(timeout_s=0.5)
                    time.sleep(0.05)
                self.assertTrue(
                    _wait_for(lambda: bus.link_dead, timeout_s=1.0),
                    f"应判掉线，实际 link_dead=False reason={bus.link_dead_reason()!r}",
                )
            finally:
                bus.close()

    def test_send_after_close_raises(self) -> None:
        bus = CanBus()
        with self.assertRaises(CanBusNotOpenError):
            bus.send(0x141, XXJ_SPEED)


class TestRxRedLines(unittest.TestCase):
    def test_normal_frame_reaches_listener(self) -> None:
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            got: list[tuple[int, bytes]] = []
            bus.add_listener(lambda arb, data: got.append((arb, data)))
            try:
                fake_bus(bus).inject(0x241, XXJ_SPEED)
                self.assertTrue(_wait_for(lambda: bool(got)))
                self.assertEqual(got[0][0], 0x241)
                self.assertEqual(got[0][1], XXJ_SPEED[: len(got[0][1])])
            finally:
                bus.close()

    def test_error_frame_never_reaches_state_listener(self) -> None:
        """🔴 红线：错误帧 arb=0，若派发出去达妙会解出"假角度"。"""
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            state: list[tuple[int, bytes]] = []
            logged: list[tuple[str, int, bytes]] = []
            bus.add_listener(lambda arb, data: state.append((arb, data)))
            bus.add_log_listener(lambda d, arb, data: logged.append((d, arb, data)))
            try:
                fake_bus(bus).inject_error_frame(CAN_ERR_ACK)
                self.assertTrue(_wait_for(lambda: bool(logged), timeout_s=1.0))
                time.sleep(0.1)
                self.assertEqual(state, [], "错误帧绝不能进状态 listener")
                self.assertIsNotNone(bus.last_error_register())
                self.assertIn("未被应答", bus.last_error_register() or "")
            finally:
                bus.close()

    def test_tx_echo_never_reaches_state_listener(self) -> None:
        """🔴 红线：发送失败回执（is_rx=False）不是电机应答，不能进状态 listener。"""
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            state: list[tuple[int, bytes]] = []
            bus.add_listener(lambda arb, data: state.append((arb, data)))
            try:
                fake_bus(bus).inject_tx_echo(0x141, XXJ_SPEED)
                time.sleep(0.2)
                self.assertEqual(state, [])
            finally:
                bus.close()

    def test_stats_keep_frozen_keys(self) -> None:
        """`snapshot_stats()` 的键名是冻结契约：一个都不能少。"""
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            try:
                stats = bus.snapshot_stats()
                for key in (
                    "session",
                    "port",
                    "tx",
                    "rx",
                    "tx_err",
                    "rx_err",
                    "recv_none",
                    "recv_ok",
                    "tx_while_silent",
                    "tx_q",
                    "tx_q_drops",
                    "err_reg",
                    "link_dead",
                    "link_dead_reason",
                    "silence_s",
                    "since_open_s",
                    "since_tx_s",
                    "wanted_open",
                    "bus_alive",
                    "rx_thread_alive",
                    "tx_thread_alive",
                    "serial",
                ):
                    self.assertIn(key, stats)
                self.assertEqual(stats["backend"], "gs_usb")
                self.assertEqual(stats["port"], "gs_usb#0")
            finally:
                bus.close()

    def test_link_diag_reads_gs_usb_fields(self) -> None:
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            try:
                diag = bus._link_diag()  # noqa: SLF001
                self.assertTrue(diag["ok"])
                self.assertEqual(diag["backend"], "gs_usb")
                self.assertEqual(diag["usb_bus"], 1)
                self.assertEqual(diag["usb_address"], 5)
                self.assertEqual(diag["serial_number"], "FAKE0001")
                self.assertEqual(diag["fclk_can"], 48_000_000)
            finally:
                bus.close()


class TestProbeLinkDead(unittest.TestCase):
    def test_probe_failure_marks_link_dead(self) -> None:
        """🔴 拔掉适配器后必须被发现：探活失败 3 次 → link_dead。"""
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            fake = fake_bus(bus)
            try:
                fake.set_alive(False)
                # 直接驱动探活路径（不等 1 秒静默计时器）
                for _ in range(3):
                    if bus._probe_alive():  # noqa: SLF001
                        self.fail("设备已拔，探活不该成功")
                    bus._note_io_error(  # noqa: SLF001
                        can.CanOperationError("USB adapter disappeared (probe failed)"),
                        "PROBE",
                    )
                self.assertTrue(bus.link_dead)
                self.assertIn("PROBE", bus.link_dead_reason() or "")
            finally:
                bus.close()

    def test_probe_uses_short_timeout_and_only_reads(self) -> None:
        """探活只做只读 control 传输，且必须带**短** timeout。"""
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            fake = fake_bus(bus)
            try:
                self.assertTrue(bus._probe_alive())  # noqa: SLF001
                self.assertEqual(len(fake.probe_calls), 1)
                args, kwargs = fake.probe_calls[0]
                self.assertEqual(args[0], 0xC1)  # control-IN
                self.assertLessEqual(kwargs.get("timeout", 1000), 100)
            finally:
                bus.close()

    def test_probe_failure_recovers_after_replug(self) -> None:
        """插回来之后再探活应成功，连击清零（不误判掉线）。"""
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            fake = fake_bus(bus)
            try:
                fake.set_alive(False)
                self.assertFalse(bus._probe_alive())  # noqa: SLF001
                fake.set_alive(True)
                self.assertTrue(bus._probe_alive())  # noqa: SLF001
                bus._note_io_ok()  # noqa: SLF001
                self.assertFalse(bus.link_dead)
            finally:
                bus.close()

    def test_request_error_dump_is_noop_without_crashing(self) -> None:
        with _patch_bus():
            bus = CanBus()
            bus.open("gs_usb#0", 1_000_000)
            try:
                bus.request_error_dump()  # gs_usb 没有 E 查询：空实现
                self.assertIsNone(bus.last_error_register())
            finally:
                bus.close()


class TestPureHelpers(unittest.TestCase):
    def test_parse_index_accepts_label_and_bare_number(self) -> None:
        self.assertEqual(parse_gs_usb_index("gs_usb#3 CANable (bus1 addr5)"), 3)
        self.assertEqual(parse_gs_usb_index("2"), 2)
        self.assertEqual(parse_gs_usb_index(1), 1)

    def test_parse_index_rejects_garbage(self) -> None:
        for bad in ("", "   ", "/dev/cu.usbmodem1", "gs_usb#", "COM3"):
            with self.assertRaises(GsUsbSelectionError):
                parse_gs_usb_index(bad)

    def test_describe_error_frame_maps_class_bits(self) -> None:
        """类别位 → 中文说明；**调用方先判错误帧**，本函数只看类别位。

        ⚠️ 注意这里**不能**拿 ``0x241`` 当"非错误帧"样本：``CAN_ERR_MASK`` 与普通
        仲裁 ID 共用位空间，0x241 恰好带 CAN_ERR_TX_TIMEOUT 位。判"是不是错误帧"
        是调用方的责任（``Message.is_error_frame``），见 ``_rx_loop``。
        """
        self.assertIn("未被应答", describe_error_frame(CAN_ERR_ACK) or "")
        self.assertIn("bus-off", describe_error_frame(CAN_ERR_BUSOFF) or "")
        self.assertIn("未被应答", describe_error_frame(CAN_ERR_FLAG | CAN_ERR_ACK) or "")
        # 类别位全 0 → 兜底文案（不是 None：能让状态栏说"有总线错误"比沉默好）
        self.assertIn("未给出类别", describe_error_frame(0) or "")
        # 0x100 是 CAN_ERR_RESTARTED（"控制器已自动恢复"）：低位空间全被定义过，
        # 所以这里验的是"能识别出具体类别"，兜底分支由上面的 0 覆盖。
        self.assertIn("自动恢复", describe_error_frame(0x100) or "")

    def test_is_error_frame_looks_at_the_flag(self) -> None:
        from wormcontrol.link.gs_usb import is_error_frame

        self.assertTrue(is_error_frame(CAN_ERR_FLAG | CAN_ERR_ACK))
        self.assertFalse(is_error_frame(0x241))
        self.assertFalse(is_error_frame(0))

    def test_format_label_carries_index_and_ids(self) -> None:
        from wormcontrol.link.gs_usb import GsUsbDevice

        dev = GsUsbDevice(
            index=1, bus=1, address=7, vid=0x1D50, pid=0x606F, product="CANable", serial="SN1"
        )
        label = format_device_label(dev)
        self.assertTrue(label.startswith("gs_usb#1 "))
        self.assertIn("bus1 addr7", label)
        self.assertIn("SN:SN1", label)
        self.assertEqual(parse_gs_usb_index(label), 1)


class TestRealBackendContract(unittest.TestCase):
    """与**真库**的接口契约（不连设备，只验签名）。

    为什么要有这一类：本文件的假总线是我自己写的，**假的东西永远不会告诉你
    "真库的签名不是这样"**。实际就栽过一次 —— 我按官方文档写成
    ``can.Bus(interface="gs_usb", index=0, bitrate=…)``，而 python-can **4.6.1**
    的 ``GsUsbBus.__init__`` 把 ``channel`` 当第一个位置参数（必填），
    真机上直接 ``TypeError``；假总线因为 ``*args, **kwargs`` 太宽松而"全绿"。
    所以这里直接问真库拿签名，真库升级导致行为变化时**测试会立刻提醒**。
    """

    def test_installed_python_can_gets_channel_from_our_open(self) -> None:
        import inspect

        import can.interfaces.gs_usb as real

        from wormcontrol.bus import can_bus as cb

        params = list(inspect.signature(real.GsUsbBus.__init__).parameters.values())[1:]
        self.assertTrue(params, "真后端签名读不到，说明 python-can 结构变了")
        self.assertEqual(
            params[0].name,
            "channel",
            "python-can 的 GsUsbBus 第一个参数变了：请重新核对 can_bus.open() 的调用方式",
        )
        if params[0].default is inspect.Parameter.empty:
            # 当前 4.6.1 的分支：channel 必填 → open() 必须显式传它，否则真机 TypeError
            self.assertIn(
                "channel=",
                inspect.getsource(cb.CanBus.open),
                "channel 是必填参数，CanBus.open() 里必须显式传 channel=",
            )

    def test_fake_bus_signature_matches_real_one(self) -> None:
        """假总线的前几个参数名/顺序必须与真后端一致（防止假货掩盖真 bug）。"""
        import inspect

        import can.interfaces.gs_usb as real

        real_names = [p.name for p in list(inspect.signature(real.GsUsbBus.__init__).parameters.values())[1:6]]
        fake_names = [
            p.name
            for p in list(inspect.signature(FakeGsUsbBus.__init__).parameters.values())[1:6]
        ]
        self.assertEqual(fake_names, real_names)


def fake_bus(bus: CanBus) -> FakeGsUsbBus:
    """取回 ``CanBus`` 内部那块假总线（断言用）。"""
    raw = bus._bus  # noqa: SLF001
    assert isinstance(raw, FakeGsUsbBus), f"内部总线不是假 gs_usb：{type(raw)!r}"
    return raw


if __name__ == "__main__":
    unittest.main()
