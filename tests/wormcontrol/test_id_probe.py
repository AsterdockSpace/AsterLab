"""M16：读探测 mock 自测（probe_xinxieji / probe_damiao，无硬件）。

覆盖：
- 成功路径：注入合法回包 → ok，带真实读到的 ID
- 超时失败：无回包 → ok=False，motor_id / mst_id 必须为 None（禁止假 ID）

不写探测（M19）。不改 id_probe.py。
"""

from __future__ import annotations

import struct
import sys
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Optional

# 允许 `python3 tests/test_id_probe.py` 直接跑（仓库根加入 path）
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.drivers.damiao import REG_CMD_ARB, RID_ESC_ID
from wormcontrol.drivers.xinxieji import CAN_ID_CFG_ARB
from wormcontrol.id_probe import probe_damiao, probe_xinxieji

# 短超时：无回包时尽快失败，单测不拖时间
_SHORT_TIMEOUT_S = 0.05


class MockProbeBus:
    """模拟 CanBus 的最小接口：add_listener + remove_listener + send；可注入 RX。

    行为对齐真机 CanBus：
    - **send 不会把本机 TX 回灌给状态 listener**（真机 TX 只走 log listener；
      ``echo_tx=True`` 是刻意保留的"如果哪天真回灌了"的对照开关）
    - 可在 add_listener 后立刻投递待听帧（达妙阶段 1「先听反馈」）
    - 可在 send 后注入 RX 回包（鑫械技读回复 / 达妙寄存器回复）
    """

    def __init__(self) -> None:
        self.listeners: list[Callable[[int, bytes], None]] = []
        self.sent: list[tuple[int, bytes, bool]] = []
        self._rx_on_listen: list[tuple[int, bytes]] = []
        self._on_send: Optional[
            Callable[["MockProbeBus", int, bytes], None]
        ] = None
        # 真机 CanBus.send 不回灌状态 listener；默认按真机来
        self.echo_tx: bool = False

    def queue_rx_on_listen(self, arb_id: int, data: bytes) -> None:
        """下一轮 add_listener 注册后立刻投递给该 listener（模拟已在总线上的反馈）。"""
        self._rx_on_listen.append((int(arb_id), bytes(data)))

    def set_on_send(
        self, handler: Callable[["MockProbeBus", int, bytes], None]
    ) -> None:
        """send 且 TX 回灌后调用，便于注入 RX 回包。"""
        self._on_send = handler

    def add_listener(self, callback: object) -> None:
        if not callable(callback):
            raise TypeError("callback 须为可调用对象")
        cb = callback  # type: ignore[assignment]
        self.listeners.append(cb)
        for arb_id, data in self._rx_on_listen:
            cb(arb_id, data)

    def remove_listener(self, callback: object) -> None:
        try:
            self.listeners.remove(callback)  # type: ignore[arg-type]
        except ValueError:
            pass

    def send(
        self,
        arbitration_id: int,
        data: bytes,
        is_extended: bool = False,
    ) -> None:
        payload = bytes(data)
        self.sent.append((int(arbitration_id), payload, bool(is_extended)))
        if self.echo_tx:
            for cb in list(self.listeners):
                cb(int(arbitration_id), payload)
        if self._on_send is not None:
            self._on_send(self, int(arbitration_id), payload)

    def inject(self, arb_id: int, data: bytes) -> None:
        """模拟总线收到一帧 RX，通知全部 listener。"""
        payload = bytes(data)
        for cb in list(self.listeners):
            cb(int(arb_id), payload)


def _assert_failure_no_fake_ids(test: unittest.TestCase, result) -> None:
    """失败结果不得带假 motor_id / mst_id。"""
    test.assertFalse(result.ok)
    test.assertTrue(result.message, "失败须有中文 message")
    test.assertIsNone(result.motor_id)
    test.assertIsNone(result.mst_id)


class TestProbeXinxiejiRead(unittest.TestCase):
    """鑫械技读探测：成功注入 / 超时失败。"""

    def test_success_injects_pdf_reply(self) -> None:
        """注入 PDF 读示例回包 → 成功，motor_id=2。"""
        bus = MockProbeBus()
        reply = bytes.fromhex("79 00 01 00 00 00 42 02")  # → ID 2

        def on_send(b: MockProbeBus, arb: int, _data: bytes) -> None:
            if arb == CAN_ID_CFG_ARB:
                b.inject(CAN_ID_CFG_ARB, reply)

        bus.set_on_send(on_send)
        result = probe_xinxieji(bus, timeout_s=1.0)

        self.assertTrue(result.ok)
        self.assertEqual(result.vendor, "xinxieji")
        self.assertEqual(result.motor_id, 2)
        self.assertIsNone(result.mst_id)
        self.assertTrue(bus.sent, "应发出读请求")
        self.assertEqual(bus.sent[0][0], CAN_ID_CFG_ARB)

    def test_timeout_no_fake_motor_id(self) -> None:
        """无回包超时 → 失败，motor_id / mst_id 均为 None。"""
        bus = MockProbeBus()
        result = probe_xinxieji(bus, timeout_s=_SHORT_TIMEOUT_S)
        _assert_failure_no_fake_ids(self, result)
        self.assertIn("超时", result.message)


class TestProbeDamiaoRead(unittest.TestCase):
    """达妙读探测：反馈+寄存器成功 / 各阶段超时失败。"""

    def test_success_feedback_then_esc_register(self) -> None:
        """先听反馈得 MST，再注入 RID8 回包 → 成功，带 motor_id 与 mst_id。"""
        mst_id = 22
        esc_id = 6
        bus = MockProbeBus()
        # 反馈：arb=MST；D[0] 低 4 bit 作 ESC 寻址提示
        fb = bytes([esc_id & 0x0F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
        bus.queue_rx_on_listen(mst_id, fb)

        def on_send(b: MockProbeBus, arb: int, data: bytes) -> None:
            if arb != REG_CMD_ARB:
                return
            if len(data) < 4 or data[2] != 0x33 or data[3] != RID_ESC_ID:
                return
            # 寄存器回复仲裁 ID = MST_ID
            reply = bytes([esc_id & 0xFF, 0x00, 0x33, RID_ESC_ID]) + struct.pack(
                "<I", esc_id
            )
            b.inject(mst_id, reply)

        bus.set_on_send(on_send)
        result = probe_damiao(bus, timeout_s=1.0)

        self.assertTrue(result.ok)
        self.assertEqual(result.vendor, "damiao")
        self.assertEqual(result.motor_id, esc_id)
        self.assertEqual(result.mst_id, mst_id)
        self.assertTrue(bus.sent, "应发出寄存器读请求")
        self.assertEqual(bus.sent[0][0], REG_CMD_ARB)

    def test_timeout_no_feedback_no_fake_ids(self) -> None:
        """听不到反馈且扫读也无回包 → 失败，不得带假 motor_id / mst_id。"""
        bus = MockProbeBus()
        result = probe_damiao(bus, timeout_s=_SHORT_TIMEOUT_S)
        _assert_failure_no_fake_ids(self, result)
        # 新策略：失败文案含「无合法回包」或「反馈」类说明，禁止假成功
        self.assertTrue(
            ("回包" in result.message)
            or ("反馈" in result.message)
            or ("超时" in result.message),
            result.message,
        )

    def test_timeout_no_esc_reply_no_fake_ids(self) -> None:
        """听到反馈但寄存器读无回包 → 失败，仍不得带假 ID（含已听到的 mst）。"""
        mst_id = 22
        esc_hint = 6
        bus = MockProbeBus()
        fb = bytes([esc_hint & 0x0F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
        bus.queue_rx_on_listen(mst_id, fb)
        # 不注入寄存器回包 → 提示读 + 扫读均失败
        result = probe_damiao(bus, timeout_s=_SHORT_TIMEOUT_S)
        _assert_failure_no_fake_ids(self, result)
        self.assertTrue(
            ("寄存器" in result.message)
            or ("回包" in result.message)
            or ("超时" in result.message),
            result.message,
        )

    def test_success_sweep_register_without_feedback(self) -> None:
        """电机不主动发反馈：扫到 ESC=6 的 RID8 回包 → 成功（MST 来自回复 arb）。"""
        mst_id = 22
        esc_id = 6
        bus = MockProbeBus()

        def on_send(b: MockProbeBus, arb: int, data: bytes) -> None:
            if arb != REG_CMD_ARB:
                return
            if len(data) < 4 or data[2] != 0x33 or data[3] != RID_ESC_ID:
                return
            addr = data[0] | (data[1] << 8)
            if addr != esc_id:
                return
            reply = bytes([esc_id & 0xFF, 0x00, 0x33, RID_ESC_ID]) + struct.pack(
                "<I", esc_id
            )
            b.inject(mst_id, reply)

        bus.set_on_send(on_send)
        result = probe_damiao(bus, timeout_s=1.0)

        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.vendor, "damiao")
        self.assertEqual(result.motor_id, esc_id)
        self.assertEqual(result.mst_id, mst_id)
        self.assertTrue(
            any(s[0] == REG_CMD_ARB for s in bus.sent),
            "扫读应发出 0x7FF 读请求",
        )

    def test_hub_tx_echo_not_treated_as_feedback(self) -> None:
        """Hub POS_VEL TX 回灌（arb=0x106）不得当成 MST 反馈。"""
        bus = MockProbeBus()
        # 模拟 listener 刚挂上就收到 Hub 锁定 TX 回灌
        pos_vel_tx = bytes(8)  # 任意 8 字节
        bus.queue_rx_on_listen(0x106, pos_vel_tx)
        result = probe_damiao(bus, timeout_s=_SHORT_TIMEOUT_S)
        _assert_failure_no_fake_ids(self, result)


if __name__ == "__main__":
    unittest.main()
