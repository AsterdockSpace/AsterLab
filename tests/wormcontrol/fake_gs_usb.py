"""硬件无关的假 candleLight(gs_usb) 适配器。

目的：让 ``CanBus`` 走**真实的 python-can 调用路径**（``can.Bus(interface="gs_usb", …)``
的参数、``send`` 的 ``can.Message``、``recv`` 的返回值），但不碰真的 USB —— 于是
"打开参数对不对 / 错误帧有没有被误派发 / 发送回执有没有被当应答 / 探活失败会不会判掉线"
这些**必须验的红线**都能在没有板子的机器上跑。

用法::

    fake = FakeGsUsbBus(index=0, bitrate=1_000_000)
    with patch("wormcontrol.bus.can_bus.can.Bus", fake_factory):
        bus = CanBus()
        bus.open("gs_usb#0 FAKE", 1_000_000)

- ``fake.sent``      上位机发出去的 ``can.Message``
- ``fake.inject(arb, data)``        模拟电机回包（``is_rx=True``）
- ``fake.inject_error_frame(bits)`` 模拟总线错误帧（arb 被掩成 0）
- ``fake.inject_tx_echo(arb, data)`` 模拟"发送失败回执"（``is_rx=False``）
- ``fake.alive = False``            模拟设备被拔（探活失败）
- ``fake.send_error = …``           模拟 ``send`` 抛 ``CanOperationError``
"""

from __future__ import annotations

import can

from wormcontrol.link.gs_usb import CAN_ERR_MASK, CAN_ERR_FLAG

GS_USB_NONE_ECHO_ID = 0xFFFFFFFF


class FakePyUsbDevice:
    """``bus.gs_usb.gs_usb`` 位置上的 pyusb 设备替身（探活用它）。

    - ``alive=False`` 时 ``ctrl_transfer`` 抛错（真机上是 ``usb.core.USBError``）；
    - 记录 ``calls``，断言"探活只做只读请求、且给了短 timeout"。
    """

    def __init__(self, *, alive: bool = True) -> None:
        self.alive = alive
        self.calls: list[tuple] = []
        # pyusb 的 `usb.core.Device` 自带 `default_timeout`，默认 **1000 ms**。
        # 这里如实复刻：`CanBus.open()` 会把它改成 250 ms（防止一帧写不上就卡死
        # 一秒、把急停也拖住）。测试要能观测到这个改动，否则"保护措施被删掉"没人发现。
        self.default_timeout = 1000

    def ctrl_transfer(self, *args, **kwargs):  # noqa: D401 - 与 pyusb 同名同形
        self.calls.append((args, dict(kwargs)))
        if not self.alive:
            raise OSError("libusb: device not found (fake)")
        return bytes(40)


class FakeGsUsbInner:
    """``bus.gs_usb`` 位置上的 python-can ``GsUsb`` 替身（只放诊断读得到的字段）。"""

    def __init__(self, raw: FakePyUsbDevice) -> None:
        self.gs_usb = raw
        self.bus = 1
        self.address = 5
        self.serial_number = "FAKE0001"
        self.device_flags = 0
        self.device_capability = type("Caps", (), {"fclk_can": 48_000_000, "feature": 0})()


class FakeGsUsbBus:
    """假 ``can.interfaces.gs_usb.GsUsbBus``：与真后端同形的公开属性 + **同形的签名**。

    ⚠️ 签名必须与 python-can **4.6.1 的真实签名**一致::

        GsUsbBus(channel, bitrate=500_000, index=None, bus=None, address=None,
                 can_filters=None, **kwargs)

    `channel` 是**第一个位置参数且必填**（4.6.1 就是这样；官方文档里
    ``can.Bus(interface="gs_usb", index=0)`` 那种省略 channel 的写法只适用于更新版本）。
    这里刻意**不用** ``*args, **kwargs`` 兜底：曾经因为兜底太宽松，漏传 channel 的
    真 bug 在假总线上"通过"了，直到装上真库才暴露。签名严格 = 这类 bug 无处可躲。
    """

    constructions: list["FakeGsUsbBus"] = []

    def __init__(
        self,
        channel=None,
        bitrate: int = 500_000,
        index=None,
        bus=None,
        address=None,
        can_filters=None,
        **kwargs,
    ) -> None:
        if channel is None:
            # 与真后端一致：漏了 channel 直接炸（而不是悄悄吞掉）
            raise TypeError(
                "GsUsbBus.__init__() missing 1 required positional argument: 'channel'"
            )
        self.channel = channel
        self.index = index
        self.kwargs = {
            "channel": channel,
            "bitrate": bitrate,
            "index": index,
            "bus": bus,
            "address": address,
            "can_filters": can_filters,
            **kwargs,
        }
        self.channel_info = str(index if index is not None else channel)
        self._bitrate = bitrate
        self._raw = FakePyUsbDevice()
        self.gs_usb = FakeGsUsbInner(self._raw)

        self.sent: list[can.Message] = []
        self.send_times: list[float] = []
        # 非 None 时每次 send 抛它（模拟 USB 写失败 → CanOperationError）
        self.send_error: Exception | None = None
        self.shutdown_calls = 0
        self._rx: list[can.Message] = []
        FakeGsUsbBus.constructions.append(self)

    # ---- python-can 总线协议 ----
    def send(self, msg: can.Message, timeout=None) -> None:
        _ = timeout
        if self.send_error is not None:
            raise self.send_error
        import time as _time

        self.sent.append(msg)
        self.send_times.append(_time.monotonic())

    def recv(self, timeout=None):
        _ = timeout
        if self._rx:
            return self._rx.pop(0)
        return None

    def shutdown(self) -> None:
        self.shutdown_calls += 1

    # ---- 测试驱动 ----
    @classmethod
    def factory(cls):
        """给 ``patch("wormcontrol.bus.can_bus.can.Bus", …)`` 用的可调用对象。"""
        cls.constructions.clear()

        def _make(*args, **kwargs):
            return cls(*args, **kwargs)

        return _make

    def inject(self, arb_id: int, data: bytes) -> None:
        """电机主动上报（真收包：``is_rx=True``）。"""
        self._rx.append(
            can.Message(
                arbitration_id=arb_id,
                data=bytes(data),
                is_extended_id=False,
                is_rx=True,
            )
        )

    def inject_error_frame(self, class_bits: int) -> None:
        """总线错误帧：``can_id`` 带 ``CAN_ERR_FLAG``，python-can 掩完后 arb=类别位。

        ⚠️ 这里假定真机上 ``Message.arbitration_id`` 仍带着错误类别位（ACK/位填充/…），
        因为 python-can 的 gs_usb 后端用的是 ``frame.arbitration_id``，而它等于
        ``can_id & CAN_EFF_MASK`` —— ``CAN_ERR_FLAG`` 被掩掉、类别位留下。
        真机上要确认这一点：CAN 日志里 ``BUS_ERR desc=…`` 若总是兜底文案
        （"未识别类别"），说明该固件没给类别位，这不影响"有总线错误"这个结论。
        """
        self._rx.append(
            can.Message(
                arbitration_id=int(class_bits) & CAN_ERR_MASK,
                data=bytes(8),
                is_extended_id=False,
                is_error_frame=True,
                is_rx=True,
            )
        )

    def inject_tx_echo(self, arb_id: int, data: bytes) -> None:
        """发送失败回执（gs_usb 只在发失败时回帧，``is_rx=False``）。"""
        msg = can.Message(
            arbitration_id=arb_id,
            data=bytes(data),
            is_extended_id=False,
            is_rx=False,
        )
        self._rx.append(msg)

    def set_alive(self, alive: bool) -> None:
        """模拟"设备被拔掉 / 又插回来"。"""
        self._raw.alive = alive

    @property
    def alive(self) -> bool:
        return self._raw.alive

    @property
    def probe_calls(self) -> list[tuple]:
        return self._raw.calls
