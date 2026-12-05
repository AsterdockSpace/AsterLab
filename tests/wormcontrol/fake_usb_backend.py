"""用**真 python-can + 真 gs_usb 包**跑通一条完整链路：假的只有 pyusb 设备层。

为什么需要它（比 ``fake_gs_usb.py`` 强在哪）：

``fake_gs_usb.py`` 换掉的是 ``can.Bus`` **整个类**，所以它验证不了"我们传给
python-can 的参数对不对、python-can 内部怎么解释它们"。真机前就栽过一次：

    我按官方文档写 ``can.Bus(interface="gs_usb", index=0, bitrate=…)``，
    而 python-can **4.6.1** 的 ``GsUsbBus.__init__`` 把 ``channel`` 当第一个
    位置参数（必填）→ 真机上直接 ``TypeError: missing 1 required positional
    argument: 'channel'``。假 ``can.Bus`` 因为 ``*args, **kwargs`` 太宽松，
    一路"全绿"，直到装上真库才暴露。

本文件的假只做到 **pyusb 的 ``usb.core.Device``**：枚举、control transfer、bulk
read/write 全部由假设备实现，其余（``can.Bus`` 工厂、``GsUsbBus``、``GsUsb``、
``GsUsbFrame`` 打包解包、``DeviceCapability``…）都是**真代码**。
于是"参数名错、位时序算错、帧结构打包错"这类问题才会真的被挡住。

用法::

    backend = FakeUsbBackend()
    with backend.install():
        bus = CanBus()
        bus.open("gs_usb#0 CANable", 1_000_000)
        backend.device.inject_frame(0x241, b"...")   # 模拟电机回包
        backend.device.tx_frames                     # 上位机发出去的帧
"""

from __future__ import annotations

import struct
from contextlib import contextmanager
from typing import Optional

import usb.core

from gs_usb.constants import CAN_ERR_FLAG, GS_CAN_MODE_HW_TIMESTAMP
from gs_usb.gs_usb import (
    _GS_USB_BREQ_BITTIMING,
    _GS_USB_BREQ_BT_CONST,
    _GS_USB_BREQ_DEVICE_CONFIG,
    _GS_USB_BREQ_MODE,
    GS_USB_CANDLELIGHT_PRODUCT_ID,
    GS_USB_CANDLELIGHT_VENDOR_ID,
    GS_USB_ID_PRODUCT,
    GS_USB_ID_VENDOR,
)

# gs_usb 的 USB 端点：bulk OUT = 0x02，bulk IN = 0x81（见 candleLight 描述符）
_EP_OUT = 0x02
_EP_IN = 0x81

# 帧长度：无/有硬件时间戳
_FRAME_SIZE = 20
_FRAME_SIZE_HW_TS = 24

_GS_USB_IDS = {
    (GS_USB_ID_VENDOR, GS_USB_ID_PRODUCT),
    (GS_USB_CANDLELIGHT_VENDOR_ID, GS_USB_CANDLELIGHT_PRODUCT_ID),
}


class FakeUsbDevice:
    """一个假的 pyusb ``usb.core.Device``（candleLight / gs_usb 那块板子）。

    与真设备同形的部分：``idVendor``/``idProduct``/``bus``/``address``/``product``/
    ``serial_number``/``ctrl_transfer``/``read``/``write``/``reset``/
    ``is_kernel_driver_active``/``detach_kernel_driver``。
    """

    def __init__(
        self,
        *,
        vid: int = GS_USB_ID_VENDOR,
        pid: int = GS_USB_ID_PRODUCT,
        product: str = "CANable gs_usb",
        serial: str = "FAKE-USB-01",
        bus: int = 1,
        address: int = 5,
        fclk_can: int = 48_000_000,
        feature: int = GS_CAN_MODE_HW_TIMESTAMP,
        present: bool = True,
    ) -> None:
        self.idVendor = vid
        self.idProduct = pid
        self.bus = bus
        self.address = address
        self._product = product
        self.serial_number = serial

        self.fclk_can = fclk_can
        self.feature = feature

        # 记录 / 状态
        self.present = present
        self.control_calls: list[tuple] = []
        self.tx_frames: list[bytes] = []  # 上位机 → 适配器（bulk OUT）
        self.bitrate_brp: Optional[int] = None
        self.mode_flags: Optional[int] = None
        self.reset_calls = 0

        self._to_host = bytearray()  # 适配器 → 上位机（bulk IN）

    # ---- pyusb Device 的公开面 ----
    @property
    def product(self) -> str:
        self._require_present()
        return self._product

    def is_kernel_driver_active(self, interface: int) -> bool:
        _ = interface
        return False

    def detach_kernel_driver(self, interface: int) -> None:
        _ = interface
        return None

    def reset(self) -> None:
        self._require_present()
        self.reset_calls += 1

    def ctrl_transfer(
        self,
        bmRequestType,
        bRequest,
        wValue=0,
        wIndex=0,
        data_or_wLength=None,
        timeout=None,
    ):
        self._require_present()
        self.control_calls.append(
            (bmRequestType, bRequest, wValue, wIndex, data_or_wLength, timeout)
        )
        if bmRequestType & 0x80:  # IN
            return self._ctrl_in(bRequest, data_or_wLength)
        return self._ctrl_out(bRequest, data_or_wLength)

    def write(self, endpoint: int, data) -> int:
        self._require_present()
        assert endpoint == _EP_OUT, f"gs_usb 的 bulk OUT 端点是 {_EP_OUT:#x}，收到 {endpoint:#x}"
        raw = bytes(data)
        self.tx_frames.append(raw)
        return len(raw)

    def read(self, endpoint: int, size: int, timeout=None):
        self._require_present()
        assert endpoint == _EP_IN, f"gs_usb 的 bulk IN 端点是 {_EP_IN:#x}，收到 {endpoint:#x}"
        _ = timeout
        if len(self._to_host) < size:
            # 真设备在没有帧时是"读超时"，pyusb 抛 USBTimeoutError
            raise usb.core.USBTimeoutError("fake: no frame available")
        chunk = bytes(self._to_host[:size])
        del self._to_host[:size]
        return chunk

    # ---- 假设备行为 ----
    def _require_present(self) -> None:
        if not self.present:
            # 拔掉设备后 pyusb 的样子：任何操作都抛 USBError
            raise usb.core.USBError("fake: device not found (unplugged)")

    def _ctrl_in(self, bRequest: int, length) -> bytes:
        want = int(length or 0)
        if bRequest == _GS_USB_BREQ_BT_CONST:
            # DeviceCapability: struct.unpack("<10I", data) —— 正好 40 字节
            blob = struct.pack(
                "<10I",
                self.feature,  # feature
                self.fclk_can,  # clk（位时序基准时钟）
                1,  # tseg1_min
                16,  # tseg1_max
                1,  # tseg2_min
                8,  # tseg2_max
                4,  # sjw_max
                1,  # brp_min
                1024,  # brp_max
                1,  # brp_inc
            )
            return blob[:want] if want else blob
        if bRequest == _GS_USB_BREQ_DEVICE_CONFIG:
            # DeviceInfo: struct.unpack("<4B2I", data) —— 12 字节
            return struct.pack("<4B2I", 0, 0, 0, 1, 0, 0)
        raise usb.core.USBError(f"fake: unknown control IN request {bRequest:#x}")

    def _ctrl_out(self, bRequest: int, data) -> int:
        payload = bytes(data or b"")
        if bRequest == _GS_USB_BREQ_BITTIMING:
            # DeviceBitTiming: pack("<5I") = prop_seg, phase_seg1, phase_seg2, sjw, brp
            _, _, _, _, brp = struct.unpack("<5I", payload[:20])
            self.bitrate_brp = brp
        elif bRequest == _GS_USB_BREQ_MODE:
            # DeviceMode: pack("<II") = mode, flags；mode==1 是 START
            mode, flags = struct.unpack("<II", payload[:8])
            self.mode_flags = flags if mode == 1 else None
        # 其它控制请求（HOST_FORMAT 等）不改变假设备状态，只记录
        return len(payload)

    # ---- 测试驱动 ----
    def _hw_timestamps(self) -> bool:
        return (self.feature & GS_CAN_MODE_HW_TIMESTAMP) == GS_CAN_MODE_HW_TIMESTAMP

    def inject_frame(self, can_id: int, data: bytes, *, is_error: bool = False) -> None:
        """把一帧"总线上来的"数据塞进 bulk IN（等价电机主动上报 / 总线错误帧）。"""
        cid = int(can_id) | (CAN_ERR_FLAG if is_error else 0)
        payload = bytes(data)
        frame = (
            struct.pack(
                "<IIBBBB",
                0xFFFFFFFF,  # echo_id：真收包（python-can 据此给 is_rx=True）
                cid,
                len(payload),
                0,  # channel
                0,  # flags
                0,  # reserved
            )
            + payload
            + bytes(8 - len(payload))
        )
        if self._hw_timestamps():
            frame += struct.pack("<I", 0)
        self._to_host.extend(frame)

    def inject_tx_echo(self, can_id: int, data: bytes) -> None:
        """发送失败回执：echo_id != 0xFFFFFFFF（python-can 会标 is_rx=False）。"""
        payload = bytes(data)
        frame = (
            struct.pack("<IIBBBB", 1, int(can_id), len(payload), 0, 0, 0)
            + payload
            + bytes(8 - len(payload))
        )
        if self._hw_timestamps():
            frame += struct.pack("<I", 0)
        self._to_host.extend(frame)

    def unplug(self) -> None:
        self.present = False

    def replug(self) -> None:
        self.present = True


class FakeUsbBackend:
    """把假设备接到 ``usb.core.find`` 上（其余走真 pyusb/gs_usb 代码）。"""

    def __init__(self, devices: Optional[list[FakeUsbDevice]] = None) -> None:
        self.devices = devices if devices is not None else [FakeUsbDevice()]
        self.find_calls = 0

    def _find(self, find_all: bool = False, custom_match=None, **kwargs):
        self.find_calls += 1
        matched = []
        for dev in self.devices:
            if (dev.idVendor, dev.idProduct) not in _GS_USB_IDS:
                continue
            if custom_match is not None and not custom_match(dev):
                continue
            matched.append(dev)
        if find_all:
            return matched
        return matched[0] if matched else None

    @contextmanager
    def install(self):
        """上下文里让 ``usb.core.find``（以及 libusb1 后端查询）指向假设备。"""
        import usb.backend.libusb1 as libusb1

        real_find = usb.core.find
        real_get_backend = libusb1.get_backend

        usb.core.find = self._find  # type: ignore[assignment]
        libusb1.get_backend = lambda *a, **k: object()  # type: ignore[assignment]
        try:
            yield self
        finally:
            usb.core.find = real_find  # type: ignore[assignment]
            libusb1.get_backend = real_get_backend  # type: ignore[assignment]

    @property
    def device(self) -> FakeUsbDevice:
        return self.devices[0]


__all__ = ["FakeUsbBackend", "FakeUsbDevice"]
