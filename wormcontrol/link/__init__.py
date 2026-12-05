"""总线链路层：candleLight(gs_usb) 设备细节与 TX 队列。

这一层只认「怎么把一帧交到适配器 / 怎么从适配器取回一帧」，不认电机协议。

- :mod:`wormcontrol.link.gs_usb` —— 设备枚举、适配器条目文本、错误帧 → 中文说明（纯函数）
- :mod:`wormcontrol.link.txqueue` —— TX 优先级堆 / 同槽合并 / 在途跟踪

slcan 文本协议层（``host2/link/slcan.py``）已随固件切换删除；要跑老固件请看 ``host/``
或 git 里删除前的版本。
"""

from __future__ import annotations

from .gs_usb import (
    GS_USB_IDS,
    GsUsbDevice,
    GsUsbSelectionError,
    describe_error_frame,
    format_device_label,
    gs_usb_available,
    is_error_frame,
    list_gs_usb_devices,
    parse_gs_usb_index,
)
from .txqueue import TxItem, TxQueue, TxPriority

__all__ = [
    "GS_USB_IDS",
    "GsUsbDevice",
    "GsUsbSelectionError",
    "TxItem",
    "TxPriority",
    "TxQueue",
    "describe_error_frame",
    "format_device_label",
    "gs_usb_available",
    "is_error_frame",
    "list_gs_usb_devices",
    "parse_gs_usb_index",
]
