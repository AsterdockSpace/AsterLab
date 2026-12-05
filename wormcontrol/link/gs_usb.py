"""gs_usb（candleLight 固件）链路层：设备枚举、适配器标签、错误帧解析。

**纯函数层**：本模块不在模块顶层 import ``usb`` / ``gs_usb`` / ``can``（缺依赖时
import 本模块仍然安全），也不碰线程与总线对象，只做「USB 设备 ↔ 一行可读文本」与
「错误帧 → 中文说明」的换算，因此可以脱离硬件单测。

协议依据（candleLight / gs_usb）::

    VID:PID          0x1D50:0x606F（gs_usb）、0x1209:0x2323（candleLight 原生）
    打开             can.Bus(interface="gs_usb", index=N, bitrate=…)
    位率             后端自己算 BTR 下发，主机不需要位率码表
    错误线索         没有 slcan 的 ``E`` 命令；总线错误改由**错误帧**得到：

                     - ``can_id & CAN_ERR_FLAG(0x20000000)`` 非 0 → 这是一帧错误帧；
                     - python-can 暴露的 ``Message.arbitration_id`` 已被 ``CAN_EFF_MASK``
                       掩掉 ERR 位，只剩"错误类别位"（ACK/位填充/CRC…），见 :data:`CAN_ERR_MASK`。

**为什么这件事很重要**：错误帧的 ``arbitration_id`` 是 0，若被当成普通帧派发给电机驱动，
达妙 MIT 反馈解析器会把它当"角度"（与 README 里"寄存器 ACK 被当反馈"同源的坑）。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "CAN_EFF_MASK",
    "CAN_ERR_FLAG",
    "CAN_ERR_MASK",
    "GS_USB_IDS",
    "GsUsbDevice",
    "GsUsbSelectionError",
    "describe_error_frame",
    "format_device_label",
    "gs_usb_available",
    "is_error_frame",
    "list_gs_usb_devices",
    "parse_gs_usb_index",
]

# ---- 设备识别 ----

GS_USB_IDS: frozenset[tuple[int, int]] = frozenset(
    {
        (0x1D50, 0x606F),  # Geschwister Schneider / candleLight（gs_usb 通用 ID）
        (0x1209, 0x2323),  # candleLight 原生 ID
    }
)
"""能当 gs_usb 用的 VID:PID 组合（与 ``gs_usb`` 包的判据一致）。"""

_LABEL_PREFIX = "gs_usb#"

# ---- CAN ID / 错误帧掩码（Linux uapi/linux/can/error.h） ----

CAN_EFF_FLAG = 0x80000000
CAN_RTR_FLAG = 0x40000000
CAN_ERR_FLAG = 0x20000000
CAN_EFF_MASK = 0x1FFFFFFF
CAN_ERR_MASK = 0x1FFFFFFF
"""标准位与掩码；与 ``gs_usb/constants.py`` 逐字一致。"""

# ---- CAN 错误帧类别位 ----

CAN_ERR_TX_TIMEOUT = 0x00000001
CAN_ERR_LOSTARB = 0x00000002
CAN_ERR_CRTL = 0x00000004
CAN_ERR_PROT = 0x00000008
CAN_ERR_TRX = 0x00000010
CAN_ERR_ACK = 0x00000020
CAN_ERR_BUSOFF = 0x00000040
CAN_ERR_BUSERROR = 0x00000080
CAN_ERR_RESTARTED = 0x00000100

# 类别位 → 中文说明（按"用户下一步该查什么"写，不是照抄寄存器名）
_CLASS_HINTS: tuple[tuple[int, str], ...] = (
    (CAN_ERR_BUSOFF, "总线关闭(bus-off)：查 120R 终端电阻 / 电机强电 / CANH-CANL 接反 / 波特率一致"),
    (CAN_ERR_BUSERROR, "总线错误(未被 ACK 或位填充/格式错)：查 120R 终端电阻 / 强电 / 线长与接触"),
    (CAN_ERR_ACK, "发送未被应答：总线上没有上电的节点（强电没上？ID 对不上？）"),
    (CAN_ERR_TRX, "收发器错误：CANH/CANL 接线或终端电阻"),
    (CAN_ERR_PROT, "协议层错误：波特率不一致 / 位填充 / 帧格式"),
    (CAN_ERR_CRTL, "控制器状态告警：错误计数上升（线缆质量、干扰、终端电阻）"),
    (CAN_ERR_TX_TIMEOUT, "发送超时（没人应答）"),
    (CAN_ERR_LOSTARB, "仲裁丢失（同 ID 抢总线，查电机 ID 是否冲突）"),
    (CAN_ERR_RESTARTED, "控制器已自动恢复（可忽略，仅记录）"),
)


class GsUsbSelectionError(ValueError):
    """下拉框里的适配器条目不是合法的 gs_usb 选择（缺前缀 / 序号不是整数）。"""


@dataclass(frozen=True)
class GsUsbDevice:
    """一台被嗅探到的 gs_usb 适配器。

    ``index`` 是**嗅探序号**（0 起），也是 ``can.Bus(interface="gs_usb", index=…)``
    要的值；``bus`` / ``address`` 只用于显示与诊断（多台时靠它俩加序号区分）。
    """

    index: int
    bus: int
    address: int
    vid: int
    pid: int
    product: str
    serial: Optional[str] = None

    @property
    def vid_pid(self) -> str:
        return f"{self.vid:04X}:{self.pid:04X}"

    @property
    def is_candlelight_native(self) -> bool:
        return (self.vid, self.pid) == (0x1209, 0x2323)


_BACKEND_OK: bool = False
_BACKEND_CACHE_LOCK = threading.Lock()


def gs_usb_available() -> bool:
    """**真机连接**是否具备条件：``pyusb`` + ``gs_usb`` 可导入，**且** libusb 后端可用。

    启动自检用，**不抛异常**。

    为什么要连后端一起探：只 `import usb` 成功是**假绿灯** —— pyusb 装了但系统没装
    libusb 时（macOS 忘了 `brew install libusb`，本仓库开发机 Windows 上也一样），
    import 一切正常、枚举时才抛 `NoBackendError`，用户看到的是"未发现适配器"，
    于是跑去查线材和固件，方向全错。这里直接把"后端不可用"也算成依赖不齐，
    界面就会给出 `brew install libusb` 这句能照做的话。

    探测结果**成功即缓存**（libusb 不会在进程运行中消失）：界面每 50 ms 的状态刷新
    都会经过这条路径，不缓存就等于每 50 ms 探一次 USB，白烧 CPU。
    失败**不缓存**，这样用户装完 libusb 不用重启就能连上。
    """
    global _BACKEND_OK
    try:
        import gs_usb  # noqa: F401
        import usb.core  # noqa: F401
    except Exception:
        return False
    if _BACKEND_OK:
        return True
    with _BACKEND_CACHE_LOCK:
        if _BACKEND_OK:
            return True
        if _usb_backend_available():
            _BACKEND_OK = True
            return True
    return False


def _usb_backend_available() -> bool:
    """libusb（pyusb 的后端）是否可用；不可用返回 ``False`` 而不是抛。

    判据见 :func:`wormcontrol.link.libusb.backend`。
    """
    from . import libusb

    return libusb.backend() is not None


def list_gs_usb_devices() -> list[GsUsbDevice]:
    """嗅探本机 gs_usb 设备，供 GUI 下拉框调用。

    与废弃的 ``serial_ports.list_serial_ports`` 同一约定：

    - 没装 ``pyusb`` / 没装 libusb / 没有权限 / 设备列表读不出来 → **返回 ``[]``，绝不抛**；
    - 真正的可用性判断留给 :meth:`wormcontrol.bus.can_bus.CanBus.open`（它抛可读中文异常，UI 据此弹"连接失败"）。

    枚举顺序即 ``index`` 顺序，必须与 python-can 内部的
    ``_find_gs_usb_devices()``（同一个 ``usb.core.find(find_all=True)``）保持一致。
    """
    try:
        from . import libusb

        libusb.backend()
        import usb.core

        raw_devices = list(usb.core.find(find_all=True) or [])
    except Exception:
        return []

    found: list[GsUsbDevice] = []
    for raw in raw_devices:
        try:
            vid = int(getattr(raw, "idVendor", 0))
            pid = int(getattr(raw, "idProduct", 0))
            if (vid, pid) not in GS_USB_IDS:
                continue
            found.append(
                GsUsbDevice(
                    index=len(found),
                    bus=int(getattr(raw, "bus", -1)),
                    address=int(getattr(raw, "address", -1)),
                    vid=vid,
                    pid=pid,
                    product=_device_text(raw, "product") or "gs_usb adapter",
                    serial=_device_text(raw, "serial_number"),
                )
            )
        except Exception:
            # 单台设备读描述符失败不能带走整张列表
            continue
    return found


def _device_text(raw: object, attr: str) -> Optional[str]:
    """读 pyusb 设备的一个字符串描述符；读不到返回 ``None``（不抛）。"""
    try:
        value = getattr(raw, attr, None)
    except Exception:
        return None
    return None if value is None else str(value)


def format_device_label(device: GsUsbDevice) -> str:
    """适配器条目文本：``gs_usb#0 CANable gs_usb (bus1 addr5, SN:ABCD)``。

    - 前缀 ``gs_usb#<index>`` 是 :func:`parse_gs_usb_index` 的唯一依据；
    - 多台设备时显示 ``bus``/``address``/序列号，用户才能分清点的是哪一块。
    """
    head = f"{_LABEL_PREFIX}{device.index} {device.product}"
    tail = f"bus{device.bus} addr{device.address}"
    if device.serial:
        tail = f"{tail}, SN:{device.serial}"
    return f"{head} ({tail})"


def parse_gs_usb_index(text: str | int) -> int:
    """把下拉框条目（或裸整数）换成 ``can.Bus`` 用的 ``index``。

    接受 ``"gs_usb#2 …"`` 与裸 ``2`` / ``"2"``（手打友好）；其它一律抛
    :class:`GsUsbSelectionError`（中文），由 UI 弹"连接失败"，**绝不猜一个序号**。
    """
    if isinstance(text, bool):  # bool 是 int 的子类，先挡掉
        raise GsUsbSelectionError(f"不是合法的适配器选择：{text!r}")
    if isinstance(text, int):
        if text < 0:
            raise GsUsbSelectionError(f"适配器序号不能为负：{text}")
        return text

    raw = str(text).strip()
    if not raw:
        raise GsUsbSelectionError("没有选择适配器：请先点「刷新」再选一项")
    if raw.startswith(_LABEL_PREFIX):
        number = ""
        for ch in raw[len(_LABEL_PREFIX) :]:
            if ch.isdigit():
                number += ch
            else:
                break
        if number:
            return int(number)
    if raw.isdigit():
        return int(raw)
    raise GsUsbSelectionError(
        f"不是合法的 gs_usb 适配器条目：{text!r}"
        f"（应形如 {_LABEL_PREFIX}0 …；请点「刷新」后从下拉框里选）"
    )


def is_error_frame(can_id: int) -> bool:
    """``can_id`` 是否带 ``CAN_ERR_FLAG``（0x20000000）。"""
    try:
        return bool(int(can_id) & CAN_ERR_FLAG)
    except Exception:
        return False


def describe_error_frame(can_id: int) -> Optional[str]:
    """gs_usb 错误帧 → 给状态栏用的中文说明；不是错误帧返回 ``None``。

    约定（很重要，决定了调用方式）：

    1. **调用方先确认"这确实是一帧错误帧"**（``can.Message.is_error_frame``），
       再把它传进来 —— 因为 python-can 暴露的 ``arbitration_id`` 已经把
       ``CAN_ERR_FLAG`` 掩掉了，本函数光看入参**分辨不出**"错误帧"与"普通帧"。
    2. 入参可以是原始 ``can_id``（带 ``CAN_ERR_FLAG``，本函数会先掩掉标志位），
       也可以是被掩过的 ``arbitration_id``（剩下的位就是错误类别位）。
    3. 必须把判据放在**标志位**上而不是"低位像不像错误类别"：``CAN_ERR_MASK``
       与普通仲裁 ID 是同一段位空间，拿它当判据会把 0x241 这种正常帧误判成
       "发送超时"。

    识别得出"有错"但认不出具体类别时给兜底文案（"有总线错误"本身就是重要信息）。
    """
    try:
        raw = int(can_id)
    except Exception:
        return None
    class_bits = raw & CAN_ERR_MASK
    if not class_bits:
        return "总线错误（固件未给出类别，见 CAN 日志的 BUS_ERR 行）"
    hints = [text for bit, text in _CLASS_HINTS if class_bits & bit]
    if not hints:
        return f"总线错误（未知类别 0x{class_bits:X}，见 CAN 日志的 BUS_ERR 行）"
    return "；".join(hints)
