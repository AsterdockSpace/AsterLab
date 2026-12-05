"""链路健康：判定「适配器 USB/串口掉了」，而不是「总线上一时没人说话」。

真机事故（第一代 ``can_diag.log``，2026-09-15 21:52，连续 932 次 ENXIO）：
CANable 的 USB CDC 掉线后，收发同时报 ``OSError(6, 'Device not configured')``
（ENXIO），**而 pyserial 的 ``is_open`` 仍然是 True**。旧代码把这类异常当"偶发"
一路吞掉，于是：收包线程每 50 ms 空转、发帧线程继续往死串口灌帧、界面照样显示
"已连接"。用户看到的就是"连上了但什么都不动，重连也连不上"。

本模块把这段判断从总线实现里抽出来，做成一个可单测的状态机：

- 只有**设备级**错误（ENXIO/EIO/ENODEV/… 或 python-can 包装后的那几种文案）
  才计数；
- 连续 :data:`DIE_AFTER` 次判定掉线，之后一直保持掉线直到重新打开；
- 非设备级错误（偶发超时等）把连击清零。

判定必须**穿透异常链**：python-can 的 ``error_check`` 会把底层 ``OSError(ENXIO)``
包成 ``CanOperationError('Could not read from serial device')``，只看最外层会漏判。
"""

from __future__ import annotations

import errno
from collections.abc import Callable
from typing import Optional

DIE_AFTER = 3
"""连续多少次设备级 IO 错误后判定掉线。"""

FATAL_IO_ERRNOS = frozenset(
    {
        errno.EIO,
        errno.ENXIO,
        errno.ENODEV,
        errno.ENOENT,
        errno.EBADF,
        errno.EINVAL,
        errno.EPIPE,
    }
)
"""「设备没了」这一类 errno。"""

FATAL_IO_MESSAGES = (
    # slcan(串口) 时代留下的文案：pyserial / python-can 把底层错误包起来后的样子。
    # 现在跑的是 gs_usb，但**一条都不删** —— 探活抛出的 OSError 也可能命中，
    # 而且这些字符串是单测覆盖过的判据（删了等于悄悄削弱回归）。
    "Could not read from serial device",
    "Could not write to serial device",
    "device is not open",
    "Device not configured",
    "clearCommError failed",
    # gs_usb(USB) 时代新增：
    "The message could not be sent",  # python-can gs_usb send 失败（CanOperationError）
    "USB adapter disappeared",  # CanBus 探活失败的固定文案
    "No such device",  # libusb 设备被拔
    "device not found",
    "Entity not found",  # macOS IOKit
    "libusb_error_no_device",
)
"""python-can / pyserial / libusb 把底层错误包起来后留下的文案（跨平台兜底）。

⚠️ **不要把权限错误**（``Access denied`` / ``not enough rights``）放进来：
权限错是配置错、不是掉线，判成掉线会把用户往"拔插设备"的错误方向引。
它应该在 ``CanBus.open()`` 失败时给专门文案。
"""

_MAX_CHAIN = 5


def _exception_chain(exc: BaseException) -> list[BaseException]:
    """展开 ``__cause__`` / ``__context__`` 链（有限深度，防环）。"""
    chain: list[BaseException] = []
    seen: list[BaseException] = []
    cur: Optional[BaseException] = exc
    for _ in range(_MAX_CHAIN):
        if cur is None or any(cur is item for item in seen):
            break
        seen.append(cur)
        chain.append(cur)
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return chain


def is_fatal_io_error(exc: BaseException) -> bool:
    """这个异常是不是「设备没了」这一类（而不是一次偶发超时）。"""
    for item in _exception_chain(exc):
        code = getattr(item, "errno", None)
        if isinstance(item, OSError) and code in FATAL_IO_ERRNOS:
            return True
        text = str(item)
        if any(msg in text for msg in FATAL_IO_MESSAGES):
            return True
    return False


class LinkHealth:
    """连续设备级 IO 错误的连击计数 + 掉线判定（线程安全由调用方保证）。

    调用方（收发线程）在捕获异常时调 :meth:`note_error`，成功读写时调
    :meth:`note_ok`；:meth:`note_error` 返回 ``True`` 表示**本次刚好判定掉线**，
    调用方据此停发并通知上层。
    """

    def __init__(
        self,
        *,
        die_after: int = DIE_AFTER,
        on_dead: Optional[Callable[[str], None]] = None,
    ) -> None:
        if die_after < 1:
            raise ValueError(f"die_after 须 ≥ 1，收到 {die_after}")
        self._die_after = int(die_after)
        self._streak = 0
        self._dead = False
        self._reason: Optional[str] = None
        self._on_dead = on_dead

    @property
    def dead(self) -> bool:
        """链路是否已判定掉线（此时"已连接"是假象）。"""
        return self._dead

    @property
    def reason(self) -> Optional[str]:
        """掉线原因（``"<位置>: <原始异常>"``）；没掉线返回 ``None``。"""
        return self._reason

    @property
    def error_streak(self) -> int:
        return self._streak

    def reset(self) -> None:
        """重新打开串口时复位。"""
        self._streak = 0
        self._dead = False
        self._reason = None

    def note_ok(self) -> None:
        """一次成功的读写：连击清零。"""
        self._streak = 0

    def note_error(self, exc: BaseException, where: str) -> bool:
        """记录一次 IO 异常；返回「本次刚好判定掉线」。"""
        if not is_fatal_io_error(exc):
            self._streak = 0
            return False
        self._streak += 1
        if self._streak < self._die_after or self._dead:
            return False
        self._dead = True
        self._reason = f"{where}: {exc}"
        if self._on_dead is not None:
            try:
                self._on_dead(self._reason)
            except Exception:  # pragma: no cover - 回调不得影响收发包
                pass
        return True
