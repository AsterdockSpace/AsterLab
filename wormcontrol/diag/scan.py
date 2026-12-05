"""需要**打开总线**的检查：听帧、逐轴点名、ID 盘点、波特率扫描。

与 :mod:`wormcontrol.diag.checks` 的分工：那个模块只查"不碰硬件"的东西（依赖、libusb、
USB 枚举、配置文件）；本模块**真的要占用总线**，所以只在用户明确点按钮时跑，
而且每一项都是**只读**（除了点名会发查询帧，不改任何寄存器）。

这些函数拿的都是"总线鸭子类型"（有 ``add_log_listener`` / ``send`` 就够），
所以能用真 ``CanBus``、也能用 ``SimCanBus``，还能在测试里塞一个假总线。
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Sequence

from wormcontrol.drivers.xinxieji import build_query_92, rx_id as xxj_rx_id, tx_id as xxj_tx_id
from wormcontrol.models import AxisConfig
from wormcontrol.protocol import damiao as dm_proto
from wormcontrol.protocol import xinxieji as xxj_proto

_ERROR_ARB_MAX = 0x0FF
"""低于这个数的仲裁 ID **可能**是错误帧（错误类别位被掩到低位）。

判据说明：``CanBus`` 收到 gs_usb 错误帧时，``Message.arbitration_id`` 已被
``CAN_EFF_MASK`` 掩过，剩下的就是"错误类别位"（ACK=0x20、BUSOFF=0x40…）。

⚠️ 这条**只是兜底**，不能单独用：达妙拿 ESC_ID(8/9) 当命令 ID、MST_ID(24/25) 当
反馈 ID，全落在 0x000–0x0FF 里。早先只看区间，于是一开"听 3 秒总线"就报
"错误帧 300 多个"，其实一个错误帧都没有（真机 2026-10-23）。所以：

1. 优先用 ``bus.error_frame_count``（真 ``CanBus`` 有，直接来自 ``is_error_frame``）；
2. 只有拿不到计数器时，才退回"小于 0x100 **且不在轴表已知 ID 里**"这个判据。
"""


def _error_counter(bus: object) -> Optional[int]:
    """取总线自己的错误帧计数；鸭子类型，没有就返回 ``None``。"""
    value = getattr(bus, "error_frame_count", None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class FrameStat:
    """某一仲裁 ID 在窗口期内出现的次数。"""

    arb_id: int
    count: int
    is_error: bool

    @property
    def label(self) -> str:
        if self.is_error:
            return f"错误帧 0x{self.arb_id:03X}"
        return f"0x{self.arb_id:03X}"


@dataclass(frozen=True)
class ListenReport:
    """「听 N 秒总线」的结果。"""

    duration_s: float
    rx_total: int
    tx_total: int
    frames: tuple[FrameStat, ...]
    error_frames: int
    known_ids: dict[int, str] = field(default_factory=dict)
    """``{仲裁 ID: 轴名}``（来自当前轴表，用来把 ID 变成人话）。"""

    @property
    def silent(self) -> bool:
        return self.rx_total == 0

    def unknown_frames(self) -> tuple[FrameStat, ...]:
        return tuple(
            frame
            for frame in self.frames
            if not frame.is_error and frame.arb_id not in self.known_ids
        )

    def summary(self) -> str:
        if self.silent:
            return (
                f"{self.duration_s:.0f} 秒内总线上没有任何帧："
                "查电机强电 / 120Ω 终端电阻 / CANH-CANL 是否接反 / 两端波特率是否都是 1 Mbps"
            )
        parts = [f"{self.duration_s:.0f} 秒收到 {self.rx_total} 帧"]
        if self.error_frames:
            parts.append(f"其中错误帧 {self.error_frames} 个")
        named = [
            f"{frame.label}({self.known_ids[frame.arb_id]})×{frame.count}"
            for frame in self.frames
            if frame.arb_id in self.known_ids
        ]
        if named:
            parts.append("认识的ID：" + " ".join(named[:6]))
        unknown = self.unknown_frames()
        if unknown:
            parts.append(
                "不认识的ID："
                + " ".join(f"{frame.label}×{frame.count}" for frame in unknown[:6])
            )
        return "；".join(parts)


@dataclass(frozen=True)
class AxisPing:
    """单轴点名结果。"""

    name: str
    vendor: str
    request_id: int
    replied: bool
    reply_id: Optional[int] = None
    reply_count: int = 0

    @property
    def status_text(self) -> str:
        if self.replied:
            return f"回了 {self.reply_count} 帧（仲裁 0x{self.reply_id or 0:03X}）"
        return "没有回包"


@dataclass(frozen=True)
class PingReport:
    duration_s: float
    axes: tuple[AxisPing, ...]

    @property
    def offline_axes(self) -> tuple[str, ...]:
        return tuple(axis.name for axis in self.axes if not axis.replied)

    def summary(self) -> str:
        total = len(self.axes)
        online = total - len(self.offline_axes)
        if total == 0:
            return "轴表是空的"
        text = f"{online}/{total} 轴有回包"
        if self.offline_axes:
            text += "；没回包：" + "、".join(self.offline_axes)
        return text


@dataclass(frozen=True)
class InventoryReport:
    """ID 盘点结果。"""

    vendor: str
    found: tuple[int, ...]
    note: str = ""

    def summary(self) -> str:
        if not self.found:
            return f"{self.vendor}：总线上没盘点到任何电机" + (
                f"（{self.note}）" if self.note else ""
            )
        ids = "、".join(str(item) for item in self.found)
        return f"{self.vendor}：盘点到 {len(self.found)} 台，ID = {ids}"


@dataclass(frozen=True)
class BitrateResult:
    bitrate: int
    rx_total: int
    detail: str = ""

    @property
    def heard_anything(self) -> bool:
        return self.rx_total > 0


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------


def known_id_map(axes: Sequence[AxisConfig]) -> dict[int, str]:
    """把轴表翻译成 ``{仲裁ID: 轴名}``（两边厂商的收发 ID 都算上）。"""
    mapping: dict[int, str] = {}
    for axis in axes:
        if axis.vendor == "xinxieji":
            mapping.setdefault(xxj_tx_id(axis.motor_id), f"{axis.name}·发")
            mapping.setdefault(xxj_rx_id(axis.motor_id), axis.name)
        else:
            mapping.setdefault(axis.motor_id, f"{axis.name}·使能")
            mapping.setdefault(0x100 + axis.motor_id, f"{axis.name}·位置")
            mapping.setdefault(0x200 + axis.motor_id, f"{axis.name}·速度")
            if axis.mst_id is not None:
                mapping.setdefault(axis.mst_id, f"{axis.name}·反馈")
    return mapping


def _collector() -> tuple[Callable[[str, int, bytes], None], dict[str, Counter[int]]]:
    """造一个日志 listener 与它的桶（TX/RX 分开数）。"""
    buckets: dict[str, Counter[int]] = {"TX": Counter(), "RX": Counter()}

    def listener(direction: str, arb_id: int, data: bytes) -> None:
        _ = data
        buckets.setdefault(direction, Counter())[int(arb_id)] += 1

    return listener, buckets


# --------------------------------------------------------------------------
# 听总线
# --------------------------------------------------------------------------


@dataclass
class _FrameLog:
    """一个小型帧记录器：同时按**仲裁 ID** 和**原始数据**留存 RX 帧。

    为什么不能只数仲裁 ID：达妙的反馈帧用的是它自己的 MST_ID，而"某台电机有没有
    回我"必须靠**数据域里回显的 ESC_ID** 判断（否则邻居的反馈会被当成它的应答，
    一台根本没接的达妙也会显示"有回包"）。所以这里两种视图都要。

    线程安全：``append`` 由 RX 线程调用，``snapshot`` 在调用方线程读。
    用一把锁保护列表尾部就行 —— 这些扫描都是秒级操作，不必追求极致性能。
    """

    rx: list[tuple[int, bytes]] = field(default_factory=list)
    tx_count: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def listener(self, direction: str, arb_id: int, data: bytes) -> None:
        if direction == "TX":
            with self._lock:
                self.tx_count += 1
            return
        with self._lock:
            self.rx.append((int(arb_id), bytes(data)))

    def clear(self) -> None:
        with self._lock:
            self.rx.clear()

    def snapshot(self) -> list[tuple[int, bytes]]:
        with self._lock:
            return list(self.rx)

    def count_arb(self, arb_id: int) -> int:
        return sum(1 for arb, _data in self.snapshot() if arb == arb_id)

    def damiao_reply(self, esc_id: int) -> tuple[Optional[int], int]:
        """找"回显了这台 ESC_ID 的寄存器读回复"，返回 ``(仲裁ID, 次数)``。"""
        low = int(esc_id) & 0xFF
        high = (int(esc_id) >> 8) & 0xFF
        found: dict[int, int] = {}
        for arb, data in self.snapshot():
            if arb == dm_proto.REG_CMD_ARB or len(data) != 8:
                continue
            if data[0] != low or data[1] != high:
                continue
            if data[2] != 0x33:  # 读参数回复
                continue
            found[arb] = found.get(arb, 0) + 1
        if not found:
            return None, 0
        arb_id, count = max(found.items(), key=lambda kv: kv[1])
        return int(arb_id), int(count)


def listen_bus(
    bus: object,
    seconds: float = 3.0,
    *,
    axes: Sequence[AxisConfig] = (),
) -> ListenReport:
    """听 ``seconds`` 秒，统计各仲裁 ID 的帧数（**不改任何设备状态**）。"""
    before = _error_counter(bus)
    listener, buckets = _collector()
    add = getattr(bus, "add_log_listener", None)
    remove = getattr(bus, "remove_log_listener", None)
    if callable(add):
        add(listener)
    try:
        time.sleep(max(0.1, float(seconds)))
    finally:
        if callable(remove):
            try:
                remove(listener)
            except Exception:
                pass
    after = _error_counter(bus)

    rx = buckets.get("RX", Counter())
    tx = buckets.get("TX", Counter())
    known = known_id_map(axes)
    real_errors: Optional[int] = None
    if before is not None and after is not None and after >= before:
        real_errors = int(after - before)
    if real_errors is None:
        # 兜底：没有计数器才按 ID 区间猜，而且已知轴上出现的 ID 一律不算错误帧
        # （达妙 MST_ID 24/25 就落在这个区间里，见模块常量说明）。
        def is_error(arb_id: int) -> bool:
            return arb_id <= _ERROR_ARB_MAX and arb_id not in known
    else:
        def is_error(arb_id: int) -> bool:  # noqa: ARG001 - 统一签名
            return False

    frames = tuple(
        FrameStat(arb_id, count, is_error(arb_id))
        for arb_id, count in sorted(rx.items())
    )
    error_frames = (
        sum(frame.count for frame in frames if frame.is_error)
        if real_errors is None
        else real_errors
    )
    return ListenReport(
        duration_s=float(seconds),
        rx_total=sum(rx.values()),
        tx_total=sum(tx.values()),
        frames=frames,
        error_frames=error_frames,
        known_ids=known,
    )


# --------------------------------------------------------------------------
# 逐轴点名
# --------------------------------------------------------------------------


def ping_axes(
    bus: object,
    axes: Sequence[AxisConfig],
    *,
    timeout_s: float = 0.6,
) -> PingReport:
    """逐轴发一条**只读**查询，看谁回包。

    - 鑫械技：发 ``0x92``（读多圈角）到 ``0x140+id``，认 ``0x240+id`` 的回包；
    - 达妙：发"读寄存器 RID7（MST_ID）"到 ``0x7FF``，认**数据回显 ESC_ID** 的回包
      （不能只按"仲裁 ID 不是 0x7FF"判断 —— 邻居的反馈也是这个形状），
      顺便把回包仲裁 ID 当成它真正在用的 MST_ID。

    这是排查"某个轴为什么不动"最快的一步：**一次点击就知道是哪一轴没接上**。
    """
    log = _FrameLog()
    add = getattr(bus, "add_log_listener", None)
    remove = getattr(bus, "remove_log_listener", None)
    send = getattr(bus, "send", None)
    if callable(add):
        add(log.listener)
    results: list[AxisPing] = []
    try:
        for axis in axes:
            log.clear()
            request_id = 0
            try:
                if axis.vendor == "xinxieji":
                    request_id = xxj_tx_id(axis.motor_id)
                    if callable(send):
                        send(request_id, build_query_92())
                    time.sleep(max(0.05, float(timeout_s)))
                    expect = xxj_rx_id(axis.motor_id)
                    count = log.count_arb(expect)
                    results.append(
                        AxisPing(
                            name=axis.name,
                            vendor=axis.vendor,
                            request_id=request_id,
                            replied=bool(count),
                            reply_id=expect if count else None,
                            reply_count=count,
                        )
                    )
                else:
                    request_id = dm_proto.REG_CMD_ARB
                    if callable(send):
                        arb, data = dm_proto.build_read_register(
                            axis.motor_id, dm_proto.RID_MST_ID
                        )
                        send(arb, data)
                    time.sleep(max(0.05, float(timeout_s)))
                    reply_id, count = log.damiao_reply(axis.motor_id)
                    results.append(
                        AxisPing(
                            name=axis.name,
                            vendor=axis.vendor,
                            request_id=request_id,
                            replied=bool(count),
                            reply_id=reply_id,
                            reply_count=count,
                        )
                    )
            except Exception:
                results.append(
                    AxisPing(
                        name=axis.name,
                        vendor=axis.vendor,
                        request_id=request_id,
                        replied=False,
                    )
                )
    finally:
        if callable(remove):
            try:
                remove(log.listener)
            except Exception:
                pass
    return PingReport(duration_s=float(timeout_s) * len(axes), axes=tuple(results))


# --------------------------------------------------------------------------
# ID 盘点
# --------------------------------------------------------------------------


def inventory_xxj(bus: object, *, timeout_s: float = 0.6) -> InventoryReport:
    """鑫械技 ID 盘点：发一帧**广播读 ID**（``0x79``），收集所有 ``0x24x`` 回包。

    ``0x300`` 是广播，所以总线上**所有**鑫械技电机都会回一帧，回包仲裁 ID 就是
    ``0x240+实际ID``。这比逐个 ID 去猜快得多，而且**只读**、不会改任何电机。

    注意：如果两台电机被写成了**同一个 ID**，它们会同时回复、互相撞车，盘点只能
    看到"有一个"，看不出来"有两个"——所以结果里会附一句提示。
    """
    log = _FrameLog()
    add = getattr(bus, "add_log_listener", None)
    remove = getattr(bus, "remove_log_listener", None)
    send = getattr(bus, "send", None)
    if callable(add):
        add(log.listener)
    try:
        if callable(send):
            send(xxj_proto.CAN_ID_CFG_ARB, xxj_proto.build_read_can_id())
        time.sleep(max(0.1, float(timeout_s)))
    finally:
        if callable(remove):
            try:
                remove(log.listener)
            except Exception:
                pass

    found: list[int] = []
    for arb_id, _data in log.snapshot():
        if 0x241 <= arb_id <= 0x260:
            motor_id = arb_id - 0x240
            if motor_id not in found:
                found.append(motor_id)
    found.sort()
    note = "若同一 ID 有两台电机会撞车，盘点看起来只会有 1 台" if found else ""
    return InventoryReport(vendor="鑫械技", found=tuple(found), note=note)


def inventory_damiao(
    bus: object,
    *,
    esc_range: Iterable[int] = range(0, 64),
    timeout_s: float = 0.12,
) -> InventoryReport:
    """达妙 ID 盘点：对每个候选 ESC_ID 发"读 RID8（ESC_ID）"，谁回了就说明它存在。

    **成本**：每个候选要等一个超时，64 个候选约 8 秒；没有回包说明该 ID 上没有电机。
    只读操作（``D[2]=0x33``），不会改寄存器；但会在总线上灌一串没人应答的帧，
    所以界面上标成"高级 / 会慢一点"。

    判据同样是**数据回显 ESC_ID**（见 :meth:`_FrameLog.damiao_reply`），否则邻居的
    反馈会让一台没接的电机也"显示在线"。
    """
    log = _FrameLog()
    add = getattr(bus, "add_log_listener", None)
    remove = getattr(bus, "remove_log_listener", None)
    send = getattr(bus, "send", None)
    if callable(add):
        add(log.listener)
    found: list[int] = []
    try:
        for esc in esc_range:
            log.clear()
            try:
                if callable(send):
                    arb, data = dm_proto.build_read_register(
                        int(esc), dm_proto.RID_ESC_ID
                    )
                    send(arb, data)
                time.sleep(max(0.05, float(timeout_s)))
            except Exception:
                continue
            reply_id, count = log.damiao_reply(int(esc))
            if count:
                found.append(int(esc))
    finally:
        if callable(remove):
            try:
                remove(log.listener)
            except Exception:
                pass
    return InventoryReport(vendor="达妙", found=tuple(found))

# --------------------------------------------------------------------------
# 波特率扫描
# --------------------------------------------------------------------------


def scan_bitrates(
    adapter: str,
    *,
    bitrates: Sequence[int] = (1_000_000, 500_000, 250_000, 125_000),
    listen_s: float = 1.0,
    bus_factory: Optional[Callable[[], object]] = None,
    axes: Sequence[AxisConfig] = (),
) -> list[BitrateResult]:
    """依次用不同波特率打开适配器听一会儿，**谁会说话就是哪个波特率**。

    只应该在没有别的连接时跑（适配器是独占的）；界面会先要求断开。
    ``bus_factory`` 只为测试注入假总线，生产用 :class:`wormcontrol.bus.can_bus.CanBus`。
    """
    results: list[BitrateResult] = []
    for bitrate in bitrates:
        bus = None
        try:
            if bus_factory is not None:
                bus = bus_factory()
            else:
                from wormcontrol.bus.can_bus import CanBus

                bus = CanBus()
            open_fn = getattr(bus, "open", None)
            if callable(open_fn):
                open_fn(adapter, int(bitrate))
            report = listen_bus(bus, listen_s, axes=axes)
            detail = report.summary() if not report.silent else "没听到帧"
            results.append(
                BitrateResult(bitrate=int(bitrate), rx_total=report.rx_total, detail=detail)
            )
        except Exception as exc:
            results.append(
                BitrateResult(bitrate=int(bitrate), rx_total=0, detail=f"打不开：{exc}")
            )
        finally:
            if bus is not None:
                try:
                    bus.close()  # type: ignore[attr-defined]
                except Exception:
                    pass
    return results


def best_bitrate(results: Sequence[BitrateResult]) -> Optional[int]:
    """扫描结果里"听到帧最多"的那个波特率。"""
    heard = [item for item in results if item.heard_anything]
    if not heard:
        return None
    return max(heard, key=lambda item: item.rx_total).bitrate


__all__ = [
    "AxisPing",
    "BitrateResult",
    "FrameStat",
    "InventoryReport",
    "ListenReport",
    "PingReport",
    "best_bitrate",
    "inventory_damiao",
    "inventory_xxj",
    "known_id_map",
    "listen_bus",
    "ping_axes",
    "scan_bitrates",
]
