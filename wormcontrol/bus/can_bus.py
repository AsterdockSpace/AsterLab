"""candleLight(gs_usb) 总线封装：编排打开/关闭、TX 线程、RX 线程、listener、诊断。

分层说明（第二代重写）
----------------------

本模块**只做编排**，具体细节都在下层：

- gs_usb 设备枚举、适配器条目文本、错误帧 → 中文说明 → :mod:`wormcontrol.link.gs_usb`
- TX 优先级堆 / 同槽合并 / 在途跟踪 → :mod:`wormcontrol.link.txqueue`
- 滚动诊断日志（8 MiB × 2 片）→ :mod:`wormcontrol.core.diag`
- 「适配器掉线」判定状态机 → :mod:`wormcontrol.core.health.LinkHealth`

这里保留的是：`can.Bus(interface="gs_usb")` 的打开参数、TX 匀速节流、
RX 线程与 listener 分发、统计快照、探活、静默阶梯。所有 `diag_log`
输出仍然落到 ``host2/can_diag.log``。

**真机上必须知道的三件事**（决定了这里的线程与锁结构）：

1. 适配器是**一个 USB 设备**（不是串口），所有访问都经同一套 libusb/pyusb →
   `send()` 只入队，独立的 ``CanBus-tx`` 线程按 :data:`TX_MIN_INTERVAL_S` 匀速写出；
   `send()` / `recv()` / 探活共用一把非可重入的 ``_io_lock``，每次只占锁一帧。
2. **python-can 的 gs_usb 后端会吞掉 USB 异常**（``recv()`` 里
   ``except usb.core.USBError: return False``）。所以"拔掉适配器"表现为
   **永远收不到消息**，而不是抛错 —— 老式"数连续 IO 异常"的掉线检测在这里**失效**。
   本模块的对策是主动**探活**（:data:`_PROBE_AFTER_S` / :data:`_PROBE_INTERVAL_S`）：
   整线静默一段时间后，周期性对设备做一次只读 control 传输，连续
   :data:`_LINK_DEAD_AFTER` 次失败即判掉线 → 置 ``_tx_pause``、记原因、写
   ``LINK_DEAD`` 日志，并让 UI/Hub 能读到 ``link_dead`` 去提示拔插。
3. **错误帧与发送回执绝不能当电机应答**：gs_usb 错误帧的 ``arbitration_id`` 是 0、
   发送失败回执的 ``is_rx`` 是 False；两者若被派发给状态 listener，达妙 MIT 反馈
   解析器会把它当"角度"（与 README「寄存器 ACK 被当反馈」同源的坑），
   写 ID 也会"假成功"。见 :meth:`CanBus._rx_loop` 里的两条 ``continue``。

**第一代的死锁坑（本代必须避开）**：第一代在**持有** ``_io_lock`` 时调用
``_note_io_error``，而它在判死那条分支里调 ``snapshot_stats()`` → ``_link_diag()``
→ 再次 ``with self._io_lock``（``threading.Lock`` 不可重入）→ TX 线程永久死锁并
一直持锁，随后 RX 线程与 ``close()`` 全部阻塞。本代的做法：

- ``CanBus`` 自己不再数连击，改由 :class:`~wormcontrol.core.health.LinkHealth` 状态机判定；
- ``_note_io_error`` 本身**不取任何锁**，判死时只在锁外记一次日志；
- ``_wire_send`` 把「掉线判定」放在 ``with self._io_lock`` 块**外**的 ``finally`` 里。
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Deque, Literal, Optional

import can

from ..core.diag import diag_log, diag_log_path
from ..core.health import (
    DIE_AFTER,
    FATAL_IO_ERRNOS,
    FATAL_IO_MESSAGES,
    LinkHealth,
    is_fatal_io_error,
)
from ..link.gs_usb import (
    GS_USB_IDS,
    GsUsbSelectionError,
    describe_error_frame,
    gs_usb_available,
    is_error_frame,
    list_gs_usb_devices,
    parse_gs_usb_index,
)
from ..link.txqueue import DEFAULT_PRIORITY, PRIO_RANK, TxItem, TxPriority, TxQueue

logger = logging.getLogger(__name__)

__all__ = [
    "CanBus",
    "CanBusNotOpenError",
    "Listener",
    "LogListener",
    "TxPriority",
    "list_gs_usb_devices",
    "gs_usb_available",
    "diag_log_path",
    "diag_log",
    "TX_MIN_INTERVAL_S",
    "STALL_HINT",
]

Listener = Callable[[int, bytes], None]
"""状态 listener：``(arb_id, data)``，在 RX 线程里回调。"""

LogListener = Callable[[str, int, bytes], None]
"""收发日志 listener：``(direction, arb_id, data)``，direction ∈ {"TX","RX"}。"""

# ---- 常量（第三代：节流默认值改为可配；现场含义不变） ----

_SILENCE_LADDER_S: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
_SILENCE_DUMP_S: frozenset[float] = frozenset({1.0, 3.0})
"""静默时只在这两档 dump 环形缓冲，避免刷爆日志。"""

_RING_N = 40

TX_MIN_INTERVAL_S = 0.025
"""全总线发送节流上限约 40 帧/s（含 UI 点动）。

**这个值来自 slcan 时代**（那时是串口缓冲的物理需要）；gs_usb 是 USB bulk，
物理上限高得多，继续用它等于自我限速。本次改造**有意不改**：没有真机实测数据
之前不动节流参数（见 ``docs/plan/slcan-firmware-to-candlelight-usb-改造计划.md`` §6）。
"""

STALL_HINT = "适配器报错/总线上没应答"
"""导出给上层的默认提示文案（本模块内部不用）。"""

_PROBE_AFTER_S = 1.0
"""整线静默超过这个秒数才开始探活（见模块 docstring 第 2 条）。"""

_PROBE_INTERVAL_S = 0.5
"""两次探活之间的最小间隔；探活本身是只读 control 传输，代价很小。"""

_PROBE_TIMEOUT_MS = 50
"""单次探活的 libusb 超时。**必须给短的**：pyusb 默认 1000 ms，设备半死时会把
``_io_lock`` 占满一秒 —— TX 卡住、连"掉线"都判不出来。"""

_GS_USB_BREQ_BT_CONST = 0x04
"""``GS_USB_BREQ_BT_CONST``：只读、无副作用，拿来当"设备还在不在"的探针。"""

_LINK_DEAD_AFTER = DIE_AFTER
"""连续多少次设备级 IO 错误判定掉线（= :data:`wormcontrol.core.health.DIE_AFTER`）。"""

_FATAL_IO_ERRNOS = FATAL_IO_ERRNOS
_FATAL_IO_MESSAGES = FATAL_IO_MESSAGES

# 计时补偿：让「相邻两次写出」稳稳 ≥ 配置间隔。
# 只用 sleep(interval) 时，sleep 误差与调度抖动会让实测间隔偶尔掉到阈值以下
# （`tests/test_tx_pipeline.py` 允许的下限是 0.02s，正好卡在边界）。多加 1 ms
# 对 25 ms 的预算没有影响（仍约 38 帧/s），却把「匀速」从概率保证变成确定保证。
_PACE_EPSILON_S = 0.001

# ---- 总线级阻塞相关的保护参数（第三代新增） ----
#
# 背景：candleLight（gs_usb）是**我们自己控制收发**的 USB 设备 —— 没有串口那样
# 的内核缓冲替我们兜底。一次 ``bus.send()`` 实际上是 pyusb 的 bulk write，
# 它要等设备把这个帧收进自己的 TX FIFO：
#
# - 设备 FIFO 满（总线没 ACK / BUS-OFF / 强电没上）→ 这次写会**阻塞到超时**；
# - pyusb 的默认超时是 **1000 ms**（``usb.core._DEFAULT_TIMEOUT``），而且
#   python-can 的 ``GsUsbBus.send`` 不传 timeout，所以默认就吃这 1 秒；
# - 这 1 秒里 TX 线程卡在 write 里，**排在后面的急停帧也发不出去**。
#
# 所以这里做三件事（全部有测试）：
# 1. 打开设备后把 pyusb 的 ``default_timeout`` 改成 :data:`USB_WRITE_TIMEOUT_MS`：
#    把"一帧最多卡 1000 ms"压到 250 ms，且仍远大于一帧真实需要的 ~1 ms；
# 2. 取 ``_io_lock`` 一律带超时，**永不无限等**；
# 3. 写超时**不直接判掉线**，先做一次只读探活：探活成功说明设备还在、是总线回压
#    （没 ACK / BUS-OFF），探活失败才算掉线 —— 否则总线一抖就报"拔插适配器"，
#    把人往错误方向引。

USB_WRITE_TIMEOUT_MS = 250
"""单帧 USB 写的超时（毫秒）。设给 pyusb 的 ``Device.default_timeout``。"""

_IO_LOCK_TIMEOUT_S = 0.15
"""普通帧等 ``_io_lock`` 的上限。拿不到就丢这一帧并计数（说明链路已经很不正常）。"""

_IO_LOCK_TIMEOUT_ESTOP_S = 0.5
"""急停帧等锁的上限：愿意多等一点，但**不无限等**（等不到也要让界面知道）。"""

TX_SLOW_MS = 20.0
"""单帧写出超过这个时间就算"设备在回压"（正常约 1 ms）。"""

TX_STALL_MS = 200.0
"""单帧写出超过这个时间算"明显卡住"，必须让用户看到。"""

_ESTOP_LATE_MS = 200.0
"""急停从入队到真正写出的延迟超过这个值就记一次"迟到"。"""

# 本模块内部不做 errno / 异常链判定：完全交给 core.health 的状态机与判据。
_is_fatal_io_error = is_fatal_io_error


class CanBusNotOpenError(RuntimeError):
    """未 open 时调用 send 等需要总线的操作。"""


def _with_estop_priority(priority: str) -> str:
    """非法优先级静默退化成 ``control``（旧调用方传 None/笔误不能炸）。"""
    return priority if priority in PRIO_RANK else DEFAULT_PRIORITY


class CanBus:
    """python-can + gs_usb（candleLight）；TX 匀速管道 + RX 后台线程 + 探活。

    线程模型：

    - ``CanBus-tx``（daemon）：从 :class:`~wormcontrol.link.txqueue.TxQueue` 取帧、
      按最小间隔写出、通知 TX 日志 listener；
    - ``CanBus-rx``（daemon）：``recv(timeout=0.01)`` 轮询、分发状态 listener，
      **并在静默时周期性探活**（gs_usb 后端不会为"设备拔了"抛异常）。

    两个线程共用 ``_io_lock``，保证「一次只动一次 USB 传输」。
    """

    def __init__(self, *, tx_min_interval_s: float = TX_MIN_INTERVAL_S) -> None:
        self._bus: Optional[can.BusABC] = None
        self._listeners: list[Listener] = []
        self._log_listeners: list[LogListener] = []
        self._listeners_lock = threading.Lock()
        # USB 传输互斥。**非可重入**：任何持锁路径都不得再调 _link_diag()。
        self._io_lock = threading.Lock()
        self._rx_thread: Optional[threading.Thread] = None
        self._rx_stop = threading.Event()
        self._tx_thread: Optional[threading.Thread] = None
        self._tx_stop = threading.Event()
        self._tx_pause = threading.Event()  # set = 暂停出队发送（掉线/关闭）
        self._tx_queue = TxQueue()
        self._tx_min_interval = float(tx_min_interval_s)
        self._port: Optional[str] = None
        self._bitrate: int = 1_000_000
        self._open_mono: Optional[float] = None
        self._last_rx_mono: Optional[float] = None
        self._last_tx_mono: Optional[float] = None
        self._wanted_open: bool = False
        self._tx_count = 0
        self._rx_count = 0
        self._tx_err_count = 0
        self._rx_err_count = 0
        self._recv_none_count = 0
        self._recv_ok_count = 0
        self._tx_while_silent = 0
        self._tx_queue_drops = 0
        self._err_frame_count = 0
        # —— 总线级阻塞的观测与保护（见文件顶部 USB_WRITE_TIMEOUT_MS 段的注释）——
        self._tx_ms_max = 0.0
        self._tx_ms_avg = 0.0
        self._tx_slow_count = 0
        self._tx_stall_count = 0
        self._tx_timeouts = 0
        self._tx_lock_timeouts = 0
        self._estop_count = 0
        self._estop_late = 0
        self._estop_latency_max_ms = 0.0
        self._last_backpressure_mono = 0.0
        self._estop_enqueued_mono: Optional[float] = None
        self._last_error_register: Optional[str] = None
        """最近一帧**错误帧**的中文说明（gs_usb 没有 slcan 的 ``E`` 查询）。"""
        # 适配器掉线（USB 连接丢失）判定。用 core.health 的状态机而不是自己数数：
        # 判据（errno 集合 + 包装文案 + 异常链穿透）已经单测过。
        #
        # ⚠️ gs_usb 的 recv() 吞掉 USBError 只返回 None，所以"数异常"在这里**收不到信号**；
        # 真正的信号来自 _probe_alive()：静默时主动做只读 control 传输，失败即算一次
        # 设备级错误，连续 _LINK_DEAD_AFTER 次判掉线。
        self._health = LinkHealth(die_after=_LINK_DEAD_AFTER)
        self._last_probe_mono: float = 0.0
        self._probe_fail_count = 0
        self._last_stats_mono: float = 0.0
        self._silence_ladder_hit: set[float] = set()
        self._was_silent: bool = False
        self._ring_tx: Deque[str] = deque(maxlen=_RING_N)
        self._ring_rx: Deque[str] = deque(maxlen=_RING_N)
        self._ring_lock = threading.Lock()
        self._session_id = 0

    # ---- 第一代私有属性名的兼容别名 ----
    #
    # 测试与旧调用方直接摸这几个名字（`bus._tx_heap` / `bus._tx_wake` /
    # `bus._tx_inflight`），所以队列内部对象必须原样露出来，而不是另存一份副本。

    @property
    def _tx_heap(self) -> list[TxItem]:
        return self._tx_queue.heap

    @property
    def _tx_wake(self) -> threading.Condition:
        return self._tx_queue.condition

    @property
    def _tx_inflight(self) -> bool:
        return self._tx_queue.inflight

    @property
    def _tx_seq(self) -> int:
        queue = self._tx_queue
        with queue.condition:
            return queue._seq  # noqa: SLF001 - 只读快照，供诊断/旧调用方

    # ---- 状态查询 ----

    @property
    def is_open(self) -> bool:
        """是否**意图**打开（不是 `_bus is not None`）。

        用 `_wanted_open` 才能表达「open 失败时不留半开状态」：`can.Bus(...)`
        抛异常时它还是 False，UI 据此弹「连接失败」。
        """
        return self._wanted_open

    @property
    def link_dead(self) -> bool:
        """适配器的 USB 连接是否已丢（此时"已连接"是假象）。"""
        return self._health.dead

    def link_dead_reason(self) -> Optional[str]:
        """掉线原因（形如 ``"PROBE: USB adapter disappeared"``）；没掉线返回 None。"""
        return self._health.reason

    @property
    def port(self) -> Optional[str]:
        """最近一次 open 的适配器条目（``gs_usb#0 …``）；close 后不清空。"""
        return self._port

    def seconds_since_rx(self) -> Optional[float]:
        if self._last_rx_mono is None:
            return None
        return time.monotonic() - self._last_rx_mono

    def seconds_since_open(self) -> Optional[float]:
        if self._open_mono is None or not self._wanted_open:
            return None
        return time.monotonic() - self._open_mono

    def seconds_since_tx(self) -> Optional[float]:
        if self._last_tx_mono is None:
            return None
        return time.monotonic() - self._last_tx_mono

    # ---- 掉线检测（探活 + core.health 的薄封装） ----

    def _note_io_error(self, exc: BaseException, where: str) -> None:
        """记录一次设备级 IO 错误；连续多次即判定掉线。

        **绝不在本方法里取 `_io_lock`**（第一代就是在这里经 `snapshot_stats()`
        重入死锁的）。判死时只写一行日志，`snapshot_stats()` 内部虽然会短暂取
        `_io_lock`，但本方法本身不持锁，因此不会重入。
        """
        if not self._health.note_error(exc, where):
            return
        # 别再把帧往一个已经死掉的设备里灌
        self._tx_pause.set()
        diag_log(
            "LINK_DEAD after %s consecutive IO errors (%s) reason=%r stats=%s",
            self._health.error_streak,
            where,
            self._health.reason,
            self.snapshot_stats(),
        )

    def _note_io_ok(self) -> None:
        """一次成功的写出/探活：连击清零。"""
        self._health.note_ok()

    def _probe_alive(self) -> Optional[bool]:
        """对适配器做一次**只读**探活。

        返回值三态（第三种是关键）：

        - ``True``  —— 探到了，设备还在；
        - ``False`` —— 探活失败，设备大概率没了；
        - ``None``  —— **没条件判断**（拿不到 pyusb 设备对象 / 锁被占），
          "不知道"就必须和"活着"区分开：掉线判定可以放过它，但"写失败要不要算
          设备级错误"必须退回原来的判据，否则假总线/结构变化时会永远判不出掉线。

        为什么需要它：python-can 的 gs_usb 后端把 ``usb.core.USBError`` 全吞掉
        （``recv()`` 只返回 None），所以"拔掉适配器"不会以异常形式到达这里，
        老式"数连续 IO 异常"的判定永远等不到信号 —— 界面会一直显示"已连接"。

        实现约束（都很重要）：

        - 用 ``_io_lock.acquire(blocking=False)``：拿不到锁就当作"不知道"。
          用阻塞版会让 RX 线程和 TX 线程互相等，设备半死时连"掉线"都判不出来；
        - 只发 ``GS_USB_BREQ_BT_CONST`` 这种只读请求，**绝不** start/stop 设备、
          绝不复位、绝不重开 —— 那会搅乱 CAN 控制器状态，也违反
          "绝不自动重连/绝不重绑"的红线；
        - 必须给短 ``timeout``（pyusb 默认 1000 ms，会把 ``_io_lock`` 占满一秒）。
        """
        if not self._io_lock.acquire(blocking=False):
            return None
        error: Optional[BaseException] = None
        undecidable = False
        try:
            bus = self._bus
            gs = getattr(bus, "gs_usb", None) if bus is not None else None
            raw = getattr(gs, "gs_usb", None)  # pyusb 的 usb.core.Device
            if raw is None:
                # 假总线/内部结构变了：**不知道**，别乱判掉线
                undecidable = True
                return None
            raw.ctrl_transfer(0xC1, _GS_USB_BREQ_BT_CONST, 0, 0, 40, timeout=_PROBE_TIMEOUT_MS)
            return True
        except Exception as exc:
            error = exc
            return False
        finally:
            self._io_lock.release()
            # ⚠️ 诊断必须在**放锁之后**做：`_link_diag()` 自己会取同一把非可重入
            # 的 `_io_lock`，持锁调用就是死锁（第一代踩过的坑，这里的再现）。
            # 用 if/else 而不是 except 分支里的语句，就是为了保证顺序。
            if error is not None:
                self._probe_fail_count += 1
                if self._probe_fail_count <= 3 or self._probe_fail_count % 20 == 0:
                    diag_log(
                        "PROBE_FAIL n=%s err=%r link=%s",
                        self._probe_fail_count,
                        error,
                        self._link_diag(),
                    )
            _ = undecidable

    def _maybe_probe(self) -> None:
        """静默超过 :data:`_PROBE_AFTER_S` 时按 :data:`_PROBE_INTERVAL_S` 探活。

        探活失败 = 一次设备级 IO 错误；连续 :data:`_LINK_DEAD_AFTER` 次即掉线。

        时序（真机上"拔掉 USB 多久会报警"）：探活失败**每次都计一次连击**
        （`USB adapter disappeared` 在 `FATAL_IO_MESSAGES` 里），所以最坏情况约

            _PROBE_AFTER_S + _LINK_DEAD_AFTER × _PROBE_INTERVAL_S
            = 1.0 + 3 × 0.5 = 约 2.5 秒

        且 `_PROBE_INTERVAL_S` 只是"两次探活的最小间隔"，真实节奏由 RX 空转循环
        的 5 ms sleep 决定，实际观测更快（约 1~1.5 秒）。
        ⚠️ **不要为了"更快"把 `_LINK_DEAD_AFTER` 调到 1**：总线一时抖动就该继续探，
        误判掉线会把后面的指令全拒掉（用户得拔插重连才能恢复）。
        """
        sil = self.seconds_since_rx()
        if sil is None:
            sil = self.seconds_since_open()
        if sil is None or sil < _PROBE_AFTER_S:
            return
        now = time.monotonic()
        if (now - self._last_probe_mono) < _PROBE_INTERVAL_S:
            return
        self._last_probe_mono = now
        alive = self._probe_alive()
        if alive is not False:  # True 或 None（不知道）都放过，不累计掉线连击
            self._note_io_ok()
            return
        if not self._health.dead:
            self._note_io_error(
                can.CanOperationError("USB adapter disappeared (probe failed)"),
                "PROBE",
            )

    # ---- listener ----

    def add_listener(self, callback: Listener) -> None:
        if not callable(callback):
            raise TypeError("callback 须为可调用对象")
        with self._listeners_lock:
            self._listeners.append(callback)

    def add_log_listener(self, callback: LogListener) -> None:
        if not callable(callback):
            raise TypeError("callback 须为可调用对象")
        with self._listeners_lock:
            self._log_listeners.append(callback)

    def remove_listener(self, callback: Listener) -> None:
        """注销状态 listener（幂等）。探测/向导用完必须摘，否则永久监听。"""
        with self._listeners_lock:
            try:
                self._listeners.remove(callback)  # type: ignore[arg-type]
            except ValueError:
                pass

    def remove_log_listener(self, callback: LogListener) -> None:
        """注销 TX/RX 日志 listener（幂等）。"""
        with self._listeners_lock:
            try:
                self._log_listeners.remove(callback)  # type: ignore[arg-type]
            except ValueError:
                pass

    def _notify_listeners(self, arb_id: int, data: bytes) -> None:
        with self._listeners_lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(arb_id, data)
            except Exception:
                # 单个 listener 崩了不能带走收包线程
                logger.exception("CanBus listener 异常，已忽略")

    def _notify_log_listeners(self, direction: str, arb_id: int, data: bytes) -> None:
        with self._listeners_lock:
            listeners = list(self._log_listeners)
        for cb in listeners:
            try:
                cb(direction, arb_id, data)
            except Exception:
                logger.exception("CanBus log_listener 异常，已忽略")

    # ---- 生命周期 ----

    def open(self, adapter: str, bitrate: int = 1_000_000) -> None:
        """打开 gs_usb 适配器并启动收发线程。失败时异常上抛、`is_open` 保持 False。

        ``adapter`` 是下拉框里的**条目文本**（形如 ``gs_usb#0 CANable gs_usb (bus1 addr5)``），
        也接受裸序号 ``0`` / ``"0"``（见 :func:`wormcontrol.link.gs_usb.parse_gs_usb_index`）。

        参数名从 ``port`` 改成 ``adapter``：这里已经没有"端口"这个概念了
        （candleLight 不枚举成串口），旧调用方按位置传参不会受影响。
        """
        index = parse_gs_usb_index(adapter)
        if self._bus is not None or self._wanted_open:
            self.close()
        self._session_id += 1
        self._port = adapter
        self._bitrate = int(bitrate)
        self._open_mono = None
        self._last_rx_mono = None
        self._last_tx_mono = None
        self._tx_count = self._rx_count = 0
        self._tx_err_count = self._rx_err_count = 0
        self._recv_none_count = self._recv_ok_count = 0
        self._tx_while_silent = 0
        self._tx_queue_drops = 0
        self._err_frame_count = 0
        self._tx_ms_max = 0.0
        self._tx_ms_avg = 0.0
        self._tx_slow_count = 0
        self._tx_stall_count = 0
        self._tx_timeouts = 0
        self._tx_lock_timeouts = 0
        self._estop_count = 0
        self._estop_late = 0
        self._estop_latency_max_ms = 0.0
        self._last_backpressure_mono = 0.0
        self._last_error_register = None
        self._health.reset()
        self._last_probe_mono = 0.0
        self._probe_fail_count = 0
        self._silence_ladder_hit.clear()
        self._was_silent = False
        with self._ring_lock:
            self._ring_tx.clear()
            self._ring_rx.clear()
        self._tx_queue.reset()
        # candleLight(gs_usb)：后端自己 reset → 设 BTR → START，**没有 slcan 的
        # C/S8/O 握手，也没有要等的 2 秒 CDC 枚举**（那个 sleep_after_open 已随
        # slcan 一起删除；要跑老固件的 slcan 版本请看 host/）。
        #
        # ⚠️ `channel` 必须传：**python-can 4.6.1 的 `GsUsbBus.__init__` 把它放在
        # 第一个位置参数**（`(channel, bitrate=..., index=None, bus=None, address=None)`），
        # 官方文档里那种 `can.Bus(interface="gs_usb", index=0, bitrate=…)` 写法只适用于
        # 更新版本（main 分支已把它改成 `channel: Channel` 且可省略）——
        # 在 4.6.1 上漏了 channel 会得到 `TypeError: GsUsbBus.__init__() missing 1
        # required positional argument: 'channel'`。这里把选中条目的原文当 channel 传：
        # 传了 index 时它不参与选设备，只进 `channel_info` 与错误文案（对用户更好读）。
        self._assert_device_present(index)
        self._bus = can.Bus(
            interface="gs_usb",
            channel=adapter,
            index=index,
            bitrate=int(bitrate),
        )
        write_timeout = self._apply_write_timeout(self._bus)
        self._wanted_open = True
        self._open_mono = time.monotonic()
        self._tx_pause.clear()
        self._last_stats_mono = time.monotonic()
        self._start_tx_thread()
        self._start_rx_thread()
        diag_log(
            "======== SESSION %s OPEN adapter=%r index=%s bitrate=%s tx_interval=%.3f "
            "usb_write_timeout_ms=%s pycan=gs_usb ========",
            self._session_id,
            adapter,
            index,
            bitrate,
            self._tx_min_interval,
            write_timeout,
        )
        diag_log("OPEN_LINK %s", self._link_diag())

    def _assert_device_present(self, index: int) -> None:
        """开之前确认这个序号真的还有设备、且 USB 后端可用。

        只做**友好的前置判定**：`usb` 层不可用时（或枚举读不出来）直接放过，
        让 python-can 自己去抛 —— 我们绝不能在缺少信息时凭空拒绝连接。

        检查顺序有意为之：**先**验证序号（选择问题，用户能自己改），**后**验证
        USB 后端（环境问题）。反过来会让"选了台不存在的设备"变成一句不相干的
        libusb 提示。
        """
        if not gs_usb_available():
            return
        devices: list[object] = []
        try:
            devices = list(list_gs_usb_devices())
        except Exception:
            devices = []
        if devices and index >= len(devices):
            raise GsUsbSelectionError(
                f"适配器 #{index} 不存在：当前只发现 {len(devices)} 台 gs_usb 设备。"
                "请拔插 CANable 后点「刷新」重新选择。"
            )
        # 没有 libusb 后端时 pyusb 抛的是英文 "No backend available"，
        # 直接冒到界面上用户看不懂（真机第一次跑最容易踩）。这里提前换成能照做的中文。
        # 注意：能走到这里说明 `gs_usb_available()` 已经是 True，所以下面这一探
        # 只可能是"模块在、后端也真的在"（那时 find 不会抛），保留它是为了兜住
        # "import 之后后端才坏掉"这种竞态。
        try:
            import usb.core

            usb.core.find(find_all=True)
        except Exception as exc:
            if "backend" in str(exc).lower() or "NoBackend" in type(exc).__name__:
                from wormcontrol.link.libusb import INSTALL_HINT

                raise RuntimeError(
                    f"找不到 USB 后端（libusb）：{INSTALL_HINT}，然后重启本程序。"
                ) from exc

    def close(self) -> None:
        """停线程、`bus.shutdown()`（gs_usb：stop 控制器 + 释放 USB）。可重复调用。"""
        was = self._wanted_open
        sid = self._session_id
        self._wanted_open = False
        self._stop_tx_thread()
        self._stop_rx_thread()
        with self._io_lock:
            bus = self._bus
            self._bus = None
        if bus is None:
            if was:
                diag_log(
                    "CLOSE session=%s (already empty) stats=%s",
                    sid,
                    self.snapshot_stats(),
                )
            return
        try:
            bus.shutdown()
        except Exception:
            # 设备已经拔掉的时候 shutdown 也会抛；我们只要尽力关掉
            pass
        self._open_mono = None
        diag_log("CLOSE session=%s stats=%s", sid, self.snapshot_stats())
        self.dump_rings("CLOSE")
        diag_log("======== SESSION %s END ========", sid)

    def recover(self) -> bool:
        """已废弃：不再关开设备。保留空实现以免旧调用把灯闪成循环。"""
        diag_log("RECOVER_SKIPPED stats=%s", self.snapshot_stats())
        logger.info("CanBus.recover 已拆除，忽略重绑请求")
        return False

    # ---- 发送 ----

    def send(
        self,
        arbitration_id: int,
        data: bytes,
        is_extended: bool = False,
        *,
        priority: TxPriority = "control",
    ) -> None:
        """入队发送；由 TX 线程匀速写出。``priority``: estop > control > keep。

        **校验顺序与第一代一致**（测试锁死）：类型 → 长度 → 是否 open。
        即关闭状态下发超长数据抛的是 ``ValueError`` 而不是 ``CanBusNotOpenError``。

        注意：``link_dead`` 之后本方法**仍然正常入队、不抛异常**——真正"拒发"
        发生在总线上（``_tx_pause`` 让 TX 线程不出队），提示由 UI/Hub 层做。
        """
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError(f"data 须为 bytes，收到 {type(data).__name__}")
        if len(data) > 8:
            raise ValueError(f"CAN 数据长度不能超过 8 字节，当前为 {len(data)}")
        if not self._wanted_open:
            raise CanBusNotOpenError("CanBus 未打开，请先调用 open(port, bitrate)")
        prio = _with_estop_priority(priority)
        if prio == "estop":
            # 记下入队时刻，等它真的写出去时算"急停延迟"（见 _note_estop_written）
            self._estop_enqueued_mono = time.monotonic()
        accepted = self._tx_queue.queue(
            arbitration_id,
            bytes(data),
            is_extended,
            priority=prio,
        )
        if not accepted:
            # 被 estop 顶掉也计一次队列丢弃（与第一代同源计数器）
            self._tx_queue_drops += 1

    def flush_tx(self, timeout_s: float = 1.0) -> bool:
        """等到队列清空**且**在途那一帧真正写完为止。超时返回 False。

        旧实现只看队列长度：帧被 TX 线程弹出、还在匀速间隔里睡或还在抢
        ``_io_lock`` 时就算"空"，于是调用方（含测试与断开流程）会在帧上线前
        就往下走，表现为"偶发漏帧"。
        """
        if self._tx_queue.wait_empty(timeout_s):
            return True
        diag_log(
            "FLUSH_TX timeout q=%s inflight=%s stats=%s",
            len(self._tx_queue),
            self._tx_queue.inflight,
            self.snapshot_stats(),
        )
        return False

    def _clear_tx_queue(self, *, keep_estop: bool) -> None:
        """清空 TX 队列（``keep_estop=True`` 保留急停帧）。当前仓库无调用方，保留 API。"""
        self._tx_queue_drops += self._tx_queue.clear(keep_estop=keep_estop)

    @staticmethod
    def _tx_same_slot(item: TxItem, arb_id: int, data: bytes) -> bool:
        """槽位判定（保留为公开可测的静态方法；实现见 link.txqueue.same_slot）。"""
        from ..link.txqueue import same_slot

        return same_slot(item, arb_id, data)

    # ---- TX 线程 ----

    def _start_tx_thread(self) -> None:
        self._stop_tx_thread()
        self._tx_stop.clear()
        thread = threading.Thread(target=self._tx_loop, name="CanBus-tx", daemon=True)
        self._tx_thread = thread
        thread.start()
        diag_log("TX_THREAD start id=%s", thread.ident)

    def _stop_tx_thread(self) -> None:
        self._tx_stop.set()
        self._tx_queue.wake()
        thread = self._tx_thread
        self._tx_thread = None
        if thread is None or thread is threading.current_thread():
            return
        thread.join(timeout=2.0)
        if thread.is_alive():
            logger.warning("CanBus 发送线程在 close 后仍未退出")
            diag_log("TX_THREAD join_timeout")
        else:
            diag_log("TX_THREAD stopped")

    def _paused(self) -> bool:
        """是否该停止出队发送：暂停（掉线/关闭中）或已经不在打开状态。"""
        return self._tx_pause.is_set() or not self._wanted_open

    def _tx_loop(self) -> None:
        """匀速发送循环：相邻两次真正写出之间至少 ``_tx_min_interval``。"""
        diag_log("TX_LOOP enter interval=%.3f", self._tx_min_interval)
        queue = self._tx_queue
        cond = queue.condition
        last_send = 0.0
        while not self._tx_stop.is_set():
            if self._paused():
                with cond:
                    cond.wait(timeout=0.05)
                continue
            with cond:
                while not queue.heap and not self._tx_stop.is_set():
                    cond.wait(timeout=0.05)
                    if self._paused():
                        break
                if self._tx_stop.is_set() or self._paused() or not queue.heap:
                    continue
                item = queue.next_item()
            if item is None:  # pragma: no cover - 上面的 heap 判空已挡住
                continue
            try:
                wait = self._tx_min_interval - (time.monotonic() - last_send)
                if wait > 0:
                    time.sleep(wait + _PACE_EPSILON_S)
                if self._paused():
                    # 暂停/关闭时把帧塞回（按原 rank/seq 归位，estop 依旧优先）
                    queue.requeue(item)
                    continue
                try:
                    written = self._wire_send(
                        item.arb_id,
                        item.data,
                        item.is_extended,
                        is_estop=(item.priority == "estop"),
                    )
                    if not written:
                        # 连锁都没抢到：急停**必须**重排（下一拍再试），普通帧丢掉。
                        # 正常情况等锁上限只有 150/500 ms，抢不到说明链路已经很糟。
                        if item.priority == "estop":
                            queue.requeue(item)
                        continue
                    last_send = time.monotonic()
                except CanBusNotOpenError:
                    # 总线被摘走 → 线程退出（帧丢弃是正确行为）
                    break
                except Exception:
                    # 写失败不重试：帧丢失，_classify_tx_error 里已记日志/判活
                    logger.exception("CanBus TX 写出失败 arb=0x%X", item.arb_id)
            finally:
                queue.complete()
        diag_log("TX_LOOP exit")

    def _apply_write_timeout(self, bus: object) -> Optional[int]:
        """把 pyusb 的单次写超时从默认 1000 ms 压到 :data:`USB_WRITE_TIMEOUT_MS`。

        为什么必须动它：python-can 的 ``GsUsbBus.send`` 调 ``gs_usb.send`` →
        pyusb ``Device.write``，**不传 timeout**，于是用 pyusb 的
        ``default_timeout``（1000 ms）。总线没 ACK / 设备 FIFO 满时，这一帧就会把
        TX 线程按在 write 里整整一秒 —— 排在后面的急停也一起被拖住。

        250 ms 对一帧（1 Mbps、8 字节，约 0.1 ms 线时间 + USB 往返）是极宽松的上限，
        正常情况永远碰不到；一旦碰到，说明设备真的在回压，那么"快速失败 + 明确告知"
        远好于"卡住一秒然后照样失败"。

        拿不到内部对象（假总线 / 后端换了）时返回 ``None``，不影响任何功能。
        """
        gs = getattr(bus, "gs_usb", None)
        raw = getattr(gs, "gs_usb", None)
        if raw is None or not hasattr(raw, "default_timeout"):
            return None
        try:
            raw.default_timeout = int(USB_WRITE_TIMEOUT_MS)
            return int(getattr(raw, "default_timeout", USB_WRITE_TIMEOUT_MS))
        except Exception:  # pragma: no cover - 只读属性/后端差异
            return None

    def _is_tx_timeout(self, exc: BaseException) -> bool:
        """这次写失败是"设备忙/超时"还是"设备没了"？

        判据顺序：类型名（pyusb 的 ``USBTimeoutError``）→ 文案（python-can 把写失败
        统一包成 ``The message could not be sent``）→ 异常链里的 timeout 字样。
        """
        chain: list[BaseException] = []
        cur: Optional[BaseException] = exc
        for _ in range(5):
            if cur is None or any(cur is item for item in chain):
                break
            chain.append(cur)
            cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
        for item in chain:
            name = type(item).__name__.lower()
            text = str(item).lower()
            if "timeout" in name or "timeout" in text or "timed out" in text:
                return True
            if "could not be sent" in text:
                return True
        return False

    def _note_tx_backpressure(self, elapsed_ms: float, *, timeout: bool) -> None:
        """记录一次"设备回压"（写慢或写超时）。**不判掉线**，只观测 + 提示。

        ⚠️ **调用方必须保证此刻没有持有 ``_io_lock``**：本方法会调 ``_link_diag()``，
        而后者自己要取那把非可重入的锁。持锁调用 = 立刻自死锁（施工时踩过）。
        """
        self._last_backpressure_mono = time.monotonic()
        if timeout:
            self._tx_timeouts += 1
        if elapsed_ms > TX_SLOW_MS:
            self._tx_slow_count += 1
        if elapsed_ms > TX_STALL_MS:
            self._tx_stall_count += 1
        diag_log(
            "TX_BACKPRESSURE timeout=%s send_ms=%.1f slow=%s stall=%s timeouts=%s link=%s",
            timeout,
            elapsed_ms,
            self._tx_slow_count,
            self._tx_stall_count,
            self._tx_timeouts,
            self._link_diag(),
        )

    def tx_backpressure(self) -> Optional[str]:
        """设备是否在回压？返回一句能给用户看的中文，没有则 ``None``。"""
        if self._tx_stall_count or self._tx_timeouts:
            return (
                f"总线发送受阻（写超时 {self._tx_timeouts} 次 / 卡顿 {self._tx_stall_count} 次，"
                f"最长 {self._tx_ms_max:.0f} ms）：多半是总线上没人应答（强电没上 / 120Ω / "
                "CANH-CANL）或 BUS-OFF；设备本身还在"
            )
        if self._tx_slow_count:
            return f"发送偏慢（{self._tx_slow_count} 帧 > {TX_SLOW_MS:.0f} ms，最长 {self._tx_ms_max:.0f} ms）"
        return None

    def _wire_send(
        self,
        arbitration_id: int,
        payload: bytes,
        is_extended: bool,
        *,
        is_estop: bool = False,
    ) -> bool:
        """把一帧真正写进适配器（唯一持有 ``_io_lock`` 写总线的地方）。

        返回 ``True`` 表示真的写出去了；``False`` 表示**连锁都没抢到**（链路已经
        很不正常，调用方据此决定重排还是丢弃）。写失败抛异常，由 TX 线程统一处理。

        凡是跨"USB 写"的等待都有上限：锁用 ``acquire(timeout=…)``，写用 pyusb 的
        ``default_timeout``（见 :meth:`_apply_write_timeout`）。**这里不允许出现
        无限等待** —— 急停帧排在同一个 TX 线程后面，等多久它就晚多久。
        """
        msg = can.Message(
            arbitration_id=arbitration_id,
            data=payload,
            is_extended_id=is_extended,
            is_rx=False,
        )
        lock_timeout = _IO_LOCK_TIMEOUT_ESTOP_S if is_estop else _IO_LOCK_TIMEOUT_S
        if not self._io_lock.acquire(timeout=lock_timeout):
            self._tx_lock_timeouts += 1
            diag_log(
                "TX_LOCK_TIMEOUT estop=%s wait>%.0fms arb=0x%03X n=%s",
                is_estop,
                lock_timeout * 1000.0,
                arbitration_id,
                self._tx_lock_timeouts,
            )
            return False
        t0 = time.monotonic()
        io_error: Optional[BaseException] = None
        write_ms = 0.0
        try:
            if self._bus is None:
                raise CanBusNotOpenError("CanBus 未打开，请先调用 open(port, bitrate)")
            try:
                self._bus.send(msg)
            except Exception as exc:
                self._tx_err_count += 1
                io_error = exc
                raise
            write_ms = (time.monotonic() - t0) * 1000.0
            self._tx_count += 1
            self._last_tx_mono = time.monotonic()
            self._tx_ms_max = max(self._tx_ms_max, write_ms)
            # EWMA：只看最近几十帧的典型耗时，不被一次尖峰带偏
            self._tx_ms_avg = (
                write_ms if self._tx_ms_avg <= 0 else self._tx_ms_avg * 0.9 + write_ms * 0.1
            )
            if is_estop:
                self._note_estop_written()
            self._note_io_ok()
        finally:
            self._io_lock.release()
            # ⚠️ 下面两件事**必须在放锁之后**做：它们都会调 `_link_diag()`，
            # 而 `_link_diag()` 自己要取同一把**非可重入**的 `_io_lock`。
            # 持锁调用会立刻自死锁（这次施工时真的踩了一次，由 faulthandler 抓到）。
            if io_error is None and write_ms > TX_SLOW_MS:
                self._note_tx_backpressure(write_ms, timeout=False)
            if io_error is not None:
                self._classify_tx_error(io_error, arbitration_id, payload)
        if io_error is not None:
            raise io_error
        sil = self.seconds_since_rx()
        self._ring_push_tx(arbitration_id, payload, write_ms, sil)
        if sil is not None and sil >= 0.5:
            self._tx_while_silent += 1
            if self._tx_while_silent in (1, 5, 20) or self._tx_while_silent % 50 == 0:
                diag_log(
                    "TX_WHILE_SILENT n=%s sil=%.2f arb=0x%03X data=%s send_ms=%.2f",
                    self._tx_while_silent,
                    sil,
                    arbitration_id,
                    payload.hex(),
                    write_ms,
                )
        self._check_silence_ladder()
        # TX 只进日志 listener，**不进状态 listener**：写 ID 只能等电机那一帧 ACK，
        # 不能等本机 TX 回灌（否则会把"发出去"误判成"电机应答了"）。
        self._notify_log_listeners("TX", arbitration_id, payload)
        self._maybe_log_stats()
        return True

    def _note_estop_written(self) -> None:
        """急停真正写出去时，算一下它从入队到上线等了多久。"""
        self._estop_count += 1
        started = self._estop_enqueued_mono
        if started is None:
            return
        self._estop_enqueued_mono = None
        latency_ms = (time.monotonic() - started) * 1000.0
        self._estop_latency_max_ms = max(self._estop_latency_max_ms, latency_ms)
        if latency_ms > _ESTOP_LATE_MS:
            self._estop_late += 1
            diag_log(
                "ESTOP_LATE latency_ms=%.0f late=%s max=%.0f",
                latency_ms,
                self._estop_late,
                self._estop_latency_max_ms,
            )

    def _classify_tx_error(
        self, exc: BaseException, arbitration_id: int, payload: bytes
    ) -> None:
        """TX 写失败：区分"设备忙"与"设备没了"，但**都计入掉线连击**。

        为什么不把"探活成功"当成"没事"：

        - 现场最常见的"发不出去"其实是**总线没 ACK**（强电没上 / 120R / 接反）。
          那种情况下 gs_usb 的 bulk 写通常是**成功**的（设备收进 FIFO，由 CAN 控制器
          报 ACK 错误帧）—— 所以"写失败"本身就已经是更严重的信号；
        - 真正"设备活着但发送通路坏了"（bulk 端点 stall、USB 半死）时，只读探活
          （control 传输）**照样成功**。若因此不计数，就会永远判不出掉线。
        - 因此这里：**探活只用来补充诊断信息与回压计数，不改变掉线判据。**
          连续 3 次写失败仍然判掉线（与第二代现场验证过的行为一致）。
        """
        elapsed_ms = 0.0
        timed_out = self._is_tx_timeout(exc)
        if timed_out:
            self._note_tx_backpressure(elapsed_ms, timeout=True)
            alive = self._probe_alive()
            diag_log(
                "TX_TIMEOUT arb=0x%03X data=%s err=%r probe_alive=%r "
                "→ %s（仍计入掉线连击）",
                arbitration_id,
                payload.hex(),
                exc,
                alive,
                "设备还在，属发送通路受阻" if alive is True else "探活也没通过",
            )
        diag_log(
            "TX_ERR arb=0x%03X data=%s err=%r n=%s link=%s",
            arbitration_id,
            payload.hex(),
            exc,
            self._tx_err_count,
            self._link_diag(),
        )
        self._note_io_error(exc, "TX")

    # ---- RX 线程 ----

    def _start_rx_thread(self) -> None:
        self._stop_rx_thread()
        self._rx_stop.clear()
        thread = threading.Thread(target=self._rx_loop, name="CanBus-rx", daemon=True)
        self._rx_thread = thread
        thread.start()
        diag_log("RX_THREAD start id=%s", thread.ident)

    def _stop_rx_thread(self) -> None:
        self._rx_stop.set()
        thread = self._rx_thread
        self._rx_thread = None
        if thread is None or thread is threading.current_thread():
            return
        thread.join(timeout=2.0)
        if thread.is_alive():
            logger.warning("CanBus 收包线程在 close 后仍未退出")
            diag_log("RX_THREAD join_timeout")
        else:
            diag_log("RX_THREAD stopped")

    def _rx_loop(self) -> None:
        """收包循环：``recv(timeout=0.01)`` 一次只占锁一帧，空转睡 5 ms。

        三条特殊分支（都是 gs_usb 才有的）：

        1. **错误帧** → 只记 ``BUS_ERR`` + 日志 listener，**绝不**派发给状态 listener；
        2. **发送失败回执**（``is_rx=False``）→ 同样只记日志，不当成电机应答；
        3. **静默** → 周期性探活（:meth:`_maybe_probe`），这是"设备被拔掉"唯一的信号来源。
        """
        diag_log("RX_LOOP enter")
        none_streak = 0
        while not self._rx_stop.is_set():
            if self._bus is None or not self._wanted_open:
                break
            try:
                with self._io_lock:
                    bus = self._bus
                    if bus is None:
                        break
                    msg = bus.recv(timeout=0.01)
            except Exception as exc:
                self._rx_err_count += 1
                if self._rx_stop.is_set() or self._bus is None:
                    # 关闭过程中摘总线引发的异常不算故障
                    break
                # 此处已释放 _io_lock（在 with 之外），_link_diag() 不会重入
                self._note_io_error(exc, "RX")
                logger.exception("CanBus 收包异常，继续循环")
                diag_log(
                    "RX_ERR n=%s err=%r link=%s",
                    self._rx_err_count,
                    exc,
                    self._link_diag(),
                )
                time.sleep(0.05)
                continue
            if msg is None:
                self._recv_none_count += 1
                none_streak += 1
                if none_streak in (200, 500) or none_streak % 2000 == 0:
                    diag_log(
                        "RECV_NONE_STREAK n=%s stats=%s",
                        none_streak,
                        self.snapshot_stats(),
                    )
                self._check_silence_ladder()
                self._maybe_probe()
                time.sleep(0.005)
                continue
            none_streak = 0
            self._recv_ok_count += 1
            data = bytes(msg.data) if msg.data is not None else b""
            arb_id = msg.arbitration_id

            # ① 错误帧：`can_id` 带 CAN_ERR_FLAG，arb 被掩成 0（只剩下错误类别位）。
            #    它是总线出问题的**唯一**线索（gs_usb 没有 slcan 的 E 查询），
            #    但**绝不能**派发给状态 listener —— 达妙 MIT 解析器会把 arb=0
            #    当成一帧反馈、解出假角度（README「寄存器 ACK 被当反馈」同源）。
            #
            #    判据必须用 `msg.is_error_frame`：python-can 暴露的 arbitration_id
            #    已经把 CAN_ERR_FLAG 掩掉了，`is_error_frame(arb)` 在真后端上恒为 False。
            #    第二个条件只是兜底（万一某个后端没填 is_error_frame）。
            if getattr(msg, "is_error_frame", False) or is_error_frame(arb_id):
                # 传 arb_id 就够：过了上面的判据，剩下的位就是错误类别位。
                desc = describe_error_frame(arb_id) or "总线错误（未识别类别）"
                self._err_frame_count += 1
                self._last_error_register = desc
                # 错误帧也是"总线在动"：刷新 last_rx，避免我们自己的静默阶梯
                # 把"适配器正在报总线错"误当成"整线没动静"。
                self._last_rx_mono = time.monotonic()
                self._rx_count += 1
                self._ring_push_rx(arb_id, data)
                diag_log(
                    "BUS_ERR n=%s desc=%s stats=%s",
                    self._err_frame_count,
                    desc,
                    self._safe_stats(),
                )
                self._notify_log_listeners("RX", arb_id, data)
                self._maybe_log_stats()
                continue

            # ② 发送失败回执（gs_usb 只在**发失败**时回帧，is_rx=False）：
            #    它不是"电机说话"，同样不能进状态 listener（否则写 ID 会假成功）。
            if getattr(msg, "is_rx", True) is False:
                self._tx_err_count += 1
                diag_log(
                    "TX_ECHO_ERR arb=0x%03X data=%s n=%s stats=%s",
                    arb_id,
                    data.hex(),
                    self._tx_err_count,
                    self._safe_stats(),
                )
                self._notify_log_listeners("RX", arb_id, data)
                continue

            now = time.monotonic()
            prev_sil = None if self._last_rx_mono is None else (now - self._last_rx_mono)
            self._last_rx_mono = now
            self._rx_count += 1
            self._ring_push_rx(arb_id, data)
            if prev_sil is not None and prev_sil >= 0.5:
                diag_log(
                    "RX_RESUME after_silence=%.3f arb=0x%03X data=%s "
                    "tx_while_silent=%s stats=%s",
                    prev_sil,
                    arb_id,
                    data.hex(),
                    self._tx_while_silent,
                    self.snapshot_stats(),
                )
                self.dump_rings("RX_RESUME")
                self._silence_ladder_hit.clear()
                self._tx_while_silent = 0
                self._was_silent = False
            self._notify_listeners(arb_id, data)
            self._notify_log_listeners("RX", arb_id, data)
            self._maybe_log_stats()
            # 注意：RX 成功**不**调 _note_io_ok()。只有 TX 成功才清零致命连击
            # （第一代的 quirk，保留：RX 报错时连击由 TX 侧恢复来打破）。
        diag_log("RX_LOOP exit wanted_open=%s", self._wanted_open)

    # ---- 适配器错误线索（gs_usb 没有 slcan 的 ``E`` 查询） ----

    def request_error_dump(self) -> None:
        """**空实现**：gs_usb 没有 slcan 的 ``E`` 命令可查。

        保留这个方法只为兼容调用方（``host2/motor_hub.py`` 用
        ``getattr(bus, "request_error_dump", None)`` 探测后调用）。错误线索改由
        **错误帧**被动获得：见 :meth:`_rx_loop` 里的 ``BUS_ERR`` 分支与
        :meth:`last_error_register`。

        这里**不**去读 ``GS_USB_BREQ_GET_STATE``：那要摸 python-can 内部对象，
        第一版不做（计划 §4.3.2 标为可选后续项）。写一行日志，免得将来
        有人看着"调了没反应"以为是 bug。
        """
        diag_log("E_QUERY skipped (gs_usb has no error-register command)")

    def last_error_register(self) -> Optional[str]:
        """最近一帧**错误帧**的中文说明（没出现过总线错误返回 ``None``）。

        名字沿用 slcan 时代的 ``last_error_register``：冻结的是**名字与用法**
        （``motor_hub`` 把返回值拼进状态栏），不是"寄存器"这个实现细节。
        """
        return self._last_error_register

    @property
    def error_frame_count(self) -> int:
        """真正收到的错误帧总数（来自 gs_usb 的 ``is_error_frame``）。

        为什么要有它：诊断页「听 N 秒总线」早先靠"仲裁 ID 小于 0x100 就是错误帧"
        猜，可达妙用 ESC_ID(8/9) 当命令 ID、MST_ID(24/25) 当反馈 ID，全都低于
        0x100 —— 于是两秒里几百帧正常反馈被数成"错误帧"（真机 2026-10-23 现场：
        提示"错误帧 300 多个"，而这里其实是 0）。数真值，不猜。
        """
        return int(self._err_frame_count)

    # ---- 静默阶梯 / 环形缓冲 / 诊断 ----

    def snapshot_stats(self) -> dict[str, object]:
        """统计快照（键名与第一代逐字一致，UI/Hub/诊断脚本都按名字读）。

        ⚠️ **键名是冻结契约**：`err_reg` / `"serial"` 这些名字在 slcan 时代定下，
        现在内容换成 gs_usb 的说法（`err_reg` = 最近错误帧说明、`"serial"` = 链路
        诊断字典），**但键名一个都不能删**，否则 UI/Hub/诊断脚本会取不到值。
        """
        rx_alive = self._rx_thread is not None and self._rx_thread.is_alive()
        tx_alive = self._tx_thread is not None and self._tx_thread.is_alive()
        with self._tx_wake:
            qlen = len(self._tx_heap)
        return {
            "session": self._session_id,
            "port": self._port,
            "backend": "gs_usb",            "tx": self._tx_count,
            "rx": self._rx_count,
            "tx_err": self._tx_err_count,
            "rx_err": self._rx_err_count,
            "err_frame": self._err_frame_count,
            "recv_none": self._recv_none_count,
            "recv_ok": self._recv_ok_count,
            "tx_while_silent": self._tx_while_silent,
            "tx_q": qlen,
            "tx_q_drops": self._tx_queue_drops,
            # 被同槽的新帧顶掉、从没写上总线的帧数（含被急停挡下的）。入队比写出快时它会持续增长，
            # 而 tx_q_drops 只数被急停挡下的那几帧：判断“总线跟不上”要看这一项。
            "tx_q_replaced": self._tx_queue.drops,
            # —— 总线级时序（第三代新增；诊断页与状态栏读这些）——
            "tx_ms_avg": round(self._tx_ms_avg, 3),
            "tx_ms_max": round(self._tx_ms_max, 3),
            "tx_slow": self._tx_slow_count,
            "tx_stall": self._tx_stall_count,
            "tx_timeouts": self._tx_timeouts,
            "tx_lock_timeouts": self._tx_lock_timeouts,
            "usb_write_timeout_ms": USB_WRITE_TIMEOUT_MS,
            "estop_count": self._estop_count,
            "estop_late": self._estop_late,
            "estop_latency_ms_max": round(self._estop_latency_max_ms, 1),
            "backpressure": self.tx_backpressure(),
            "err_reg": self._last_error_register,
            "link_dead": self.link_dead,
            "link_dead_reason": self.link_dead_reason(),
            "probe_fail": self._probe_fail_count,
            "silence_s": self.seconds_since_rx(),
            "since_open_s": self.seconds_since_open(),
            "since_tx_s": self.seconds_since_tx(),
            "wanted_open": self._wanted_open,
            "bus_alive": self._bus is not None,
            "rx_thread_alive": rx_alive,
            "tx_thread_alive": tx_alive,
            # 名字保留（冻结契约），内容是 gs_usb 链路诊断
            "serial": self._link_diag(),
        }

    def _safe_stats(self) -> object:
        """诊断路径专用：快照出错（设备正被拔等）也不能带走收包线程。"""
        try:
            return self.snapshot_stats()
        except Exception as exc:  # pragma: no cover - 极端竞态
            return f"<stats failed: {exc!r}>"

    def dump_rings(self, tag: str) -> None:
        """把 TX/RX 环形缓冲逐行写进诊断日志（关连接、静默后恢复、1s/3s 静默档）。"""
        with self._ring_lock:
            txs = list(self._ring_tx)
            rxs = list(self._ring_rx)
        diag_log("%s RING_TX n=%s", tag, len(txs))
        for line in txs:
            diag_log("%s   %s", tag, line)
        diag_log("%s RING_RX n=%s", tag, len(rxs))
        for line in rxs:
            diag_log("%s   %s", tag, line)

    def note_hub_burst(self, frames: list[tuple[str, str, int, bytes]]) -> None:
        """Hub 每拍实际发帧后调用；只有整线静默 ≥1s 才记一行（否则日志刷爆）。"""
        if not frames:
            return
        sil = self.seconds_since_rx()
        if sil is None or sil < 1.0:
            return
        arbs = ",".join(f"0x{a:03X}/{k}" for _, k, a, _ in frames)
        diag_log(
            "TICK_BURST_DETAIL n=%s silence=%.3f arbs=[%s] stats=%s",
            len(frames),
            sil,
            arbs,
            self.snapshot_stats(),
        )

    def _check_silence_ladder(self) -> None:
        """静默阶梯：0.5/1/2/3/4/5 s 每档只报一次，收到帧（RX_RESUME）才复位。"""
        sil = self.seconds_since_rx()
        if sil is None or sil < 0.5:
            return
        self._was_silent = True
        for thr in _SILENCE_LADDER_S:
            if sil >= thr and thr not in self._silence_ladder_hit:
                self._silence_ladder_hit.add(thr)
                diag_log(
                    "SILENCE_WARN thr=%.1fs actual=%.3f stats=%s",
                    thr,
                    sil,
                    self.snapshot_stats(),
                )
                if thr in _SILENCE_DUMP_S:
                    self.dump_rings(f"SILENCE_{thr:g}")

    def _ring_push_tx(
        self,
        arb: int,
        data: bytes,
        send_ms: float,
        sil: Optional[float],
    ) -> None:
        line = (
            f"t={time.monotonic():.3f} TX arb=0x{arb:03X} data={data.hex()} "
            f"send_ms={send_ms:.2f} sil={sil if sil is not None else -1:.3f}"
        )
        with self._ring_lock:
            self._ring_tx.append(line)

    def _ring_push_rx(self, arb: int, data: bytes) -> None:
        line = f"t={time.monotonic():.3f} RX arb=0x{arb:03X} data={data.hex()}"
        with self._ring_lock:
            self._ring_rx.append(line)

    def _link_diag(self) -> dict[str, object]:
        """读 gs_usb 链路快照（给 ``diag_log`` 与 ``snapshot_stats()["serial"]`` 用）。

        **调用约束**：调用方不得已持有 ``_io_lock``（本方法自己会取，非可重入）。
        当前所有调用点都在锁外：``open`` / ``close`` / ``RX_ERR`` 分支 / ``PROBE_FAIL`` /
        ``_wire_send`` 的 TX_ERR 分支 / ``_note_io_error`` / ``snapshot_stats()`` 的调用方。

        字段尽量只做 ``getattr`` 读取（不触发 USB I/O），因此即使设备刚被拔掉也不会二次抛错；
        拿不到的一律留空，绝不因为诊断读失败而影响收发。

        有两个字段（``serial_number`` / ``device_capability``）在真硬件上可能**触发
        control 传输**，所以各自单独 try 住；``device_capability`` 通常在 ``open()``
        时已经取过一次并被 ``gs_usb`` 包缓存，正常情况下这里不会再走 USB。
        """
        out: dict[str, object] = {"ok": False, "backend": "gs_usb"}
        with self._io_lock:
            bus = self._bus
            if bus is None:
                out["reason"] = "no_bus"
                return out
            try:
                out["ok"] = True
                out["channel_info"] = getattr(bus, "channel_info", None)
                gs = getattr(bus, "gs_usb", None)
                if gs is None:
                    out["reason"] = "no_gs_usb_attr"
                    return out
                out["usb_bus"] = getattr(gs, "bus", None)
                out["usb_address"] = getattr(gs, "address", None)
                try:
                    out["serial_number"] = gs.serial_number
                except Exception:
                    out["serial_number"] = None
                try:
                    caps = getattr(gs, "device_capability", None)
                    if caps is not None:
                        out["fclk_can"] = getattr(caps, "fclk_can", None)
                        out["feature"] = getattr(caps, "feature", None)
                except Exception:
                    out["fclk_can"] = None
                out["device_flags"] = getattr(gs, "device_flags", None)
            except Exception as exc:
                out["ok"] = False
                out["reason"] = repr(exc)
        return out

    def _maybe_log_stats(self) -> None:
        """周期 STATS：静默（≥1s）时 2 s 一次，正常时 10 s 一次。

        由 TX/RX 两个线程并发调用，不加锁（可能重复打点，属可接受 quirk）。
        """
        now = time.monotonic()
        sil = self.seconds_since_rx()
        interval = 2.0 if (sil is not None and sil >= 1.0) else 10.0
        if (now - self._last_stats_mono) < interval:
            return
        self._last_stats_mono = now
        diag_log("STATS %s", self.snapshot_stats())
