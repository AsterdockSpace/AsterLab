"""TX 队列：优先级堆 + 同槽位合并 + 在途跟踪。

**为什么要有这一层**：slcan 是「一条 USB 串口上跑文本协议」，写太猛会让读侧失步
（真机表现：连上了但 RX 一直是 0）。对策是把 `send()` 变成「入队」，由单独的 TX
线程按最小间隔匀速写出。这里只负责队列本身（优先级、合并、在途标记、flush 条件），
不管串口、不管日志、不开线程——因此可以脱离硬件单测。

两处历史坑必须在合并规则里保留：

1. **同仲裁 ID 合并**：周期控制帧每拍都发，队列里堆 20 条没意义，只保留最新一帧。
   但达妙把「写 MST / 写 ESC / 保存参数」都挤在 ``0x7FF`` 上，**必须**额外按
   ``data[:2]``（ESC ID 低/高字节）区分槽位，否则两颗达妙的寄存器读写会互挤、
   甚至同一颗的「写 MST → 写 ESC」被合并掉（现象是 ID 向导报"写后读回不一致"，
   其实是传输层丢帧）。
2. **estop 不可被顶掉**：``0x80`` 解锁/急停帧若被紧随其后的周期 ``0x81`` 合并且
   覆盖，电机会停在"没解锁"的状态——现场就是"点了解锁不动"。所以已有 estop 占槽
   时，后来的 control/keep 直接丢弃（计入一次 queue drop），旧 estop 留在队列里。

队列判空**不能只看堆**：帧被弹出、还在最小间隔里睡或还在抢串口锁时堆里是空的，
但它还没上线。所以另有 :attr:`TxQueue.inflight` 在途标记，
:meth:`TxQueue.wait_empty` 要求「堆空 **且** 无在途」才算真的发完。
"""

from __future__ import annotations

import heapq
import threading
import time
from dataclasses import dataclass, field
from typing import Literal, Optional

TxPriority = Literal["estop", "control", "keep"]
"""发送优先级：estop（急停/解锁）> control（用户动作）> keep（探活）。"""

PRIO_RANK: dict[str, int] = {"estop": 0, "control": 1, "keep": 2}
"""优先级 → 堆排序主键（越小越先出队）。"""

DEFAULT_PRIORITY: TxPriority = "control"
"""非法/未指定优先级时的退化值（与第一代一致）。"""

MERGE_PREFIX_ARB = 0x7FF
"""达妙寄存器通道：该 ID 下要额外按 ``data[:2]`` 区分槽位。"""

FLUSH_POLL_S = 0.002
"""`wait_empty` 的轮询间隔。"""


def priority_rank(priority: str) -> int:
    """优先级 → 排序主键；未知优先级按 :data:`DEFAULT_PRIORITY` 处理。"""
    return PRIO_RANK.get(priority, PRIO_RANK[DEFAULT_PRIORITY])


@dataclass(order=True)
class TxItem:
    """待发的一帧。

    排序键是 ``(rank, seq)``：``rank`` 决定优先级，``seq`` 是入队时自增的全局序号
    （同优先级 FIFO，不会被堆的任意顺序打乱）。其余字段 ``compare=False``——
    它们不参与比较，字节串之间比大小既慢又没意义。
    """

    rank: int
    seq: int
    arb_id: int = field(compare=False)
    data: bytes = field(compare=False)
    is_extended: bool = field(compare=False)
    priority: str = field(compare=False)

    @classmethod
    def make(
        cls,
        *,
        arbitration_id: int,
        data: bytes,
        is_extended: bool,
        priority: str,
        seq: int,
    ) -> "TxItem":
        return cls(
            rank=priority_rank(priority),
            seq=int(seq),
            arb_id=int(arbitration_id),
            data=bytes(data),
            is_extended=bool(is_extended),
            priority=priority,
        )


def same_slot(item: TxItem, arbitration_id: int, data: bytes) -> bool:
    """两帧是不是同一个「合并槽位」。

    - 仲裁 ID 不同 → 不同槽；
    - ``0x7FF`` → 再比 ``data[:2]``（ESC ID 低/高字节），避免两颗达妙互挤；
    - 其它 ID → 只按仲裁 ID 合并（周期帧只留最新）。
    """
    if item.arb_id != int(arbitration_id):
        return False
    if int(arbitration_id) == MERGE_PREFIX_ARB:
        return bytes(item.data[:2]) == bytes(data[:2])
    return True


class TxQueue:
    """TX 优先级队列（线程安全；锁就是 :attr:`condition` 的内置锁）。

    ``CanBus`` 通过 :attr:`heap` / :attr:`condition` 直接拿到内部对象：TX 线程用
    ``heap`` + ``condition`` 等待/唤醒，与第一代共享同一个 ``_tx_wake`` 语义。
    """

    def __init__(self, *, lock: Optional[threading.Lock] = None) -> None:
        self._lock = lock or threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._heap: list[TxItem] = []
        self._seq = 0
        self._inflight = False
        self._drops = 0

    # ---- 内部对象（与第一代私有属性同名同义，测试直接摸） ----
    @property
    def heap(self) -> list[TxItem]:
        """内部堆（调用方必须持 :attr:`condition`）。"""
        return self._heap

    @property
    def condition(self) -> threading.Condition:
        """内部条件变量（其锁保护 :attr:`heap` 与 :attr:`inflight`）。"""
        return self._condition

    @property
    def lock(self) -> threading.Lock:
        """条件变量背后的锁（`with queue.lock:` 等价于 `with queue.condition:`）。

        必须是**非可重入**锁：TX 线程会在持锁期间等待唤醒，可重入锁会让
        「持锁 → wait」的语义失效。
        """
        return self._lock

    @property
    def inflight(self) -> bool:
        """是否有一帧已出队、还没真正写出去（等间隔 / 抢串口锁 / 正在写）。"""
        return self._inflight

    @property
    def drops(self) -> int:
        """被合并顶掉或被 estop 挡下的帧总数。"""
        return self._drops

    def __len__(self) -> int:
        return len(self._heap)

    # ---- 生产端 ----
    def queue(
        self,
        arbitration_id: int,
        data: bytes,
        is_extended: bool = False,
        *,
        priority: str = DEFAULT_PRIORITY,
    ) -> bool:
        """入队一帧；返回 ``True`` = 已入队，``False`` = 被 estop 挡下（丢弃）。

        调用方负责前置校验（类型/长度/是否 open）与优先级退化。
        """
        with self._condition:
            kept: list[TxItem] = []
            dropped = 0
            blocked_by_estop = False
            for item in self._heap:
                if not same_slot(item, arbitration_id, data):
                    kept.append(item)
                    continue
                if item.priority == "estop" and priority != "estop":
                    # 解锁/急停帧占着槽：新帧直接丢，别把 0x80 顶成 0x81。
                    blocked_by_estop = True
                    kept.append(item)
                    continue
                dropped += 1
            if dropped:
                # 有替换：用堆化代替「弹一条压一条」，保持 O(n)。
                self._drops += dropped
                heapq.heapify(kept)
                self._heap = kept
            else:
                self._heap = kept
            if blocked_by_estop:
                self._drops += 1
                self._condition.notify()
                return False
            self._seq += 1
            heapq.heappush(
                self._heap,
                TxItem.make(
                    arbitration_id=arbitration_id,
                    data=data,
                    is_extended=is_extended,
                    priority=priority,
                    seq=self._seq,
                ),
            )
            self._condition.notify()
            return True

    # ---- 消费端（TX 线程） ----
    def next_item(self) -> Optional[TxItem]:
        """弹出一条优先级最高的帧并置 :attr:`inflight`；空队列返回 ``None``。

        调用方须持 :attr:`condition`。
        """
        if not self._heap:
            return None
        item = heapq.heappop(self._heap)
        self._inflight = True
        return item

    def requeue(self, item: TxItem) -> None:
        """把已出队的帧塞回堆（暂停/关闭时用，按原 rank/seq 归位）。"""
        with self._condition:
            heapq.heappush(self._heap, item)
            self._condition.notify_all()

    def complete(self) -> None:
        """一帧处理完毕（写出、或塞回、或失败丢弃）：清在途并唤醒 flush 等待者。"""
        with self._condition:
            self._inflight = False
            self._condition.notify_all()

    # ---- 维护 ----
    def clear(self, *, keep_estop: bool = False) -> int:
        """清空队列（``keep_estop=True`` 时保留 estop），返回丢弃条数。"""
        with self._condition:
            if keep_estop:
                kept = [item for item in self._heap if item.priority == "estop"]
                dropped = len(self._heap) - len(kept)
                heapq.heapify(kept)
                self._heap = kept
            else:
                dropped = len(self._heap)
                self._heap.clear()
            self._drops += dropped
            self._condition.notify_all()
            return dropped

    def wake(self) -> None:
        """唤醒等待中的 TX 线程（与第一代 `_tx_wake.notify()` 等价）。"""
        with self._condition:
            self._condition.notify()

    def reset(self) -> None:
        """重新 open 时复位：清堆、连击序号归零、清在途标记。"""
        with self._condition:
            self._heap.clear()
            self._seq = 0
            self._inflight = False

    def wait_empty(self, timeout_s: float = 1.0) -> bool:
        """等到「堆空 **且** 无在途帧」；超时返回 ``False``。"""
        deadline = time.monotonic() + float(timeout_s)
        while True:
            with self._condition:
                if not self._heap and not self._inflight:
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(FLUSH_POLL_S)
