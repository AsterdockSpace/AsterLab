"""总线层的**纯数据契约**：驱动申报的一帧长什么样、调度器交给谁。

为什么单独一个文件（与 ``host2`` 的差别）
-----------------------------------------

在第二代里这几个类型和调度器写在同一个模块（``bus_scheduler.py``），于是
``drivers/*`` 不得不 ``import`` 调度器模块本身 —— 依赖方向是"驱动 → 调度"，
反了。第三代的修法是：**类型下沉到总线层**（本文件只依赖 ``dataclasses`` 与
``typing``，谁都可以安全 import），调度器再从总线层取用。

调度器仍然把 ``TxKind`` / ``TickWant`` / ``PlannedTx`` re-export 出去，
所以 ``from wormcontrol.hub.scheduler import TickWant`` 这类旧写法继续可用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TxKind = Literal["control", "stream", "teach", "keep"]
"""一帧的性质，决定它在每拍预算里的优先级（高 → 低）。

- ``control``：用户**当下**要的动作（点动、锁定、锚点夹紧、按钮下发的移动）。
- ``stream``：回放时的时间序列目标点（可以晚一拍，不能丢）。
- ``teach``：示教/采样期的只读轮询（读角度、读状态）。
- ``keep``：离线探活、空闲轮询（最不着急）。

排序在 :mod:`wormcontrol.hub.scheduler` 里实现；这里只定义字面量，
避免驱动层反过来依赖调度器实现。
"""


@dataclass(frozen=True)
class TickWant:
    """驱动申报：本拍想发的一帧（还不带轴名）。"""

    kind: TxKind
    arb_id: int
    data: bytes


@dataclass(frozen=True)
class PlannedTx:
    """带上轴名的待发帧，交给 Hub 真正 ``bus.send``。"""

    axis: str
    kind: TxKind
    arb_id: int
    data: bytes


__all__ = ["PlannedTx", "TickWant", "TxKind"]
