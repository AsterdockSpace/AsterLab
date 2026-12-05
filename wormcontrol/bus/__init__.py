"""总线层：一帧怎么交给适配器、按什么优先级/节奏交。"""

from __future__ import annotations

from .contracts import PlannedTx, TickWant, TxKind

__all__ = ["PlannedTx", "TickWant", "TxKind"]