"""周期 TX 总调度：整条总线每拍的帧预算，以及「控制帧优先于探活」这条硬规矩。

背景（2026-09 真机事故：连上以后一个轴都不动）
------------------------------------------------

``plan_tick`` 里空闲/离线轴会申报 ``keep``（读寄存器探活），锁定位/速度位/位置位
的轴申报 ``control``。九轴配置里只要有一半电机没接，错开申报会让**每一拍都恰好
有一个离线轴**在申报 keep；而预算 ``MAX_TX_PER_TICK = 1`` 时，探活若先占坑，
真正在线的电机就永远拿不到那一帧——表现就是"连上了但什么都没反应，九个轴全灭灯"。

因此这里把优先级定死（预算=1 时同样成立）：

    control（用户按了按钮真要的动作/保持） > keep（探活）

- 探活最多占 :data:`MAX_PROBE_PER_TICK` 个坑，且**当拍有 control 时必须让位**；
- 没有 control 的拍照常轮询探活，所以离线轴不会被饿死；
- 同一轴每拍最多一帧。

本模块只做「从候选里挑谁上总线」这一个决策，不碰总线、不碰 GUI。即时命令
（``set_speed`` / 急停 / 录姿）不走这里，由驱动直发。
"""

from __future__ import annotations

from wormcontrol.bus.contracts import PlannedTx, TickWant, TxKind

__all__ = [
    "BusScheduler",
    "KEEP_RESERVE_WHEN_CONTROL",
    "MAX_PROBE_PER_TICK",
    "MAX_TX_PER_TICK",
    "PlannedTx",
    "TickWant",
    "TxKind",
]

MAX_TX_PER_TICK = 1
"""每拍最多几帧；``lock_hz=10`` 时峰值约 10 帧/s。

**数值来自 slcan 时代**（那时串口缓冲有限）。现在跑的是 gs_usb（USB bulk），物理上限
高得多，所以这个值偏保守 —— 九轴同控时每轴约 1 Hz。**未经真机实测不改**：
改动要与 ``can_bus.TX_MIN_INTERVAL_S`` 一起评估，见改造计划 §6 的实测表。
"""

KEEP_RESERVE_WHEN_CONTROL = 0
"""每拍仅 1 帧时不给 keep 留坑；有 control 时全部名额给 control。"""

MAX_PROBE_PER_TICK = 1
"""离线轴探活每拍最多占几个坑（再少就退化成"永远不探活"）。"""


class BusScheduler:
    """每拍选 ≤ ``max_tx_per_tick`` 帧：control 先占坑，探活最多一坑，其余轮询。"""

    def __init__(self, max_tx_per_tick: int = MAX_TX_PER_TICK) -> None:
        if max_tx_per_tick < 1:
            raise ValueError(f"max_tx_per_tick 须 ≥ 1，收到 {max_tx_per_tick}")
        self._max = int(max_tx_per_tick)
        self._control_rr = 0
        self._keep_rr = 0

    @property
    def max_tx_per_tick(self) -> int:
        return self._max

    def select(
        self,
        candidates: list[PlannedTx],
        offline_axes: set[str],
    ) -> list[PlannedTx]:
        """按预算选出本拍应发的帧（同轴最多一帧）。"""
        controls = [c for c in candidates if c.kind == "control"]
        keeps = [k for k in candidates if k.kind == "keep"]

        ctrl_by_axis, ctrl_order = _unique_by_axis(controls)
        ctrl_axes = set(ctrl_order)
        idle_keeps = [k for k in keeps if k.axis not in ctrl_axes]
        offline_keeps = [k for k in idle_keeps if k.axis in offline_axes]
        online_keeps = [k for k in idle_keeps if k.axis not in offline_axes]

        selected: list[PlannedTx] = []

        # 1) 离线探活：最多 MAX_PROBE_PER_TICK 个坑；有 control 要发时必须让位
        probe_slots = 0
        if offline_keeps and self._max > 0:
            reserved_for_control = 1 if ctrl_order else 0
            probe_slots = min(
                MAX_PROBE_PER_TICK, max(0, self._max - reserved_for_control)
            )
        if probe_slots > 0:
            selected.extend(self._pick_keeps(offline_keeps, offline_axes, probe_slots))

        # 2) control 占剩下的坑（轮询，多轴公平）
        remaining = self._max - len(selected)
        if ctrl_order and remaining > 0:
            slots = remaining
            if idle_keeps and KEEP_RESERVE_WHEN_CONTROL > 0:
                slots = max(1, remaining - KEEP_RESERVE_WHEN_CONTROL)
            start = self._control_rr % len(ctrl_order)
            picked = 0
            for i in range(len(ctrl_order)):
                if picked >= slots:
                    break
                selected.append(ctrl_by_axis[ctrl_order[(start + i) % len(ctrl_order)]])
                picked += 1
            if picked:
                # 整轮 control 都被选上时 picked == len(order)，``(start + picked) % len``
                # 原地不动 —— 于是**每拍的入队顺序完全一样**。拍比发送快时（真机实测：
                # 一拍只上得了约 4 帧，7 轴要 7 帧）TX 队列永远排满，队尾的轴每一拍都被
                # 后来的同槽帧顶掉、永远轮不到发（真机表现：J1–J4 正常，J6/J7 一声不吭）。
                # 所以整轮发完时把起点往前推一格，让"谁排在队首"逐拍轮换。
                step = 1 if picked >= len(ctrl_order) else picked
                self._control_rr = (start + step) % len(ctrl_order)

        # 3) 剩下的坑给在线轴 keep（轮询）
        remaining = self._max - len(selected)
        if remaining > 0 and online_keeps:
            already = {s.axis for s in selected}
            pool = [k for k in online_keeps if k.axis not in already]
            selected.extend(self._pick_keeps(pool, offline_axes, remaining))

        return selected

    # ---- 内部 ----
    def _pick_keeps(
        self,
        keeps: list[PlannedTx],
        offline_axes: set[str],
        slots: int,
    ) -> list[PlannedTx]:
        """从 keep 候选里轮询 ``slots`` 条（离线轴优先排前面）。"""
        if slots <= 0 or not keeps:
            return []
        by_axis, order = _unique_by_axis(keeps)
        order = _offline_first(order, offline_axes)
        start = self._keep_rr % len(order)
        out: list[PlannedTx] = []
        for i in range(len(order)):
            if len(out) >= slots:
                break
            out.append(by_axis[order[(start + i) % len(order)]])
        if out:
            self._keep_rr = (start + len(out)) % len(order)
        return out


def _unique_by_axis(items: list[PlannedTx]) -> tuple[dict[str, PlannedTx], list[str]]:
    """同轴多帧只保留先出现的一条；顺序 = 首次出现顺序。"""
    by_axis: dict[str, PlannedTx] = {}
    order: list[str] = []
    for item in items:
        if item.axis in by_axis:
            continue
        by_axis[item.axis] = item
        order.append(item.axis)
    return by_axis, order


def _offline_first(order: list[str], offline_axes: set[str]) -> list[str]:
    """离线轴排前面——它们更需要一次探活来"重新上线"。"""
    offline = [a for a in order if a in offline_axes]
    online = [a for a in order if a not in offline_axes]
    return offline + online
