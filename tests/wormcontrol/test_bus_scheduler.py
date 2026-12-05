"""BusScheduler 单测：每拍 1 帧、control 优先、keep 轮询公平。"""

from __future__ import annotations

import unittest

from wormcontrol.hub.scheduler import MAX_TX_PER_TICK, BusScheduler, PlannedTx


def _ctrl(axis: str, n: int = 0) -> PlannedTx:
    return PlannedTx(axis, "control", 0x100 + n, bytes([n & 0xFF]))


def _keep(axis: str, n: int = 0) -> PlannedTx:
    return PlannedTx(axis, "keep", 0x200 + n, bytes([n & 0xFF]))


class TestBusScheduler(unittest.TestCase):
    def test_default_budget_is_one(self) -> None:
        self.assertEqual(MAX_TX_PER_TICK, 1)

    def test_select_respects_budget(self) -> None:
        sched = BusScheduler()
        cands = [_ctrl(f"A{i}") for i in range(9)] + [
            _keep(f"K{i}") for i in range(9)
        ]
        out = sched.select(cands, offline_axes=set())
        self.assertLessEqual(len(out), 1)

    def test_control_wins_single_slot_over_online_keep(self) -> None:
        """全员在线时，control 仍占唯一坑（探活不抢）。"""
        sched = BusScheduler()
        for _ in range(20):
            cands = [_ctrl("M0")] + [_keep(f"K{i}") for i in range(9)]
            out = sched.select(cands, offline_axes=set())
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0].kind, "control")
            self.assertEqual(out[0].axis, "M0")

    def test_control_beats_offline_probe_when_budget_one(self) -> None:
        """有离线轴探活时，预算=1 也必须先发 control。

        旧实现让探活先占坑，导致 9 轴配置里只要有一半电机没接，
        `_KEEP_STAGGER=9` 会让每一拍都恰好有一个离线轴把所有名额吃光，
        真正在线的电机一帧都收不到 —— 真机表现就是"连上了但全都不动"。
        """
        sched = BusScheduler()
        for _ in range(20):
            cands = [_ctrl("L0"), _keep("J1"), _keep("J2")]
            out = sched.select(cands, offline_axes={"J1", "J2"})
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0].kind, "control")
            self.assertEqual(out[0].axis, "L0")

    def test_offline_probe_still_runs_when_nothing_to_control(self) -> None:
        """没有 control 要发时，离线探活照常轮询（不能把探活饿死）。"""
        sched = BusScheduler()
        hits: dict[str, int] = {}
        for _ in range(20):
            out = sched.select(
                [_keep("J1"), _keep("J2")], offline_axes={"J1", "J2"}
            )
            self.assertEqual(len(out), 1)
            hits[out[0].axis] = hits.get(out[0].axis, 0) + 1
        self.assertEqual(hits, {"J1": 10, "J2": 10})

    def test_online_axis_never_starved_by_absent_axes(self) -> None:
        """9 轴只剩 1 个在线并处于锁定态：它必须每拍都拿到自己的 holding 帧。

        这是真机"完全连不上"的根因回归测试：按 ``_KEEP_STAGGER=9`` 错开申报时，
        离线轴每拍恰好有一条 keep 候选。
        """
        sched = BusScheduler()
        axes = [f"J{i}" for i in range(1, 10)]
        offline = set(axes[1:])  # 只有 J1 在线

        for tick in range(90):
            cands = [
                _keep(a) for i, a in enumerate(axes) if tick % 9 == i % 9
            ]
            cands.append(_ctrl("J1"))  # J1 锁定，每拍申报 control
            out = sched.select(cands, offline_axes=offline)
            self.assertEqual(len(out), 1)
            self.assertEqual(
                (out[0].kind, out[0].axis),
                ("control", "J1"),
                f"第 {tick} 拍在线轴被不在线的轴挤掉：{out}",
            )

    def test_idle_keep_fairness_nine_axes(self) -> None:
        sched = BusScheduler()
        axes = [f"J{i}" for i in range(1, 10)]
        counts = {a: 0 for a in axes}
        for _ in range(90):
            cands = [_keep(a) for a in axes]
            out = sched.select(cands, offline_axes=set())
            self.assertEqual(len(out), 1)
            counts[out[0].axis] += 1
        vals = list(counts.values())
        self.assertEqual(sum(vals), 90)
        self.assertLessEqual(max(vals) - min(vals), 1, counts)

    def test_offline_keep_priority(self) -> None:
        sched = BusScheduler()
        axes = [f"J{i}" for i in range(1, 10)]
        offline = {"J9"}
        offline_hits = 0
        online_hits = {a: 0 for a in axes if a not in offline}
        for _ in range(40):
            cands = [_keep(a) for a in axes]
            out = sched.select(cands, offline_axes=offline)
            self.assertEqual(len(out), 1)
            if out[0].axis in offline:
                offline_hits += 1
            else:
                online_hits[out[0].axis] += 1
        self.assertGreaterEqual(offline_hits, max(online_hits.values()))

    def test_control_round_robin(self) -> None:
        sched = BusScheduler()
        counts = {"C0": 0, "C1": 0, "C2": 0}
        for _ in range(30):
            cands = [_ctrl(a) for a in counts]
            out = sched.select(cands, offline_axes=set())
            self.assertEqual(len(out), 1)
            counts[out[0].axis] += 1
        self.assertEqual(counts["C0"], 10)
        self.assertEqual(counts["C1"], 10)
        self.assertEqual(counts["C2"], 10)

    def test_head_rotates_when_all_controls_fit(self) -> None:
        """预算够、整轮都选上时，队首也必须逐拍轮换。

        真机回归（2026-10-23）：7 轴锁定态、预算 9，所有轴每拍都被选上，
        ``(start + picked) % len`` 原地不动 → 入队顺序永远是 J1…J7。发送跟不上时
        （实测一拍只上约 4 帧）队尾的 J6/J7 每拍都被顶掉，整场一声不吭，
        界面显示离线，而电机其实是好的（0x79 广播能回）。
        """
        sched = BusScheduler(9)
        axes = [f"J{i}" for i in range(1, 8)]
        heads = []
        for _ in range(7):
            out = sched.select([_ctrl(a) for a in axes], offline_axes=set())
            self.assertEqual(len(out), 7)
            heads.append(out[0].axis)
        self.assertEqual(sorted(heads), axes, heads)

    def test_tail_axes_not_starved_when_tx_slower_than_tick(self) -> None:
        """发送跟不上时，最后几个轴也必须能轮到（不能永远排 0 帧）。"""
        from wormcontrol.link.txqueue import TxQueue

        sched = BusScheduler(9)
        queue = TxQueue()
        axes = [f"J{i}" for i in range(1, 8)]
        counts = {a: 0 for a in axes}
        for _ in range(700):
            cands = [_ctrl(a, int(a[1:])) for a in axes]
            for tx in sched.select(cands, offline_axes=set()):
                queue.queue(tx.arb_id, tx.data, priority="control")
            for _ in range(4):  # 一拍真正上得了的帧数（真机实测约 4）
                item = queue.next_item()
                if item is None:
                    break
                counts[f"J{item.arb_id - 0x100}"] += 1
                queue.complete()
        self.assertGreater(min(counts.values()), 0, counts)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 2, counts)


if __name__ == "__main__":
    unittest.main()
