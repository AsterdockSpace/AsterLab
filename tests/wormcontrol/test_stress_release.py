"""释放应力：数字顺序解析、计划校验、后台执行器（全离线）。

这些用例不碰真总线、不碰 Qt。执行器用假 session，只验证“先松什么、再锁什么、
最后读什么”，以及中止时是否真的回锁。
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.config import AppConfig, StressReleaseSettings  # noqa: E402
from wormcontrol.hub.session import Phase  # noqa: E402
from wormcontrol.models import AxisConfig, MotorState  # noqa: E402
from wormcontrol.safety.stress_release import (  # noqa: E402
    StressPlan,
    StressReleaseError,
    StressReleaseRunner,
    build_plan,
    default_groups,
    format_digit_order,
    parse_digit_order,
    validate_order,
)


def _config(names: tuple[str, ...] = ("J1", "J2", "J3", "J4", "J5", "J6", "J7")) -> AppConfig:
    axes = tuple(
        AxisConfig(name, "xinxieji", index + 1) for index, name in enumerate(names)
    )
    return AppConfig(
        axes=axes,
        stress_release=StressReleaseSettings(),
        path=Path("config.json"),
    )


class DigitOrderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = _config()
        self.names = [axis.name for axis in self.config.axes]

    def test_default_is_123_4_567(self) -> None:
        self.assertEqual(
            default_groups(list(self.config.axes)),
            (("J1", "J2", "J3"), ("J4",), ("J5", "J6", "J7")),
        )
        self.assertEqual(
            format_digit_order(default_groups(list(self.config.axes)), self.names),
            "123 4 567",
        )

    def test_parse_digits_and_spaces(self) -> None:
        groups = parse_digit_order("123 4 567", self.names)
        self.assertEqual(groups, (("J1", "J2", "J3"), ("J4",), ("J5", "J6", "J7")))
        self.assertEqual(parse_digit_order("1234567", self.names), (
            ("J1", "J2", "J3", "J4", "J5", "J6", "J7"),
        ))
        self.assertEqual(parse_digit_order("1  23   4 567", self.names), (
            ("J1",),
            ("J2", "J3"),
            ("J4",),
            ("J5", "J6", "J7"),
        ))

    def test_punctuation_is_rejected(self) -> None:
        with self.assertRaises(StressReleaseError) as ctx:
            parse_digit_order("1,2,3 4 567", self.names)
        self.assertIn("数字和空格", str(ctx.exception))

    def test_missing_duplicate_and_out_of_range_are_explained(self) -> None:
        with self.assertRaises(StressReleaseError) as ctx:
            parse_digit_order("123 4 56", self.names)
        self.assertIn("漏了", str(ctx.exception))
        with self.assertRaises(StressReleaseError) as ctx:
            parse_digit_order("123 4 577", self.names)
        self.assertIn("两次", str(ctx.exception))
        with self.assertRaises(StressReleaseError) as ctx:
            parse_digit_order("123 4 5678", self.names)
        self.assertIn("没有 8", str(ctx.exception))

    def test_validate_rejects_damiao_and_missing(self) -> None:
        with_anchor = AppConfig(
            axes=(
                AxisConfig("L0", "damiao", 8, mst_id=24, p_max=12.5, v_max=30.0, t_max=10.0),
                AxisConfig("J1", "xinxieji", 1),
            ),
            path=Path("config.json"),
        )
        self.assertIn("不是鑫械技关节", validate_order(with_anchor, (("L0",),)))
        two_joints = AppConfig(
            axes=(AxisConfig("J1", "xinxieji", 1), AxisConfig("J2", "xinxieji", 2)),
            path=Path("config.json"),
        )
        self.assertIn("漏了", validate_order(two_joints, (("J1",),)))

    def test_build_plan_uses_explicit_order(self) -> None:
        config = replace(
            self.config,
            stress_release=replace(
                self.config.stress_release,
                rounds=2,
                order=(("J7", "J6", "J5"), ("J4",), ("J3", "J2", "J1")),
            ),
        )
        plan = build_plan(config)
        self.assertEqual(plan.rounds, 2)
        self.assertEqual(
            plan.groups,
            (("J7", "J6", "J5"), ("J4",), ("J3", "J2", "J1")),
        )

    def test_build_plan_reports_bad_config_order(self) -> None:
        config = replace(
            self.config,
            stress_release=replace(
                self.config.stress_release,
                order_error="顺序格式不对",
            ),
        )
        with self.assertRaises(StressReleaseError) as ctx:
            build_plan(config)
        self.assertIn("顺序格式不对", str(ctx.exception))


class _FakeRuntime:
    def __init__(self, config: AxisConfig, position: float) -> None:
        self.config = config
        self._state = MotorState(position=position, online=True, mode="lock")

    def state(self) -> MotorState:
        return self._state

    def logical_position_of(self, state: MotorState) -> Optional[float]:
        return state.position


class _FakeSession:
    """执行器需要的最小会话：只记录调用顺序，不碰总线。"""

    def __init__(self, config: AppConfig, positions: dict[str, float], iq: dict[str, float]) -> None:
        self.config = config
        self.phase = Phase.READY
        self.is_connected = True
        self.link_dead = False
        self.calls: list[tuple[str, object]] = []
        self._runtimes = {
            axis.name: _FakeRuntime(axis, positions[axis.name])
            for axis in config.axes
        }
        self._positions = positions
        self._iq = iq

    @property
    def runtimes(self) -> dict[str, _FakeRuntime]:
        return dict(self._runtimes)

    def bus_usable(self) -> bool:
        return self.is_connected and not self.link_dead

    def begin_stress_release(self) -> None:
        self.calls.append(("begin", None))
        self.phase = Phase.STRESS_RELEASE

    def release_group(self, names: list[str], *, timeout_s: Optional[float] = None) -> list[str]:
        self.calls.append(("release", tuple(names)))
        return list(names)

    def lock_group_at_current(self, names: list[str]) -> list[str]:
        self.calls.append(("lock", tuple(names)))
        return []

    def measure_iq(self, names: list[str], *, timeout_s: float = 0.4) -> dict[str, Optional[float]]:
        self.calls.append(("measure", tuple(names)))
        return {name: self._iq.get(name) for name in names}

    def end_stress_release(self, message: str = "") -> None:
        self.calls.append(("end", message))
        self.phase = Phase.READY

    def abort_stress_release(self, reason: str) -> None:
        self.calls.append(("abort", reason))
        self.phase = Phase.READY

    def capture_pose(self) -> dict[str, float]:
        return dict(self._positions)


class RunnerTest(unittest.TestCase):
    def _make(self, *, rounds: int = 1, groups: tuple[tuple[str, ...], ...] | None = None):
        config = _config()
        plan = StressPlan(
            rounds=rounds,
            groups=groups or (("J1", "J2"), ("J3",)),
            release_settle_s=0.01,
            lock_settle_s=0.01,
            axis_names=("J1", "J2", "J3"),
        )
        session = _FakeSession(
            config,
            positions={"J1": 1.0, "J2": 2.0, "J3": 3.0, "J4": 4.0, "J5": 5.0, "J6": 6.0, "J7": 7.0},
            iq={"J1": 0.5, "J2": 1.5, "J3": 0.2},
        )
        return session, plan

    def test_runner_releases_locks_measures_and_reports_max(self) -> None:
        session, plan = self._make()
        progress: list[object] = []
        finished: list[object] = []
        runner = StressReleaseRunner(
            session,
            plan,
            on_progress=progress.append,
            on_finished=finished.append,
        )
        runner.start()
        runner.join(3.0)
        self.assertFalse(runner.running)
        self.assertEqual(len(finished), 1)
        result = finished[0]
        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.max_axis, "J2")
        self.assertAlmostEqual(result.max_iq or 0.0, 1.5)
        names = [call[0] for call in session.calls]
        self.assertEqual(names[0], "begin")
        self.assertEqual(names[-1], "end")
        self.assertIn(("release", ("J1", "J2")), session.calls)
        self.assertIn(("lock", ("J1", "J2")), session.calls)
        self.assertIn(("release", ("J3",)), session.calls)
        self.assertIn(("measure", ("J1", "J2", "J3")), session.calls)
        phases = [getattr(item, "phase", "") for item in progress]
        self.assertIn("release", phases)
        self.assertIn("lock", phases)
        self.assertIn("round_done", phases)

    def test_runner_stop_aborts_and_holds(self) -> None:
        session, plan = self._make()
        plan = replace(plan, release_settle_s=0.5, lock_settle_s=0.5)
        holder: dict[str, StressReleaseRunner] = {}
        finished: list[object] = []

        def on_progress(item: object) -> None:
            if getattr(item, "phase", "") == "release" and holder:
                holder["runner"].request_stop("测试停止")

        runner = StressReleaseRunner(
            session,
            plan,
            on_progress=on_progress,
            on_finished=finished.append,
        )
        holder["runner"] = runner
        runner.start()
        runner.join(3.0)
        self.assertFalse(runner.running)
        result = finished[0]
        self.assertFalse(result.ok)
        self.assertIn("中止", result.message)
        self.assertIn("abort", [call[0] for call in session.calls])


if __name__ == "__main__":
    unittest.main()
