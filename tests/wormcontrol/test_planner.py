"""规划器行为：点位必达、限速限加速度、起停平滑、拐角减速、退化输入。

为什么这些用例值得写
--------------------
规划器是"用户看不见但会立刻感觉到"的那一层：点位差 0.5° 就是撞夹具，速度超一点点
就是丢步/过流，起步加速度阶跃就是整台机器晃一下。所以这里不测内部实现细节，只测
**对外的物理承诺**：每个点位都被精确经过、峰值不超上限、起止速度为 0、段间不停顿、
拐角明显减速、退化输入不炸。

数值差分说明
------------
"不超 cap"这一条用 ``sample`` 的二阶/一阶差分来验（留 5% 容差），因为那才是播放
线程和电机真正吃到的东西。注意差分只适合**光滑段**：按规划器的约定，折角处必须
"精确经过点位且不停下"，于是速度方向在拐点必然突变，二阶差分在那里是个冲量尖峰
（这是折线路径的数学性质，见 :mod:`wormcontrol.record.planner` 的模块说明）。所以
速度/加速度的上限检查用的是**共线路径**（没有拐点），拐角行为另有用例专门测。
"""

from __future__ import annotations

import math
import sys
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.record.planner import (  # noqa: E402
    CORNER_MIN_FACTOR,
    RESAMPLE_STEP_DEG,
    Caps,
    PlannedPath,
    PreflightReport,
    plan_path,
    preflight,
)

DEFAULT = Caps(20.0, 60.0)
"""测试默认上限：20°/s、60°/s²（与 docs/PLAN.md 的示例一致）。"""

SEVEN = {f"J{i}": Caps(20.0, 60.0) for i in range(1, 8)}


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------


def _collinear(count: int = 4, step: float = 30.0) -> list[dict[str, float]]:
    """共线点位：每段位移相同，所以相邻段方向完全一致（没有拐点）。"""
    return [{"J1": step * index} for index in range(count)]


def _series(
    path: PlannedPath, rate: float = 200.0
) -> tuple[list[dict[str, float]], float]:
    """按固定频率把轨迹采成列表，返回 (采样点, 步长秒)。"""
    count = max(3, int(round(path.duration_s * rate)) + 1)
    step = path.duration_s / (count - 1)
    return [path.sample(step * index) for index in range(count)], step


def _peak_rates(
    path: PlannedPath, axes: tuple[str, ...], rate: float = 200.0
) -> dict[str, tuple[float, float]]:
    """数值差分求各轴峰值 (|速度|, |加速度|)，单位 °/s、°/s²。"""
    poses, step = _series(path, rate)
    peaks: dict[str, tuple[float, float]] = {}
    for axis in axes:
        values = [pose[axis] for pose in poses]
        speeds = [
            (values[index + 1] - values[index - 1]) / (2.0 * step)
            for index in range(1, len(values) - 1)
        ]
        accels = [
            (values[index + 1] - 2.0 * values[index] + values[index - 1]) / (step * step)
            for index in range(2, len(values) - 2)
        ]
        speed_peak = max((abs(value) for value in speeds), default=0.0)
        accel_peak = max((abs(value) for value in accels), default=0.0)
        peaks[axis] = (speed_peak, accel_peak)
    return peaks


class TestWaypoints(unittest.TestCase):
    """点位必达、首尾精确、起停平滑。"""

    def test_passes_through_every_waypoint(self) -> None:
        waypoints = [
            {"J1": 0.0, "J2": 0.0, "J3": 0.0},
            {"J1": 12.0, "J2": -8.0, "J3": 6.0},
            {"J1": 30.0, "J2": -8.0, "J3": 20.0},
            {"J1": 5.0, "J2": 4.0, "J3": -3.0},
        ]
        path = plan_path(waypoints, caps=SEVEN, default_caps=DEFAULT)
        self.assertEqual(len(path.waypoint_times_s), len(waypoints))
        self.assertGreater(path.duration_s, 0.0)
        for index, pose in enumerate(waypoints):
            moment = path.waypoint_times_s[index]
            sample = path.sample(moment)
            for axis, expected in pose.items():
                self.assertAlmostEqual(
                    sample[axis],
                    expected,
                    delta=1e-3,
                    msg=f"第 {index + 1} 点 {axis} 没走到：{sample[axis]} vs {expected}",
                )

    def test_start_and_end_are_exact(self) -> None:
        waypoints = [
            {"J1": 0.0, "J2": 0.0},
            {"J1": 25.5, "J2": -13.25},
            {"J1": 40.0, "J2": 7.0},
        ]
        path = plan_path(waypoints, caps=SEVEN, default_caps=DEFAULT)
        first = path.sample(0.0)
        last = path.sample(path.duration_s)
        for axis, value in waypoints[0].items():
            self.assertAlmostEqual(first[axis], value, delta=1e-6)
        for axis, value in waypoints[-1].items():
            self.assertAlmostEqual(last[axis], value, delta=1e-6)
        # 越界夹取后也必须还是这两个端点
        self.assertAlmostEqual(path.sample(-99.0)["J1"], waypoints[0]["J1"], delta=1e-6)
        self.assertAlmostEqual(
            path.sample(path.duration_s + 99.0)["J1"], waypoints[-1]["J1"], delta=1e-6
        )

    def test_start_pose_is_inserted(self) -> None:
        path = plan_path(
            [{"J1": 30.0}], caps=SEVEN, default_caps=DEFAULT, start={"J1": 0.0}
        )
        self.assertGreater(path.duration_s, 0.0)
        self.assertAlmostEqual(path.sample(0.0)["J1"], 0.0, delta=1e-9)
        self.assertAlmostEqual(path.sample(path.duration_s)["J1"], 30.0, delta=1e-6)
        self.assertEqual(len(path.waypoint_times_s), 1)
        self.assertAlmostEqual(path.waypoint_times_s[0], path.duration_s, delta=1e-9)

    def test_endpoint_speed_is_zero(self) -> None:
        path = plan_path(_collinear(), caps=SEVEN, default_caps=DEFAULT)
        for axis, value in path.velocity(0.0).items():
            self.assertAlmostEqual(value, 0.0, delta=1e-9, msg=f"{axis} 起步速度不是 0")
        for axis, value in path.velocity(path.duration_s).items():
            self.assertAlmostEqual(value, 0.0, delta=1e-9, msg=f"{axis} 终点速度不是 0")

    def test_start_is_gentle_not_a_jerk(self) -> None:
        """起步要"缓"：头 1% 时间走的路，远小于按匀速跑会走的路。

        这一条能区分"S 形起停"和"直接上加速度"：后者在头 1% 时间里就能把速度顶到
        接近巡航，位移比例会接近 1%。
        """
        path = plan_path(_collinear(count=4, step=30.0), caps=SEVEN, default_caps=DEFAULT)
        window = path.duration_s * 0.01
        moved = path.sample(window)["J1"] - path.sample(0.0)["J1"]
        cruise = 20.0 * window
        total = path.sample(path.duration_s)["J1"] - path.sample(0.0)["J1"]
        self.assertLess(moved, cruise * 0.25, "起步不够缓")
        self.assertLess(moved, total * 0.03, "起步占全程比例过大")

    def test_waypoint_times_are_monotone(self) -> None:
        waypoints = [
            {"J1": 0.0},
            {"J1": 10.0},
            {"J1": 10.0},
            {"J1": -5.0},
        ]
        path = plan_path(waypoints, caps=SEVEN, default_caps=DEFAULT)
        times = path.waypoint_times_s
        for index in range(1, len(times)):
            self.assertGreaterEqual(times[index], times[index - 1] - 1e-12)

    def test_no_nan_or_inf_anywhere(self) -> None:
        path = plan_path(
            [{"J1": 0.0, "J2": 0.0}, {"J1": 15.0, "J2": -9.0}, {"J1": 40.0, "J2": 3.0}],
            caps=SEVEN,
            default_caps=DEFAULT,
        )
        for index in range(501):
            moment = path.duration_s * index / 500.0
            for value in path.sample(moment).values():
                self.assertTrue(math.isfinite(value))
            for value in path.velocity(moment).values():
                self.assertTrue(math.isfinite(value))


class TestLimits(unittest.TestCase):
    """限速、限加速度、段限速、转角限速、段间不停顿。"""

    def test_speed_and_accel_within_caps(self) -> None:
        """共线路径上的数值差分必须不超上限（留 5% 容差）。"""
        caps = {
            "J1": Caps(20.0, 60.0),
            "J2": Caps(12.0, 45.0),
            "J3": Caps(30.0, 90.0),
            "J4": Caps(8.0, 24.0),
        }
        delta = {"J1": 12.0, "J2": -9.0, "J3": 6.0, "J4": 4.0}
        waypoints = [
            {
                "J1": delta["J1"] * index,
                "J2": delta["J2"] * index,
                "J3": delta["J3"] * index,
                "J4": delta["J4"] * index,
            }
            for index in range(4)
        ]
        path = plan_path(waypoints, caps=caps, default_caps=DEFAULT)
        peaks = _peak_rates(path, path.axes)
        for axis in path.axes:
            speed, accel = peaks[axis]
            self.assertLessEqual(
                speed,
                caps[axis].v_deg_s * 1.05,
                f"{axis} 速度超限：{speed:.3f} > {caps[axis].v_deg_s}",
            )
            self.assertLessEqual(
                accel,
                caps[axis].a_deg_s2 * 1.05,
                f"{axis} 加速度超限：{accel:.3f} > {caps[axis].a_deg_s2}",
            )

    def test_speed_and_accel_within_caps_away_from_corners(self) -> None:
        """带拐点的路径上，**远离拐点**的采样点也必须守住上限。

        拐点本身那一下速度方向突变是折线路径的固有冲量（见模块说明），所以差分窗口
        跨过拐点的那几个采样点不参与加速度判定；速度仍然全程参与——速度在拐点两侧
        各自都不超限，差分跨过去也只是两者的加权平均。
        """
        caps = {"J1": Caps(20.0, 60.0), "J2": Caps(15.0, 50.0), "J3": Caps(25.0, 80.0)}
        waypoints = [
            {"J1": 0.0, "J2": 0.0, "J3": 0.0},
            {"J1": 12.0, "J2": -9.0, "J3": 4.0},
            {"J1": -6.0, "J2": -9.0, "J3": 14.0},
            {"J1": -6.0, "J2": 3.0, "J3": 14.0},
        ]
        path = plan_path(waypoints, caps=caps, default_caps=DEFAULT)
        poses, step = _series(path, 250.0)
        corners = path.waypoint_times_s
        for axis in path.axes:
            values = [pose[axis] for pose in poses]
            for index in range(1, len(values) - 1):
                moment = index * step
                speed = abs(values[index + 1] - values[index - 1]) / (2.0 * step)
                self.assertLessEqual(
                    speed, caps[axis].v_deg_s * 1.05, f"{axis} 在 {moment:.3f}s 速度超限"
                )
                if any(abs(moment - corner) < 5.0 * step for corner in corners):
                    continue
                if index < 2 or index > len(values) - 3:
                    continue
                accel = abs(
                    values[index + 1] - 2.0 * values[index] + values[index - 1]
                ) / (step * step)
                self.assertLessEqual(
                    accel, caps[axis].a_deg_s2 * 1.05, f"{axis} 在 {moment:.3f}s 加速度超限"
                )

    def test_governing_axis_reaches_but_not_exceeds_cap(self) -> None:
        """最快的那根轴应该刚好用到上限（不然就是白慢），但不能越过。"""
        path = plan_path(
            _collinear(count=4, step=30.0), caps={"J1": Caps(20.0, 60.0)}, default_caps=DEFAULT
        )
        middle = path.waypoint_times_s[1] + 1e-3
        speed = path.velocity(middle)["J1"]
        self.assertGreater(speed, 19.9)
        self.assertLessEqual(speed, 20.0 + 1e-6)

    def test_segment_speed_scale_slows_that_segment(self) -> None:
        waypoints = [{"J1": 0.0}, {"J1": 30.0}, {"J1": 60.0}]
        scaled = plan_path(
            waypoints,
            caps={"J1": Caps(20.0, 60.0)},
            default_caps=DEFAULT,
            segment_speed_scale=[1.0, 0.2, 1.0],
        )
        plain = plan_path(
            waypoints, caps={"J1": Caps(20.0, 60.0)}, default_caps=DEFAULT
        )
        times = scaled.waypoint_times_s
        slow = scaled.velocity(0.5 * (times[0] + times[1]))["J1"]
        fast = scaled.velocity(0.5 * (times[1] + times[2]))["J1"]
        self.assertAlmostEqual(slow, 4.0, delta=0.4)  # 0.2 × 20°/s
        self.assertAlmostEqual(fast, 20.0, delta=0.4)
        self.assertLess(slow, fast * 0.35)
        self.assertGreater(scaled.duration_s, plain.duration_s * 1.5)

    def test_speed_scale_is_called_per_arrival_waypoint(self) -> None:
        """``segment_speed_scale[i]`` 管的是"走到第 i 点"那一段（与文档语义一致）。"""
        waypoints = [{"J1": 0.0}, {"J1": 30.0}, {"J1": 60.0}]
        path = plan_path(
            waypoints,
            caps={"J1": Caps(20.0, 60.0)},
            default_caps=DEFAULT,
            segment_speed_scale=[1.0, 1.0, 0.25],
        )
        times = path.waypoint_times_s
        first = path.velocity(0.5 * (times[0] + times[1]))["J1"]
        second = path.velocity(0.5 * (times[1] + times[2]))["J1"]
        self.assertAlmostEqual(first, 20.0, delta=0.4)
        self.assertAlmostEqual(second, 5.0, delta=0.4)

    def test_speed_scale_above_one_is_clamped(self) -> None:
        """倍率只能减速：给 3.0 也不能越过物理上限。"""
        path = plan_path(
            [{"J1": 0.0}, {"J1": 30.0}],
            caps={"J1": Caps(20.0, 60.0)},
            default_caps=DEFAULT,
            segment_speed_scale=[3.0, 3.0],
        )
        peak = _peak_rates(path, ("J1",))["J1"][0]
        self.assertLessEqual(peak, 20.0 * 1.05)

    def test_corner_speed_is_much_lower_than_straight(self) -> None:
        """直角转折处速度明显低于直行段。"""
        waypoints = [
            {"J1": 0.0, "J2": 0.0},
            {"J1": 20.0, "J2": 0.0},
            {"J1": 20.0, "J2": 20.0},
        ]
        path = plan_path(waypoints, caps=SEVEN, default_caps=DEFAULT)
        times = path.waypoint_times_s
        cruise = path.velocity(0.5 * times[0] + 0.5 * times[1])
        # 拐点前后各取一点点：velocity() 在拐点上是单侧值（取所在段的方向）
        before = path.velocity(times[1] - 1e-5)
        after = path.velocity(times[1] + 1e-5)
        self.assertAlmostEqual(cruise["J1"], 20.0, delta=0.5)
        self.assertAlmostEqual(before["J1"], 20.0 * CORNER_MIN_FACTOR, delta=0.8)
        self.assertAlmostEqual(after["J2"], 20.0 * CORNER_MIN_FACTOR, delta=0.8)
        self.assertLess(abs(before["J1"]), abs(cruise["J1"]) * 0.35)
        self.assertLess(abs(after["J2"]), abs(cruise["J1"]) * 0.35)

    def test_shallow_corner_is_only_slightly_slowed(self) -> None:
        """浅折角（20°）不该被砍到最低档：系数应接近 1-20/90。"""
        angle = math.radians(20.0)
        waypoints = [
            {"J1": 0.0, "J2": 0.0},
            {"J1": 20.0, "J2": 0.0},
            {"J1": 20.0 + 20.0 * math.cos(angle), "J2": 20.0 * math.sin(angle)},
        ]
        path = plan_path(waypoints, caps=SEVEN, default_caps=DEFAULT)
        before = path.velocity(path.waypoint_times_s[1] - 1e-5)
        expected = 20.0 * (1.0 - 20.0 / 90.0)
        self.assertAlmostEqual(before["J1"], expected, delta=0.8)
        self.assertGreater(expected, 20.0 * CORNER_MIN_FACTOR * 2.0)

    def test_straight_segments_do_not_stall(self) -> None:
        """方向一致时，段边界上速度不许掉到 0（"走一点停一下"是核心禁忌）。"""
        path = plan_path(_collinear(count=4, step=30.0), caps=SEVEN, default_caps=DEFAULT)
        times = path.waypoint_times_s
        for index in range(1, len(times) - 1):
            before = path.velocity(max(0.0, times[index] - 1e-3))["J1"]
            after = path.velocity(min(path.duration_s, times[index] + 1e-3))["J1"]
            self.assertGreater(before, 19.0, f"第 {index + 1} 点前掉速了：{before}")
            self.assertGreater(after, 19.0, f"第 {index + 1} 点后掉速了：{after}")
        # 每段的中段速度也必须 > 0
        for index in range(len(times) - 1):
            middle = 0.5 * (times[index] + times[index + 1])
            self.assertGreater(path.velocity(middle)["J1"], 0.0)

    def test_max_step_respects_resample_constant(self) -> None:
        """重采样粒度：内部路点上任一轴的单步位移不超过 0.25°。"""
        path = plan_path(
            [{"J1": 0.0, "J2": 0.0}, {"J1": 37.0, "J2": -11.0}, {"J1": 12.0, "J2": 23.0}],
            caps=SEVEN,
            default_caps=DEFAULT,
        )
        knots = path._ks
        self.assertGreater(len(knots), 3)
        worst = 0.0
        for index in range(len(knots) - 1):
            span = knots[index + 1] - knots[index]
            segment = path._knot_seg[index + 1]
            for slope in path._seg_slope[segment]:
                worst = max(worst, abs(slope) * span)
        self.assertLessEqual(worst, RESAMPLE_STEP_DEG + 1e-9)


class TestDegenerate(unittest.TestCase):
    """空输入、单点、重复点、缺轴。"""

    def test_empty_input(self) -> None:
        path = plan_path([], caps=SEVEN, default_caps=DEFAULT)
        self.assertEqual(path.duration_s, 0.0)
        self.assertEqual(path.axes, ())
        self.assertEqual(path.sample(0.0), {})
        self.assertEqual(path.sample(12.0), {})
        self.assertEqual(path.velocity(0.0), {})

    def test_single_point_does_not_move(self) -> None:
        path = plan_path([{"J1": 12.5, "J2": -3.0}], caps=SEVEN, default_caps=DEFAULT)
        self.assertEqual(path.duration_s, 0.0)
        self.assertEqual(path.axes, ("J1", "J2"))
        for moment in (-1.0, 0.0, 0.5, 100.0):
            pose = path.sample(moment)
            self.assertAlmostEqual(pose["J1"], 12.5, delta=1e-9)
            self.assertAlmostEqual(pose["J2"], -3.0, delta=1e-9)
        self.assertEqual(path.velocity(0.0), {"J1": 0.0, "J2": 0.0})

    def test_duplicate_points_keep_timeline(self) -> None:
        waypoints = [{"J1": 0.0}, {"J1": 0.0}, {"J1": 10.0}, {"J1": 10.0}]
        path = plan_path(waypoints, caps=SEVEN, default_caps=DEFAULT)
        self.assertGreater(path.duration_s, 0.0)
        times = path.waypoint_times_s
        self.assertAlmostEqual(times[0], 0.0, delta=1e-12)
        self.assertAlmostEqual(times[1], times[0], delta=1e-12)
        self.assertGreater(times[2], times[1])
        self.assertAlmostEqual(times[3], times[2], delta=1e-12)
        for index, pose in enumerate(waypoints):
            self.assertAlmostEqual(
                path.sample(times[index])["J1"], pose["J1"], delta=1e-6
            )

    def test_all_points_identical_is_zero_duration(self) -> None:
        path = plan_path(
            [{"J1": 5.0}, {"J1": 5.0}, {"J1": 5.0}], caps=SEVEN, default_caps=DEFAULT
        )
        self.assertEqual(path.duration_s, 0.0)
        self.assertAlmostEqual(path.sample(0.0)["J1"], 5.0, delta=1e-12)
        self.assertAlmostEqual(path.sample(7.0)["J1"], 5.0, delta=1e-12)

    def test_missing_axis_holds_previous_value(self) -> None:
        """中间缺席的轴保持上一个已知值，不许跳到 0，也不许乱动。"""
        waypoints = [
            {"J1": 0.0, "J2": 5.0},
            {"J1": 10.0},
            {"J1": 20.0, "J2": 15.0},
        ]
        path = plan_path(waypoints, caps=SEVEN, default_caps=DEFAULT)
        times = path.waypoint_times_s
        self.assertAlmostEqual(path.sample(times[1])["J2"], 5.0, delta=1e-9)
        # 第 1→2 段里 J2 全程不动
        for fraction in (0.1, 0.5, 0.9):
            moment = times[0] + fraction * (times[1] - times[0])
            self.assertAlmostEqual(path.sample(moment)["J2"], 5.0, delta=1e-9)
        # 到第 3 点才动到 15
        self.assertAlmostEqual(path.sample(times[2])["J2"], 15.0, delta=1e-3)

    def test_missing_axis_at_head_is_backfilled(self) -> None:
        """开头就缺的轴用第一次出现的值回填（不能凭空跳到 0）。"""
        waypoints = [{"J1": 0.0}, {"J1": 10.0, "J2": 7.0}, {"J1": 20.0, "J2": 7.0}]
        path = plan_path(waypoints, caps=SEVEN, default_caps=DEFAULT)
        self.assertIn("J2", path.axes)
        self.assertAlmostEqual(path.sample(0.0)["J2"], 7.0, delta=1e-9)
        for index in range(201):
            moment = path.duration_s * index / 200.0
            self.assertAlmostEqual(path.sample(moment)["J2"], 7.0, delta=1e-9)

    def test_empty_waypoint_is_skipped_without_breaking_time(self) -> None:
        waypoints = [{"J1": 0.0}, {}, {"J1": 20.0}]
        path = plan_path(waypoints, caps=SEVEN, default_caps=DEFAULT)
        self.assertGreater(path.duration_s, 0.0)
        times = path.waypoint_times_s
        self.assertAlmostEqual(path.sample(times[1])["J1"], 0.0, delta=1e-6)
        self.assertAlmostEqual(path.sample(times[2])["J1"], 20.0, delta=1e-6)


class TestValidation(unittest.TestCase):
    """非法输入必须抛出中文 ``ValueError``，不许算出 NaN/Inf。"""

    def test_negative_caps_rejected(self) -> None:
        with self.assertRaises(ValueError) as caught:
            Caps(-1.0, 60.0)
        self.assertIn("上限", str(caught.exception))

    def test_zero_accel_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Caps(20.0, 0.0)

    def test_nan_caps_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Caps(float("nan"), 60.0)
        with self.assertRaises(ValueError):
            Caps(20.0, float("inf"))

    def test_bad_caps_in_mapping_rejected(self) -> None:
        with self.assertRaises(ValueError) as caught:
            plan_path(
                [{"J1": 0.0}, {"J1": 10.0}],
                caps={"J1": {"v_deg_s": -5.0, "a_deg_s2": 60.0}},
                default_caps=DEFAULT,
            )
        self.assertIn("上限", str(caught.exception))
        with self.assertRaises(ValueError):
            plan_path(
                [{"J1": 0.0}], caps={"J1": "很快"}, default_caps=DEFAULT
            )

    def test_bad_default_caps_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_path(
                [{"J1": 0.0}, {"J1": 10.0}],
                caps={},
                default_caps={"v_deg_s": 0.0, "a_deg_s2": 60.0},
            )

    def test_nan_pose_rejected(self) -> None:
        with self.assertRaises(ValueError) as caught:
            plan_path(
                [{"J1": 0.0}, {"J1": float("nan")}], caps=SEVEN, default_caps=DEFAULT
            )
        self.assertIn("有限", str(caught.exception))

    def test_pose_must_be_mapping(self) -> None:
        with self.assertRaises(ValueError):
            plan_path([{"J1": 0.0}, [1, 2, 3]], caps=SEVEN, default_caps=DEFAULT)  # type: ignore[list-item]

    def test_scale_length_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError) as caught:
            plan_path(
                [{"J1": 0.0}, {"J1": 10.0}, {"J1": 20.0}],
                caps=SEVEN,
                default_caps=DEFAULT,
                segment_speed_scale=[1.0, 1.0],
            )
        self.assertIn("长度", str(caught.exception))

    def test_non_positive_scale_rejected(self) -> None:
        for scale in (0.0, -1.0):
            with self.assertRaises(ValueError):
                plan_path(
                    [{"J1": 0.0}, {"J1": 10.0}],
                    caps=SEVEN,
                    default_caps=DEFAULT,
                    segment_speed_scale=[1.0, scale],
                )

    def test_tiny_caps_still_finite(self) -> None:
        path = plan_path(
            [{"J1": 0.0}, {"J1": 1.0}],
            caps={"J1": Caps(1e-6, 1e-6)},
            default_caps=DEFAULT,
        )
        self.assertTrue(math.isfinite(path.duration_s))
        self.assertGreater(path.duration_s, 0.0)
        self.assertTrue(math.isfinite(path.sample(path.duration_s)["J1"]))


class TestClipping(unittest.TestCase):
    """时刻夹取：t<0、t>duration、NaN 都不许炸。"""

    def test_out_of_range_time_is_clamped(self) -> None:
        path = plan_path(_collinear(), caps=SEVEN, default_caps=DEFAULT)
        self.assertEqual(path.sample(-1.0), path.sample(0.0))
        self.assertEqual(path.sample(path.duration_s + 1.0), path.sample(path.duration_s))
        self.assertEqual(path.velocity(-5.0), path.velocity(0.0))
        self.assertEqual(
            path.velocity(path.duration_s * 10.0), path.velocity(path.duration_s)
        )

    def test_nan_time_does_not_poison_output(self) -> None:
        path = plan_path(_collinear(), caps=SEVEN, default_caps=DEFAULT)
        pose = path.sample(float("nan"))
        self.assertTrue(all(math.isfinite(value) for value in pose.values()))
        self.assertEqual(pose, path.sample(0.0))

    def test_non_numeric_time_raises(self) -> None:
        path = plan_path(_collinear(), caps=SEVEN, default_caps=DEFAULT)
        with self.assertRaises(ValueError):
            path.sample("半秒")  # type: ignore[arg-type]


class TestPreflight(unittest.TestCase):
    """预检：越界点、时长/最快轴摘要、空程序。"""

    caps_one = {"J1": Caps(20.0, 60.0)}

    def test_flags_setpoint_out_of_limits(self) -> None:
        report = preflight(
            [{"J1": 0.0}, {"J1": 12.0}, {"J1": 150.0}],
            caps=self.caps_one,
            default_caps=DEFAULT,
            limits={"J1": (-100.0, 100.0)},
        )
        self.assertIsInstance(report, PreflightReport)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.violations), 1)
        self.assertIn("第 3 点", report.violations[0])
        self.assertIn("J1", report.violations[0])
        self.assertGreater(report.duration_s, 0.0)

    def test_clean_program_is_ok_with_summary(self) -> None:
        report = preflight(
            [{"J1": 0.0}, {"J1": 20.0}],
            caps=self.caps_one,
            default_caps=DEFAULT,
            limits={"J1": (-100.0, 100.0)},
        )
        self.assertTrue(report.ok, report.violations)
        self.assertEqual(report.violations, ())
        self.assertGreater(report.duration_s, 0.0)
        self.assertIn("约", report.summary)
        self.assertIn("秒", report.summary)
        self.assertIn("最快 J1", report.summary)
        self.assertLessEqual(report.max_speed_deg_s["J1"], 20.0 + 1e-6)
        self.assertLessEqual(report.max_accel_deg_s2["J1"], 60.0 + 1e-6)

    def test_missing_limit_axis_is_not_a_violation(self) -> None:
        report = preflight(
            [{"J1": 0.0, "J2": 500.0}, {"J1": 10.0, "J2": 500.0}],
            caps=SEVEN,
            default_caps=DEFAULT,
            limits={"J1": (-10.0, 10.0)},
        )
        self.assertTrue(report.ok, report.violations)

    def test_empty_program_is_not_ok(self) -> None:
        report = preflight([], caps=SEVEN, default_caps=DEFAULT)
        self.assertFalse(report.ok)
        self.assertEqual(report.duration_s, 0.0)
        self.assertTrue(report.violations)
        self.assertTrue(report.summary)

    def test_single_point_program_is_quiet(self) -> None:
        report = preflight([{"J1": 3.0}], caps=self.caps_one, default_caps=DEFAULT)
        self.assertTrue(report.ok)
        self.assertEqual(report.duration_s, 0.0)
        self.assertIn("0.0 秒", report.summary)

    def test_bad_limits_rejected(self) -> None:
        with self.assertRaises(ValueError):
            preflight(
                [{"J1": 0.0}, {"J1": 10.0}],
                caps=self.caps_one,
                default_caps=DEFAULT,
                limits={"J1": 5.0},  # type: ignore[dict-item]
            )

    def test_preflight_uses_speed_scales_when_given(self) -> None:
        """传了真实段限速，预检时长应和回放一致（而不是"最快情况"）。"""
        waypoints = [{"J1": 0.0}, {"J1": 30.0}]
        fast = preflight(waypoints, caps=self.caps_one, default_caps=DEFAULT)
        slow = preflight(
            waypoints,
            caps=self.caps_one,
            default_caps=DEFAULT,
            segment_speed_scale=[1.0, 0.25],
        )
        self.assertGreater(slow.duration_s, fast.duration_s * 1.5)


class TestPerformance(unittest.TestCase):
    """9 轴 × 200 个点的规划速度（粗上限，别卡太紧）。"""

    def test_nine_axes_two_hundred_points(self) -> None:
        caps = {f"J{index}": Caps(20.0, 80.0) for index in range(1, 10)}
        waypoints = [
            {
                f"J{axis}": index * 8.0 * (1.0 if axis % 2 else -0.7)
                for axis in range(1, 10)
            }
            for index in range(200)
        ]
        started = time.perf_counter()
        path = plan_path(waypoints, caps=caps, default_caps=DEFAULT)
        elapsed = time.perf_counter() - started
        self.assertGreater(path.duration_s, 0.0)
        self.assertEqual(len(path.waypoint_times_s), 200)
        self.assertAlmostEqual(
            path.sample(path.duration_s)["J1"], waypoints[-1]["J1"], delta=1e-6
        )
        self.assertLess(elapsed, 1.5, f"9 轴 200 点规划耗时 {elapsed * 1000:.0f} ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
