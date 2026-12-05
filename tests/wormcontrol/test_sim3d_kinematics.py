"""3D 自旋链运动学的纯逻辑测试（不需要 Qt / 总线）。"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.sim3d.geometry import default_geometry  # noqa: E402
from wormcontrol.sim3d.kinematics import (  # noqa: E402
    Sim3DKinematicsError,
    TwistArm,
)
from wormcontrol.sim3d.math3d import angle_between_deg, v_dist, v_dot  # noqa: E402


def _assert_close(test: unittest.TestCase, a, b, tol: float = 1e-6) -> None:
    test.assertAlmostEqual(float(a), float(b), delta=tol)


def _assert_point(test: unittest.TestCase, a, b, tol: float = 1e-6) -> None:
    for index in range(3):
        _assert_close(test, a[index], b[index], tol)


class TwistArmTest(unittest.TestCase):
    def setUp(self) -> None:
        self.arm = default_geometry().build_arm()

    def test_zero_pose_matches_configured_points(self) -> None:
        pose = self.arm.zero_pose()
        self.assertEqual(len(pose.points), 8)
        for actual, expected in zip(pose.points, self.arm.zero_points):
            _assert_point(self, actual, expected)

    def test_lengths_and_90_degree_bends_are_preserved(self) -> None:
        angles = {"J1": 37.0, "J2": -120.0, "J3": 91.0, "J4": 5.0,
                  "J5": -44.0, "J6": 210.0, "J7": 13.0}
        pose = self.arm.pose(angles)
        for actual, expected in zip(pose.lengths, self.arm.lengths):
            _assert_close(self, actual, expected, 1e-9)
        for index in range(7):
            _assert_close(
                self,
                v_dist(pose.points[index], pose.points[index + 1]),
                self.arm.lengths[index],
                1e-9,
            )
        for index in range(6):
            self.assertAlmostEqual(
                angle_between_deg(pose.directions[index], pose.directions[index + 1]),
                90.0,
                delta=1e-6,
            )

    def test_zero_pose_is_centrally_symmetric(self) -> None:
        points = self.arm.zero_points
        center = self.arm.center
        for index in range(8):
            mirrored = tuple(2.0 * center[k] - points[index][k] for k in range(3))
            found = any(
                max(abs(mirrored[k] - point[k]) for k in range(3)) < 1e-9
                for point in points
            )
            self.assertTrue(found, f"点 {index} 的中心对称点不在零位里：{mirrored}")
        _assert_point(self, center, (50.0, 0.0, 450.0))

    def test_j1_spin_keeps_first_direction_and_turns_whole_arm(self) -> None:
        zero = self.arm.zero_pose()
        pose = self.arm.pose({"J1": 90.0})
        _assert_point(self, pose.directions[0], zero.directions[0])
        # 端点 (100,0,900) 绕竖轴转 90° 后到 (0,100,900)
        _assert_point(self, pose.tcp, (0.0, 100.0, 900.0), 1e-6)
        self.assertAlmostEqual(v_dist(zero.tcp, pose.tcp), math.sqrt(2.0) * 100.0, delta=1e-6)

    def test_j2_spin_keeps_second_direction_but_swings_rest(self) -> None:
        zero = self.arm.zero_pose()
        pose = self.arm.pose({"J2": 90.0})
        _assert_point(self, pose.directions[1], zero.directions[1])
        self.assertGreater(v_dist(zero.tcp, pose.tcp), 100.0)

    def test_each_joint_spin_moves_only_from_that_segment_onward(self) -> None:
        zero = self.arm.zero_pose()
        for index in range(7):
            name = self.arm.joints[index]
            pose = self.arm.pose({name: 90.0})
            # 该段之前的段完全不动
            for earlier in range(index + 1):
                _assert_point(self, pose.directions[earlier], zero.directions[earlier])
            # 该段之后必须真的变了：可能末端动，也可能只是后续段/最后一段截面转
            changed = v_dist(zero.tcp, pose.tcp) > 0.01
            if not changed:
                changed = any(
                    v_dist(zero.directions[later], pose.directions[later]) > 0.01
                    for later in range(index + 1, 7)
                )
            if not changed:
                changed = any(
                    v_dist(
                        (zero.frames[later][0][0], zero.frames[later][1][0], zero.frames[later][2][0]),
                        (pose.frames[later][0][0], pose.frames[later][1][0], pose.frames[later][2][0]),
                    )
                    > 0.01
                    for later in range(index, 7)
                )
            self.assertTrue(changed, f"{name} 转 90° 后画面没有任何变化")

    def test_360_degrees_returns_zero_pose(self) -> None:
        zero = self.arm.zero_pose()
        pose = self.arm.pose({name: 360.0 for name in self.arm.joints})
        for actual, expected in zip(pose.points, zero.points):
            _assert_point(self, actual, expected, 1e-6)

    def test_sequence_angles_and_missing_angles(self) -> None:
        zero = self.arm.zero_pose()
        pose = self.arm.pose([0.0] * 7)
        _assert_point(self, pose.tcp, zero.tcp)
        partial = self.arm.pose({"J1": 90.0})
        _assert_point(self, partial.tcp, (0.0, 100.0, 900.0))

    def test_sign_and_zero_offset(self) -> None:
        points = default_geometry().zero_points
        # 先测“正转 30°”与“反转 30°”不等价
        normal = TwistArm(points, self.arm.joints)
        flipped = TwistArm(
            points,
            self.arm.joints,
            spin_sign={"J2": -1},
        )
        a = normal.pose({"J2": 30.0}).tcp
        b = flipped.pose({"J2": 30.0}).tcp
        self.assertGreater(v_dist(a, b), 1.0)
        # 零点偏移：把 J2 的零点设成 30°，再给 30° 就应该回到零位
        shifted = TwistArm(
            points,
            self.arm.joints,
            spin_zero_deg={"J2": 30.0},
        )
        _assert_point(self, shifted.pose({"J2": 30.0}).tcp, self.arm.zero_pose().tcp)

    def test_invalid_zero_points_rejected(self) -> None:
        points = default_geometry().zero_points
        with self.assertRaises(Sim3DKinematicsError):
            TwistArm(points[:-1], self.arm.joints)
        with self.assertRaises(Sim3DKinematicsError):
            TwistArm([(0, 0, 0)] * 8, self.arm.joints)  # 全零段
        bad = list(points)
        bad[2] = (100.0, 0.0, 200.0)  # 第二段与第一段成 45°，不是 90°
        with self.assertRaises(Sim3DKinematicsError):
            TwistArm(bad, self.arm.joints)

    def test_invalid_angles_rejected(self) -> None:
        with self.assertRaises(Sim3DKinematicsError):
            self.arm.pose([0.0] * 6)
        with self.assertRaises(Sim3DKinematicsError):
            self.arm.pose({"J1": float("nan")})
        with self.assertRaises(Sim3DKinematicsError):
            self.arm.pose({"J1": "abc"})  # type: ignore[dict-item]
        with self.assertRaises(Sim3DKinematicsError):
            self.arm.pose("1234567")

    def test_center_and_span(self) -> None:
        _assert_point(self, self.arm.center, (50.0, 0.0, 450.0))
        self.assertAlmostEqual(self.arm.span, v_dist((0, 0, 0), (100, 0, 900)), delta=1e-6)


if __name__ == "__main__":
    unittest.main()
