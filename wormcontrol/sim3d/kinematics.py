"""7 段“自旋 + 固定 90° 弯”臂的运动学（仅用于 3D 显示）。

模型（与用户确认的实物一致）
----------------------------

- 7 段刚性杆，7 个电机 J1–J7；第 i 个电机让第 i 段绕**自身长度方向**自旋；
- 相邻两段之间的夹角是**固定 90°**，不随电机角度变化；
- 零位时第一段竖直，整条臂在一个平面内；具体零位点由几何配置给出；
- 首段电机 J1 相当于绕竖轴转的“转台”，只拧弯后面各段的弯曲平面。

变换顺序（``F_i`` 是零位局部坐标系，``B_i`` 是固定弯，``Rz`` 是绕段轴自旋）::

    R_1 = F_1 · Rz(s_1 · (θ_1 - z_1))
    R_i = R_{i-1} · B_{i-1} · Rz(s_i · (θ_i - z_i))
    P_i = P_{i-1} + R_i · (0, 0, l_i)
    B_{i-1} = F_{i-1}^T · F_i

``s_i`` 是 ``spin_sign``（默认 +1，右手定则沿该段指向下一段），``z_i`` 是
``spin_zero_deg``（电机零点与几何零点的偏差）。

本模块**不 import PySide6 / can / usb**，因此可以在没有界面的测试里验证零位、
段长、90° 弯和自旋。它只算显示坐标，**不下发任何运动指令、不做逆解**。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence

from .math3d import (
    Mat3,
    Vec3,
    angle_between_deg,
    as_vec3,
    mat_from_axis_angle,
    mat_mul,
    mat_transpose,
    mat_vec,
    v_add,
    v_dist,
    v_dot,
    v_len,
    v_norm,
    v_sub,
    frame_from_direction,
)


class Sim3DKinematicsError(ValueError):
    """几何/角度不合法（消息可直接显示给用户）。"""


@dataclass(frozen=True)
class ArmPose:
    """一次正运动学的结果（纯数据，界面只读）。"""

    points: tuple[Vec3, ...]
    """8 个关节点；``points[0]`` 是基座，``points[-1]`` 是 TCP。"""

    frames: tuple[Mat3, ...]
    """7 段的局部坐标系；第三列是段方向。"""

    directions: tuple[Vec3, ...]
    """7 段的单位方向。"""

    lengths: tuple[float, ...]
    """7 段长度（mm，与几何配置一致）。"""

    tcp: Vec3
    """末端点，等于 ``points[-1]``。"""

    center: Vec3
    """零位包围盒中心（相机默认对准这里）。"""


class TwistArm:
    """7 段自旋链。构造时校验几何，之后 ``pose()`` 是纯计算。"""

    def __init__(
        self,
        zero_points: Sequence[Sequence[float]],
        joint_names: Sequence[str],
        *,
        spin_sign: Optional[Mapping[str, float] | Sequence[float]] = None,
        spin_zero_deg: Optional[Mapping[str, float] | Sequence[float]] = None,
    ) -> None:
        points = tuple(as_vec3(point, f"零位点 {index}") for index, point in enumerate(zero_points))
        if len(points) != 8:
            raise Sim3DKinematicsError(
                f"零位点必须是 8 个（7 段的首尾），实际 {len(points)} 个"
            )
        names = tuple(str(name).strip() for name in joint_names)
        if len(names) != 7 or any(not name for name in names):
            raise Sim3DKinematicsError(
                f"关节名必须是 7 个非空字符串，实际 {list(names)!r}"
            )
        if len(set(names)) != 7:
            raise Sim3DKinematicsError(f"关节名有重复：{list(names)!r}")

        lengths: list[float] = []
        directions: list[Vec3] = []
        for index in range(7):
            vector = v_sub(points[index + 1], points[index])
            length = v_len(vector)
            if length <= 1e-9:
                raise Sim3DKinematicsError(f"第 {index + 1} 段长度为 0，无法建模")
            lengths.append(length)
            directions.append(v_norm(vector, f"第 {index + 1} 段方向"))

        for index in range(6):
            angle = angle_between_deg(directions[index], directions[index + 1])
            if abs(angle - 90.0) > 0.1:
                raise Sim3DKinematicsError(
                    f"第 {index + 1} 与第 {index + 2} 段的夹角应为 90°，"
                    f"实际 {angle:.2f}°"
                )

        self._points = points
        self._joints = names
        self._lengths = tuple(lengths)
        self._directions = tuple(directions)
        self._frames = tuple(frame_from_direction(direction) for direction in directions)
        self._bends = tuple(
            mat_mul(mat_transpose(self._frames[index]), self._frames[index + 1])
            for index in range(6)
        )
        self._signs = self._read_spin(
            spin_sign, default=1.0, where="spin_sign"
        )
        self._zeros = self._read_spin(
            spin_zero_deg, default=0.0, where="spin_zero_deg", integer=False
        )

        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        zs = [point[2] for point in points]
        self._center = (
            (min(xs) + max(xs)) / 2.0,
            (min(ys) + max(ys)) / 2.0,
            (min(zs) + max(zs)) / 2.0,
        )

    # ------------------------------------------------------------------
    # 只读属性
    # ------------------------------------------------------------------
    @property
    def joints(self) -> tuple[str, ...]:
        return self._joints

    @property
    def lengths(self) -> tuple[float, ...]:
        return self._lengths

    @property
    def zero_points(self) -> tuple[Vec3, ...]:
        return self._points

    @property
    def center(self) -> Vec3:
        return self._center

    @property
    def span(self) -> float:
        """零位包围盒对角线长度（相机取景用）。"""
        return v_dist(self._points[0], self._points[-1])

    @property
    def spin_sign(self) -> tuple[float, ...]:
        return self._signs

    @property
    def spin_zero_deg(self) -> tuple[float, ...]:
        return self._zeros

    # ------------------------------------------------------------------
    # 正运动学
    # ------------------------------------------------------------------
    def zero_pose(self) -> ArmPose:
        return self.pose({name: 0.0 for name in self._joints})

    def pose(self, angles_deg: Optional[Mapping[str, float] | Sequence[float]] = None) -> ArmPose:
        """按关节角（逻辑角，度）算显示姿态；缺省角度按 0 处理。"""
        angles = self._read_angles(angles_deg)
        points: list[Vec3] = [self._points[0]]
        frames: list[Mat3] = []
        directions: list[Vec3] = []

        for index in range(7):
            spin_deg = self._signs[index] * (angles[index] - self._zeros[index])
            spin = mat_from_axis_angle((0.0, 0.0, 1.0), math.radians(spin_deg))
            if index == 0:
                frame = mat_mul(self._frames[0], spin)
            else:
                frame = mat_mul(
                    mat_mul(frames[index - 1], self._bends[index - 1]), spin
                )
            direction = mat_vec(frame, (0.0, 0.0, 1.0))
            frames.append(frame)
            directions.append(direction)
            start = points[index]
            length = self._lengths[index]
            points.append(
                (
                    start[0] + direction[0] * length,
                    start[1] + direction[1] * length,
                    start[2] + direction[2] * length,
                )
            )

        return ArmPose(
            points=tuple(points),
            frames=tuple(frames),
            directions=tuple(directions),
            lengths=self._lengths,
            tcp=points[-1],
            center=self._center,
        )

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _read_angles(
        self, angles_deg: Optional[Mapping[str, float] | Sequence[float]]
    ) -> tuple[float, ...]:
        if angles_deg is None:
            return (0.0,) * 7
        if isinstance(angles_deg, Mapping):
            raw = [angles_deg.get(name, 0.0) for name in self._joints]
        elif isinstance(angles_deg, (str, bytes)):
            raise Sim3DKinematicsError("角度不能是字符串")
        else:
            raw = list(angles_deg)
            if len(raw) != 7:
                raise Sim3DKinematicsError(
                    f"角度必须是 7 个，实际 {len(raw)} 个"
                )
        values: list[float] = []
        for index, value in enumerate(raw):
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise Sim3DKinematicsError(
                    f"{self._joints[index]} 的角度不是数字：{value!r}"
                ) from exc
            if not math.isfinite(number):
                raise Sim3DKinematicsError(
                    f"{self._joints[index]} 的角度不是有限数：{value!r}"
                )
            values.append(number)
        return tuple(values)

    def _read_spin(
        self,
        raw: Optional[Mapping[str, float] | Sequence[float]],
        *,
        default: float,
        where: str,
        integer: bool = True,
    ) -> tuple[float, ...]:
        if raw is None:
            return (default,) * 7
        values: list[float] = []
        if isinstance(raw, Mapping):
            for name in self._joints:
                values.append(float(raw.get(name, default)))
        elif isinstance(raw, (str, bytes)):
            raise Sim3DKinematicsError(f"{where} 不能是字符串")
        else:
            values = [float(item) for item in raw]
            if len(values) != 7:
                raise Sim3DKinematicsError(
                    f"{where} 必须是 7 个，实际 {len(values)} 个"
                )
        for index, value in enumerate(values):
            if not math.isfinite(value):
                raise Sim3DKinematicsError(
                    f"{where} 第 {index + 1} 个值不是有限数：{value!r}"
                )
            if integer and value not in (-1.0, 1.0):
                raise Sim3DKinematicsError(
                    f"{where} 只能是 +1 或 -1（第 {index + 1} 个是 {value!r}）"
                )
        return tuple(values)


__all__ = [
    "ArmPose",
    "Sim3DKinematicsError",
    "TwistArm",
]
