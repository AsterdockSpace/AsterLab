"""3D 数学：只做 3D 仿真需要的向量与 3x3 旋转，不 import Qt / can / usb。

坐标与存储约定
--------------

- 右手系；``Vec3`` 是 ``(x, y, z)`` 元组；
- 矩阵用**行主序**的 3x3 元组：``M[r][c]``；``mat_vec(M, v)`` 计算 ``M · v``；
- 所有函数都不改传入对象，返回新元组；
- 非法输入（NaN / inf / 零向量）抛 ``ValueError``，消息可直接给界面兜底用。

为什么不用 numpy：requirements 故意只留 PySide6 + python-can；7 段臂只有
几十次矩阵乘法，纯 Python 足够快，而且这些函数能在**没有 Qt** 的测试里跑。
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple, TypeAlias

Vec3: TypeAlias = Tuple[float, float, float]
Mat3: TypeAlias = Tuple[
    Tuple[float, float, float],
    Tuple[float, float, float],
    Tuple[float, float, float],
]

_EPS = 1e-12


def _check_finite(value: float, where: str = "数值") -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{where}不是有限数：{value!r}")
    return number


def vec3(x: float, y: float, z: float) -> Vec3:
    return (_check_finite(x, "x"), _check_finite(y, "y"), _check_finite(z, "z"))


def as_vec3(value: Sequence[float], where: str = "向量") -> Vec3:
    """把任意长度为 3 的序列转成 Vec3；拒绝 bool / 非数。"""
    if isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError(f"{where}须为长度 3 的数组，收到 {value!r}")
    return (
        _check_finite(value[0], f"{where}[0]"),
        _check_finite(value[1], f"{where}[1]"),
        _check_finite(value[2], f"{where}[2]"),
    )


def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_mul(a: Vec3, scale: float) -> Vec3:
    return (a[0] * scale, a[1] * scale, a[2] * scale)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_len(a: Vec3) -> float:
    return math.sqrt(v_dot(a, a))


def v_dist(a: Vec3, b: Vec3) -> float:
    return v_len(v_sub(a, b))


def v_norm(a: Vec3, where: str = "向量") -> Vec3:
    length = v_len(a)
    if not math.isfinite(length) or length <= _EPS:
        raise ValueError(f"{where}长度为 0，无法归一化")
    return (a[0] / length, a[1] / length, a[2] / length)


def mat_identity() -> Mat3:
    return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def mat_mul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(
        tuple(sum(a[r][k] * b[k][c] for k in range(3)) for c in range(3))
        for r in range(3)
    )  # type: ignore[return-value]


def mat_vec(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def mat_transpose(m: Mat3) -> Mat3:
    return tuple(
        tuple(m[c][r] for c in range(3)) for r in range(3)
    )  # type: ignore[return-value]


def mat_from_columns(x: Vec3, y: Vec3, z: Vec3) -> Mat3:
    """三列分别是 x/y/z 轴。"""
    return (
        (x[0], y[0], z[0]),
        (x[1], y[1], z[1]),
        (x[2], y[2], z[2]),
    )


def mat_from_axis_angle(axis: Vec3, angle_rad: float) -> Mat3:
    """Rodrigues 公式：绕 ``axis`` 转 ``angle_rad``。"""
    x, y, z = v_norm(axis, "旋转轴")
    c = math.cos(float(angle_rad))
    s = math.sin(float(angle_rad))
    one_c = 1.0 - c
    return (
        (c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s),
        (y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s),
        (z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c),
    )


def mat_from_euler_deg(rx: float, ry: float, rz: float) -> Mat3:
    """按 X→Y→Z 的顺序旋转：``Rz · Ry · Rx``。

    3D 模型默认全 0；这个函数只用于 ``sim3d.json`` 的整机安装方向微调。
    """
    ax = mat_from_axis_angle((1.0, 0.0, 0.0), math.radians(float(rx)))
    ay = mat_from_axis_angle((0.0, 1.0, 0.0), math.radians(float(ry)))
    az = mat_from_axis_angle((0.0, 0.0, 1.0), math.radians(float(rz)))
    return mat_mul(az, mat_mul(ay, ax))


def rotate_vec(m: Mat3, v: Vec3) -> Vec3:
    return mat_vec(m, v)


def rotate_point(point: Vec3, rotation: Mat3, origin: Vec3 = (0.0, 0.0, 0.0)) -> Vec3:
    return v_add(mat_vec(rotation, v_sub(point, origin)), origin)


def frame_from_direction(direction: Vec3, up: Vec3 = (0.0, 1.0, 0.0)) -> Mat3:
    """构造一个局部坐标系：第三列沿 ``direction``，第一列尽量靠近 ``up``。

    7 段默认零位都在 XZ 平面内，``up=(0,1,0)`` 正好是平面法线，因此所有段的
    x 轴一致、固定弯都是绕局部 x 轴的 ±90°，数值最稳。
    """
    z = v_norm(direction, "段方向")
    helper = up
    if abs(v_dot(helper, z)) > 0.95:
        helper = (1.0, 0.0, 0.0)
    x = v_sub(helper, v_mul(z, v_dot(helper, z)))
    x = v_norm(x, "段坐标 x 轴")
    y = v_cross(z, x)
    return mat_from_columns(x, y, z)


def angle_between_deg(a: Vec3, b: Vec3) -> float:
    la, lb = v_len(a), v_len(b)
    if la <= _EPS or lb <= _EPS:
        raise ValueError("零长度向量没有夹角")
    cosine = v_dot(a, b) / (la * lb)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def clamp(value: float, low: float, high: float) -> float:
    return max(float(low), min(float(high), float(value)))


def mat_rows(m: Mat3) -> tuple[float, ...]:
    """展平成 16 个浮点（行主序，最后一行 0,0,0,1），供 Qt 画布用。"""
    return (
        m[0][0], m[0][1], m[0][2], 0.0,
        m[1][0], m[1][1], m[1][2], 0.0,
        m[2][0], m[2][1], m[2][2], 0.0,
        0.0, 0.0, 0.0, 1.0,
    )


__all__ = [
    "Mat3",
    "Vec3",
    "angle_between_deg",
    "as_vec3",
    "clamp",
    "frame_from_direction",
    "mat_from_axis_angle",
    "mat_from_columns",
    "mat_from_euler_deg",
    "mat_identity",
    "mat_mul",
    "mat_rows",
    "mat_transpose",
    "mat_vec",
    "rotate_point",
    "rotate_vec",
    "v_add",
    "v_cross",
    "v_dist",
    "v_dot",
    "v_len",
    "v_mul",
    "v_norm",
    "v_sub",
    "vec3",
]
