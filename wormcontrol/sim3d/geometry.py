"""3D 仿真几何配置：``sim3d.json`` 的读取、校验与内置默认值。

为什么单独一份文件，不塞进 ``config.json``
------------------------------------------

``config.json`` 是电机/总线/安全的唯一真相，有自己的向后兼容与原子写回路径。
3D 模型只是**显示用的可选资源**：它坏了最多是 3D 页不好看，绝不该影响电机配置。
所以这里单独读 ``wormControl/sim3d.json``；文件不存在就用内置默认，文件写坏了
就退回默认并在 3D 页提示一行原因，不弹模态、不改 ``config.json``。

内部约定
--------

- 长度单位一律 mm；角度一律度。
- ``zero_points`` 是**最终世界坐标**（已经过 ``base_rotation_deg`` /
  ``base_position_mm`` 变换），8 个点、7 段；第一段默认竖直向上。
- 关节按 ``joints`` 的顺序对应 7 段：第 1 段由 J1 自旋，以此类推。
- ``spin_sign`` 取 +1/-1；``spin_zero_deg`` 是电机零点与几何零点的偏差。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from wormcontrol import paths

from .kinematics import Sim3DKinematicsError, TwistArm
from .math3d import (
    Vec3,
    as_vec3,
    mat_from_euler_deg,
    mat_vec,
    v_add,
)

FORMAT = "wormcontrol/sim3d/1"

LEGACY_FORMAT = "winworm/sim3d/1"
"""改名为 wormControl 之前写出的文件用的标识，内容相同，照常读取。"""

DEFAULT_JOINTS: tuple[str, ...] = ("J1", "J2", "J3", "J4", "J5", "J6", "J7")

#: 用户确认的平面折线，旋转成“第一段竖直向上”后的 3D 零位（mm）。
#: 原始折线：右100 / 上100 / 右350 / 下100 / 右350 / 上100 / 右100；
#: 这里把绘图平面的 x 映射到世界 z（竖直），y 映射到世界 x（水平）。
DEFAULT_ZERO_POINTS: tuple[Vec3, ...] = (
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 100.0),
    (100.0, 0.0, 100.0),
    (100.0, 0.0, 450.0),
    (0.0, 0.0, 450.0),
    (0.0, 0.0, 800.0),
    (100.0, 0.0, 800.0),
    (100.0, 0.0, 900.0),
)

DEFAULT_SPIN_SIGN: tuple[int, ...] = (1, 1, 1, 1, 1, 1, 1)
DEFAULT_SPIN_ZERO_DEG: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
DEFAULT_SEGMENT_WIDTH_MM = 28.0
DEFAULT_JOINT_RADIUS_MM = 22.0


class Sim3DGeometryError(ValueError):
    """``sim3d.json`` 不合法（消息可直接给用户看）。"""


@dataclass(frozen=True)
class Sim3DGeometry:
    """一份 3D 模型几何（不可变；改配置请重新 load）。"""

    joints: tuple[str, ...]
    zero_points: tuple[Vec3, ...]
    spin_sign: tuple[int, ...]
    spin_zero_deg: tuple[float, ...]
    base_position_mm: Vec3 = (0.0, 0.0, 0.0)
    base_rotation_deg: Vec3 = (0.0, 0.0, 0.0)
    segment_width_mm: float = DEFAULT_SEGMENT_WIDTH_MM
    joint_radius_mm: float = DEFAULT_JOINT_RADIUS_MM
    source: str = "内置默认"

    def build_arm(self) -> TwistArm:
        """按这份几何造一条可计算姿态的臂。"""
        signs = {name: value for name, value in zip(self.joints, self.spin_sign)}
        zeros = {name: value for name, value in zip(self.joints, self.spin_zero_deg)}
        return TwistArm(
            self.zero_points,
            self.joints,
            spin_sign=signs,
            spin_zero_deg=zeros,
        )

    def joint_index(self, name: str) -> Optional[int]:
        try:
            return self.joints.index(str(name))
        except ValueError:
            return None


def default_geometry() -> Sim3DGeometry:
    """内置默认模型：与用户描述的实机一致，不依赖任何文件。"""
    return Sim3DGeometry(
        joints=DEFAULT_JOINTS,
        zero_points=DEFAULT_ZERO_POINTS,
        spin_sign=DEFAULT_SPIN_SIGN,
        spin_zero_deg=DEFAULT_SPIN_ZERO_DEG,
        source="内置默认",
    )


def load_geometry(path: Optional[Path] = None) -> tuple[Sim3DGeometry, str]:
    """读 ``sim3d.json``；返回 ``(几何, 警告文本)``。

    - 文件不存在：``(默认几何, "")``，这是正常情况；
    - 文件存在但不合法：``(默认几何, 中文警告)``，界面显示警告但不崩；
    - 文件合法：``(几何, "")``。
    """
    target = Path(path) if path is not None else paths.sim3d_path()
    if not target.is_file():
        return default_geometry(), ""
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        return default_geometry(), f"3D 模型读不了（{target}）：{exc}；已用内置默认模型"
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        return (
            default_geometry(),
            f"3D 模型 JSON 有语法错误（{target}）：{exc}；已用内置默认模型",
        )
    try:
        return parse_geometry(raw, source=str(target)), ""
    except Sim3DGeometryError as exc:
        return default_geometry(), f"{exc}；已用内置默认模型"
    except Exception as exc:  # 兜底：任何解析问题都只影响 3D 页
        return (
            default_geometry(),
            f"3D 模型解析失败（{target}）：{exc}；已用内置默认模型",
        )


def parse_geometry(raw: object, *, source: str = "sim3d.json") -> Sim3DGeometry:
    """校验一份已解析的 JSON 字典并返回几何。"""
    if not isinstance(raw, Mapping):
        raise Sim3DGeometryError(
            f"3D 模型根须为对象，实际是 {type(raw).__name__}（{source}）"
        )

    fmt = raw.get("format", FORMAT)
    if fmt not in (FORMAT, LEGACY_FORMAT):
        raise Sim3DGeometryError(
            f"3D 模型 format 应为 {FORMAT!r}，实际 {fmt!r}（{source}）"
        )
    unit = raw.get("unit", "mm")
    if unit != "mm":
        raise Sim3DGeometryError(
            f"3D 模型 unit 目前只支持 'mm'，实际 {unit!r}（{source}）"
        )

    joints_raw = raw.get("joints")
    if not _is_sequence(joints_raw) or len(joints_raw) != 7:
        raise Sim3DGeometryError(f"3D 模型 joints 须为 7 个字符串（{source}）")
    joints = tuple(str(name).strip() for name in joints_raw)
    if any(not name for name in joints):
        raise Sim3DGeometryError(f"3D 模型 joints 里有空名字（{source}）")
    if len(set(joints)) != 7:
        raise Sim3DGeometryError(f"3D 模型 joints 有重复：{list(joints)!r}（{source}）")

    points_raw = raw.get("zero_points")
    if not _is_sequence(points_raw) or len(points_raw) != 8:
        raise Sim3DGeometryError(
            f"3D 模型 zero_points 须为 8 个三维点（{source}）"
        )
    try:
        local_points = tuple(
            as_vec3(point, f"zero_points[{index}]")
            for index, point in enumerate(points_raw)
        )
    except (TypeError, ValueError) as exc:
        raise Sim3DGeometryError(f"3D 模型 zero_points 不合法：{exc}") from exc

    base_position = _read_vec3(
        raw.get("base_position_mm", (0.0, 0.0, 0.0)), "base_position_mm"
    )
    base_rotation = _read_vec3(
        raw.get("base_rotation_deg", (0.0, 0.0, 0.0)), "base_rotation_deg"
    )
    rotation = mat_from_euler_deg(*base_rotation)
    world_points = tuple(
        v_add(mat_vec(rotation, point), base_position) for point in local_points
    )

    signs = _read_spin_map(
        raw.get("spin_sign"), joints, default=1, integer=True
    )
    zeros = _read_spin_map(
        raw.get("spin_zero_deg"), joints, default=0.0, integer=False
    )

    visual = raw.get("visual", {})
    if visual is None:
        visual = {}
    if not isinstance(visual, Mapping):
        raise Sim3DGeometryError(f"3D 模型 visual 须为对象（{source}）")
    width = _read_range(
        visual.get("segment_width_mm", DEFAULT_SEGMENT_WIDTH_MM),
        "visual.segment_width_mm",
        2.0,
        500.0,
    )
    radius = _read_range(
        visual.get("joint_radius_mm", DEFAULT_JOINT_RADIUS_MM),
        "visual.joint_radius_mm",
        2.0,
        500.0,
    )

    # 用同一套运动学校验 8 点 / 7 段 / 90° 弯；顺手把错误消息统一成中文。
    try:
        TwistArm(world_points, joints, spin_sign=dict(zip(joints, signs)),
                 spin_zero_deg=dict(zip(joints, zeros)))
    except Sim3DKinematicsError as exc:
        raise Sim3DGeometryError(f"3D 模型几何不合法：{exc}（{source}）") from exc

    return Sim3DGeometry(
        joints=joints,
        zero_points=world_points,
        spin_sign=signs,
        spin_zero_deg=zeros,
        base_position_mm=base_position,
        base_rotation_deg=base_rotation,
        segment_width_mm=width,
        joint_radius_mm=radius,
        source=source,
    )


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _read_vec3(value: object, where: str) -> Vec3:
    if not _is_sequence(value) or len(value) != 3:
        raise Sim3DGeometryError(f"3D 模型 {where} 须为 3 个数字")
    try:
        return as_vec3(value, where)
    except (TypeError, ValueError) as exc:
        raise Sim3DGeometryError(f"3D 模型 {where} 不合法：{exc}") from exc


def _read_spin_map(
    value: object,
    joints: Sequence[str],
    *,
    default: float,
    integer: bool,
) -> tuple:
    if value is None:
        return tuple(int(default) if integer else float(default) for _ in joints)
    if not isinstance(value, Mapping):
        raise Sim3DGeometryError(
            f"3D 模型 spin 字段须为对象（键为关节名），实际 {type(value).__name__}"
        )
    out: list[float] = []
    for name in joints:
        item = value.get(name, default)
        if isinstance(item, bool):
            raise Sim3DGeometryError(f"3D 模型 {name} 的 spin 值不能是 bool")
        try:
            number = float(item)
        except (TypeError, ValueError) as exc:
            raise Sim3DGeometryError(
                f"3D 模型 {name} 的 spin 值不是数字：{item!r}"
            ) from exc
        if not math.isfinite(number):
            raise Sim3DGeometryError(f"3D 模型 {name} 的 spin 值不是有限数：{item!r}")
        if integer and number not in (-1.0, 1.0):
            raise Sim3DGeometryError(
                f"3D 模型 {name} 的 spin_sign 只能是 +1 或 -1，实际 {item!r}"
            )
        out.append(number)
    return tuple(int(item) if integer else float(item) for item in out)


def _read_range(value: object, where: str, low: float, high: float) -> float:
    if isinstance(value, bool):
        raise Sim3DGeometryError(f"3D 模型 {where} 不能是 bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise Sim3DGeometryError(f"3D 模型 {where} 不是数字：{value!r}") from exc
    if not math.isfinite(number) or not (low <= number <= high):
        raise Sim3DGeometryError(
            f"3D 模型 {where} 须在 {low:g}–{high:g} mm 之间，实际 {number:g}"
        )
    return number


__all__ = [
    "DEFAULT_JOINTS",
    "DEFAULT_JOINT_RADIUS_MM",
    "DEFAULT_SEGMENT_WIDTH_MM",
    "DEFAULT_SPIN_SIGN",
    "DEFAULT_SPIN_ZERO_DEG",
    "DEFAULT_ZERO_POINTS",
    "FORMAT",
    "Sim3DGeometry",
    "Sim3DGeometryError",
    "default_geometry",
    "load_geometry",
    "parse_geometry",
]
