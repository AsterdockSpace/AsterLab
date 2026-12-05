"""3D 仿真内部实现包：纯几何 / 运动学 / 配置解析。

**公开入口**（界面与测试）::

    from wormcontrol.sim3d.geometry import load_geometry, default_geometry
    from wormcontrol.sim3d.kinematics import TwistArm, ArmPose

本包**不 import PySide6 / can / usb**；OpenGL/QPainter 在 ``wormcontrol/ui/widgets`` 里。
它只算显示坐标，不下发运动、不做逆解——这是用户批准的“仅显示用 FK”边界。
"""

from __future__ import annotations

from .geometry import (
    DEFAULT_JOINTS,
    DEFAULT_ZERO_POINTS,
    Sim3DGeometry,
    Sim3DGeometryError,
    default_geometry,
    load_geometry,
    parse_geometry,
)
from .kinematics import ArmPose, Sim3DKinematicsError, TwistArm
from .math3d import Mat3, Vec3

__all__ = [
    "ArmPose",
    "DEFAULT_JOINTS",
    "DEFAULT_ZERO_POINTS",
    "Mat3",
    "Sim3DGeometry",
    "Sim3DGeometryError",
    "Sim3DKinematicsError",
    "TwistArm",
    "Vec3",
    "default_geometry",
    "load_geometry",
    "parse_geometry",
]
