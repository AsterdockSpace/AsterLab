"""单位换算与数值小工具（无副作用、无依赖）。

约定
----
- 鑫械技（YF 系列）：对外统一用 **度 / 度每秒**，协议里是 0.01 dps/LSB。
- 达妙（DM-J4310 族）：对外统一用 **弧度 / 弧度每秒**，协议里是 float32。

界面一律显示角度（°），因此界面对话框与会话层要显式换算；换算函数只在本模块
实现一份，避免各处再写 ``* 180 / math.pi`` 这种魔数。
"""

from __future__ import annotations

import math

DEG_PER_RAD = 180.0 / math.pi
"""1 rad = 57.29577951308232°。"""


def clamp(value: float, low: float, high: float) -> float:
    """把 ``value`` 夹在 ``[low, high]`` 内（``low > high`` 时按 ``high`` 处理）。"""
    if low > high:
        low, high = high, low
    if value < low:
        return low
    if value > high:
        return high
    return value


def rad_to_deg(rad: float) -> float:
    """弧度 → 度。"""
    return float(rad) * DEG_PER_RAD


def deg_to_rad(deg: float) -> float:
    """度 → 弧度。"""
    return float(deg) / DEG_PER_RAD


def rad_s_to_dps(rad_s: float) -> float:
    """弧度每秒 → 度每秒。"""
    return float(rad_s) * DEG_PER_RAD


def dps_to_rad_s(dps: float) -> float:
    """度每秒 → 弧度每秒。"""
    return float(dps) / DEG_PER_RAD
