"""与业务无关的公共设施：诊断日志、链路健康、单位换算。"""

from __future__ import annotations

from .diag import DiagLog, diag, diag_log, diag_log_path
from .health import LinkHealth, is_fatal_io_error
from .units import (
    DEG_PER_RAD,
    clamp,
    deg_to_rad,
    dps_to_rad_s,
    rad_s_to_dps,
    rad_to_deg,
)

__all__ = [
    "DEG_PER_RAD",
    "DiagLog",
    "LinkHealth",
    "clamp",
    "deg_to_rad",
    "diag",
    "diag_log",
    "diag_log_path",
    "dps_to_rad_s",
    "is_fatal_io_error",
    "rad_s_to_dps",
    "rad_to_deg",
]
