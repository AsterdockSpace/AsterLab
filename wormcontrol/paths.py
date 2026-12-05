"""路径约定：wormcontrol 在 WormLab 仓库里的位置。

三类文件，各有一处：

1. **源码**：仓库根目录下的 ``wormcontrol/`` 包。
2. **配置与程序库**：``config/wormcontrol/``，放 ``config.json``、``gamepad.json``、
   ``sim3d.json`` 和 ``programs/``。设置页把学到的锚点位置和软限位写回这里。
3. **运行数据**：``local/wormcontrol/``，放日志、录制草稿和诊断报告。``local/`` 是本机
   专用目录，不进版本控制。环境变量 ``WORMCONTROL_DATA_DIR`` 可以把它改到别处。

所有函数都不创建目录、不抛异常（``ensure_*`` 前缀的才创建），方便被自检与测试调用。
"""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "wormControl"
"""界面标题和快捷方式的显示名。"""


def app_root() -> Path:
    """仓库根目录（本文件在 ``wormcontrol/`` 下一层）。"""
    return Path(__file__).resolve().parent.parent


def package_dir() -> Path:
    """包目录：``wormcontrol/``（只用于读随包资源，不往里写）。"""
    return Path(__file__).resolve().parent


def config_dir() -> Path:
    """配置目录：``config/wormcontrol/``。"""
    return app_root() / "config" / "wormcontrol"


def config_path() -> Path:
    """轴表 / 总线参数：``config/wormcontrol/config.json``。"""
    return config_dir() / "config.json"


def gamepad_path() -> Path:
    """手柄映射：``config/wormcontrol/gamepad.json``。"""
    return config_dir() / "gamepad.json"


def sim3d_path() -> Path:
    """3D 仿真几何：``config/wormcontrol/sim3d.json``（可选，缺失用内置默认）。"""
    return config_dir() / "sim3d.json"


def programs_dir() -> Path:
    """录制程序目录：``config/wormcontrol/programs/``。"""
    return config_dir() / "programs"


def data_dir() -> Path:
    """运行数据根：``WORMCONTROL_DATA_DIR``，未设置时为 ``local/wormcontrol/``。

    每次调用都重新读环境变量，所以运行期改 ``WORMCONTROL_DATA_DIR`` 立刻生效。
    """
    override = os.environ.get("WORMCONTROL_DATA_DIR")
    if override:
        return Path(override)
    return app_root() / "local" / "wormcontrol"


def logs_dir() -> Path:
    """日志目录：``<data_dir>/logs``。"""
    return data_dir() / "logs"


def diag_log_path() -> Path:
    """滚动诊断日志：``<logs>/can_diag.log``。"""
    return logs_dir() / "can_diag.log"


def crash_log_path() -> Path:
    """未捕获异常栈：``<logs>/crash.log``。"""
    return logs_dir() / "crash.log"


def drafts_dir() -> Path:
    """录制草稿（每 5 秒自动存）：``<data_dir>/drafts``。"""
    return data_dir() / "drafts"


def reports_dir() -> Path:
    """诊断报告导出目录：``<data_dir>/reports``。"""
    return data_dir() / "reports"


def ensure_dir(path: Path) -> Path:
    """尽力创建目录；失败**不抛**（调用方是日志/草稿，不该因为只读盘崩掉）。"""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return path


def ensure_logs_dir() -> Path:
    return ensure_dir(logs_dir())


def ensure_drafts_dir() -> Path:
    return ensure_dir(drafts_dir())


def describe() -> dict[str, str]:
    """给诊断报告用的一览（不需要文件存在）。"""
    return {
        "仓库目录": str(app_root()),
        "配置文件": str(config_path()),
        "手柄映射": str(gamepad_path()),
        "3D 模型": str(sim3d_path()),
        "程序库": str(programs_dir()),
        "运行数据": str(data_dir()),
        "日志": str(logs_dir()),
    }


__all__ = [
    "APP_NAME",
    "app_root",
    "config_dir",
    "config_path",
    "crash_log_path",
    "data_dir",
    "describe",
    "diag_log_path",
    "drafts_dir",
    "ensure_dir",
    "ensure_drafts_dir",
    "ensure_logs_dir",
    "gamepad_path",
    "logs_dir",
    "package_dir",
    "programs_dir",
    "reports_dir",
    "sim3d_path",
]
