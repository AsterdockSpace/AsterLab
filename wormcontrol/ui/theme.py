"""界面档（桌面 / 触屏）：尺寸、字号、样式表、启动参数与自动判定。

为什么单独一层
--------------

原来字号和尺寸散落在各个页面里，触屏要"整体放大"就必须改十几个文件。这里把
**所有可调的量**收进不可变的 :class:`UiProfile`，页面只接收 profile、不自己硬编码
尺寸。桌面档的数值与改动前一致，所以桌面外观不变。

自动判定只做"尽力而为"：Windows 上用 ``GetSystemMetrics(SM_DIGITIZER)`` 判断有没有
触摸数字化仪（和 XInput 一样是 ctypes，零依赖），再用屏幕尺寸兜底；判定失败时
保持桌面档，用户可以用 ``config.json`` 的 ``ui.touch`` 或 ``--touch`` 强制打开。

本模块不碰总线、不建窗口；样式表是纯字符串，方便单测。
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, replace
from typing import Mapping, Optional, Sequence

from wormcontrol.config import UiSettings

# 自动判定：逻辑宽度超过这个值就不算掌机（触摸笔记本保持桌面档）
_AUTO_MAX_WIDTH = 1500
_AUTO_MAX_INCHES = 10.5


@dataclass(frozen=True)
class UiProfile:
    """一套界面尺寸。``touch=False`` 时字段保持现状（不放大）。"""

    touch: bool
    scale: float = 1.0

    font_pt: float = 9.0
    button_min_height: int = 0
    button_min_width: int = 0
    tab_min_height: int = 0
    tab_min_width: int = 0
    list_row_height: int = 0
    slider_height: int = 0
    slider_handle: int = 0
    scrollbar_width: int = 0
    spacing: int = 6
    margin: int = 8
    estop_min_width: int = 0
    estop_min_height: int = 0
    light_px: int = 12
    title_pt: float = 9.0
    card_columns_threshold: int = 1100
    nav_width: int = 0
    nav_button_height: int = 0
    record_action_width: int = 0
    side_panel_width: int = 0

    def scaled(self, factor: float) -> "UiProfile":
        """再乘一个缩放系数（只用于触屏档；桌面档不做缩放）。"""
        factor = min(2.0, max(0.5, float(factor)))
        if not self.touch or abs(factor - 1.0) < 1e-9:
            return self

        def _px(value: int) -> int:
            return max(1, int(round(value * factor)))

        return replace(
            self,
            scale=self.scale * factor,
            font_pt=round(self.font_pt * factor, 1),
            button_min_height=_px(self.button_min_height),
            button_min_width=_px(self.button_min_width),
            tab_min_height=_px(self.tab_min_height),
            tab_min_width=_px(self.tab_min_width),
            list_row_height=_px(self.list_row_height),
            slider_height=_px(self.slider_height),
            slider_handle=_px(self.slider_handle),
            scrollbar_width=_px(self.scrollbar_width),
            spacing=_px(self.spacing),
            margin=_px(self.margin),
            estop_min_width=_px(self.estop_min_width),
            estop_min_height=_px(self.estop_min_height),
            light_px=_px(self.light_px),
            title_pt=round(self.title_pt * factor, 1),
            nav_width=_px(self.nav_width),
            nav_button_height=_px(self.nav_button_height),
            record_action_width=_px(self.record_action_width),
            side_panel_width=_px(self.side_panel_width),
        )


DESKTOP_PROFILE = UiProfile(
    touch=False,
    scale=1.0,
    font_pt=9.0,
    spacing=6,
    margin=8,
    light_px=12,
    title_pt=9.0,
)

TOUCH_PROFILE = UiProfile(
    touch=True,
    scale=1.0,
    font_pt=11.0,
    button_min_height=46,
    button_min_width=80,
    tab_min_height=48,
    tab_min_width=140,
    list_row_height=52,
    slider_height=48,
    slider_handle=34,
    scrollbar_width=18,
    spacing=8,
    margin=8,
    estop_min_width=200,
    estop_min_height=68,
    light_px=18,
    title_pt=11.0,
    nav_width=104,
    nav_button_height=64,
    record_action_width=320,
    side_panel_width=300,
)


def build_profile(*, touch: bool, scale: float = 1.0) -> UiProfile:
    """按开关与额外缩放造一个 profile（缩放系数限制在 0.75–1.5）。"""
    scale = min(1.5, max(0.75, float(scale)))
    if not touch:
        return DESKTOP_PROFILE
    return TOUCH_PROFILE.scaled(scale)


# --------------------------------------------------------------------------
# 自动判定
# --------------------------------------------------------------------------


def _env_touch_override(env: Optional[Mapping[str, str]] = None) -> Optional[bool]:
    raw = (env or os.environ).get("WORMCONTROL_TOUCH")
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in ("1", "true", "yes", "on", "touch"):
        return True
    if text in ("0", "false", "no", "off", "desktop"):
        return False
    return None


def has_touchscreen() -> bool:
    """这台机器有没有触摸数字化仪（Windows 优先，Qt 兜底）。"""
    if sys.platform.startswith("win"):
        try:
            import ctypes

            user32 = ctypes.windll.user32
            flags = int(user32.GetSystemMetrics(94))  # SM_DIGITIZER
            max_touches = int(user32.GetSystemMetrics(95))  # SM_MAXIMUMTOUCHES
            # NID_INTEGRATED_TOUCH=0x01, NID_EXTERNAL_TOUCH=0x02
            if (flags & 0x03) or max_touches > 0:
                return True
        except Exception:
            pass
    try:
        from PySide6.QtGui import QInputDevice

        for device in QInputDevice.devices():
            if "touch" in str(device.type()).lower():
                return True
    except Exception:
        pass
    return False


def resolve_touch_mode(
    configured: str,
    *,
    env: Optional[Mapping[str, str]] = None,
    has_touchscreen: bool = False,
    logical_size: tuple[int, int] = (1280, 720),
    physical_inches: Optional[float] = None,
    override: Optional[bool] = None,
) -> bool:
    """按“命令行 → 环境变量 → 配置 → 自动”决定是否触屏档。

    ``override`` 是命令行结果（``--touch``/``--no-touch``），优先级最高。
    """
    if override is not None:
        return bool(override)
    env_value = _env_touch_override(env)
    if env_value is not None:
        return env_value
    mode = str(configured or "auto").strip().lower()
    if mode == "on":
        return True
    if mode == "off":
        return False
    if not has_touchscreen:
        return False
    width = int(logical_size[0])
    if width <= _AUTO_MAX_WIDTH:
        return True
    if physical_inches is not None and 0 < physical_inches <= _AUTO_MAX_INCHES:
        return True
    return False


def _screen_diagonal_inches(screen: object) -> Optional[float]:
    try:
        size = screen.physicalSize()  # type: ignore[attr-defined]
        width_mm = float(size.width())
        height_mm = float(size.height())
        if width_mm > 0 and height_mm > 0:
            return math.hypot(width_mm, height_mm) / 25.4
    except Exception:
        pass
    return None


def profile_for_window(
    ui: UiSettings,
    *,
    override: Optional[bool] = None,
) -> UiProfile:
    """按配置 + 当前屏幕算出 profile；没有 QApplication 时退回桌面档。"""
    try:
        from PySide6.QtGui import QGuiApplication

        screen = QGuiApplication.primaryScreen()
        if screen is None:
            raise RuntimeError("没有屏幕")
        size = screen.size()
        logical_size = (int(size.width()), int(size.height()))
        inches = _screen_diagonal_inches(screen)
    except Exception:
        logical_size = (800, 600)
        inches = None
    touch = resolve_touch_mode(
        getattr(ui, "touch", "auto"),
        has_touchscreen=has_touchscreen(),
        logical_size=logical_size,
        physical_inches=inches,
        override=override,
    )
    return build_profile(touch=touch, scale=float(getattr(ui, "scale", 1.0) or 1.0))


# --------------------------------------------------------------------------
# 启动参数
# --------------------------------------------------------------------------


def parse_ui_args(argv: Sequence[str]) -> dict[str, object]:
    """解析 ``--touch/--no-touch/--fullscreen/--windowed/--ui-scale``。

    不认识的参数原样忽略（Qt 自己会消费剩下那些）。
    """
    result: dict[str, object] = {
        "touch": None,
        "fullscreen": None,
        "scale": None,
    }
    args = list(argv)
    index = 0
    while index < len(args):
        arg = str(args[index])
        if arg == "--touch":
            result["touch"] = True
        elif arg == "--no-touch":
            result["touch"] = False
        elif arg == "--fullscreen":
            result["fullscreen"] = True
        elif arg == "--windowed":
            result["fullscreen"] = False
        elif arg == "--ui-scale" and index + 1 < len(args):
            index += 1
            try:
                result["scale"] = float(args[index])
            except (TypeError, ValueError):
                pass
        elif arg.startswith("--ui-scale="):
            try:
                result["scale"] = float(arg.split("=", 1)[1])
            except (TypeError, ValueError):
                pass
        index += 1
    return result


# --------------------------------------------------------------------------
# 样式表
# --------------------------------------------------------------------------


def grid_columns(profile: UiProfile, viewport_width: int) -> int:
    """轴卡片列数：触屏档窄于阈值就单列，免得每张卡里的按钮挤成一团。"""
    if not profile.touch:
        return 2
    return 2 if int(viewport_width) >= profile.card_columns_threshold else 1


def build_stylesheet(profile: UiProfile) -> str:
    """触屏档的全局 QSS；桌面档返回空串（保持原样）。"""
    if not profile.touch:
        return ""
    unit = profile.slider_handle
    return f"""
QPushButton {{
    min-height: {profile.button_min_height}px;
    min-width: {profile.button_min_width}px;
    padding: 4px 14px;
    font-size: {profile.font_pt + 1:.0f}pt;
}}
QPushButton:disabled {{ color: #888888; }}
QTabBar::tab {{
    min-height: {profile.tab_min_height}px;
    min-width: {profile.tab_min_width}px;
    padding: 6px 18px;
    font-size: {profile.font_pt + 1:.0f}pt;
}}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    min-height: {profile.slider_height - 2}px;
    font-size: {profile.font_pt:.0f}pt;
    padding: 2px 6px;
}}
QCheckBox {{
    min-height: {profile.button_min_height}px;
    font-size: {profile.font_pt:.0f}pt;
}}
QCheckBox::indicator {{ width: 28px; height: 28px; }}
QListWidget::item {{
    min-height: {profile.list_row_height}px;
    padding: 6px 8px;
    font-size: {profile.font_pt:.0f}pt;
}}
QTreeWidget::item {{
    min-height: {profile.list_row_height - 4}px;
    font-size: {profile.font_pt:.0f}pt;
}}
QGroupBox {{
    font-size: {profile.font_pt:.0f}pt;
    margin-top: 18px;
    padding-top: 8px;
}}
QGroupBox::title {{ padding: 0 8px; }}
QScrollBar:vertical {{ width: {profile.scrollbar_width}px; }}
QScrollBar:horizontal {{ height: {profile.scrollbar_width}px; }}
QSlider {{ min-height: {profile.slider_height}px; }}
QSlider::groove:horizontal {{
    height: 12px;
    border-radius: 6px;
    background: #cfcfcf;
}}
QSlider::sub-page:horizontal, QSlider::add-page:horizontal {{
    background: #cfcfcf;
    border-radius: 6px;
}}
QSlider::handle:horizontal {{
    width: {unit}px;
    height: {unit}px;
    margin: -{(unit - 12) // 2}px 0;
    border-radius: {unit // 2}px;
    background: #1976d2;
}}
QMessageBox QPushButton, QDialog QPushButton {{
    min-height: {profile.button_min_height}px;
    min-width: 110px;
}}
QToolTip {{
    font-size: {profile.font_pt:.0f}pt;
    padding: 6px;
}}
"""


def apply_app_theme(app: object, profile: UiProfile) -> None:
    """把 profile 应用到整个 QApplication（字体 + 全局样式）。"""
    try:
        from PySide6.QtGui import QFont

        from wormlab.qt_runtime import ui_font

        font = QFont(ui_font())
        font.setPointSizeF(float(profile.font_pt))
        app.setFont(font)  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        app.setStyleSheet(build_stylesheet(profile))  # type: ignore[attr-defined]
    except Exception:
        pass


__all__ = [
    "DESKTOP_PROFILE",
    "TOUCH_PROFILE",
    "UiProfile",
    "apply_app_theme",
    "build_profile",
    "build_stylesheet",
    "grid_columns",
    "has_touchscreen",
    "parse_ui_args",
    "profile_for_window",
    "resolve_touch_mode",
]
