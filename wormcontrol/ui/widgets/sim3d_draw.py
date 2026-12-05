"""3D 画布的 QPainter 部分：HUD 与关节标签。

OpenGL 视图和软件线框视图都调这里，保证两边显示同样的相位/角度/抓手状态。
本模块只读 ``Sim3DModel``，不发任何动作。
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen
from PySide6.QtWidgets import QWidget

from wormlab.qt_runtime import ui_font

from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile

from .sim3d_scene import Sim3DModel, SimCamera

BG = QColor(10, 20, 28, 210)
BG_SOFT = QColor(10, 20, 28, 150)
TEXT = QColor(232, 241, 245)
MUTED = QColor(150, 170, 180)
ACCENT = QColor(79, 195, 247)
ACTIVE = QColor(255, 213, 79)
OK = QColor(129, 199, 132)
WARN = QColor(255, 183, 77)
ERROR = QColor(239, 83, 80)
ANCHOR = QColor(255, 167, 38)
PANEL_BORDER = QColor(255, 255, 255, 26)

SEGMENT_COLORS = (
    QColor(64, 196, 255),
    QColor(77, 208, 225),
    QColor(129, 212, 250),
    QColor(100, 181, 246),
    QColor(79, 195, 247),
    QColor(77, 208, 225),
    QColor(64, 196, 255),
)

_PHASE_TEXT = {
    "disconnected": "未连接",
    "ready": "就绪（保持中）",
    "jog": "点动中",
    "teach": "示教中（有轴松手）",
    "playback": "回放中",
    "stress_release": "放松中",
    "clamp": "锚点夹紧中",
    "estop": "急停（保持中）",
}

_ANCHOR_COLORS = {
    "clamped": OK,
    "released": MUTED,
    "moving": ANCHOR,
    "failed": ERROR,
    "offline": MUTED,
    "unknown": MUTED,
}


def phase_text(phase: object) -> str:
    value = getattr(phase, "value", phase)
    text = str(value or "").strip()
    return _PHASE_TEXT.get(text, text or "—")


def _font(point_size: float, *, bold: bool = False, mono: bool = False) -> QFont:
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont) if mono else QFont(ui_font())
    font.setPointSizeF(max(7.0, float(point_size)))
    font.setBold(bool(bold))
    return font


def _panel(painter: QPainter, rect: QRectF, color: QColor = BG) -> None:
    painter.setPen(QPen(PANEL_BORDER, 1.0))
    painter.setBrush(color)
    painter.drawRoundedRect(rect, 8.0, 8.0)
    painter.setPen(Qt.PenStyle.NoPen)


def joint_state_color(model: Sim3DModel, name: str) -> QColor:
    if name in model.active_axes:
        return ACTIVE
    state = model.joint_states.get(name, "offline")
    return {
        "ok": OK,
        "limit": WARN,
        "error": ERROR,
        "offline": MUTED,
    }.get(state, MUTED)


def anchor_color(state: str) -> QColor:
    return _ANCHOR_COLORS.get(str(state), MUTED)


def draw_joint_labels(
    painter: QPainter,
    rect: QRectF,
    model: Sim3DModel,
    camera: SimCamera,
    profile: UiProfile,
) -> None:
    """在关节附近画 J1–J7 / TCP 小标签（屏幕上，不参与深度）。"""
    pose = model.pose
    if pose is None:
        return
    painter.save()
    font = _font(max(8.0, profile.font_pt - 1.0), bold=True)
    painter.setFont(font)
    for index, point in enumerate(pose.points):
        projected = camera.project(point, rect.width(), rect.height())
        if projected is None:
            continue
        x, y, _depth = projected
        if not (0 <= x <= rect.width() and 0 <= y <= rect.height()):
            continue
        label = "TCP" if index == 7 else (f"J{index}" if index >= 1 else "L0")
        if index == 0:
            color = anchor_color(model.anchors[0].state) if model.anchors else ANCHOR
        elif index == 7:
            color = OK
        else:
            color = joint_state_color(model, f"J{index}")
        painter.setPen(QPen(QColor(0, 0, 0, 160), 3.0))
        painter.drawText(QPointF(x + 7, y - 7), label)
        painter.setPen(QPen(color, 1.0))
        painter.drawText(QPointF(x + 7, y - 7), label)
    painter.restore()


def draw_hud(
    painter: QPainter,
    rect: QRectF,
    model: Sim3DModel,
    camera: SimCamera,
    profile: UiProfile,
    *,
    mode_text: str = "",
    note: str = "",
) -> None:
    """画四角 HUD；在 GL 的 paintGL 和软件 paintEvent 里共用。"""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    width = rect.width()
    height = rect.height()
    margin = 10.0
    small = max(8.0, profile.font_pt - 1.0)
    normal = max(9.0, profile.font_pt)
    title = max(11.0, profile.font_pt + 2.0)

    if width < 260 or height < 180:
        painter.restore()
        return

    # ---- 左上：标题 / 相位 ----
    left_w = min(300.0, max(210.0, width * 0.28))
    left_rect = QRectF(margin, margin, left_w, 64.0)
    _panel(painter, left_rect)
    painter.setFont(_font(title, bold=True))
    painter.setPen(TEXT)
    painter.drawText(
        QRectF(left_rect.left() + 10, left_rect.top() + 6, left_rect.width() - 20, 24),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        "3D 仿真 · 仅仿真模式",
    )
    painter.setFont(_font(normal, bold=True))
    painter.setPen(ACCENT if model.connected else MUTED)
    painter.drawText(
        QRectF(left_rect.left() + 10, left_rect.top() + 30, left_rect.width() - 20, 22),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        phase_text(model.phase),
    )
    if mode_text:
        mode_line = f"{mode_text} · {model.fps:.0f} FPS"
        painter.setFont(_font(small))
        painter.setPen(MUTED)
        painter.drawText(
            QRectF(left_rect.left() + 10, left_rect.top() + 46, left_rect.width() - 20, 16),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            mode_line,
        )

    # ---- 右上：速度 / 正在动 ----
    right_w = min(260.0, max(190.0, width * 0.24))
    right_rect = QRectF(width - margin - right_w, margin, right_w, 64.0)
    _panel(painter, right_rect)
    painter.setFont(_font(normal, bold=True))
    painter.setPen(ACTIVE)
    painter.drawText(
        QRectF(right_rect.left() + 10, right_rect.top() + 6, right_rect.width() - 20, 24),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        f"速度 {model.speed_scale:.2f}×",
    )
    active = " ".join(model.active_axes) if model.active_axes else "—"
    painter.setFont(_font(small))
    painter.setPen(TEXT if model.active_axes else MUTED)
    painter.drawText(
        QRectF(right_rect.left() + 10, right_rect.top() + 32, right_rect.width() - 20, 24),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        f"正在动：{active}",
    )

    # ---- 左侧：七轴角度 ----
    row_h = 19.0
    angle_w = min(210.0, max(170.0, width * 0.19))
    angle_h = 34.0 + row_h * 7
    angle_rect = QRectF(margin, margin + 76.0, angle_w, angle_h)
    if angle_rect.bottom() < height - 90:
        _panel(painter, angle_rect, BG_SOFT)
        painter.setFont(_font(small, bold=True))
        painter.setPen(MUTED)
        painter.drawText(
            QRectF(angle_rect.left() + 10, angle_rect.top() + 5, angle_rect.width() - 20, 20),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "关节角度（显示 °）",
        )
        mono = _font(small, mono=True)
        painter.setFont(mono)
        names = model.arm.joints if model.arm is not None else ()
        for index, name in enumerate(names):
            angle = model.angles.get(name, 0.0)
            color = joint_state_color(model, name)
            y = angle_rect.top() + 26.0 + row_h * index
            painter.setPen(color)
            painter.drawText(
                QRectF(angle_rect.left() + 10, y, 38, row_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                name,
            )
            painter.drawText(
                QRectF(angle_rect.left() + 48, y, angle_rect.width() - 58, row_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{angle:+8.2f}",
            )

    # ---- 右侧：抓手 + TCP ----
    grip_w = min(270.0, max(200.0, width * 0.22))
    grip_h = 34.0 + 24.0 * max(1, len(model.anchors)) + 84.0
    grip_rect = QRectF(width - margin - grip_w, margin + 76.0, grip_w, grip_h)
    if grip_rect.bottom() < height - 90:
        _panel(painter, grip_rect, BG_SOFT)
        painter.setFont(_font(small, bold=True))
        painter.setPen(MUTED)
        painter.drawText(
            QRectF(grip_rect.left() + 10, grip_rect.top() + 5, grip_rect.width() - 20, 20),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "抓手 / 末端",
        )
        painter.setFont(_font(small))
        for index, anchor in enumerate(model.anchors):
            color = anchor_color(anchor.state)
            y = grip_rect.top() + 26.0 + 24.0 * index
            painter.setPen(color)
            painter.drawText(
                QRectF(grip_rect.left() + 10, y, 36, 22),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                anchor.name,
            )
            painter.drawText(
                QRectF(grip_rect.left() + 46, y, grip_rect.width() - 56, 22),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                anchor.label,
            )
        tcp = model.last_tcp
        tcp_y = grip_rect.bottom() - 76.0
        painter.setFont(_font(small, bold=True))
        painter.setPen(TEXT)
        painter.drawText(
            QRectF(grip_rect.left() + 10, tcp_y, grip_rect.width() - 20, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "TCP mm",
        )
        painter.setFont(_font(small, mono=True))
        painter.setPen(TEXT if tcp is not None else MUTED)
        if tcp is None:
            rows = ("X —", "Y —", "Z —")
        else:
            rows = (
                f"X {tcp[0]:+9.1f}",
                f"Y {tcp[1]:+9.1f}",
                f"Z {tcp[2]:+9.1f}",
            )
        for index, text in enumerate(rows):
            painter.drawText(
                QRectF(
                    grip_rect.left() + 10,
                    tcp_y + 18.0 + 18.0 * index,
                    grip_rect.width() - 20,
                    18,
                ),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                text,
            )

    # ---- 底部：手柄 / 相机提示 + 告警 ----
    bottom_h = 42.0 if profile.touch else 38.0
    bottom_rect = QRectF(margin, height - margin - bottom_h, width - margin * 2, bottom_h)
    _panel(painter, bottom_rect, QColor(10, 20, 28, 170))
    painter.setFont(_font(small))
    painter.setPen(MUTED)
    if model.gamepad_connected:
        gamepad_hint = (
            "手柄：已连接 · 沿用点动键位 · 摇杆/方向键点动 · LB/RB 抓手 · "
            "A 保持 · LT/RT 速度 · Start 切页 · Back 急停"
        )
    else:
        gamepad_hint = (
            "手柄：未连接 —— 3D 页只能看；点动/保持请先接手柄"
            "（顶栏/Esc 急停仍然有效）"
        )
    camera_hint = (
        "相机：单指旋转 · 双指缩放 · 双击复位"
        if profile.touch
        else "相机：左键拖动旋转 · 滚轮缩放 · 双击复位"
    )
    painter.drawText(
        QRectF(bottom_rect.left() + 10, bottom_rect.top() + 2, bottom_rect.width() - 20, 17),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        gamepad_hint,
    )
    painter.setPen(MUTED)
    painter.drawText(
        QRectF(bottom_rect.left() + 10, bottom_rect.top() + 19, bottom_rect.width() - 20, 17),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        camera_hint,
    )

    messages: list[str] = []
    if note:
        messages.append(note)
    if model.warnings:
        messages.append("告警：" + str(model.warnings[0]))
    if messages:
        text = "　".join(messages)
        painter.setFont(_font(small, bold=True))
        painter.setPen(WARN)
        painter.drawText(
            QRectF(
                bottom_rect.left() + 10,
                bottom_rect.top() - 24,
                bottom_rect.width() - 20,
                20,
            ),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            text,
        )

    if not model.connected:
        painter.setFont(_font(title, bold=True))
        painter.setPen(MUTED)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "未连接仿真")

    painter.restore()


__all__ = [
    "ACTIVE",
    "ANCHOR",
    "ERROR",
    "MUTED",
    "OK",
    "SEGMENT_COLORS",
    "TEXT",
    "WARN",
    "anchor_color",
    "draw_hud",
    "draw_joint_labels",
    "joint_state_color",
    "phase_text",
]
