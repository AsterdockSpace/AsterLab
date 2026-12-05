"""可点的 Xbox 手柄图（纯 QPainter，不依赖图片资源）。

只负责画图和命中测试；绑定逻辑在 :mod:`wormcontrol.ui.page_gamepad`。
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from wormlab.qt_runtime import ui_font


class XboxPadWidget(QWidget):
    """一张可点的 Xbox 手柄图。

    画的是"标准布局"：左摇杆在左、右摇杆在右下、ABXY 在右上、D-pad 在中下、
    LB/RB 在肩部、LT/RT 在最上面。插着手柄时它会实时显示摇杆位置、按键和扳机。
    """

    control_clicked = Signal(str)
    """点了图上的某个控件：``a`` / ``left_stick`` / ``dpad_up`` / ``lt`` …"""

    _DESIGN_W = 520.0
    _DESIGN_H = 360.0

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        compact: bool = False,
    ) -> None:
        super().__init__(parent)
        # 触屏档给编辑器让路：图还能看清按键，但不占掉半屏高度。
        if compact:
            self.setMinimumSize(280, 180)
        else:
            self.setMinimumSize(360, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self._state = None
        self._highlight = ""
        self._hover = ""
        self._caption = "点图上的控件，或直接改右边的表"
        self._scale = 1.0
        self._ox = 0.0
        self._oy = 0.0
        self._hits: list[tuple[str, QPainterPath]] = self._build_hits()
        self.setToolTip(
            "实时手柄图：摇杆会动、按键会亮。\n"
            "点一个控件，右边的表会跳到对应绑定。"
        )

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------
    def set_state(self, state: object) -> None:
        self._state = state
        self.update()

    def set_highlight(self, name: str) -> None:
        self._highlight = str(name or "")
        self.update()

    def set_caption(self, text: str) -> None:
        self._caption = str(text or "")
        self.update()

    # ------------------------------------------------------------------
    # 几何
    # ------------------------------------------------------------------
    @staticmethod
    def _circle(cx: float, cy: float, radius: float) -> QPainterPath:
        path = QPainterPath()
        path.addEllipse(QPointF(cx, cy), radius, radius)
        return path

    @staticmethod
    def _round_rect(
        x: float, y: float, w: float, h: float, r: float = 6.0
    ) -> QPainterPath:
        path = QPainterPath()
        path.addRoundedRect(QRectF(x, y, w, h), r, r)
        return path

    def _build_hits(self) -> list[tuple[str, QPainterPath]]:
        hits: list[tuple[str, QPainterPath]] = [
            ("lt", self._round_rect(92, 10, 96, 24, 8)),
            ("rt", self._round_rect(332, 10, 96, 24, 8)),
            ("lb", self._round_rect(84, 38, 108, 26, 9)),
            ("rb", self._round_rect(328, 38, 108, 26, 9)),
            ("left_stick", self._circle(166, 181, 44)),
            ("right_stick", self._circle(354, 228, 44)),
            ("start", self._circle(300, 145, 14)),
            ("back", self._circle(232, 145, 14)),
        ]
        cx, cy, arm, thick = 255.0, 242.0, 31.0, 20.0
        hits.extend(
            [
                ("dpad_up", self._round_rect(cx - thick / 2, cy - arm, thick, arm, 5)),
                ("dpad_down", self._round_rect(cx - thick / 2, cy, thick, arm, 5)),
                ("dpad_left", self._round_rect(cx - arm, cy - thick / 2, arm, thick, 5)),
                ("dpad_right", self._round_rect(cx, cy - thick / 2, arm, thick, 5)),
            ]
        )
        for name, x, y in (
            ("y", 405, 110),
            ("a", 405, 190),
            ("x", 367, 150),
            ("b", 443, 150),
        ):
            hits.append((name, self._circle(x, y, 21)))
        return hits

    # ------------------------------------------------------------------
    # 交互
    # ------------------------------------------------------------------
    def _to_design(self, point: QPointF) -> Optional[QPointF]:
        if self._scale <= 0.01:
            return None
        return QPointF(
            (point.x() - self._ox) / self._scale,
            (point.y() - self._oy) / self._scale,
        )

    def _hit_at(self, point: QPointF) -> str:
        design = self._to_design(point)
        if design is None:
            return ""
        for name, path in reversed(self._hits):
            if path.contains(design):
                return name
        return ""

    def _pressed(self, name: str) -> bool:
        state = self._state
        if state is None:
            return False
        try:
            return bool(state.pressed(name))
        except Exception:
            return False

    def _trigger(self, name: str) -> float:
        state = self._state
        if state is None:
            return 0.0
        try:
            return float(state.trigger(name))
        except Exception:
            return 0.0

    def _stick(self, name: str) -> float:
        state = self._state
        if state is None:
            return 0.0
        try:
            return float(getattr(state, name, 0.0))
        except (TypeError, ValueError):
            return 0.0

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.button() == Qt.MouseButton.LeftButton:
            name = self._hit_at(event.position())
            if name:
                self.control_clicked.emit(name)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        name = self._hit_at(event.position())
        if name != self._hover:
            self._hover = name
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if name
                else Qt.CursorShape.ArrowCursor
            )
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover:
            self._hover = ""
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        width = float(self.width())
        height = float(self.height())
        self._scale = min(
            width / self._DESIGN_W,
            height / self._DESIGN_H,
        )
        self._scale = max(0.1, self._scale)
        self._ox = (width - self._DESIGN_W * self._scale) / 2.0
        self._oy = (height - self._DESIGN_H * self._scale) / 2.0
        painter.translate(self._ox, self._oy)
        painter.scale(self._scale, self._scale)

        self._draw_body(painter)
        self._draw_shoulders(painter)
        self._draw_sticks(painter)
        self._draw_dpad(painter)
        self._draw_abxy(painter)
        self._draw_center_buttons(painter)
        self._draw_caption(painter)
        painter.end()

    def _draw_body(self, painter: QPainter) -> None:
        body = QPainterPath()
        body.moveTo(150, 68)
        body.cubicTo(188, 44, 332, 44, 370, 68)
        body.cubicTo(432, 84, 472, 150, 472, 250)
        body.cubicTo(472, 318, 442, 342, 404, 332)
        body.cubicTo(374, 323, 352, 276, 332, 242)
        body.lineTo(188, 242)
        body.cubicTo(168, 276, 146, 323, 116, 332)
        body.cubicTo(78, 342, 48, 318, 48, 250)
        body.cubicTo(48, 150, 88, 84, 150, 68)
        body.closeSubpath()
        painter.setPen(QPen(QColor("#111418"), 3))
        painter.setBrush(QColor("#2b3036"))
        painter.drawPath(body)

        # 一点高光，让手绘图不像一块黑砖
        highlight = QPainterPath()
        highlight.moveTo(150, 68)
        highlight.cubicTo(188, 44, 332, 44, 370, 68)
        highlight.cubicTo(420, 82, 455, 130, 465, 205)
        highlight.cubicTo(430, 130, 350, 100, 260, 100)
        highlight.cubicTo(180, 100, 120, 128, 58, 205)
        highlight.cubicTo(64, 130, 104, 82, 150, 68)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 12))
        painter.drawPath(highlight)

    def _draw_shoulders(self, painter: QPainter) -> None:
        for name, x, y, w, h in (
            ("lt", 92, 10, 96, 24),
            ("rt", 332, 10, 96, 24),
            ("lb", 84, 38, 108, 26),
            ("rb", 328, 38, 108, 26),
        ):
            active = name in ("lt", "rt") and self._trigger(name) >= 0.5
            active = active or (name in ("lb", "rb") and self._pressed(name))
            self._draw_control_base(
                painter,
                self._round_rect(x, y, w, h, 8),
                name,
                active=active,
                text=name.upper(),
                font_size=10,
            )
            if name in ("lt", "rt"):
                ratio = max(0.0, min(1.0, self._trigger(name)))
                if ratio > 0.0:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(67, 160, 71, 135))
                    inner = QRectF(
                        x + 3,
                        y + h - 3 - (h - 6) * ratio,
                        w - 6,
                        (h - 6) * ratio,
                    )
                    painter.drawRoundedRect(inner, 4, 4)

    def _draw_sticks(self, painter: QPainter) -> None:
        for name, cx, cy, slot_x, slot_y in (
            ("left_stick", 166.0, 181.0, "left_x", "left_y"),
            ("right_stick", 354.0, 228.0, "right_x", "right_y"),
        ):
            painter.setPen(QPen(QColor("#15191d"), 3))
            painter.setBrush(QColor("#1e2328"))
            painter.drawEllipse(QPointF(cx, cy), 42, 42)
            painter.setPen(QPen(QColor("#3d464f"), 2))
            painter.setBrush(QColor("#333b43"))
            painter.drawEllipse(QPointF(cx, cy), 33, 33)

            x = max(-1.0, min(1.0, self._stick(slot_x)))
            y = max(-1.0, min(1.0, self._stick(slot_y)))
            knob_x = cx + x * 20.0
            knob_y = cy - y * 20.0
            painter.setPen(QPen(QColor("#111418"), 2))
            painter.setBrush(QColor("#59636d"))
            painter.drawEllipse(QPointF(knob_x, knob_y), 18, 18)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 28))
            painter.drawEllipse(QPointF(knob_x - 5, knob_y - 6), 8, 5)

            if self._highlight == name or self._hover == name:
                painter.setPen(QPen(QColor("#1976d2"), 3))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(cx, cy), 45, 45)
            painter.setPen(QColor("#8d99a4"))
            painter.setFont(QFont(ui_font(), 8))
            painter.drawText(
                QRectF(cx - 30, cy + 44, 60, 16),
                Qt.AlignmentFlag.AlignCenter,
                "左摇杆" if name == "left_stick" else "右摇杆",
            )

    def _draw_dpad(self, painter: QPainter) -> None:
        cx, cy, arm, thick = 255.0, 242.0, 31.0, 20.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#1b2025"))
        painter.drawRoundedRect(
            QRectF(cx - thick / 2, cy - arm, thick, arm * 2), 5, 5
        )
        painter.drawRoundedRect(
            QRectF(cx - arm, cy - thick / 2, arm * 2, thick), 5, 5
        )
        for name, rect in (
            ("dpad_up", QRectF(cx - thick / 2, cy - arm, thick, arm)),
            ("dpad_down", QRectF(cx - thick / 2, cy, thick, arm)),
            ("dpad_left", QRectF(cx - arm, cy - thick / 2, arm, thick)),
            ("dpad_right", QRectF(cx, cy - thick / 2, arm, thick)),
        ):
            active = self._pressed(name)
            if active or self._highlight == name or self._hover == name:
                color = QColor("#43a047") if active else QColor("#1976d2")
                painter.setBrush(color)
                painter.drawRoundedRect(rect.adjusted(2, 2, -2, -2), 3, 3)
        if self._highlight in ("dpad_up", "dpad_down", "dpad_left", "dpad_right"):
            painter.setPen(QPen(QColor("#1976d2"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(
                QRectF(cx - arm - 3, cy - arm - 3, arm * 2 + 6, arm * 2 + 6), 7, 7
            )

    def _draw_abxy(self, painter: QPainter) -> None:
        colors = {
            "y": QColor("#d4af37"),
            "a": QColor("#43a047"),
            "x": QColor("#2f7fd0"),
            "b": QColor("#d04040"),
        }
        for name, x, y in (
            ("y", 405, 110),
            ("a", 405, 190),
            ("x", 367, 150),
            ("b", 443, 150),
        ):
            active = self._pressed(name)
            color = colors[name]
            painter.setPen(QPen(color.darker(150), 2))
            painter.setBrush(color if active else QColor("#242a30"))
            painter.drawEllipse(QPointF(x, y), 20, 20)
            if active:
                painter.setPen(QColor("#ffffff"))
            else:
                painter.setPen(color)
            painter.setFont(QFont(ui_font(), 13, QFont.Weight.Bold))
            painter.drawText(
                QRectF(x - 18, y - 16, 36, 32),
                Qt.AlignmentFlag.AlignCenter,
                name.upper(),
            )
            if self._highlight == name or self._hover == name:
                painter.setPen(QPen(QColor("#1976d2"), 3))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(x, y), 23, 23)

    def _draw_center_buttons(self, painter: QPainter) -> None:
        for name, x, y, text in (
            ("back", 232, 145, "▤"),
            ("start", 300, 145, "▶"),
        ):
            active = self._pressed(name)
            painter.setPen(QPen(QColor("#111418"), 2))
            painter.setBrush(QColor("#43a047") if active else QColor("#3a424a"))
            painter.drawEllipse(QPointF(x, y), 13, 13)
            painter.setPen(QColor("#e8eaed") if active else QColor("#aab4bd"))
            painter.setFont(QFont(ui_font(), 8))
            painter.drawText(
                QRectF(x - 12, y - 10, 24, 20),
                Qt.AlignmentFlag.AlignCenter,
                text,
            )
            if self._highlight == name or self._hover == name:
                painter.setPen(QPen(QColor("#1976d2"), 2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(x, y), 16, 16)

        # 中间的 Xbox 键只做装饰，不参与绑定
        painter.setPen(QPen(QColor("#3f484f"), 2))
        painter.setBrush(QColor("#22282d"))
        painter.drawEllipse(QPointF(266, 105), 15, 15)
        painter.setPen(QColor("#7d8993"))
        painter.setFont(QFont(ui_font(), 10, QFont.Weight.Bold))
        painter.drawText(
            QRectF(251, 95, 30, 20), Qt.AlignmentFlag.AlignCenter, "X"
        )

        painter.setPen(QColor("#7d8993"))
        painter.setFont(QFont(ui_font(), 7))
        painter.drawText(
            QRectF(214, 158, 36, 14), Qt.AlignmentFlag.AlignCenter, "BACK"
        )
        painter.drawText(
            QRectF(282, 158, 40, 14), Qt.AlignmentFlag.AlignCenter, "START"
        )
        painter.setPen(QColor("#606a73"))
        painter.drawText(
            QRectF(218, 0, 84, 12),
            Qt.AlignmentFlag.AlignCenter,
            "LT",
        )
        painter.drawText(
            QRectF(318, 0, 84, 12),
            Qt.AlignmentFlag.AlignCenter,
            "RT",
        )

    def _draw_control_base(
        self,
        painter: QPainter,
        path: QPainterPath,
        name: str,
        *,
        active: bool,
        text: str,
        font_size: int,
    ) -> None:
        selected = self._highlight == name or self._hover == name
        if active:
            fill = QColor("#43a047")
        elif selected:
            fill = QColor("#245f9e")
        else:
            fill = QColor("#3a424a")
        painter.setPen(QPen(QColor("#111418"), 2))
        painter.setBrush(fill)
        painter.drawPath(path)
        painter.setPen(
            QColor("#f2f4f6") if active or selected else QColor("#aab4bd")
        )
        painter.setFont(QFont(ui_font(), font_size, QFont.Weight.Bold))
        painter.drawText(path.boundingRect(), Qt.AlignmentFlag.AlignCenter, text)

    def _draw_caption(self, painter: QPainter) -> None:
        if not self._caption:
            return
        rect = QRectF(24, 344, 472, 16)
        painter.setPen(QColor("#8d99a4"))
        painter.setFont(QFont(ui_font(), 8))
        metrics = painter.fontMetrics()
        text = metrics.elidedText(
            self._caption,
            Qt.TextElideMode.ElideRight,
            int(rect.width()),
        )
        painter.drawText(
            rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            text,
        )


__all__ = ["XboxPadWidget"]
