"""软件线框 3D 视图：OpenGL 不可用/离屏时的兜底。

不追求真实光照，只保证：

- 和 OpenGL 视图共用同一套 ``Sim3DModel`` / ``SimCamera``；
- 能画出可辨认的 7 段折线、关节、抓手、地面网格和 HUD；
- 在 ``QT_QPA_PLATFORM=offscreen`` 的测试里也能真的画出来（QPainter，无需 GL）。
"""

from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile

from .sim3d_draw import (
    ANCHOR,
    ERROR,
    MUTED,
    OK,
    SEGMENT_COLORS,
    TEXT,
    WARN,
    anchor_color,
    draw_hud,
    draw_joint_labels,
    joint_state_color,
)
from .sim3d_scene import Sim3DModel, SimCamera


class SoftSim3DView(QWidget):
    """QPainter 线框视图。"""

    def __init__(
        self,
        model: Sim3DModel,
        camera: SimCamera,
        profile: Optional[UiProfile] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.model = model
        self.camera = camera
        self.profile = profile or DESKTOP_PROFILE
        self.mode_text = "软件绘制"
        self.note = ""
        self.frame_count = 0
        self.setMinimumSize(320, 240)
        self.setAutoFillBackground(False)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    # ------------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802
        self.frame_count += 1
        self.model.note_frame()
        painter = QPainter(self)
        try:
            self._paint(painter)
        finally:
            painter.end()

    def _paint(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        gradient = QLinearGradient(0.0, 0.0, 0.0, rect.height())
        gradient.setColorAt(0.0, QColor(10, 20, 29))
        gradient.setColorAt(1.0, QColor(22, 40, 52))
        painter.fillRect(rect, gradient)

        self._draw_grid(painter, rect)
        self._draw_axes(painter, rect)
        self._draw_trail(painter, rect)
        self._draw_arm(painter, rect)
        draw_joint_labels(painter, rect, self.model, self.camera, self.profile)
        draw_hud(
            painter,
            rect,
            self.model,
            self.camera,
            self.profile,
            mode_text=self.mode_text,
            note=self.note,
        )

    # ------------------------------------------------------------------
    def _project(self, point, rect: QRectF) -> Optional[tuple[float, float, float]]:
        return self.camera.project(point, rect.width(), rect.height())

    def _draw_grid(self, painter: QPainter, rect: QRectF) -> None:
        painter.save()
        painter.setPen(QPen(QColor(90, 130, 155, 55), 1.0))
        low, high, step = -600, 1200, 150
        value = low
        while value <= high:
            a = self._project((value, low, 0.0), rect)
            b = self._project((value, high, 0.0), rect)
            if a is not None and b is not None:
                painter.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))
            a = self._project((low, value, 0.0), rect)
            b = self._project((high, value, 0.0), rect)
            if a is not None and b is not None:
                painter.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))
            value += step
        painter.restore()

    def _draw_axes(self, painter: QPainter, rect: QRectF) -> None:
        origin = self._project((0.0, 0.0, 0.0), rect)
        if origin is None:
            return
        painter.save()
        painter.setFont(painter.font())
        for endpoint, color, label in (
            ((200.0, 0.0, 0.0), QColor(239, 83, 80), "X"),
            ((0.0, 200.0, 0.0), QColor(129, 199, 132), "Y"),
            ((0.0, 0.0, 250.0), QColor(79, 195, 247), "Z"),
        ):
            projected = self._project(endpoint, rect)
            if projected is None:
                continue
            painter.setPen(QPen(color, 2.0))
            painter.drawLine(QPointF(origin[0], origin[1]), QPointF(projected[0], projected[1]))
            painter.drawText(QPointF(projected[0] + 4, projected[1] - 4), label)
        painter.restore()

    def _draw_trail(self, painter: QPainter, rect: QRectF) -> None:
        if len(self.model.trail) < 2:
            return
        points: list[QPointF] = []
        for point in self.model.trail:
            projected = self._project(point, rect)
            if projected is not None:
                points.append(QPointF(projected[0], projected[1]))
        if len(points) < 2:
            return
        painter.save()
        painter.setPen(QPen(QColor(255, 213, 79, 90), 1.5))
        painter.drawPolyline(QPolygonF(points))
        painter.restore()

    def _draw_arm(self, painter: QPainter, rect: QRectF) -> None:
        pose = self.model.pose
        if pose is None:
            return
        eye = self.camera.eye()
        segments: list[tuple[float, int]] = []
        for index in range(7):
            midpoint = tuple(
                (pose.points[index][axis] + pose.points[index + 1][axis]) / 2.0
                for axis in range(3)
            )
            distance = math.dist(
                (midpoint[0], midpoint[1], midpoint[2]),
                (eye.x(), eye.y(), eye.z()),
            )
            segments.append((distance, index))
        segments.sort(reverse=True)

        painter.save()
        for _distance, index in segments:
            start = self._project(pose.points[index], rect)
            end = self._project(pose.points[index + 1], rect)
            if start is None or end is None:
                continue
            name = (
                self.model.arm.joints[index]
                if self.model.arm is not None
                else f"J{index + 1}"
            )
            color = self._segment_color(name, index)
            p0 = QPointF(start[0], start[1])
            p1 = QPointF(end[0], end[1])
            painter.setPen(QPen(QColor(0, 0, 0, 120), 13.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(p0 + QPointF(2.0, 3.0), p1 + QPointF(2.0, 3.0))
            painter.setPen(QPen(color.darker(160), 11.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(p0, p1)
            painter.setPen(QPen(color, 7.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(p0, p1)
            painter.setPen(QPen(QColor(255, 255, 255, 70), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(p0, p1)
        painter.restore()

        # 关节圆点
        painter.save()
        for index, point in enumerate(pose.points):
            projected = self._project(point, rect)
            if projected is None:
                continue
            if index == 0 or index == 7:
                color = anchor_color(
                    self.model.anchors[0].state if index == 0 and self.model.anchors else
                    (self.model.anchors[-1].state if self.model.anchors else "unknown")
                )
                radius = 10.0
            else:
                name = self.model.arm.joints[index - 1] if self.model.arm else f"J{index}"
                color = joint_state_color(self.model, name)
                radius = 7.0
            painter.setPen(QPen(QColor(8, 16, 22), 2.0))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(projected[0], projected[1]), radius, radius)
        painter.restore()

        # 抓手：端点附近画一个 C 形，开/合直观
        if self.model.anchors:
            for point, anchor in zip((pose.points[0], pose.points[-1]), self.model.anchors):
                projected = self._project(point, rect)
                if projected is None:
                    continue
                color = anchor_color(anchor.state)
                painter.save()
                painter.setPen(QPen(color, 3.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawArc(
                    QRectF(projected[0] - 16, projected[1] - 16, 32, 32),
                    30 * 16,
                    300 * 16,
                )
                painter.restore()

    def _segment_color(self, name: str, index: int) -> QColor:
        if name in self.model.active_axes:
            return QColor(255, 213, 79)
        state = self.model.joint_states.get(name, "ok")
        if state == "error":
            return QColor(239, 83, 80)
        if state == "offline":
            return QColor(120, 130, 138)
        if state == "limit":
            return QColor(255, 183, 77)
        return SEGMENT_COLORS[index % len(SEGMENT_COLORS)]


__all__ = ["SoftSim3DView"]
