"""3D 视图外壳：OpenGL 主视图 + 软件线框兜底，并处理鼠标/触摸相机。

选择规则：

- 正常桌面：OpenGL 3.3；
- ``QT_QPA_PLATFORM=offscreen``（冒烟/单测）或 ``WORMCONTROL_3D=software``：软件线框；
- GL 上下文/着色器失败：自动切到软件线框，HUD 标“软件绘制”。

外壳负责鼠标/触摸，子视图设 ``WA_TransparentForMouseEvents``，避免两套事件处理
打架。它只读模型，不发运动指令。
"""

from __future__ import annotations

import math
import os
from typing import Optional, Sequence

from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtWidgets import QApplication, QStackedLayout, QWidget

from wormcontrol.sim3d.geometry import Sim3DGeometry
from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile

from .sim3d_gl import GlSim3DView
from .sim3d_scene import Sim3DModel, SimCamera
from .sim3d_soft import SoftSim3DView

_MODE_ENV = "WORMCONTROL_3D"


def _software_requested() -> bool:
    value = os.environ.get(_MODE_ENV, "").strip().lower()
    return value in ("software", "soft", "off", "0", "qpainter")


def _gl_requested() -> bool:
    value = os.environ.get(_MODE_ENV, "").strip().lower()
    return value in ("gl", "opengl", "3d", "1")


class Sim3DView(QWidget):
    """3D 画布外壳。"""

    status = Signal(str)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        profile: Optional[UiProfile] = None,
    ) -> None:
        super().__init__(parent)
        self.profile = profile or DESKTOP_PROFILE
        self.model = Sim3DModel()
        self.camera = SimCamera()
        self.note = ""
        self._last_mouse: Optional[QPointF] = None
        self._touch_last: dict[int, QPointF] = {}
        self._touch_distance: Optional[float] = None

        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        self.setSizePolicy(
            self.sizePolicy().horizontalPolicy(),
            self.sizePolicy().verticalPolicy(),
        )

        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)
        self._soft = SoftSim3DView(self.model, self.camera, self.profile, self)
        self._use_gl = self._initial_gl_choice()
        self._gl = None
        if self._use_gl:
            self._gl = GlSim3DView(self.model, self.camera, self.profile, self)
            self._gl.failed.connect(self._on_gl_failed)
            self._stack.addWidget(self._gl)
        self._stack.addWidget(self._soft)
        self._mode_text = "OpenGL 3.3" if self._use_gl else self._software_mode_text()
        self._apply_mode()
        self._update_texts()

    # ------------------------------------------------------------------
    def _initial_gl_choice(self) -> bool:
        if _software_requested():
            return False
        if _gl_requested():
            return True
        try:
            platform = str(QApplication.platformName() or "").lower()
        except Exception:
            platform = ""
        if platform in ("offscreen", "minimal", "vnc"):
            return False
        return True

    def _software_mode_text(self) -> str:
        try:
            platform = str(QApplication.platformName() or "").lower()
        except Exception:
            platform = ""
        if platform in ("offscreen", "minimal"):
            return "软件绘制（离屏测试）"
        return "软件绘制（OpenGL 不可用）"

    def _apply_mode(self) -> None:
        if self._use_gl and self._gl is not None:
            self._stack.setCurrentWidget(self._gl)
        else:
            self._stack.setCurrentWidget(self._soft)
        self._update_texts()

    def _update_texts(self) -> None:
        note = self.note
        self._soft.mode_text = self._mode_text
        self._soft.note = note
        if self._gl is not None:
            self._gl.mode_text = self._mode_text
            self._gl.note = note

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------
    @property
    def render_mode(self) -> str:
        return "opengl" if self._use_gl and self._gl is not None else "software"

    @property
    def mode_text(self) -> str:
        return self._mode_text

    @property
    def last_tcp(self):
        return self.model.last_tcp

    @property
    def frame_count(self) -> int:
        """已绘制帧数（诊断/测试用；不显示在界面上）。"""
        if self._use_gl and self._gl is not None:
            return int(self._gl.frame_count)
        return int(self._soft.frame_count)

    def set_geometry(self, geometry: Sim3DGeometry, warning: str = "") -> None:
        self.model.set_geometry(geometry)
        self.camera.reset(self.model.center, self.model.span)
        self.note = str(warning or "")
        self._update_texts()
        self._refresh()

    def set_anchor_names(self, names: Sequence[str]) -> None:
        self.model.set_anchor_names(names)

    def set_gamepad_state(self, connected: bool, text: str = "") -> None:
        self.model.set_gamepad_state(connected, text)
        self._refresh()

    def set_session(self, session: object | None) -> None:
        if session is None:
            self.model.clear()
            self._refresh()
            return
        try:
            anchors = tuple(axis.name for axis in session.config.anchors)  # type: ignore[attr-defined]
        except Exception:
            anchors = ("L0", "L8")
        self.model.set_anchor_names(anchors)

    def set_snapshot(
        self,
        snapshot: object,
        *,
        active_axes: Sequence[str] = (),
        speed_scale: float = 1.0,
    ) -> None:
        self.model.update(
            snapshot,
            active_axes=active_axes,
            speed_scale=speed_scale,
        )
        self._refresh()

    def clear_active(self) -> None:
        self.model.active_axes = ()
        self._refresh()

    def reset_camera(self) -> None:
        self.camera.reset(self.model.center, self.model.span)
        self._refresh()

    def set_note(self, note: str) -> None:
        self.note = str(note or "")
        self._update_texts()
        self._refresh()

    # ------------------------------------------------------------------
    def _refresh(self) -> None:
        if self._use_gl and self._gl is not None:
            self._gl.update()
        else:
            self._soft.update()

    def _on_gl_failed(self, text: str) -> None:
        if not self._use_gl:
            return
        self._use_gl = False
        self._mode_text = self._software_mode_text()
        self._apply_mode()
        self.status.emit(f"OpenGL 不可用，已退回软件绘制：{text}")
        self._refresh()

    # ------------------------------------------------------------------
    # 鼠标 / 触摸相机
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_mouse = event.position()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._last_mouse is not None and event.buttons() & Qt.MouseButton.LeftButton:
            current = event.position()
            delta = current - self._last_mouse
            self.camera.orbit(delta.x(), delta.y())
            self._last_mouse = current
            self._refresh()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_mouse = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.reset_camera()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        self.camera.zoom(float(event.angleDelta().y()))
        self._refresh()
        event.accept()

    def event(self, event) -> bool:  # noqa: N802
        if event.type() in (
            QEvent.Type.TouchBegin,
            QEvent.Type.TouchUpdate,
            QEvent.Type.TouchEnd,
        ):
            self._handle_touch(event)
            return True
        return super().event(event)

    def _handle_touch(self, event) -> None:
        try:
            points = list(event.points())
        except Exception:
            points = []
        current = {int(point.id()): point.position() for point in points}
        if event.type() == QEvent.Type.TouchBegin:
            self._touch_last = dict(current)
            self._touch_distance = self._distance(current)
            return
        if event.type() == QEvent.Type.TouchEnd:
            self._touch_last = {}
            self._touch_distance = None
            return
        distance = self._distance(current)
        if len(current) >= 2 and distance is not None and self._touch_distance is not None:
            self.camera.zoom((distance - self._touch_distance) * 2.0)
            self._touch_distance = distance
            self._touch_last = dict(current)
            self._refresh()
            return
        if len(current) == 1 and len(self._touch_last) == 1:
            key = next(iter(current))
            previous = self._touch_last.get(key)
            if previous is not None:
                delta = current[key] - previous
                self.camera.orbit(delta.x(), delta.y())
                self._refresh()
        self._touch_last = dict(current)
        self._touch_distance = distance

    @staticmethod
    def _distance(points: dict[int, QPointF]) -> Optional[float]:
        if len(points) < 2:
            return None
        values = list(points.values())
        return math.hypot(
            values[1].x() - values[0].x(),
            values[1].y() - values[0].y(),
        )


__all__ = ["Sim3DView"]
