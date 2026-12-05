"""按住式按钮：鼠标和触摸都可靠地"按下=生效、松开=复位"。

为什么不用普通 ``QPushButton`` 的 ``pressed/released``
----------------------------------------------------

普通按钮在触摸屏上依赖 Qt 把触摸合成为鼠标事件。一旦系统把触摸取消、窗口失焦、
或者弹出了一个模态框，``released`` 可能永远不来 —— 对「按住松手」这种按钮，
那就意味着**轴一直松着力矩**。本控件直接接收触摸事件，并把
``TouchEnd`` / ``TouchCancel`` / 移出 / 失焦 / 窗口停用都当作松开。

``hold_ms > 0`` 时是"按住够久才生效"的版本（全部松手），期间显示倒计时；
提前松手只是取消，不会触发。
"""

from __future__ import annotations

import time
from typing import Optional

from PySide6.QtCore import QEvent, QRect, QTimer, Qt, Signal
from PySide6.QtWidgets import QPushButton, QWidget

_TOUCH_MARGIN = 24
_SYNTHETIC_MOUSE_GUARD_S = 0.35


class HoldButton(QPushButton):
    """按住才动作的按钮。"""

    hold_started = Signal()
    """刚按下（用于"先确认、再按住"的两段式流程）。"""

    held = Signal()
    """按住了；``hold_ms>0`` 时表示已经按满这么久。"""

    released = Signal()
    """松开/取消/移出/失焦；调用方应立刻回到保持态。"""

    def __init__(
        self,
        text: str = "",
        *,
        hold_ms: int = 0,
        hold_text: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(text, parent)
        self._hold_ms = max(0, int(hold_ms))
        self._hold_text = hold_text or str(text)
        self._holding = False
        self._active = False
        self._touch_active = False
        self._last_touch_end = 0.0
        self._deadline = 0.0
        self._idle_text = str(text)
        self._timer = QTimer(self)
        self._timer.setInterval(50)  # 倒计时刷新 + 到点判定的粒度
        self._timer.timeout.connect(self._on_tick)
        self.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        # 长按在 Windows 上可能被识别为右键；这个按钮只认"按住"
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)

    # ------------------------------------------------------------------
    # 对外
    # ------------------------------------------------------------------
    def is_holding(self) -> bool:
        return self._holding

    def is_active(self) -> bool:
        return self._active

    def cancel_hold(self, *, notify: bool = True) -> None:
        """外部要求结束（急停、失焦、断开）：复位并默认通知调用方回锁。"""
        if not self._holding:
            self.setDown(False)
            return
        was_holding = self._holding
        self._holding = False
        self._active = False
        self._timer.stop()
        self.setText(self._idle_text)
        self.setDown(False)
        if notify and was_holding:
            self.released.emit()

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _begin(self) -> None:
        if self._holding:
            return
        self._holding = True
        self._active = False
        # hold_started 可能弹出模态确认框；期间用户可能已经松手/触摸被取消。
        # 回到这里必须重新确认"还按着"，否则会起一个没有手指按着的倒计时。
        self.hold_started.emit()
        if not self._holding:
            return
        if self._hold_ms <= 0:
            self._fire()
            return
        self._deadline = time.monotonic() + self._hold_ms / 1000.0
        self._timer.start()
        self._update_countdown()

    def _fire(self) -> None:
        if not self._holding:
            return
        self._active = True
        self.held.emit()

    def _end(self) -> None:
        if not self._holding:
            self.setDown(False)
            return
        was_holding = self._holding
        self._holding = False
        self._active = False
        self._timer.stop()
        self.setText(self._idle_text)
        self.setDown(False)
        if was_holding:
            self.released.emit()

    def _remaining_s(self) -> float:
        if self._deadline <= 0:
            return 0.0
        return max(0.0, self._deadline - time.monotonic())

    def _update_countdown(self) -> None:
        self.setText(f"{self._hold_text} {self._remaining_s():.1f}s")

    def _on_tick(self) -> None:
        if not self._holding:
            self._timer.stop()
            return
        if self._active:
            return
        if self._remaining_s() <= 0:
            self._fire()
            self._timer.stop()
        self._update_countdown()

    def _touch_points_inside(self, event: QEvent) -> bool:
        try:
            points = event.points()  # type: ignore[attr-defined]
            if not points:
                return True
            position = points[0].position()
            area = QRect(self.rect()).adjusted(
                -_TOUCH_MARGIN, -_TOUCH_MARGIN, _TOUCH_MARGIN, _TOUCH_MARGIN
            )
            return area.contains(position.toPoint())
        except Exception:
            return True

    # ------------------------------------------------------------------
    # Qt 事件
    # ------------------------------------------------------------------
    def event(self, event: QEvent) -> bool:
        event_type = event.type()
        if event_type == QEvent.Type.TouchBegin:
            if not self._touch_active:
                self._touch_active = True
                self.setDown(True)
                self._begin()
            event.accept()
            return True
        if event_type == QEvent.Type.TouchUpdate:
            if self._touch_active and not self._touch_points_inside(event):
                self._touch_active = False
                self._last_touch_end = time.monotonic()
                self._end()
            event.accept()
            return True
        if event_type == QEvent.Type.TouchEnd:
            if self._touch_active:
                self._touch_active = False
                self._last_touch_end = time.monotonic()
                self._end()
            event.accept()
            return True
        if event_type == QEvent.Type.TouchCancel:
            if self._touch_active:
                self._touch_active = False
                self._last_touch_end = time.monotonic()
                self._end()
            event.accept()
            return True
        return super().event(event)

    def _synthetic_mouse(self) -> bool:
        return self._touch_active or (
            time.monotonic() - self._last_touch_end < _SYNTHETIC_MOUSE_GUARD_S
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._synthetic_mouse():
            event.accept()
            return
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self._begin()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._synthetic_mouse():
            event.accept()
            return
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self._end()

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._holding and not self._touch_active:
            self._end()
        super().leaveEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        if self._holding:
            self._end()
        super().focusOutEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        if self._holding:
            self._end()
        super().hideEvent(event)

    def changeEvent(self, event) -> None:  # noqa: N802
        if event.type() == QEvent.Type.EnabledChange and not self.isEnabled():
            self.cancel_hold()
        super().changeEvent(event)


__all__ = ["HoldButton"]
