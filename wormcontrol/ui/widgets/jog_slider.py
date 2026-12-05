"""松手回中的摇杆式滑条（鼠标点动一轴用）。

语义与第二代 ``host/ui/axis_row.py`` 的 ``JoystickSlider`` 一致，独立成文件是因为
第三代有三处要用它（点动页、录制页的点位微调、示教页手动试探），不再是"某一行控件
的私有零件"。

关键行为（都是踩过坑的）：

- ``sliderPressed`` 才"上膛"，只有上膛后的 ``valueChanged`` 才发 ``deflected``，
  否则程序回中时会假触发一次点动；
- 鼠标移出控件后松开也要回中（``mouseReleaseEvent`` 重写）；
- 失去焦点 / 被外部 ``reset_center()`` 时静默回中，**不发** ``sprung``。
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QSlider, QWidget

JOG_SLIDER_MAX = 100
"""滑条满行程值（±100）；实际速度 = 该轴点动速度 × 值/100。"""


class JoystickSlider(QSlider):
    """松手强制回中的摇杆式滑条（不像普通滑条停在拖到的位置）。"""

    sprung = Signal()
    """已回中（可用于"松手即保持"）。"""

    deflected = Signal(int)
    """拖动中的值（含死区外的值）。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(-JOG_SLIDER_MAX, JOG_SLIDER_MAX)
        self.setValue(0)
        self.setPageStep(0)  # 避免点轨道整页跳得太狠
        self._armed = False
        self._touch_active = False
        # 触摸屏上如果交给 QScroller 处理，横向拖动会被当成页面滚动；滑条必须
        # 自己接收触摸事件，手指按到哪就指到哪。
        self.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        self.sliderPressed.connect(self._arm)
        self.sliderReleased.connect(self._spring_back)
        self.valueChanged.connect(self._on_value_changed)

    # ---- 内部 ----
    def _arm(self) -> None:
        self._armed = True
        self.grabMouse()

    def _on_value_changed(self, value: int) -> None:
        if self._armed:
            self.deflected.emit(int(value))

    # ---- 对外 ----
    def reset_center(self) -> None:
        """外部急停等：静默回中，不发 ``sprung``。"""
        self._armed = False
        if self.mouseGrabber() is self:
            self.releaseMouse()
        self.blockSignals(True)
        self.setValue(0)
        self.blockSignals(False)

    def _spring_back(self) -> None:
        """回中并通知；可重复调用（幂等）。"""
        was_armed = self._armed
        off_center = self.value() != 0
        if not was_armed and not off_center:
            return
        self._armed = False
        if self.mouseGrabber() is self:
            self.releaseMouse()
        if off_center:
            self.blockSignals(True)
            self.setValue(0)
            self.blockSignals(False)
        self.sprung.emit()

    # ---- Qt 事件 ----
    def _value_from_touch(self, event: QEvent) -> Optional[int]:
        try:
            points = event.points()  # type: ignore[attr-defined]
            if not points:
                return None
            x = float(points[0].position().x())
        except Exception:
            return None
        width = max(1, int(self.width()))
        ratio = max(-1.0, min(1.0, (x / width) * 2.0 - 1.0))
        value = int(round(ratio * JOG_SLIDER_MAX))
        # 中心附近 2% 死区：手指刚落下时的抖动不该让电机动
        if abs(value) <= 2:
            return 0
        return value

    def event(self, event: QEvent) -> bool:
        event_type = event.type()
        if event_type == QEvent.Type.TouchBegin:
            if not self._touch_active:
                self._touch_active = True
                self._armed = True
            value = self._value_from_touch(event)
            if value is not None:
                self.setValue(value)
            event.accept()
            return True
        if event_type == QEvent.Type.TouchUpdate:
            value = self._value_from_touch(event)
            if value is not None:
                self.setValue(value)
            event.accept()
            return True
        if event_type in (QEvent.Type.TouchEnd, QEvent.Type.TouchCancel):
            if self._touch_active:
                self._touch_active = False
                self._spring_back()
            event.accept()
            return True
        return super().event(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        super().mouseReleaseEvent(event)
        # 鼠标在控件外松开时也要回中（摇杆语义）
        self._spring_back()

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        if self._armed or self.value() != 0:
            self._spring_back()


__all__ = ["JOG_SLIDER_MAX", "JoystickSlider"]
