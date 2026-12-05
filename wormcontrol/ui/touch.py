"""触屏相关的小工具：手指滚动、系统触控键盘。

不碰总线、不碰会话；只做 Qt 控件配置与"调起系统键盘"。

**为什么滚动要用 QScroller**：普通 QScrollArea 在触摸屏上只能靠拖动滚动条，手指
几乎无法操作。``QScroller`` 把"按住内容往上拖"翻译成滚动，是 Qt 自带的触屏方案；
同时把回弹关掉，避免一台控制设备的页面在松手后还在惯性滑动。

**为什么表格要改成按像素滚**：QScroller 的位移是"像素"，而 QTableWidget /
QTreeWidget / QListWidget 默认按"行"滚（ScrollPerItem）。不改成 ScrollPerPixel，
手指走 1px 内容会跳一行 —— 手柄页实测手指 80px 内容跑 975px（直接到底）。

**为什么还要一层"防误触"**：Windows 除了触摸事件，还会把同一根手指合成一套鼠标
事件交给控件（Qt 在 Windows 默认放行，普通按钮就是靠它响应手指的）。QScroller
只对"鼠标手势"延迟/吞掉按下，触摸手势不管这套；于是滑动手柄表时，格子里的按钮
照样收到按下 + 抬起，抬手坐标还常停在按钮里 —— 就变成"滑动时点中了格子/选中了
列表行"。这里按 Qt 内部 ``PressDelayHandler`` 的思路补一层：按下先扣住，一旦
QScroller 真的开始滚就丢掉，没滚（轻点）就补发一次按下。

护栏只处理 Windows 合成鼠标（``MouseEventSynthesizedBySystem``），真鼠标、按住
松手按钮、点动摇杆都不受影响。临时关掉：

    set WORMCONTROL_TOUCH_SCROLL_GUARD=0

（改完重启程序生效。）
"""

from __future__ import annotations

import os
import subprocess
import sys
import weakref
from dataclasses import dataclass
from typing import Optional, Tuple

from PySide6.QtCore import QEvent, QObject, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent, QWindow
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QApplication,
    QScrollArea,
    QScroller,
    QScrollerProperties,
    QWidget,
)

_SCROLL_PROPERTY = "wormcontrol_touch_scroll"

_DRAG_START_DISTANCE_M = 0.002
"""QScroller 默认 0.005m（5mm），这块屏上约 47 个逻辑像素：手指要挪 5mm 才开始滚，
太长的死区，小滑动全变成了"点一下"。"""

_TAP_DELAY_MS = 100
"""按下先扣住多久：够用户把手指挪出"轻点"的幅度，又不至于让轻点明显变慢。"""

_GUARD_ENV = "WORMCONTROL_TOUCH_SCROLL_GUARD"
_FAR_AWAY = -1.0e6
"""取消已下发的按下时，用这个坐标发一个"远处松开"。"""


def _read_guard_env(env: Optional[dict] = None) -> bool:
    text = (env if env is not None else os.environ).get(_GUARD_ENV)
    if text is None:
        return True
    return str(text).strip().lower() not in ("0", "false", "no", "off", "disable", "disabled")


_guard_enabled = _read_guard_env()
_guard: Optional["_TouchScrollGuard"] = None


def touch_scroll_guard_enabled() -> bool:
    """防误触护栏现在是否生效（默认生效，``WORMCONTROL_TOUCH_SCROLL_GUARD=0`` 可关）。"""
    return bool(_guard_enabled)


def set_touch_scroll_guard_enabled(enabled: bool) -> None:
    """运行时开关（测试/排障用；正常使用改环境变量即可）。"""
    global _guard_enabled
    _guard_enabled = bool(enabled)
    if not _guard_enabled and _guard is not None:
        _guard.clear()


@dataclass
class _PendingPress:
    """被护栏扣住、还没发给控件的一次按下。"""

    window: QWindow
    event: QMouseEvent
    target: QWidget
    viewport: QWidget
    delivered: bool = False


class _TouchScrollGuard(QObject):
    """Windows 触摸合成鼠标时，别让"滚动"顺手点中底下的控件。

    只看 ``MouseEventSynthesizedBySystem`` 的鼠标事件；真鼠标完全不干预。
    """

    def __init__(self, app: QApplication) -> None:
        super().__init__(app)
        self._viewports: "weakref.WeakSet[QWidget]" = weakref.WeakSet()
        self._pending: Optional[_PendingPress] = None
        self._replaying = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_delay_timeout)
        app.installEventFilter(self)

    # ------------------------------------------------------------------
    # 注册
    # ------------------------------------------------------------------
    def register(self, viewport: QWidget, scroller: QScroller) -> None:
        """记住这个视口；滚动一旦开始，就取消扣住/已下发的按下。"""
        self._viewports.add(viewport)
        viewport_ref = weakref.ref(viewport)
        scroller.stateChanged.connect(
            lambda state, ref=viewport_ref: self._on_scroller_state(ref, state)
        )

    def is_registered(self, viewport: QWidget) -> bool:
        return viewport in self._viewports

    def clear(self) -> None:
        """外部要求复位（关闭护栏、窗口失焦、触摸取消）。"""
        self._timer.stop()
        pending = self._pending
        self._pending = None
        if pending is not None and pending.delivered:
            self._send_reset_release(pending)

    # ------------------------------------------------------------------
    # 事件过滤器
    # ------------------------------------------------------------------
    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt 命名
        try:
            if not _guard_enabled:
                return False
            etype = event.type()
            if etype in (
                QEvent.Type.TouchCancel,
                QEvent.Type.WindowDeactivate,
                QEvent.Type.ApplicationDeactivate,
            ):
                self.clear()
                return False
            if etype not in (
                QEvent.Type.MouseButtonPress,
                QEvent.Type.MouseButtonDblClick,
                QEvent.Type.MouseButtonRelease,
            ):
                return False
            if self._replaying:
                return False
            if event.source() != Qt.MouseEventSource.MouseEventSynthesizedBySystem:
                # 真鼠标 / QTest / Qt 自己合成的鼠标：一概不拦
                return False
            if not isinstance(obj, QWindow):
                # 只在窗口层拦：拦住的按下不会进入 Qt 的派发，状态最干净
                return False
            if etype in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
                return self._on_press(obj, event)
            return self._on_release(obj, event)
        except Exception:
            # 输入护栏绝不能把界面打崩
            return False

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _on_press(self, window: QWindow, event: QMouseEvent) -> bool:
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        target = QApplication.widgetAt(event.globalPosition().toPoint())
        if target is None:
            return False
        viewport = self._viewport_for(target)
        if viewport is None:
            return False
        if self._touch_owns(target, viewport):
            # 按住松手按钮 / 点动摇杆自己收触摸，不延迟它们
            return False
        self.clear()
        self._pending = _PendingPress(
            window=window,
            event=QMouseEvent(event),
            target=target,
            viewport=viewport,
        )
        self._timer.start(_TAP_DELAY_MS)
        event.accept()
        return True

    def _on_release(self, window: QWindow, event: QMouseEvent) -> bool:
        pending = self._pending
        if pending is None or pending.window is not window:
            return False
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        self._timer.stop()
        if not pending.delivered:
            # 没滚 → 这是一次轻点：把扣住的按下补发出去，抬起照常走
            self._deliver(pending)
        self._pending = None
        return False

    def _on_delay_timeout(self) -> None:
        pending = self._pending
        if pending is None or pending.delivered:
            return
        try:
            self._deliver(pending)
        except RuntimeError:
            # 窗口在扣住期间没了
            self._pending = None

    def _deliver(self, pending: _PendingPress) -> None:
        self._replaying = True
        try:
            QApplication.sendEvent(pending.window, pending.event)
        finally:
            self._replaying = False
        pending.delivered = True

    def _on_scroller_state(self, ref, state) -> None:
        pending = self._pending
        if pending is None:
            return
        viewport = ref()
        if viewport is None:
            self.clear()
            return
        if pending.viewport is not viewport:
            return
        if state in (QScroller.State.Dragging, QScroller.State.Scrolling):
            self._abort_pending()

    def _abort_pending(self) -> None:
        pending = self._pending
        self._timer.stop()
        self._pending = None
        if pending is None or not pending.delivered:
            # 还没发出去：直接丢掉，控件不会收到按下 / 不会选中
            return
        # 已经发出去了（按得比较久才开始滑）：用"远处松开"把按下状态复位
        self._send_reset_release(pending)

    def _send_reset_release(self, pending: _PendingPress) -> None:
        far = QPointF(_FAR_AWAY, _FAR_AWAY)
        try:
            release = QMouseEvent(
                QEvent.Type.MouseButtonRelease,
                far,
                far,
                far,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.MouseEventSource.MouseEventSynthesizedBySystem,
            )
            release.setTimestamp(pending.event.timestamp())
            self._replaying = True
            try:
                QApplication.sendEvent(pending.target, release)
            finally:
                self._replaying = False
        except (RuntimeError, TypeError):
            pass

    def _viewport_for(self, widget: QWidget) -> Optional[QWidget]:
        current: Optional[QWidget] = widget
        while current is not None:
            if current in self._viewports:
                return current
            current = current.parentWidget()
        return None

    @staticmethod
    def _touch_owns(widget: QWidget, viewport: QWidget) -> bool:
        """控件自己收触摸事件（按住按钮、点动摇杆）时，别延迟它的鼠标事件。"""
        current: Optional[QWidget] = widget
        while current is not None and current is not viewport:
            if current.testAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents):
                return True
            current = current.parentWidget()
        return False


def _guard_instance() -> Optional["_TouchScrollGuard"]:
    global _guard
    app = QApplication.instance()
    if app is None:
        return None
    if _guard is None:
        _guard = _TouchScrollGuard(app)
    return _guard


def enable_touch_scrolling(scrollable: object, *, touch: bool = True) -> None:
    """给一个滚动控件注册手指拖动（可重复调用，幂等）。"""
    if not touch:
        return
    if not isinstance(scrollable, QAbstractScrollArea):
        return
    viewport = scrollable.viewport()
    if viewport is None:
        return
    # QScroller 按像素算位移；表格/树/列表默认按行，必须先改成按像素，
    # 否则"手指走 1px = 内容跳一行"。
    if isinstance(scrollable, QAbstractItemView):
        scrollable.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        scrollable.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    if bool(viewport.property(_SCROLL_PROPERTY)):
        return
    try:
        viewport.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        QScroller.grabGesture(viewport, QScroller.ScrollerGestureType.TouchGesture)
        scroller = QScroller.scroller(viewport)
        props = scroller.scrollerProperties()
        no_overshoot = QScrollerProperties.OvershootPolicy.OvershootAlwaysOff
        props.setScrollMetric(
            QScrollerProperties.ScrollMetric.VerticalOvershootPolicy,
            no_overshoot,
        )
        props.setScrollMetric(
            QScrollerProperties.ScrollMetric.HorizontalOvershootPolicy,
            no_overshoot,
        )
        props.setScrollMetric(
            QScrollerProperties.ScrollMetric.DecelerationFactor, 0.125
        )
        props.setScrollMetric(
            QScrollerProperties.ScrollMetric.DragStartDistance,
            _DRAG_START_DISTANCE_M,
        )
        scroller.setScrollerProperties(props)
        guard = _guard_instance()
        if guard is not None:
            guard.register(viewport, scroller)
        viewport.setProperty(_SCROLL_PROPERTY, True)
    except Exception:
        # 触屏滚动只是体验优化；注册失败时鼠标/滚轮仍然可用，不能因此让界面起不来
        pass


def make_scroll_area(
    content: QWidget,
    *,
    touch: bool = True,
    object_name: str = "",
) -> QScrollArea:
    """把内容包成纵向滚动区（横向永不出现，宽度跟着视口走）。"""
    area = QScrollArea()
    if object_name:
        area.setObjectName(object_name)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    area.setWidget(content)
    enable_touch_scrolling(area, touch=touch)
    return area


def open_touch_keyboard() -> Tuple[bool, str]:
    """调起 Windows 触控键盘；返回 ``(是否成功, 给用户看的中文说明)``。"""
    if not sys.platform.startswith("win"):
        return False, "只有 Windows 支持系统触控键盘"
    attempts: list[tuple[str, list[str]]] = [("osk.exe", ["osk.exe"])]
    tabtip: Optional[str] = None
    common = os.environ.get("CommonProgramFiles")
    if common:
        candidate = os.path.join(common, "microsoft shared", "ink", "TabTip.exe")
        if os.path.isfile(candidate):
            tabtip = candidate
    if tabtip:
        attempts.append((tabtip, [tabtip]))
    errors: list[str] = []
    for _label, command in attempts:
        try:
            subprocess.Popen(command)  # noqa: S603 - 固定命令，不拼接用户输入
            return True, "已调出触控键盘（没出现的话看一下系统触摸键盘设置）"
        except OSError as exc:
            errors.append(str(exc))
        except Exception as exc:  # pragma: no cover - 极端环境
            errors.append(str(exc))
    detail = "；".join(errors[:2]) if errors else "系统里没有找到 osk.exe / TabTip.exe"
    return False, f"调不出触控键盘：{detail}"


__all__ = [
    "enable_touch_scrolling",
    "make_scroll_area",
    "open_touch_keyboard",
    "set_touch_scroll_guard_enabled",
    "touch_scroll_guard_enabled",
]
