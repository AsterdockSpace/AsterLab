"""触屏滚动的"防误触"护栏：轻点照旧、滑动不点控件。

Windows 会把触摸合成一套鼠标事件；护栏在窗口层把按下先扣住，滚动一开始就丢掉，
轻点则补发。这里用离屏 Qt 直接构造 ``MouseEventSynthesizedBySystem`` 事件验证，
不需要真触摸屏。
"""

from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScroller,
    QScrollerProperties,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from wormcontrol.ui import touch as touch_module  # noqa: E402
from wormcontrol.ui.touch import enable_touch_scrolling  # noqa: E402


class TouchScrollGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def setUp(self) -> None:
        touch_module.set_touch_scroll_guard_enabled(True)
        self.window = QWidget()
        self.window.setGeometry(80, 80, 640, 520)
        layout = QVBoxLayout(self.window)
        self.table = QTableWidget(40, 2)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        for row in range(40):
            for col in range(2):
                self.table.setItem(row, col, QTableWidgetItem(f"r{row}c{col}"))
            self.table.setRowHeight(row, 58)
        self.button = QPushButton("cell")
        self.clicks: list[str] = []
        self.button.clicked.connect(lambda: self.clicks.append("click"))
        host = QWidget()
        line = QHBoxLayout(host)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.button)
        self.table.setCellWidget(1, 1, host)
        self.table.setColumnWidth(0, 200)
        self.table.setColumnWidth(1, 300)
        layout.addWidget(self.table)
        enable_touch_scrolling(self.table, touch=True)
        self.window.show()
        self._pump(0.15)

    def tearDown(self) -> None:
        self.window.close()
        self._pump(0.05)
        touch_module.set_touch_scroll_guard_enabled(True)

    def _pump(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    def _send(self, etype: QEvent.Type, widget: QWidget) -> None:
        point = widget.mapToGlobal(widget.rect().center())
        handle = widget.window().windowHandle()
        local = QPointF(handle.mapFromGlobal(point))
        buttons = (
            Qt.MouseButton.LeftButton
            if etype == QEvent.Type.MouseButtonPress
            else Qt.MouseButton.NoButton
        )
        event = QMouseEvent(
            etype,
            local,
            local,
            QPointF(point),
            Qt.MouseButton.LeftButton,
            buttons,
            Qt.KeyboardModifier.NoModifier,
            Qt.MouseEventSource.MouseEventSynthesizedBySystem,
        )
        event.setTimestamp(int(time.monotonic() * 1000))
        QApplication.sendEvent(handle, event)

    def _scroll_a_bit(self) -> None:
        scroller = QScroller.scroller(self.table.viewport())
        scroller.handleInput(QScroller.InputPress, QPointF(100, 300), 0)
        self._pump(0.03)
        for index in range(1, 11):
            scroller.handleInput(
                QScroller.InputMove, QPointF(100, 300 - 8 * index), index * 16
            )
            self._pump(0.02)
        self.assertIs(scroller.state(), QScroller.State.Dragging)

    # ------------------------------------------------------------------
    # 用例
    # ------------------------------------------------------------------
    def test_item_view_uses_scroll_per_pixel(self) -> None:
        self.assertIs(
            self.table.verticalScrollMode(), QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.assertIs(
            self.table.horizontalScrollMode(), QAbstractItemView.ScrollMode.ScrollPerPixel
        )

    def test_drag_start_distance_is_tightened(self) -> None:
        scroller = QScroller.scroller(self.table.viewport())
        props = scroller.scrollerProperties()
        start = props.scrollMetric(QScrollerProperties.ScrollMetric.DragStartDistance)
        self.assertAlmostEqual(float(start), 0.002, places=4)

    def test_tap_still_clicks(self) -> None:
        """轻点：按下先扣住，抬起时补发一次按下 —— 按钮照常 click。"""
        self._send(QEvent.Type.MouseButtonPress, self.button)
        self.assertFalse(self.button.isDown())
        self._send(QEvent.Type.MouseButtonRelease, self.button)
        self._pump(0.05)
        self.assertEqual(self.clicks, ["click"])

    def test_scroll_before_press_delivery_does_not_click(self) -> None:
        """按下还没发出去就开始滚：丢掉按下，控件什么都收不到。"""
        self._send(QEvent.Type.MouseButtonPress, self.button)
        self._scroll_a_bit()
        self._send(QEvent.Type.MouseButtonRelease, self.button)
        self._pump(0.05)
        self.assertEqual(self.clicks, [])

    def test_press_delivered_then_scrolled_is_cancelled(self) -> None:
        """按得比较久（按下已下发）才开始滚：用"远处松开"复位，仍然不 click。"""
        self._send(QEvent.Type.MouseButtonPress, self.button)
        self._pump(0.18)  # 越过 100ms 的扣住时间
        self.assertTrue(self.button.isDown())
        self._scroll_a_bit()
        self.assertFalse(self.button.isDown())
        self._send(QEvent.Type.MouseButtonRelease, self.button)
        self._pump(0.05)
        self.assertEqual(self.clicks, [])

    def test_guard_can_be_disabled(self) -> None:
        touch_module.set_touch_scroll_guard_enabled(False)
        self._send(QEvent.Type.MouseButtonPress, self.button)
        self.assertTrue(self.button.isDown())
        self._send(QEvent.Type.MouseButtonRelease, self.button)
        self._pump(0.05)
        self.assertEqual(self.clicks, ["click"])

    def test_list_selection_does_not_change_while_scrolling(self) -> None:
        """列表是"按下就选中"：滑动开始时扣住的按下必须丢掉，选中行不动。"""
        window = QWidget()
        window.setGeometry(60, 60, 520, 560)
        layout = QVBoxLayout(window)
        view = QListWidget()
        view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        # 离屏环境没有字体，行高只有 ~12px；多放几行，保证真的可以滚
        for index in range(80):
            view.addItem(QListWidgetItem(f"#{index + 1}"))
        view.setCurrentRow(0)
        layout.addWidget(view)
        enable_touch_scrolling(view, touch=True)
        window.show()
        self._pump(0.15)
        try:
            point = view.viewport().mapToGlobal(view.viewport().rect().center())
            handle = window.windowHandle()
            local = QPointF(handle.mapFromGlobal(point))
            press = QMouseEvent(
                QEvent.Type.MouseButtonPress,
                local,
                local,
                QPointF(point),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.MouseEventSource.MouseEventSynthesizedBySystem,
            )
            QApplication.sendEvent(handle, press)

            scroller = QScroller.scroller(view.viewport())
            scroller.handleInput(QScroller.InputPress, QPointF(100, 300), 0)
            self._pump(0.03)
            for index in range(1, 11):
                scroller.handleInput(
                    QScroller.InputMove, QPointF(100, 300 - 8 * index), index * 16
                )
                self._pump(0.02)
            release = QMouseEvent(
                QEvent.Type.MouseButtonRelease,
                local,
                local,
                QPointF(point),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.MouseEventSource.MouseEventSynthesizedBySystem,
            )
            QApplication.sendEvent(handle, release)
            self._pump(0.05)
            self.assertEqual(view.currentRow(), 0)
        finally:
            window.close()
            self._pump(0.05)


if __name__ == "__main__":
    unittest.main()
