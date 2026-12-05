"""触屏档的界面行为：布局、安全区、失焦保持、全部松手两段式。

用离屏 Qt + 仿真总线；不需要真触摸屏（触摸事件用直接构造的事件验证）。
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
# 这里会建真的 MainWindow，它会拉手柄；不许碰真手柄（急停/记点会 vibrate 出声音和震动）
os.environ.setdefault("WORMCONTROL_GAMEPAD", "fake")

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractItemView,
    QAbstractScrollArea,
    QApplication,
    QScroller,
    QScrollerProperties,
    QWidget,
)

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.hub.session import Phase, RigSession  # noqa: E402
from wormcontrol.ui.main_window import MainWindow  # noqa: E402
from wormcontrol.ui.theme import DESKTOP_PROFILE, build_profile  # noqa: E402
from wormcontrol.ui.widgets.hold_button import HoldButton  # noqa: E402


class TouchWindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def setUp(self) -> None:
        self.config = config_module.load_app_config()
        self.session = RigSession(self.config)
        self.window = MainWindow(
            self.session, profile=build_profile(touch=True)
        )
        self.window.show()
        self.window.sim_check.setChecked(True)
        self.window._on_connect()  # noqa: SLF001
        self._pump(0.7)
        self.window.record_page._ask_note = lambda default="": ("触屏点", True)  # type: ignore[assignment]  # noqa: SLF001
        self.errors: list[str] = []
        for page in (
            self.window.jog_page,
            self.window.record_page,
            self.window.settings_page,
        ):
            try:
                page.error.disconnect()
            except (RuntimeError, TypeError):
                pass
            page.error.connect(self.errors.append)

    def tearDown(self) -> None:
        self.window.close()
        self._pump(0.2)

    def _pump(self, seconds: float = 0.2) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)

    def _in_scroll(self, widget) -> bool:
        parent = widget.parentWidget()
        while parent is not None:
            if isinstance(parent, QAbstractScrollArea):
                return True
            parent = parent.parentWidget()
        return False

    # ------------------------------------------------------------------
    def test_touch_layout(self) -> None:
        self.assertTrue(self.window.profile.touch)
        self.assertIsNotNone(self.window.record_page.action_tabs)
        self.assertEqual(self.window.record_page.action_tabs.count(), 4)  # type: ignore[union-attr]
        self.assertIsNotNone(self.window.diag_page.section_tabs)
        self.assertEqual(self.window.diag_page.section_tabs.count(), 3)  # type: ignore[union-attr]
        self.assertGreaterEqual(self.window.estop_btn.minimumHeight(), 60)
        self.assertGreaterEqual(self.window.jog_page.hold_all_btn.minimumHeight(), 44)

    def test_touch_shell_fits_720(self) -> None:
        """掌机档：窗口最小高度必须 ≤ 720，页面收在左侧栏里。"""
        self.window.resize(1280, 720)
        self._pump(0.3)
        self.assertEqual(len(self.window.nav_buttons), 7)
        self.assertLessEqual(self.window.minimumSizeHint().height(), 720)
        # 0=录制 1=点动 2=手柄 3=诊断 4=放松 5=设置
        self.window.nav_buttons[1].click()
        self._pump(0.1)
        self.assertIs(self.window.tabs.currentWidget(), self.window.jog_page)
        self.assertTrue(self.window.nav_buttons[1].isChecked())

    def test_gamepad_and_settings_are_side_by_side(self) -> None:
        """手柄/设置页：说明与工具有左栏，表格在右列拿到整高。"""
        self.window.resize(1280, 720)
        self._pump(0.3)
        gamepad = self.window.gamepad_page
        self.window.tabs.setCurrentWidget(gamepad)
        self._pump(0.3)
        self.assertIsNotNone(gamepad.findChild(QWidget, "gamepadSidePanel"))
        self.assertGreater(gamepad.binding_table.height(), 400)
        self.assertEqual(gamepad.binding_table.horizontalScrollBar().maximum(), 0)

        self.window.tabs.setCurrentWidget(self.window.settings_page)
        self._pump(0.3)
        settings = self.window.settings_page
        self.assertIsNotNone(settings.findChild(QWidget, "settingsSidePanel"))
        # 设置页现在还多了全局夹紧参数（9 个输入框）；表格仍是右列最大的一块，
        # 但不可能再保持 400px 以上。这里保留“表格拿到主要纵向空间”的意图。
        self.assertGreater(settings.table.height(), 300)
        self.assertGreater(settings.clamp_host.height(), 0)
        self.assertEqual(settings.table.rowCount(), 9)

    def test_light_reports_connection_state(self) -> None:
        """触屏档用左上角灯代替文字：绿=已连接，红=急停，灰=未连接。"""
        self.assertEqual(self.window.light.property("wormcontrol_light"), "ok")
        self.window._on_estop()  # noqa: SLF001
        self._pump(0.2)
        self.assertEqual(self.window.light.property("wormcontrol_light"), "fail")
        self.window._on_recover()  # noqa: SLF001
        self.window._on_disconnect()  # noqa: SLF001
        self._pump(0.2)
        self.assertEqual(self.window.light.property("wormcontrol_light"), "off")

    def test_record_actions_are_side_by_side(self) -> None:
        """录制页：列表拿回纵向空间，操作栏在右侧。"""
        page = self.window.record_page
        self.window.resize(1280, 720)
        self._pump(0.3)
        self.assertIsNotNone(page.findChild(QWidget, "recordSidePanel"))
        self.assertGreater(page.list.height(), 400)
        self.assertGreater(page.action_tabs.height(), 400)

    def test_safety_buttons_outside_scroll(self) -> None:
        self.assertFalse(self._in_scroll(self.window.estop_btn))
        self.assertFalse(self._in_scroll(self.window.jog_page.hold_all_btn))
        self.assertFalse(self._in_scroll(self.window.jog_page.release_all_btn))
        self.assertFalse(self._in_scroll(self.window.record_page.teach_all_btn))
        self.assertFalse(self._in_scroll(self.window.record_page.teach_release_btn))

    def test_touch_scrolling_registered(self) -> None:
        viewport = self.window.jog_page.card_scroll.viewport()
        self.assertTrue(viewport.property("wormcontrol_touch_scroll"))
        gamepad_viewport = self.window.gamepad_page.binding_table.viewport()
        self.assertTrue(gamepad_viewport.property("wormcontrol_touch_scroll"))
        # 设置页轴表以前没注册：窗口矮了只能拖滚动条，现在也能手指滑
        self.assertTrue(
            self.window.settings_page.table.viewport().property("wormcontrol_touch_scroll")
        )

    def test_item_views_scroll_per_pixel(self) -> None:
        """QScroller 按像素算；表格/树必须按像素滚，否则手指 1px 内容跳一行。"""
        gamepad = self.window.gamepad_page.binding_table
        self.assertIs(
            gamepad.verticalScrollMode(), QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.assertIs(
            gamepad.horizontalScrollMode(), QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.assertIs(
            self.window.diag_page.tree.verticalScrollMode(),
            QAbstractItemView.ScrollMode.ScrollPerPixel,
        )
        self.assertIs(
            self.window.record_page.list.verticalScrollMode(),
            QAbstractItemView.ScrollMode.ScrollPerPixel,
        )

    def test_touch_drag_start_is_tightened(self) -> None:
        """Qt 默认 0.005m（这块屏约 47px）太长：小滑动全变成"点一下"。"""
        props = QScroller.scroller(
            self.window.gamepad_page.binding_table.viewport()
        ).scrollerProperties()
        start = props.scrollMetric(QScrollerProperties.ScrollMetric.DragStartDistance)
        self.assertAlmostEqual(float(start), 0.002, places=4)

    def test_no_horizontal_scroll_at_1280(self) -> None:
        self.window.resize(1280, 720)
        self._pump(0.3)
        self.assertEqual(
            self.window.jog_page.card_scroll.horizontalScrollBar().maximum(), 0
        )
        self.assertEqual(self.window.record_page.list.horizontalScrollBar().maximum(), 0)
        points = self.window.record_page.action_tabs.currentWidget()  # type: ignore[union-attr]
        if isinstance(points, QAbstractScrollArea):
            self.assertEqual(points.horizontalScrollBar().maximum(), 0)

    def test_window_deactivate_holds_jog(self) -> None:
        self.window.tabs.setCurrentWidget(self.window.jog_page)
        self.window.jog_page._on_jog("J1", 5.0)  # noqa: SLF001
        self._pump(0.3)
        self.assertIs(self.session.phase, Phase.JOG)
        QApplication.sendEvent(self.window, QEvent(QEvent.Type.WindowDeactivate))
        self._pump(0.2)
        self.assertIs(self.session.phase, Phase.READY)

    def test_application_inactive_holds(self) -> None:
        self.window.tabs.setCurrentWidget(self.window.jog_page)
        self.window.jog_page._on_jog("J1", 5.0)  # noqa: SLF001
        self._pump(0.2)
        self.window._on_application_state(  # noqa: SLF001
            Qt.ApplicationState.ApplicationInactive
        )
        self._pump(0.2)
        self.assertIs(self.session.phase, Phase.READY)

    def test_teach_all_requires_confirm_then_hold(self) -> None:
        page = self.window.record_page
        page._confirm_teach_all = lambda: True  # type: ignore[assignment]  # noqa: SLF001
        page._on_teach_all_hold_started()  # noqa: SLF001
        self.assertTrue(page._teach_all_confirmed)  # noqa: SLF001
        self.assertIsNot(self.session.phase, Phase.TEACH)
        page._on_teach_all_held()  # noqa: SLF001
        self.assertIs(self.session.phase, Phase.TEACH)
        page._on_teach_all_released()  # noqa: SLF001
        self._pump(0.1)
        self.assertIs(self.session.phase, Phase.READY)

    def test_teach_all_release_before_hold_does_not_release(self) -> None:
        page = self.window.record_page
        page._confirm_teach_all = lambda: True  # type: ignore[assignment]  # noqa: SLF001
        page._on_teach_all_hold_started()  # noqa: SLF001
        page._on_teach_all_released()  # noqa: SLF001
        self._pump(0.1)
        self.assertIsNot(self.session.phase, Phase.TEACH)

    def test_teach_all_failure_reholds(self) -> None:
        """松手失败（哪怕部分轴已松）必须立刻回锁，不能留在松着状态。"""
        page = self.window.record_page
        page._confirm_teach_all = lambda: True  # type: ignore[assignment]  # noqa: SLF001
        page._on_teach_all_hold_started()  # noqa: SLF001

        def boom():
            raise RuntimeError("模拟总线失败")

        self.session.release_all_for_teach = boom  # type: ignore[method-assign]
        page._on_teach_all_held()  # noqa: SLF001
        self.assertIsNot(self.session.phase, Phase.TEACH)
        self.assertTrue(any("回锁" in text for text in self.errors))

    def test_force_end_hold_cancels_button(self) -> None:
        page = self.window.record_page
        page.teach_release_btn._touch_active = True  # noqa: SLF001
        page.teach_release_btn._begin()  # noqa: SLF001
        self.assertTrue(page.teach_release_btn.is_holding())
        page.force_end_hold()
        self.assertFalse(page.teach_release_btn.is_holding())


class HoldButtonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def test_touch_cancel_ends_hold(self) -> None:
        button = HoldButton("按住松手")
        events: list[str] = []
        button.held.connect(lambda: events.append("held"))
        button.released.connect(lambda: events.append("released"))
        button._touch_active = True  # noqa: SLF001
        button._begin()  # noqa: SLF001
        self.assertIn("held", events)
        button.event(QEvent(QEvent.Type.TouchCancel))
        self.assertIn("released", events)
        self.assertFalse(button.is_holding())

    def test_cancel_hold_emits_release(self) -> None:
        button = HoldButton("按住松手")
        events: list[str] = []
        button.released.connect(lambda: events.append("released"))
        button._begin()  # noqa: SLF001
        button.cancel_hold()
        self.assertIn("released", events)

    def test_delayed_hold_fires_only_after_delay(self) -> None:
        button = HoldButton("全部松手", hold_ms=120)
        button.show()
        events: list[str] = []
        button.held.connect(lambda: events.append("held"))
        QTest.mousePress(button, Qt.MouseButton.LeftButton)
        QTest.qWait(40)
        self.assertNotIn("held", events)
        QTest.qWait(160)
        self.assertIn("held", events)
        button.released.connect(lambda: events.append("released"))
        QTest.mouseRelease(button, Qt.MouseButton.LeftButton)
        self.assertIn("released", events)


class DesktopDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def test_desktop_profile_keeps_old_layout(self) -> None:
        # 显式桌面档：不出现触屏的操作标签页/分区标签页
        config = config_module.load_app_config()
        session = RigSession(config)
        window = MainWindow(session, profile=DESKTOP_PROFILE)
        try:
            window.show()
            self.app.processEvents()
            self.assertFalse(window.profile.touch)
            self.assertIsNone(window.record_page.action_tabs)
            self.assertIsNone(window.diag_page.section_tabs)
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
