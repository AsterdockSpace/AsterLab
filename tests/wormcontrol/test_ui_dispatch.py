"""界面 ← 手柄动作的分发（``MainWindow._on_gamepad_action``）。

手柄层（``wormcontrol.input``）自己有 78 个用例，规划器与安全层也各有测试；
**这一层测的是"接线对不对"**：手柄说"记录一个点"，界面真的记了吗？
这类错误单测和冒烟都抓不到，但它恰好是"接上手柄发现没反应"的常见原因。

用离屏 Qt 跑，不需要真手柄。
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

from PySide6.QtWidgets import QApplication  # noqa: E402

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.hub.session import Phase, RigSession  # noqa: E402
from wormcontrol.input.router import Action  # noqa: E402
from wormcontrol.ui.main_window import MainWindow  # noqa: E402


class GamepadDispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def setUp(self) -> None:
        self.config = config_module.load_app_config()
        self.session = RigSession(self.config)
        self.window = MainWindow(self.session)
        self.window.show()
        self.window.sim_check.setChecked(True)
        self.window._on_connect()  # noqa: SLF001
        self._pump(0.8)
        # 记录点位会弹"备注"输入框；测试里把它换成固定返回值
        self.window.record_page._ask_note = lambda default="": ("手柄记点", True)  # type: ignore[assignment]  # noqa: SLF001
        # 页面的 error 信号在主窗里接的是**模态弹窗**，自动化测试里会把进程卡死；
        # 这里把它改成收集到列表里，既不断言弹窗细节，也能验证"确实报了错"。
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

    def _pump(self, seconds: float = 0.25) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)

    def _send(self, kind: str, axis: str = "", value: float = 0.0) -> None:
        self.window._on_gamepad_action(Action(kind, axis, value))  # noqa: SLF001

    # ------------------------------------------------------------------
    def test_jog_moves_axis_and_stop_returns_to_ready(self) -> None:
        self.window.tabs.setCurrentWidget(self.window.jog_page)
        self._send("jog", "J1", 5.0)
        self._pump(0.6)
        self._send("jog_stop", "J1")
        self._pump(0.2)
        snapshot = self.window._last_snapshot  # noqa: SLF001
        self.assertIsNotNone(snapshot)
        j1 = snapshot.axis("J1")
        self.assertIsNotNone(j1)
        self.assertNotEqual(j1.position, 0.0, "手柄点动应该真的让 J1 动起来")
        self.assertIs(self.session.phase, Phase.READY)

    def test_hold_all_stops_jog(self) -> None:
        self.window.tabs.setCurrentWidget(self.window.jog_page)
        self._send("jog", "J2", 5.0)
        self._pump(0.2)
        self._send("hold_all")
        self._pump(0.2)
        self.assertIs(self.session.phase, Phase.READY)

    def test_record_point_appends_waypoint_with_note(self) -> None:
        self._send("record_point")
        self._pump(0.1)
        doc = self.window.record_page._doc  # noqa: SLF001
        self.assertEqual(len(doc), 1)
        self.assertEqual(doc.waypoints[0].note, "手柄记点")
        self.assertTrue(doc.waypoints[0].pose, "点位里应该有轴角度")

    def test_step_next_moves_selection(self) -> None:
        from wormcontrol.record.document import Waypoint

        page = self.window.record_page  # noqa: SLF001
        page._doc.waypoints = [Waypoint(pose={"J1": float(i)}) for i in range(3)]  # noqa: SLF001
        page._refresh_list(select=0)  # noqa: SLF001
        self._send("step_next")
        self._pump(0.1)
        self.assertEqual(page.list.currentRow(), 1)

    def test_estop_sets_phase_and_shows_banner(self) -> None:
        self._send("estop")
        self._pump(0.2)
        self.assertIs(self.session.phase, Phase.ESTOP)
        self.assertTrue(self.window.banner.isVisible())
        self.assertTrue(self.window.recover_btn.isVisible())

    def test_switch_page_cycles_tabs(self) -> None:
        first = self.window.tabs.currentIndex()
        self._send("switch_page")
        self.assertNotEqual(self.window.tabs.currentIndex(), first)

    def test_gamepad_tab_suspends_actions_and_holds(self) -> None:
        """切到手柄设置页要暂停功能键，但先把整机收进保持态。"""
        self.window.tabs.setCurrentWidget(self.window.jog_page)
        self.window.jog_page._on_jog("J1", 5.0)  # noqa: SLF001
        self._pump(0.2)
        self.assertIs(self.session.phase, Phase.JOG)
        self.window.tabs.setCurrentWidget(self.window.gamepad_page)  # noqa: SLF001
        self._pump(0.2)
        self.assertIs(self.session.phase, Phase.READY)
        self.assertTrue(self.window.gamepad._suspended)  # noqa: SLF001

    def test_pad_disconnected_stops_jog_without_crash(self) -> None:
        self.window.tabs.setCurrentWidget(self.window.jog_page)
        self._send("jog", "J3", 5.0)
        self._pump(0.2)
        self._send("pad_disconnected")
        self._pump(0.2)
        self.assertIs(self.session.phase, Phase.READY)

    def test_teach_release_toggles_session_phase(self) -> None:
        page = self.window.record_page  # noqa: SLF001
        self.window.tabs.setCurrentWidget(page)
        page.teach_axis_combo.setCurrentIndex(0)
        self._send("teach_release_start", "J1")
        self._pump(0.2)
        self.assertIs(self.session.phase, Phase.TEACH)
        self._send("teach_release_end")
        self._pump(0.2)
        self.assertIs(self.session.phase, Phase.READY)

    def test_speed_scale_delta_on_jog_page(self) -> None:
        self.window.tabs.setCurrentWidget(self.window.jog_page)
        before = self.window.jog_page._speed_scale  # noqa: SLF001
        self._send("speed_scale_delta", "", -0.1)
        self.assertLess(self.window.jog_page._speed_scale, before)  # noqa: SLF001

    def test_delete_point_removes_last(self) -> None:
        page = self.window.record_page  # noqa: SLF001
        from wormcontrol.record.document import Waypoint

        page._doc.waypoints = [  # noqa: SLF001
            Waypoint(pose={"J1": 0.0}),
            Waypoint(pose={"J1": 5.0}),
        ]
        page._refresh_list(select=1)  # noqa: SLF001
        self._send("delete_point")
        self._pump(0.1)
        self.assertEqual(len(page._doc.waypoints), 1)  # noqa: SLF001

    def test_anchor_clamp_without_learning_explains(self) -> None:
        """锚点没学习过夹紧位时，不能静默失败 —— 要给出可照做的错误。

        这里显式把 L0 的夹紧位清掉：真机 config 可能已经学过位置，而这条用例
        测的是"没学过"的分支，不能依赖当前机器上的 config.json 内容。
        """
        from dataclasses import replace

        runtime = self.session.runtime("L0")
        anchor = runtime.config.anchor
        self.assertIsNotNone(anchor)
        runtime.config = replace(
            runtime.config, anchor=replace(anchor, clamp_deg=None)
        )
        self.window.tabs.setCurrentWidget(self.window.jog_page)
        self._send("anchor_clamp", "L0")
        self._pump(0.1)
        self.assertTrue(self.errors, "应该提示先去设置页学习锚点位置")
        self.assertIn("学习", self.errors[0])

    # ------------------------------------------------------------------
    # 阻塞 / 线程安全
    # ------------------------------------------------------------------
    def test_bus_scan_does_not_block_the_gui_thread(self) -> None:
        """「听 3 秒总线」必须**立刻返回**，不能把 GUI 线程占住 3 秒。

        这是安全要求：扫描期间窗口卡死 = 急停按钮和 Esc 都按不动。
        """
        page = self.window.diag_page  # noqa: SLF001
        started = time.monotonic()
        page.run_listen()
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.5, f"run_listen 应该马上返回，实际花了 {elapsed:.2f}s")
        self.assertTrue(page._scan_running)  # noqa: SLF001
        # 扫描期间按钮应该全部置灰，防止重复点击叠加
        self.assertFalse(page.listen_btn.isEnabled())
        self.assertFalse(page.ping_btn.isEnabled())

        # 等它真的跑完（仿真总线上 3 秒窗口）
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and page._scan_running:  # noqa: SLF001
            self.app.processEvents()
            time.sleep(0.02)
        self.assertFalse(page._scan_running, "扫描应该在超时前结束")  # noqa: SLF001
        self.assertTrue(page._scan_log, "结果应该已经写进扫描区")  # noqa: SLF001
        self.assertTrue(page.listen_btn.isEnabled(), "跑完要把按钮放回来")

    def test_second_scan_click_is_ignored_while_running(self) -> None:
        page = self.window.diag_page  # noqa: SLF001
        page.run_listen()
        self.assertTrue(page._scan_running)  # noqa: SLF001
        # 再点一次不应该起第二个工作线程（按钮已经禁用，但直接调方法也要挡住）
        page.run_listen()
        self.assertIsNotNone(page._worker)  # noqa: SLF001
        page._on_scan_failed("听 3 秒总线", "测试收尾")  # noqa: SLF001
        self.assertFalse(page._scan_running)  # noqa: SLF001

    def test_estop_from_worker_thread_is_safe(self) -> None:
        """告警回调可能从工作线程来；它必须经信号排队，不能在非 GUI 线程碰控件。"""
        import threading

        session = self.session

        def worker() -> None:
            session.estop("工作线程急停")

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(timeout=3.0)
        self._pump(0.4)
        self.assertIs(session.phase, Phase.ESTOP)
        self.assertTrue(self.window.banner.isVisible())
        self.assertIn("急停", self.window.banner.text())


if __name__ == "__main__":
    unittest.main()
