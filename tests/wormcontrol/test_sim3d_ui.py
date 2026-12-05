"""3D 仿真页与主窗集成测试（离屏 Qt + 仿真总线，不碰真手柄/USB）。"""

from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# MainWindow 会拉手柄；急停/记点会 vibrate，绝不能用真手柄。
os.environ.setdefault("WORMCONTROL_GAMEPAD", "fake")

from PySide6.QtWidgets import QApplication, QTabWidget  # noqa: E402

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.hub.session import Phase, RigSession  # noqa: E402
from wormcontrol.input.router import Action  # noqa: E402
from wormcontrol.ui.main_window import MainWindow  # noqa: E402
from wormcontrol.ui.page_sim3d import SimPage  # noqa: E402
from wormcontrol.ui.theme import build_profile  # noqa: E402
from wormcontrol.ui.widgets.sim3d_scene import Sim3DModel  # noqa: E402
from wormcontrol.ui.widgets.sim3d_view import Sim3DView  # noqa: E402
from wormcontrol.sim3d.geometry import default_geometry  # noqa: E402


class _FakeAxis:
    def __init__(self, position: float, speed: float) -> None:
        self.position = position
        self.speed = speed
        self.online = True
        self.errors: tuple[str, ...] = ()
        self.at_limit = False
        self.clamp = None
        self.mode = "velocity"


class _FakeSnapshot:
    connected = True
    phase = Phase.JOG
    warnings: tuple[str, ...] = ()

    def __init__(self, position: float, speed: float) -> None:
        self._j2 = _FakeAxis(position, speed)

    def axis(self, name: str):
        return self._j2 if name == "J2" else None


class Sim3DPoseSmoothingTest(unittest.TestCase):
    """鑫械技位置约 3 Hz；显示层用速度外推，不能把 3 Hz 直接画成 3 Hz。"""

    @staticmethod
    def _feed(model: Sim3DModel, position: float, speed: float, start: float, seconds: float) -> float:
        steps = max(1, int(round(seconds / 0.02)))
        now = start
        for _ in range(steps):
            now += 0.02
            model.update(_FakeSnapshot(position, speed), now=now)
        return now

    def test_speed_extrapolates_between_sparse_positions(self) -> None:
        model = Sim3DModel()
        model.set_geometry(default_geometry())
        model.update(_FakeSnapshot(0.0, 15.0), now=1.0)
        self.assertAlmostEqual(model.angles["J2"], 0.0, delta=1e-9)
        now = self._feed(model, 0.0, 15.0, 1.0, 0.1)
        self.assertGreater(model.angles["J2"], 1.0)
        self.assertLess(model.angles["J2"], 2.0)
        now = self._feed(model, 5.0, 15.0, now, 0.1)
        self.assertGreater(model.angles["J2"], 3.5)
        self.assertLess(model.angles["J2"], 6.2)
        self.assertAlmostEqual(model.raw_angles["J2"], 5.0, delta=1e-9)

    def test_no_speed_holds_display(self) -> None:
        model = Sim3DModel()
        model.set_geometry(default_geometry())
        model.update(_FakeSnapshot(3.0, 0.0), now=1.0)
        self._feed(model, 3.0, 0.0, 1.0, 0.2)
        self.assertAlmostEqual(model.angles["J2"], 3.0, delta=1e-9)

    def test_huge_jump_snaps_to_measured_position(self) -> None:
        model = Sim3DModel()
        model.set_geometry(default_geometry())
        model.update(_FakeSnapshot(0.0, 0.0), now=1.0)
        model.update(_FakeSnapshot(120.0, 0.0), now=1.2)
        self.assertAlmostEqual(model.angles["J2"], 120.0, delta=1e-9)


class Sim3DPageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def setUp(self) -> None:
        self.config = config_module.load_app_config()
        self.session = RigSession(self.config)
        self.window = MainWindow(
            self.session, profile=build_profile(touch=False)
        )
        self.window.resize(1180, 820)
        self.window.show()
        self._pump(0.2)

    def tearDown(self) -> None:
        try:
            self.window.close()
        except Exception:
            pass
        self._pump(0.2)

    def _pump(self, seconds: float = 0.2) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)

    def _connect_sim(self) -> None:
        self.window.sim_check.setChecked(True)
        self.window._on_connect()  # noqa: SLF001
        self._pump(0.8)

    def _open_sim(self) -> None:
        self.window.tabs.setCurrentWidget(self.window.sim_page)  # noqa: SLF001
        self._pump(0.3)

    # ------------------------------------------------------------------
    def test_sim_page_hidden_until_sim_connected(self) -> None:
        self.assertEqual(self.window.tabs.count(), 7)
        self.assertIsInstance(self.window.tabs, QTabWidget)
        self.assertFalse(self.window.tabs.isTabVisible(self.window._sim_page_index))  # noqa: SLF001
        self.assertFalse(self.window._sim_page_available)  # noqa: SLF001
        self._connect_sim()
        self.assertTrue(self.window.tabs.isTabVisible(self.window._sim_page_index))  # noqa: SLF001
        self.assertTrue(self.window._sim_page_available)  # noqa: SLF001
        # 不自动切页：仍停在录制
        self.assertIs(self.window.tabs.currentWidget(), self.window.record_page)
        self._open_sim()
        self.assertIs(self.window.tabs.currentWidget(), self.window.sim_page)

    def test_sim_page_polls_at_50hz_and_other_pages_at_20hz(self) -> None:
        self.assertEqual(self.window._timer.interval(), 50)  # noqa: SLF001
        self._connect_sim()
        self.assertEqual(self.window._timer.interval(), 50)  # noqa: SLF001
        self._open_sim()
        self.assertEqual(self.window._timer.interval(), 20)  # noqa: SLF001
        self.window.tabs.setCurrentWidget(self.window.record_page)  # noqa: SLF001
        self._pump(0.1)
        self.assertEqual(self.window._timer.interval(), 50)  # noqa: SLF001

    def test_disconnect_hides_and_returns_to_record(self) -> None:
        self._connect_sim()
        self._open_sim()
        self.window._on_disconnect()  # noqa: SLF001
        self._pump(0.3)
        self.assertFalse(self.window._sim_page_available)  # noqa: SLF001
        self.assertFalse(self.window.tabs.isTabVisible(self.window._sim_page_index))  # noqa: SLF001
        self.assertIs(self.window.tabs.currentWidget(), self.window.record_page)

    def test_real_mode_hides_sim_page(self) -> None:
        self._connect_sim()
        self._open_sim()
        with patch.object(
            RigSession, "is_sim", new_callable=PropertyMock, return_value=False
        ):
            self.window._update_sim_page_visibility()  # noqa: SLF001
            self._pump(0.1)
            self.assertFalse(self.window._sim_page_available)  # noqa: SLF001
            self.assertFalse(self.window.tabs.isTabVisible(self.window._sim_page_index))  # noqa: SLF001
            self.assertIs(self.window.tabs.currentWidget(), self.window.record_page)

    def test_gamepad_jogs_via_hidden_jog_controller(self) -> None:
        self._connect_sim()
        self._open_sim()
        self.assertIs(self.window._active_jog_page(), self.window.sim_page.jog)  # noqa: SLF001
        self.assertEqual(self.window._gamepad_mode(), "JOG")  # noqa: SLF001
        self.window._on_gamepad_action(Action("jog", "J1", 5.0))  # noqa: SLF001
        self._pump(0.7)
        snapshot = self.window._last_snapshot  # noqa: SLF001
        self.assertIsNotNone(snapshot)
        j1 = snapshot.axis("J1")
        self.assertIsNotNone(j1)
        self.assertNotEqual(j1.position, 0.0)
        self.assertIn("J1", self.window.sim_page.active_axes)
        self.assertIsNotNone(self.window.sim_page.last_tcp)
        self._pump(0.1)
        self.window._on_gamepad_action(Action("jog_stop", "J1"))  # noqa: SLF001
        self._pump(0.3)
        self.assertIs(self.session.phase, Phase.READY)
        self.assertEqual(self.window.sim_page.active_axes, ())

    def test_gamepad_hold_all_and_speed_on_sim_page(self) -> None:
        self._connect_sim()
        self._open_sim()
        before = self.window.sim_page.speed_scale
        self.window._on_gamepad_action(Action("speed_scale_delta", "", -0.1))  # noqa: SLF001
        self._pump(0.1)
        self.assertLess(self.window.sim_page.speed_scale, before)
        self.window._on_gamepad_action(Action("hold_all"))  # noqa: SLF001
        self._pump(0.2)
        self.assertIs(self.session.phase, Phase.READY)
        self.assertEqual(self.window.sim_page.active_axes, ())

    def test_switch_page_skips_hidden_sim_page(self) -> None:
        self.window._on_disconnect()  # noqa: SLF001
        self._pump(0.2)
        seen: set[int] = set()
        for _ in range(12):
            self.window._on_gamepad_action(Action("switch_page"))  # noqa: SLF001
            self._pump(0.02)
            seen.add(self.window.tabs.currentIndex())
        self.assertNotIn(self.window._sim_page_index, seen)  # noqa: SLF001
        self.assertEqual(seen, set(range(6)))

    def test_sim_error_is_non_modal_and_holds(self) -> None:
        self._connect_sim()
        self._open_sim()
        self.window.sim_page.error.emit("测试错误：3D 页点动失败")  # noqa: SLF001
        self._pump(0.2)
        self.assertTrue(self.window.banner.isVisible())
        self.assertIn("测试错误", self.window.banner.text())
        self.assertIn("测试错误", self.window.status_label.text())
        self.assertIs(self.session.phase, Phase.READY)

    def test_software_view_renders_and_page_clears(self) -> None:
        self._connect_sim()
        self._open_sim()
        view = self.window.sim_page.view
        self.assertEqual(view.render_mode, "software")
        self.assertIsNotNone(view.model.pose)
        self.assertAlmostEqual(view.last_tcp[0], 100.0, delta=1.0)
        image = view.grab()
        self.assertFalse(image.isNull())
        self.assertGreater(image.width(), 100)
        # 相机操作不应抛异常
        view.camera.orbit(10.0, 8.0)
        view.camera.zoom(120.0)
        view.reset_camera()
        # 断开后清空
        self.window.sim_page.bind_session(None)
        self.assertIsNone(self.window.sim_page.last_tcp)

    def test_sim_page_can_be_constructed_alone(self) -> None:
        page = SimPage(profile=build_profile(touch=False))
        self.assertEqual(page.render_mode, "software")
        self.assertEqual(page.active_axes, ())
        self.assertAlmostEqual(page.speed_scale, 1.0)
        page.bind_session(None)
        page.force_end_hold()
        page.deleteLater()


class Sim3DTouchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def setUp(self) -> None:
        self.session = RigSession(config_module.load_app_config())
        self.window = MainWindow(
            self.session, profile=build_profile(touch=True)
        )
        self.window.resize(1280, 720)
        self.window.show()
        self._pump(0.3)

    def tearDown(self) -> None:
        self.window.close()
        self._pump(0.2)

    def _pump(self, seconds: float = 0.2) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)

    def test_seven_nav_buttons_and_sim_only_visible(self) -> None:
        self.assertEqual(len(self.window.nav_buttons), 7)
        self.assertFalse(self.window.sim_nav_btn.isVisible())
        self.session.connect(sim=True)
        self.window._update_sim_page_visibility()  # noqa: SLF001
        self._pump(0.3)
        self.assertTrue(self.window.sim_nav_btn.isVisible())
        self.assertLessEqual(self.window.minimumSizeHint().height(), 720)
        self.window.nav_buttons[6].click()
        self._pump(0.2)
        self.assertIs(self.window.tabs.currentWidget(), self.window.sim_page)
        self.assertTrue(self.window.nav_buttons[6].isChecked())


if __name__ == "__main__":
    unittest.main()
