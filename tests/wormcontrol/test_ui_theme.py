"""界面档的纯逻辑：判定优先级、尺寸、QSS、启动参数。

这些用例不建窗口、不碰总线，跑得很快。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.ui import theme  # noqa: E402


class ProfileTest(unittest.TestCase):
    def test_touch_metrics_are_bigger(self) -> None:
        touch = theme.build_profile(touch=True)
        desktop = theme.build_profile(touch=False)
        self.assertTrue(touch.touch)
        self.assertFalse(desktop.touch)
        self.assertGreaterEqual(touch.button_min_height, 46)
        self.assertGreaterEqual(touch.font_pt, 11)
        self.assertGreaterEqual(touch.tab_min_height, 48)
        self.assertGreater(touch.estop_min_height, desktop.estop_min_height)

    def test_extra_scale_multiplies(self) -> None:
        normal = theme.build_profile(touch=True, scale=1.0)
        bigger = theme.build_profile(touch=True, scale=1.25)
        self.assertGreater(bigger.button_min_height, normal.button_min_height)
        self.assertGreater(bigger.font_pt, normal.font_pt)
        # 桌面档不受缩放影响（保持现有外观）
        self.assertIs(theme.build_profile(touch=False, scale=1.4), theme.DESKTOP_PROFILE)

    def test_columns_follow_width(self) -> None:
        touch = theme.build_profile(touch=True)
        self.assertEqual(theme.grid_columns(touch, 1280), 2)
        self.assertEqual(theme.grid_columns(touch, 1000), 1)
        self.assertEqual(theme.grid_columns(theme.DESKTOP_PROFILE, 600), 2)


class DetectTest(unittest.TestCase):
    def test_override_wins_over_everything(self) -> None:
        self.assertTrue(
            theme.resolve_touch_mode(
                "off",
                env={"WORMCONTROL_TOUCH": "0"},
                has_touchscreen=False,
                logical_size=(1920, 1080),
                override=True,
            )
        )
        self.assertFalse(
            theme.resolve_touch_mode(
                "on",
                has_touchscreen=True,
                logical_size=(1280, 720),
                override=False,
            )
        )

    def test_env_wins_over_config(self) -> None:
        self.assertTrue(
            theme.resolve_touch_mode(
                "off",
                env={"WORMCONTROL_TOUCH": "1"},
                has_touchscreen=False,
                logical_size=(1920, 1080),
            )
        )
        self.assertFalse(
            theme.resolve_touch_mode(
                "on",
                env={"WORMCONTROL_TOUCH": "0"},
                has_touchscreen=True,
                logical_size=(1280, 720),
            )
        )

    def test_auto_needs_touchscreen_and_small_screen(self) -> None:
        self.assertTrue(
            theme.resolve_touch_mode(
                "auto",
                has_touchscreen=True,
                logical_size=(1280, 720),
                physical_inches=7.0,
            )
        )
        self.assertFalse(
            theme.resolve_touch_mode(
                "auto",
                has_touchscreen=True,
                logical_size=(1920, 1080),
                physical_inches=27.0,
            )
        )
        self.assertFalse(
            theme.resolve_touch_mode(
                "auto",
                has_touchscreen=False,
                logical_size=(1280, 720),
                physical_inches=7.0,
            )
        )

    def test_unknown_mode_falls_back_to_auto(self) -> None:
        self.assertTrue(
            theme.resolve_touch_mode(
                "nonsense",
                has_touchscreen=True,
                logical_size=(1280, 720),
            )
        )

    def test_has_touchscreen_returns_bool(self) -> None:
        self.assertIsInstance(theme.has_touchscreen(), bool)

    def test_profile_for_window_honours_cli_override(self) -> None:
        from wormcontrol.config import UiSettings

        touch = theme.profile_for_window(UiSettings(touch="off"), override=True)
        self.assertTrue(touch.touch)
        desktop = theme.profile_for_window(UiSettings(touch="on"), override=False)
        self.assertFalse(desktop.touch)


class ArgsTest(unittest.TestCase):
    def test_touch_and_fullscreen(self) -> None:
        parsed = theme.parse_ui_args(["--touch", "--fullscreen"])
        self.assertIs(parsed["touch"], True)
        self.assertIs(parsed["fullscreen"], True)

    def test_no_touch_and_scale_forms(self) -> None:
        parsed = theme.parse_ui_args(["--no-touch", "--ui-scale", "1.2"])
        self.assertIs(parsed["touch"], False)
        self.assertAlmostEqual(float(parsed["scale"]), 1.2)
        parsed = theme.parse_ui_args(["--ui-scale=0.9", "--windowed"])
        self.assertAlmostEqual(float(parsed["scale"]), 0.9)
        self.assertIs(parsed["fullscreen"], False)

    def test_unknown_args_ignored(self) -> None:
        parsed = theme.parse_ui_args(["--whatever", "x"])
        self.assertIsNone(parsed["touch"])
        self.assertIsNone(parsed["scale"])


class StartupLogTest(unittest.TestCase):
    def test_log_console_without_stderr_does_not_raise(self) -> None:
        from wormcontrol.app import _log_console

        original = sys.stderr
        try:
            sys.stderr = None
            _log_console("没有控制台的启动自检")  # pythonw 场景
        finally:
            sys.stderr = original


class StylesheetTest(unittest.TestCase):
    def test_desktop_is_empty(self) -> None:
        self.assertEqual(theme.build_stylesheet(theme.DESKTOP_PROFILE), "")

    def test_touch_has_targets(self) -> None:
        touch = theme.build_profile(touch=True)
        qss = theme.build_stylesheet(touch)
        self.assertIn("QPushButton", qss)
        self.assertIn("min-height", qss)
        self.assertIn("QTabBar::tab", qss)
        self.assertIn("QSlider::handle:horizontal", qss)
        self.assertIn(f"{touch.button_min_height}px", qss)
        self.assertIn(f"{touch.slider_handle}px", qss)


if __name__ == "__main__":
    unittest.main()
