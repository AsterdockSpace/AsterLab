"""``WORMCONTROL_GAMEPAD`` 开关：``real`` / ``fake`` / ``off``。

为什么单独一个文件
------------------

``MainWindow.__init__`` 就会把手柄拉起来，而急停、记点、掉线这几处都会
``vibrate()``。``tests/test_ui_dispatch.py``、``tests/test_touch_ui.py``、
``tools/smoke_ui.py`` 全都会建 MainWindow —— 走真手柄的话，开发机上插着的那支
手柄会在没人按的时候自己震。这个文件钉住三件事：

1. 环境变量解析：不认识的值一律当真手柄（宁可多震，也不要"静悄悄没手柄"）；
2. ``fake`` 模式下**一次都不许碰** ``XInputBackend``，``vibrate()`` 只记不震；
3. 测试入口（``tests/wormcontrol/conftest.py``）默认把开关设成 ``fake``。
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# 建窗口的用例必须走假手柄（见模块 docstring）
os.environ.setdefault("WORMCONTROL_GAMEPAD", "fake")

from PySide6.QtWidgets import QApplication  # noqa: E402

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.hub.session import RigSession  # noqa: E402
from wormcontrol.input.fake import FakeBackend  # noqa: E402
from wormcontrol.input.router import Action  # noqa: E402
from wormcontrol.input.xinput import PadState  # noqa: E402
from wormcontrol.ui.gamepad_bridge import GamepadBridge, gamepad_mode  # noqa: E402
from wormcontrol.ui.main_window import MainWindow  # noqa: E402


class _FakeXInputBackend:
    """最薄的 XInput 替身：不碰 DLL，只记 vibrate。"""

    def __init__(self, index: int = 0) -> None:
        self.index = index
        self.state: PadState | None = None
        self.vibrations: list[tuple[float, float]] = []

    def available(self) -> bool:
        return True

    def poll(self) -> PadState | None:
        return self.state

    def vibrate(self, left: float, right: float) -> None:
        self.vibrations.append((float(left), float(right)))


def _explode(*args: object, **kwargs: object) -> None:
    raise AssertionError("这个用例不许碰真 XInput")


class GamepadModeTest(unittest.TestCase):
    """环境变量解析。"""

    def test_empty_means_real(self) -> None:
        with patch.dict(os.environ, {"WORMCONTROL_GAMEPAD": ""}):
            self.assertEqual(gamepad_mode(), "real")

    def test_real_and_unknown_values_mean_real(self) -> None:
        for raw in ("real", "REAL", "yes", "1", "  real  "):
            with self.subTest(raw=raw), patch.dict(os.environ, {"WORMCONTROL_GAMEPAD": raw}):
                self.assertEqual(gamepad_mode(), "real")

    def test_fake_and_off_are_case_insensitive(self) -> None:
        for raw, expected in (("fake", "fake"), ("FAKE", "fake"), (" off ", "off")):
            with self.subTest(raw=raw), patch.dict(os.environ, {"WORMCONTROL_GAMEPAD": raw}):
                self.assertEqual(gamepad_mode(), expected)


class GamepadBridgeSwitchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def test_fake_mode_never_touches_xinput(self) -> None:
        with patch.dict(os.environ, {"WORMCONTROL_GAMEPAD": "fake"}):
            with patch("wormcontrol.input.pad.pad_backend", _explode):
                bridge = GamepadBridge()
                try:
                    self.assertTrue(bridge.start())
                    self.assertIsInstance(bridge._backend, FakeBackend)  # noqa: SLF001
                    # 急停那一档：真手柄是 1.0 强度 650 ms，这里只该记一笔
                    bridge.vibrate("long")
                    self.assertEqual(
                        bridge._backend.vibrations,  # type: ignore[union-attr]
                        [(1.0, 1.0)],
                    )
                finally:
                    bridge.stop()

    def test_off_mode_is_like_no_pad(self) -> None:
        with patch.dict(os.environ, {"WORMCONTROL_GAMEPAD": "off"}):
            bridge = GamepadBridge()
            try:
                self.assertFalse(bridge.start())
                self.assertIsNone(bridge._backend)
                self.assertIn("手柄已关闭", bridge.error_text)
                bridge.vibrate("long")  # 没后端也不能炸
            finally:
                bridge.stop()

    def test_real_mode_still_uses_xinput(self) -> None:
        """默认档不能被顺手改坏：不设环境变量时应该还是真手柄。"""
        with patch.dict(os.environ, {"WORMCONTROL_GAMEPAD": ""}):
            with patch("wormcontrol.input.pad.pad_backend", _FakeXInputBackend):
                bridge = GamepadBridge()
                try:
                    self.assertTrue(bridge.start())
                    self.assertIsInstance(bridge._backend, _FakeXInputBackend)
                    bridge.vibrate("short")
                    self.assertEqual(
                        bridge._backend.vibrations,  # type: ignore[union-attr]
                        [(0.35, 0.35)],
                    )
                finally:
                    bridge.stop()

    def test_fake_backend_polls_without_pad(self) -> None:
        """假后端没脚本时 poll 返回 None：界面显示"没插手柄"，而不是假报已连接。"""
        with patch.dict(os.environ, {"WORMCONTROL_GAMEPAD": "fake"}):
            bridge = GamepadBridge()
            try:
                self.assertTrue(bridge.start())
                bridge._timer.stop()  # noqa: SLF001 - 手工驱动
                bridge._tick()  # noqa: SLF001
                self.assertIsNone(bridge.last_state)
                self.assertFalse(bridge.connected)
            finally:
                bridge.stop()


class MainWindowNoVibrationTest(unittest.TestCase):
    """最贴近现场的一条：建 MainWindow + 走一次急停，真手柄一次都不许被碰。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def test_window_estop_does_not_reach_real_pad(self) -> None:
        with patch.dict(os.environ, {"WORMCONTROL_GAMEPAD": "fake"}):
            with patch("wormcontrol.input.pad.pad_backend", _explode):
                session = RigSession(config_module.load_app_config())
                window = MainWindow(session)
                try:
                    self.assertIsInstance(window.gamepad._backend, FakeBackend)  # noqa: SLF001
                    # 没连总线时 _on_estop 会走"下发失败"分支弹模态框，这里只验"震动去了哪"
                    with patch.object(session, "estop", lambda *a, **k: None):
                        window._on_gamepad_action(Action("estop"))  # noqa: SLF001
                    self.assertTrue(
                        window.gamepad._backend.vibrations,  # type: ignore[union-attr]
                        "急停应该记一笔震动（假手柄），而不是真震",
                    )
                finally:
                    window.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
