"""释放应力页：数字顺序输入与保存（离屏 Qt，不碰真总线）。"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# 这一组不建 MainWindow，但保持和其它 UI 测试一致的假手柄开关。
os.environ.setdefault("WORMCONTROL_GAMEPAD", "fake")

from PySide6.QtWidgets import QApplication  # noqa: E402

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.hub.session import RigSession  # noqa: E402
from wormcontrol.ui.page_stress import StressPage  # noqa: E402
from wormcontrol.ui.theme import DESKTOP_PROFILE, build_profile  # noqa: E402


def _config_data() -> dict:
    return {
        "bitrate": 1000000,
        "axes": [
            {"name": f"J{i}", "vendor": "xinxieji", "motor_id": i}
            for i in range(1, 8)
        ],
        "stress_release": {
            "rounds": 3,
            "order": [["J1", "J2", "J3"], ["J4"], ["J5", "J6", "J7"]],
            "release_settle_s": 0.6,
            "lock_settle_s": 0.6,
        },
    }


class StressPageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "config.json"
        self.path.write_text(
            json.dumps(_config_data(), ensure_ascii=False), encoding="utf-8"
        )
        self.config = config_module.load_app_config(self.path)
        self.page = StressPage(self.config, profile=DESKTOP_PROFILE)
        self.page.bind_session(RigSession(self.config))
        self.errors: list[str] = []
        self.saved: list[object] = []
        self.page.error.connect(self.errors.append)
        self.page.config_saved.connect(self.saved.append)

    def tearDown(self) -> None:
        self.page.deleteLater()
        self.app.processEvents()
        self._tmp.cleanup()

    def test_initial_order_is_digits_and_spaces(self) -> None:
        self.assertEqual(self.page.order_edit.text(), "123 4 567")
        self.assertEqual(self.page._plan.axis_names, (  # noqa: SLF001
            "J1", "J2", "J3", "J4", "J5", "J6", "J7",
        ))

    def test_table_is_horizontal_and_input_is_editable(self) -> None:
        table = self.page.table
        self.assertEqual(table.rowCount(), 5)
        self.assertEqual(table.columnCount(), 7)
        self.assertEqual(table.verticalHeaderItem(0).text(), "轴")
        self.assertEqual(table.verticalHeaderItem(4).text(), "本轮 Δ °")
        self.assertEqual(table.item(0, 0).text(), "J1")
        self.assertEqual(table.item(1, 0).text(), "待机")
        # ⌨ 按钮保留（只是兜底叫出系统键盘）；页面自带的数字键盘已去掉。
        self.assertTrue(hasattr(self.page, "keyboard_btn"))
        self.assertFalse(hasattr(self.page, "keypad_host"))
        self.assertFalse(self.page.order_edit.isReadOnly())

    def test_order_can_be_typed_normally(self) -> None:
        # 普通可编辑 QLineEdit：触屏点它由系统软键盘输入，不再有页面自带键盘。
        self.page.order_edit.setText("1 2 3 4 5 6 7")
        self.page._on_order_edited()  # noqa: SLF001
        self.assertTrue(self.page._order_dirty)  # noqa: SLF001
        self.assertEqual(self.page.order_edit.text(), "1 2 3 4 5 6 7")

    def test_touch_order_input_is_editable_with_fallback_keyboard(self) -> None:
        page = StressPage(self.config, profile=build_profile(touch=True))
        try:
            page.bind_session(RigSession(self.config))
            self.assertFalse(page.order_edit.isReadOnly())
            self.assertFalse(page.keyboard_btn.isHidden())
        finally:
            page.deleteLater()
            self.app.processEvents()

    def test_invalid_order_does_not_write(self) -> None:
        before = self.path.read_text(encoding="utf-8")
        self.page.order_edit.setText("123 4 56")
        self.page._on_save_order()  # noqa: SLF001
        self.assertTrue(self.errors)
        self.assertIn("漏了", self.errors[-1])
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertFalse(self.saved)

    def test_punctuation_is_rejected(self) -> None:
        self.page.order_edit.setText("1,2,3 4 567")
        self.page._on_save_order()  # noqa: SLF001
        self.assertTrue(self.errors)
        self.assertIn("数字和空格", self.errors[-1])

    def test_save_order_writes_config_and_updates_page(self) -> None:
        self.page.order_edit.setText("7 6 5 4 3 2 1")
        self.page._on_save_order()  # noqa: SLF001
        self.assertFalse(self.errors, self.errors)
        self.assertFalse(self.page._order_dirty)  # noqa: SLF001
        self.assertEqual(len(self.saved), 1)
        again = config_module.load_app_config(self.path)
        self.assertEqual(
            again.stress_release.order,
            (("J7",), ("J6",), ("J5",), ("J4",), ("J3",), ("J2",), ("J1",)),
        )
        self.assertEqual(self.page.order_edit.text(), "7 6 5 4 3 2 1")
        self.assertEqual(
            self.page._plan.groups,  # noqa: SLF001
            (("J7",), ("J6",), ("J5",), ("J4",), ("J3",), ("J2",), ("J1",)),
        )


if __name__ == "__main__":
    unittest.main()
