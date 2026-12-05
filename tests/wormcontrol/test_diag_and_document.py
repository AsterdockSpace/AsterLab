"""诊断层与录制文档：``diag`` / ``record.document`` 的行为。

这两个模块是"用户直接看到文字"的地方（报错怎么说、文件长什么样），所以测起来
比测协议更有价值：**文案错了比字节错了更容易让人放弃**。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.diag import checks, translate  # noqa: E402
from wormcontrol.record import document as doc  # noqa: E402


class TestTranslate(unittest.TestCase):
    def test_libusb_message(self) -> None:
        explanation = translate.explain("No backEnd Available")
        self.assertEqual(explanation.key, "no_backend")
        self.assertIn("libusb", explanation.summary)
        self.assertTrue(explanation.actions)
        self.assertIn("SETUP.bat", " ".join(explanation.actions))

    def test_disconnect_message(self) -> None:
        explanation = translate.explain("USB adapter disappeared (probe failed)")
        self.assertEqual(explanation.key, "disappeared")

    def test_specific_beats_generic(self) -> None:
        """``No backend available`` 不能被泛化的 "ack" 规则抢走。"""
        self.assertEqual(translate.explain("No backend available").key, "no_backend")

    def test_unmatched_still_actionable(self) -> None:
        explanation = translate.explain("something we never saw")
        self.assertEqual(explanation.key, "unmatched")
        self.assertTrue(explanation.actions)
        self.assertIn("something we never saw", explanation.summary)

    def test_none_is_safe(self) -> None:
        explanation = translate.explain(None)
        self.assertTrue(explanation.summary)

    def test_exception_with_empty_text_uses_type(self) -> None:
        class WeirdError(Exception):
            pass

        explanation = translate.explain_exception(WeirdError())
        self.assertIn("WeirdError", explanation.summary)

    def test_as_text_contains_numbered_actions(self) -> None:
        text = translate.explain("No backend available").as_text()
        self.assertIn("1)", text)

    def test_known_keys_non_empty(self) -> None:
        self.assertTrue(list(translate.known_keys()))


class TestChecks(unittest.TestCase):
    def test_python_check_ok(self) -> None:
        result = checks.check_python()
        self.assertIn(result.status, ("ok", "warn"))
        self.assertTrue(result.detail)

    def test_dependencies_check_reports_versions(self) -> None:
        result = checks.check_dependencies()
        self.assertEqual(result.status, "ok")
        self.assertIn("PySide6", result.detail)

    def test_config_check_on_bundled_config(self) -> None:
        """程序自带的 config.json 必须能被解析，并且认得 7 关节 + 2 锚点。"""
        result = checks.check_config()
        self.assertIn(result.status, ("ok", "warn"), result.detail)
        self.assertIn("9 轴", result.detail)
        self.assertIn("7 关节", result.detail)

    def test_config_check_missing_file(self) -> None:
        result = checks.check_config(Path("does-not-exist.json"))
        self.assertEqual(result.status, "fail")
        self.assertTrue(result.actions)

    def test_summarize_counts(self) -> None:
        results = [
            checks.ok("a", "A"),
            checks.warn("b", "B"),
            checks.fail("c", "C"),
            checks.skip("d", "D"),
        ]
        self.assertEqual(checks.summarize(results), (1, 1, 1, 1))

    def test_result_text_is_human(self) -> None:
        result = checks.fail("x", "标题", "说明", ["动作一"])
        text = result.as_text()
        self.assertIn("✗", text)
        self.assertIn("1) 动作一", text)


class TestDocument(unittest.TestCase):
    def _doc(self) -> doc.ProgramDocument:
        return doc.ProgramDocument(
            title="演示",
            waypoints=[
                doc.Waypoint(pose={"J1": 10.0, "J2": -20.0}, note="起点", safe=True),
                doc.Waypoint(pose={"J1": 30.0}, note="抓取", speed_scale=0.3),
            ],
        )

    def test_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "p.json"
            original = self._doc()
            original.save(path)
            loaded = doc.load_program(path)
        self.assertEqual(loaded.title, "演示")
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded.waypoints[0].note, "起点")
        self.assertTrue(loaded.waypoints[0].safe)
        self.assertAlmostEqual(loaded.waypoints[1].speed_scale, 0.3)
        self.assertAlmostEqual(loaded.waypoints[1].pose["J1"], 30.0)

    def test_legacy_format_is_loaded(self) -> None:
        """第二代 motion_program.json 的裸点位必须能读进来。"""
        legacy = {
            "v_xxj_deg_s": 5.0,
            "v_dm_deg_s": 10.0,
            "waypoints": [
                {
                    "J1": {"vendor": "xinxieji", "pos_deg": 12.5},
                    "L0": {"vendor": "damiao", "pos_deg": 45.0},
                }
            ],
        }
        document = doc.ProgramDocument.from_json(legacy)
        self.assertEqual(len(document), 1)
        self.assertAlmostEqual(document.waypoints[0].pose["J1"], 12.5)
        self.assertAlmostEqual(document.waypoints[0].pose["L0"], 45.0)
        self.assertEqual(document.waypoints[0].note, "")

    def test_bad_json_reports_path(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "bad.json"
            path.write_text("{oops", encoding="utf-8")
            with self.assertRaises(doc.ProgramError) as ctx:
                doc.load_program(path)
        self.assertIn("bad.json", str(ctx.exception))

    def test_move_and_duplicate(self) -> None:
        document = self._doc()
        self.assertEqual(document.move(0, 1), 1)
        self.assertEqual(document.waypoints[1].note, "起点")
        index = document.duplicate(1)
        self.assertEqual(index, 2)
        self.assertEqual(len(document), 3)
        self.assertFalse(document.waypoints[2].safe, "复制出来的点不应继承安全位")

    def test_set_safe_is_exclusive(self) -> None:
        document = self._doc()
        document.set_safe(1)
        self.assertFalse(document.waypoints[0].safe)
        self.assertTrue(document.waypoints[1].safe)
        self.assertIs(document.safe_waypoint(), document.waypoints[1])

    def test_speed_scale_is_clamped(self) -> None:
        waypoint = doc.Waypoint.from_json({"pose": {"J1": 1.0}, "speed_scale": 99.0})
        assert waypoint is not None
        self.assertLessEqual(waypoint.speed_scale, doc.MAX_SPEED_SCALE)

    def test_export_csv_has_headers_and_empty_cells(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            target = Path(raw) / "out.csv"
            doc.export_csv(self._doc(), target)
            text = target.read_text(encoding="utf-8")
        lines = text.strip().splitlines()
        self.assertIn("备注", lines[0])
        self.assertIn("J1(°)", lines[0])
        self.assertEqual(len(lines), 3)
        # 第二个点没有 J2 → 该列必须是空字符串，而不是 0
        cells = lines[2].split(",")
        self.assertEqual(cells[-1], "")

    def test_draft_round_trip(self) -> None:
        original = self._doc()
        import os

        with tempfile.TemporaryDirectory() as raw:
            old = os.environ.get("WORMCONTROL_DATA_DIR")
            os.environ["WORMCONTROL_DATA_DIR"] = raw
            try:
                self.assertTrue(doc.save_draft(original))
                loaded = doc.load_draft()
                assert loaded is not None
                self.assertEqual(len(loaded), 2)
                doc.clear_draft()
                self.assertIsNone(doc.load_draft())
            finally:
                if old is None:
                    os.environ.pop("WORMCONTROL_DATA_DIR", None)
                else:
                    os.environ["WORMCONTROL_DATA_DIR"] = old

    def test_summarize_mentions_notes(self) -> None:
        self.assertIn("2 点", doc.summarize(self._doc()))
        self.assertIn("2 个有备注", doc.summarize(self._doc()))


if __name__ == "__main__":
    unittest.main()
