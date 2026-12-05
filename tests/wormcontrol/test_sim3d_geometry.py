"""``sim3d.json`` 的读取/校验测试（纯逻辑，不需要 Qt）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol import paths  # noqa: E402
from wormcontrol.sim3d.geometry import (  # noqa: E402
    DEFAULT_JOINTS,
    DEFAULT_ZERO_POINTS,
    Sim3DGeometryError,
    default_geometry,
    load_geometry,
    parse_geometry,
)


def _payload() -> dict:
    return {
        "format": "wormcontrol/sim3d/1",
        "unit": "mm",
        "joints": list(DEFAULT_JOINTS),
        "zero_points": [list(point) for point in DEFAULT_ZERO_POINTS],
        "spin_sign": {name: 1 for name in DEFAULT_JOINTS},
        "spin_zero_deg": {name: 0 for name in DEFAULT_JOINTS},
        "visual": {"segment_width_mm": 28, "joint_radius_mm": 22},
    }


class Sim3DGeometryTest(unittest.TestCase):
    def test_default_geometry(self) -> None:
        geometry = default_geometry()
        self.assertEqual(geometry.joints, DEFAULT_JOINTS)
        self.assertEqual(geometry.zero_points, DEFAULT_ZERO_POINTS)
        self.assertEqual(geometry.source, "内置默认")
        self.assertEqual(geometry.segment_width_mm, 28.0)
        arm = geometry.build_arm()
        self.assertEqual(arm.joints, DEFAULT_JOINTS)
        self.assertEqual(geometry.joint_index("J3"), 2)
        self.assertIsNone(geometry.joint_index("L0"))

    def test_missing_file_uses_default_without_warning(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            geometry, warning = load_geometry(Path(folder) / "missing.json")
        self.assertEqual(geometry.source, "内置默认")
        self.assertEqual(warning, "")

    def test_repo_default_file_is_valid(self) -> None:
        geometry, warning = load_geometry()
        self.assertEqual(warning, "")
        self.assertEqual(geometry.zero_points, DEFAULT_ZERO_POINTS)
        self.assertTrue(geometry.source.endswith("sim3d.json"))
        self.assertEqual(geometry.build_arm().lengths, (100.0, 100.0, 350.0, 100.0, 350.0, 100.0, 100.0))

    def test_bad_json_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "sim3d.json"
            target.write_text("{", encoding="utf-8")
            geometry, warning = load_geometry(target)
        self.assertEqual(geometry.source, "内置默认")
        self.assertIn("JSON", warning)
        self.assertIn("默认", warning)

    def test_format_written_before_the_rename_still_loads(self) -> None:
        payload = _payload()
        payload["format"] = "winworm/sim3d/1"
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "sim3d.json"
            target.write_text(json.dumps(payload), encoding="utf-8")
            geometry, warning = load_geometry(target)
        self.assertTrue(geometry.source.endswith("sim3d.json"))
        self.assertEqual(warning, "")

    def test_bad_format_falls_back(self) -> None:
        payload = _payload()
        payload["format"] = "wormcontrol/sim3d/2"
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "sim3d.json"
            target.write_text(json.dumps(payload), encoding="utf-8")
            geometry, warning = load_geometry(target)
        self.assertEqual(geometry.source, "内置默认")
        self.assertIn("format", warning)

    def test_wrong_point_count_falls_back(self) -> None:
        payload = _payload()
        payload["zero_points"] = payload["zero_points"][:-1]
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "sim3d.json"
            target.write_text(json.dumps(payload), encoding="utf-8")
            geometry, warning = load_geometry(target)
        self.assertEqual(geometry.source, "内置默认")
        self.assertIn("8", warning)

    def test_non_90_degree_bend_falls_back(self) -> None:
        payload = _payload()
        payload["zero_points"][2] = [100, 0, 200]
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "sim3d.json"
            target.write_text(json.dumps(payload), encoding="utf-8")
            geometry, warning = load_geometry(target)
        self.assertEqual(geometry.source, "内置默认")
        self.assertIn("90", warning)

    def test_base_transform_is_applied_to_zero_points(self) -> None:
        payload = _payload()
        payload["base_position_mm"] = [10, 20, 30]
        payload["base_rotation_deg"] = [0, 0, 90]
        geometry = parse_geometry(payload)
        self.assertAlmostEqual(geometry.zero_points[0][0], 10.0)
        self.assertAlmostEqual(geometry.zero_points[0][1], 20.0)
        self.assertAlmostEqual(geometry.zero_points[0][2], 30.0)
        # 局部 (0,0,100) 绕 Z 转 90° 不变，再平移
        self.assertAlmostEqual(geometry.zero_points[1][0], 10.0)
        self.assertAlmostEqual(geometry.zero_points[1][1], 20.0)
        self.assertAlmostEqual(geometry.zero_points[1][2], 130.0)

    def test_parse_rejects_bad_values(self) -> None:
        payload = _payload()
        payload["joints"] = ["J1"] * 7
        with self.assertRaises(Sim3DGeometryError):
            parse_geometry(payload)

        payload = _payload()
        payload["unit"] = "m"
        with self.assertRaises(Sim3DGeometryError):
            parse_geometry(payload)

        payload = _payload()
        payload["spin_sign"] = {"J1": 2}
        with self.assertRaises(Sim3DGeometryError):
            parse_geometry(payload)

        payload = _payload()
        payload["visual"] = {"segment_width_mm": 0}
        with self.assertRaises(Sim3DGeometryError):
            parse_geometry(payload)

    def test_paths_include_sim3d(self) -> None:
        self.assertEqual(paths.sim3d_path().name, "sim3d.json")
        self.assertIn("3D 模型", paths.describe())


if __name__ == "__main__":
    unittest.main()
