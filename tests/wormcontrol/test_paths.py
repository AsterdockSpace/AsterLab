"""路径约定：配置在 config/wormcontrol，运行数据在 local/wormcontrol，环境变量可改数据目录。"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol import paths  # noqa: E402


class LayoutTest(unittest.TestCase):
    def test_app_root_is_the_repository(self) -> None:
        self.assertEqual(paths.app_root(), _ROOT)
        self.assertEqual(paths.package_dir(), _ROOT / "wormcontrol")

    def test_config_files_live_under_config_wormcontrol(self) -> None:
        folder = _ROOT / "config" / "wormcontrol"
        self.assertEqual(paths.config_path(), folder / "config.json")
        self.assertEqual(paths.gamepad_path(), folder / "gamepad.json")
        self.assertEqual(paths.sim3d_path(), folder / "sim3d.json")
        self.assertEqual(paths.programs_dir(), folder / "programs")
        for path in (paths.config_path(), paths.gamepad_path(), paths.sim3d_path()):
            self.assertTrue(path.is_file(), path)


class DataDirTest(unittest.TestCase):
    def test_default_is_local_wormcontrol(self) -> None:
        with patch.dict(os.environ, clear=False):
            os.environ.pop("WORMCONTROL_DATA_DIR", None)
            self.assertEqual(paths.data_dir(), _ROOT / "local" / "wormcontrol")
            self.assertEqual(paths.diag_log_path(), _ROOT / "local" / "wormcontrol" / "logs" / "can_diag.log")

    def test_env_override_wins(self) -> None:
        with patch.dict(os.environ, {"WORMCONTROL_DATA_DIR": "/somewhere/else"}, clear=False):
            self.assertEqual(paths.data_dir(), Path("/somewhere/else"))
            self.assertEqual(paths.drafts_dir(), Path("/somewhere/else") / "drafts")

    def test_describe_lists_config_and_data(self) -> None:
        described = paths.describe()
        self.assertEqual(described["配置文件"], str(paths.config_path()))
        self.assertEqual(described["运行数据"], str(paths.data_dir()))


if __name__ == "__main__":
    unittest.main()
