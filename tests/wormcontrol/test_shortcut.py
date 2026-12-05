"""桌面快捷方式：脚本内容正确、失败有中文原因、测试里不真建 .lnk。"""

from __future__ import annotations

import base64
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.shortcut import (  # noqa: E402
    ShortcutError,
    build_shortcut_script,
    create_touch_shortcut,
    desktop_dir,
)


class _Result:
    def __init__(self, returncode: int = 0, stderr: str = "") -> None:
        self.returncode = returncode
        self.stderr = stderr


def _decode_command(command: list[str]) -> str:
    index = command.index("-EncodedCommand") + 1
    return base64.b64decode(command[index]).decode("utf-16-le")


class ShortcutScriptTest(unittest.TestCase):
    def test_script_sets_target_arguments_and_workdir(self) -> None:
        script = build_shortcut_script(
            Path(r"C:\Users\a\Desktop\wormControl 触屏版.lnk"),
            target=Path(r"C:\Python\pythonw.exe"),
            arguments="-m wormcontrol --touch",
            workdir=Path(r"C:\app\wormControl"),
            description="触屏版",
            icon=r"C:\Python\pythonw.exe,0",
        )
        self.assertIn("pythonw.exe", script)
        self.assertIn("-m wormcontrol --touch", script)
        self.assertIn("wormControl", script)
        self.assertIn("$lnk.Save()", script)

    def test_single_quotes_are_escaped(self) -> None:
        script = build_shortcut_script(
            Path(r"C:\a'b\x.lnk"),
            target=Path(r"C:\a'b\x.exe"),
            workdir=Path(r"C:\a'b"),
        )
        self.assertIn("a''b", script)


@unittest.skipUnless(sys.platform.startswith("win"), "桌面快捷方式只支持 Windows")
class CreateShortcutTest(unittest.TestCase):
    def test_fake_runner_gets_target_and_writes_lnk(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            desktop = Path(raw)
            seen: list[str] = []

            def runner(command: list[str]):
                script = _decode_command(command)
                seen.append(script)
                self.assertIn("-m wormcontrol --touch", script)
                (desktop / "测试快捷方式.lnk").write_bytes(b"fake")
                return _Result(0)

            lnk = create_touch_shortcut(
                desktop=desktop,
                app_root=_ROOT,
                name="测试快捷方式",
                runner=runner,
            )
            self.assertTrue(lnk.is_file())
            self.assertIn("pythonw.exe", seen[0])
            self.assertIn("wormControl", seen[0])

    def test_powershell_failure_is_chinese_error(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            def runner(_command):
                return _Result(1, "<S S=\"Error\">Unable to save shortcut 'x'.</S>")

            with self.assertRaises(ShortcutError) as ctx:
                create_touch_shortcut(
                    desktop=Path(raw), app_root=_ROOT, name="x", runner=runner
                )
        message = str(ctx.exception)
        self.assertIn("退出码 1", message)
        self.assertNotIn("<S", message)

    def test_result_without_file_is_error(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            def runner(_command):
                return _Result(0)

            with self.assertRaises(ShortcutError):
                create_touch_shortcut(
                    desktop=Path(raw), app_root=_ROOT, name="x", runner=runner
                )


class DesktopDirTest(unittest.TestCase):
    def test_desktop_dir_is_a_path(self) -> None:
        self.assertIsInstance(desktop_dir(), Path)


if __name__ == "__main__":
    unittest.main()
