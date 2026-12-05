"""在 Windows 桌面创建"触屏版"快捷方式。

目标：桌面出现一个 ``wormControl 触屏版.lnk``，双击**直接**以 ``--touch`` 启动，
且尽量没有控制台窗口。

为什么用 ``pythonw.exe``
------------------------

``pythonw.exe`` 是 Windows 上的无控制台解释器；让它带 ``-m wormcontrol --touch`` 启动，
界面正常出现，也没有黑窗。它取自当前解释器所在的环境，也就是 ``SETUP.bat`` 建的 ``.venv``。

创建 ``.lnk`` 本身没有标准库 API，这里调用 Windows 自带的 PowerShell
``WScript.Shell`` COM。脚本通过 ``-EncodedCommand``（UTF-16LE base64）传入，
中文路径、空格、引号都不会被命令行解析搞坏。整个模块不依赖 PySide6 / 总线，
可以离线单测。
"""

from __future__ import annotations

import base64
import ctypes
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

SHORTCUT_NAME = "wormControl 触屏版"
TOUCH_MODULE_ARGS = "-m wormcontrol --touch"


class ShortcutError(RuntimeError):
    """创建快捷方式失败（消息可直接给用户看）。"""


def desktop_dir() -> Path:
    """当前用户的桌面目录；兼容 OneDrive 重定向。"""
    if sys.platform.startswith("win"):
        try:
            buffer = ctypes.create_unicode_buffer(260)
            # CSIDL_DESKTOPDIRECTORY = 0x0010
            result = ctypes.windll.shell32.SHGetFolderPathW(
                None, 0x0010, None, 0, buffer
            )
            if result == 0 and buffer.value:
                return Path(buffer.value)
        except Exception:
            pass
    return Path.home() / "Desktop"


def _ps_quote(value: object) -> str:
    """PowerShell 单引号字符串转义（路径里理论上可以出现单引号）。"""
    return "'" + str(value).replace("'", "''") + "'"


def build_shortcut_script(
    lnk_path: Path,
    *,
    target: Path,
    arguments: str = "",
    workdir: Path,
    description: str = "",
    icon: str = "",
    window_style: int = 1,
) -> str:
    """生成创建 .lnk 的 PowerShell 脚本（纯字符串，方便测试）。"""
    lines = [
        "$ws = New-Object -ComObject WScript.Shell",
        f"$lnk = $ws.CreateShortcut({_ps_quote(lnk_path)})",
        f"$lnk.TargetPath = {_ps_quote(target)}",
        f"$lnk.Arguments = {_ps_quote(arguments)}",
        f"$lnk.WorkingDirectory = {_ps_quote(workdir)}",
        f"$lnk.WindowStyle = {int(window_style)}",
    ]
    if description:
        lines.append(f"$lnk.Description = {_ps_quote(description)}")
    if icon:
        lines.append(f"$lnk.IconLocation = {_ps_quote(icon)}")
    lines.append("$lnk.Save()")
    return "\n".join(lines) + "\n"


def _encode_powershell(script: str) -> str:
    return base64.b64encode(script.encode("utf-16-le")).decode("ascii")


def _default_runner(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - 固定 powershell 命令
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )


def _clean_powershell_error(stderr: str) -> str:
    """把 PowerShell 的 CLIXML/错误块压成一句人能看的话。"""
    import html
    import re

    text = str(stderr or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = text.replace("_x000D_", " ").replace("_x000A_", " ")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines:
        if "Unable to save shortcut" in line or "拒绝访问" in line:
            return line[:300]
    return lines[-1][:300] if lines else "没有错误输出"


def _resolve_target(app_root: Path) -> tuple[Path, str, int, str]:
    """启动目标：当前环境里无控制台的 ``pythonw.exe``，图标用随仓库的 ``wormcontrol.ico``。"""
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.is_file():
        raise ShortcutError(f"没有找到 {pythonw}：请先运行 SETUP.bat 建好 Python 环境。")
    icon = app_root / "assets" / "wormcontrol" / "wormcontrol.ico"
    return pythonw, TOUCH_MODULE_ARGS, 1, str(icon) if icon.is_file() else f"{pythonw},0"


def create_touch_shortcut(
    *,
    desktop: Optional[Path] = None,
    app_root: Optional[Path] = None,
    name: str = SHORTCUT_NAME,
    icon: Optional[str] = None,
    runner: Optional[Callable[[list[str]], object]] = None,
) -> Path:
    """创建（或覆盖）桌面触屏快捷方式，返回 ``.lnk`` 路径。"""
    if not sys.platform.startswith("win"):
        raise ShortcutError("桌面快捷方式只支持 Windows")

    from wormcontrol import paths

    root = Path(app_root) if app_root is not None else paths.app_root()
    folder = Path(desktop) if desktop is not None else desktop_dir()
    if not folder.is_dir():
        raise ShortcutError(f"桌面目录不存在：{folder}")

    target, arguments, window_style, default_icon = _resolve_target(root)
    safe_name = str(name or SHORTCUT_NAME).strip() or SHORTCUT_NAME
    if not safe_name.lower().endswith(".lnk"):
        safe_name += ".lnk"
    lnk_path = folder / safe_name

    script = build_shortcut_script(
        lnk_path,
        target=target,
        arguments=arguments,
        workdir=root,
        description="wormControl 触屏版（双击直接进入触屏模式）",
        icon=str(icon or default_icon),
        window_style=window_style,
    )
    encoded = _encode_powershell(script)
    command = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-EncodedCommand",
        encoded,
    ]
    run = runner or _default_runner
    try:
        result = run(command)
    except Exception as exc:
        raise ShortcutError(f"调用 PowerShell 失败：{exc}") from exc

    returncode = int(getattr(result, "returncode", 0) or 0)
    if returncode != 0:
        detail = _clean_powershell_error(str(getattr(result, "stderr", "") or ""))
        raise ShortcutError(f"Windows 拒绝创建快捷方式（退出码 {returncode}）：{detail}")

    if not lnk_path.is_file():
        raise ShortcutError(
            f"PowerShell 返回成功，但桌面没有出现快捷方式：{lnk_path}\n"
            "可能是桌面目录被只读/同步软件占用，换个位置再试。"
        )
    return lnk_path


__all__ = [
    "SHORTCUT_NAME",
    "ShortcutError",
    "build_shortcut_script",
    "create_touch_shortcut",
    "desktop_dir",
]
