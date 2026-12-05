"""在 Windows 桌面创建"触屏版"快捷方式。

用法::

    python tools/wormcontrol/make_touch_shortcut.py
    python tools/wormcontrol/make_touch_shortcut.py --name "wormControl 触屏版" --desktop D:\\Desktop

默认目标是无控制台的 ``pythonw.exe -m wormcontrol --touch``，工作目录为程序根目录。
只支持 Windows。重复运行会覆盖同名快捷方式。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# 中文 Windows 控制台常见 GBK；错误文本里可能有无法映射的字符，别让 print 崩掉
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass

from wormcontrol import paths  # noqa: E402
from wormcontrol.shortcut import (  # noqa: E402
    SHORTCUT_NAME,
    ShortcutError,
    create_touch_shortcut,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="创建 wormControl 触屏版桌面快捷方式")
    parser.add_argument("--name", default=SHORTCUT_NAME, help="快捷方式名字（可省略 .lnk）")
    parser.add_argument("--desktop", default=None, help="桌面目录（默认自动解析）")
    parser.add_argument("--app-root", default=None, help="程序根目录（默认本文件夹）")
    parser.add_argument("--icon", default=None, help="图标路径，例如 C:\\x\\app.ico")
    args = parser.parse_args(argv)

    try:
        lnk = create_touch_shortcut(
            desktop=Path(args.desktop) if args.desktop else None,
            app_root=Path(args.app_root) if args.app_root else paths.app_root(),
            name=args.name,
            icon=args.icon,
        )
    except ShortcutError as exc:
        print(f"[失败] {exc}")
        return 1
    print(f"[完成] 桌面快捷方式：{lnk}")
    print("双击它会以 --touch 启动（无控制台）。换机器/移动文件夹后重新运行本工具即可。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
