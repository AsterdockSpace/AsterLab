"""命令行环境自检：``python -m wormcontrol.envcheck``（或 ``python wormcontrol/envcheck.py``）。

界面上的「诊断」页跑的是同一批检查项（:mod:`wormcontrol.diag.checks`），这个入口只是
把结果打到控制台 —— 好处是：用户可以在**打不开界面**时也能拿到一份可复制的东西。

退出码：全部通过（没有 fail）返回 0，否则 1。
"""

from __future__ import annotations

import sys
from typing import Optional

from wormcontrol.diag import checks


def _utf8_console() -> None:
    """GBK 控制台遇到中文/符号会抛 UnicodeEncodeError，先把它掰成 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


def main(argv: Optional[list[str]] = None) -> int:
    _utf8_console()
    from wormcontrol import paths

    print("=" * 62)
    print(" wormControl 环境自检")
    print("=" * 62)
    print(f"  {'解释器':<10}{sys.executable}")
    for key, value in paths.describe().items():
        print(f"  {key:<10}{value}")
    print("-" * 62)

    results = checks.run_environment_checks()
    for result in results:
        print(result.as_text())
        print()
    ok, warn, fail, skip = checks.summarize(results)
    print("-" * 62)
    print(f"汇总：通过 {ok} / 注意 {warn} / 不通过 {fail} / 跳过 {skip}")
    if fail:
        print()
        print("先解决上面的【不通过】项。")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
