"""Take the pictures of the operating manual from the window itself.

Each picture is the window in a state the manual describes, brought about the way a person would: a page opened, a
task started, a policy handed the robot. Run it again after the window changes and the pictures follow.

    ./.venv/bin/python tools/build_manual_figures.py

The pictures go to docs/images/操作手册/. What the view draws over the scene (names, handles, marks) is not in a
plain grab of the window, so each picture is put together from two taken at the same instant: the window, and the
view with what it draws over itself.
"""
# 兼容转发入口：底层实现已统一迁入 wormlab.cli._ops.build_manual_figures
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import build_manual_figures as _impl

picture = _impl.picture
build = _impl.build
main = _impl.main
ROOT = _impl.ROOT

__all__ = ["picture", "build", "main", "ROOT"]


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    return _impl.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
