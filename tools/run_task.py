"""Carry a task out without a window and print what became of each step.

    ./.venv/bin/python tools/run_task.py tasks/取回展示牌.json --scene scenes/03_transition.json
    ./.venv/bin/python tools/run_task.py "走到 地面 3，然后走到 地面 1" --scene scenes/01_ground.json

The first argument is a task file, or a sentence taken apart by the fixed rules.
"""
# 兼容转发入口：底层实现已统一迁入 wormlab.cli._ops.run_task
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import run_task as _impl

main = _impl.main
ROOT = _impl.ROOT

__all__ = ["main", "ROOT"]


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    return _impl.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
