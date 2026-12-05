"""Draw the SVG figures of docs/2.0研发规划.md into docs/images/2.0研发规划.

Four diagrams laid out by hand: the closed loop, the stages and what each
waits for, the layers with their five interfaces, and where each requirement
sits by stage and difficulty. They share the drawing helpers and colours
of the technical proposal's figures.

    python tools/build_plan_figures.py            every figure
    python tools/build_plan_figures.py roadmap    the named ones
"""
# 兼容转发入口：底层实现已统一迁入 wormlab.cli._ops.build_plan_figures
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import build_plan_figures as _impl

main = _impl.main
ROOT = _impl.ROOT

__all__ = ["main", "ROOT"]


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    return _impl.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
