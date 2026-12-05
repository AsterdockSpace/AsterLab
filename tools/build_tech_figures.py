"""Draw the SVG figures of docs/技术方案.md into docs/images/技术方案.

The diagrams are laid out by hand here. The data figures are computed from the
application as it is: the posture solutions and their costs, the queries of one
swept segment, the speed profile of one docking move, and one host-restoring
loop. Run it after a change that moves those numbers, and look at the result
before committing it. The screenshots beside these figures are taken by hand.

    python tools/build_tech_figures.py            every figure
    python tools/build_tech_figures.py docking    the named ones
"""
# 兼容转发入口：底层实现已统一迁入 wormlab.cli._ops.build_tech_figures
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import build_tech_figures as _impl

BG = _impl.BG
BLUE = _impl.BLUE
INK = _impl.INK
LINE = _impl.LINE
MUTE = _impl.MUTE
ORANGE = _impl.ORANGE
PURPLE = _impl.PURPLE
RED = _impl.RED
ROOT = _impl.ROOT
TEAL = _impl.TEAL
Canvas = _impl.Canvas
esc = _impl.esc
main = _impl.main

__all__ = ["BG", "BLUE", "INK", "LINE", "MUTE", "ORANGE", "PURPLE", "RED", "ROOT", "TEAL", "Canvas", "esc", "main"]


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    return _impl.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
