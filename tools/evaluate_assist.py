"""Evaluate docking by hand with and without the docking assist, and walking whole routes by hand with it.

    ./.venv/bin/python tools/evaluate_assist.py
    ./.venv/bin/python tools/evaluate_assist.py --hands 2 --only 01_ground 02_wall

The report goes to outputs/evaluation/assist.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli.eval import (
    assist_main as main,
    docking,
    first,
    scenes,
    walking,
)

if __name__ == "__main__":
    raise SystemExit(main())
