"""Evaluate unfolding a solar wing over where it sticks and how hard.

    ./.venv/bin/python tools/evaluate_wing.py

The report goes to outputs/evaluation/wing.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli.eval import (
    ANGLES_DEG,
    TORQUES_NM,
    wing_case as case,
    wing_main as main,
)

if __name__ == "__main__":
    raise SystemExit(main())
