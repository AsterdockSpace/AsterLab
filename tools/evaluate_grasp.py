"""Evaluate grasping over a set of placements of the module and write a report.

    ./.venv/bin/python tools/evaluate_grasp.py

The report goes to outputs/evaluation/grasp.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli.eval import (
    PLACES,
    YAWS_DEG,
    grasp_case as case,
    grasp_main as main,
)

if __name__ == "__main__":
    raise SystemExit(main())
