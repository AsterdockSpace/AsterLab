"""Identical-input, serial wall-clock comparison; no cached trajectories."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli.eval import (
    DATA,
    OUT,
    planning_case as case,
    planning_main as main,
    run_planning_benchmark,
)

if __name__ == "__main__":
    raise SystemExit(main())
