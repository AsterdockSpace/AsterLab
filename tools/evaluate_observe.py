"""Evaluate close observation over the built-in scenes and write a report.

    ./.venv/bin/python tools/evaluate_observe.py                 every scene
    ./.venv/bin/python tools/evaluate_observe.py 01_ground 04    the named ones
    ./.venv/bin/python tools/evaluate_observe.py 07:t4 08:m04    single targets

The report goes to outputs/evaluation/observe.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli.eval import (
    observe_case as case,
    observe_main as main,
    picture_agrees,
)

if __name__ == "__main__":
    raise SystemExit(main())
