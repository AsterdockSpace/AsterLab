"""Evaluate plugging in over how far the socket really is from where the scene has it, with and without yielding sideways.

    ./.venv/bin/python tools/evaluate_insert.py

The report goes to outputs/evaluation/insert.json.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli.eval import (
    DIRECTIONS_DEG,
    OFFSETS_MM,
    insert_case as case,
    insert_main as main,
)


def __getattr__(name: str) -> Any:
    if name == "REAL_GUARD":
        import wormlab.skills.inserting as inserting
        return inserting._guard
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    raise SystemExit(main())
