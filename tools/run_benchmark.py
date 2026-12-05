"""Run the benchmark and write its report.

    ./.venv/bin/python tools/run_benchmark.py                 every case
    ./.venv/bin/python tools/run_benchmark.py --only patrol   the cases whose names begin so

The report goes to outputs/benchmark/report.md and report.json. The command
ends with 0 if every case ended as expected.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli.eval import (
    benchmark_main as main,
    run_benchmark_cmd,
)


def __getattr__(name: str) -> Any:
    if name == "run":
        from wormlab.benchmark import run
        return run
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    raise SystemExit(main())
