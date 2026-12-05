"""Batch-record corrective funnel demonstrations across scenes, supports and robot morphologies.

Compatibility wrapper forwarding to ``wormlab.cli.data`` (``python -m wormlab.cli data record``).
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wormlab.cli.data import _folder_mb, _format_line, _populate_record_parser, _run_one, main as _data_main

__all__ = [
    "MIX_PRESETS",
    "RANGES",
    "ROOT",
    "TASK",
    "_folder_mb",
    "_format_line",
    "_run_one",
    "main",
    "record",
    "schedule_item",
]

_LAZY_DEMO_ATTRS = {"MIX_PRESETS", "RANGES", "TASK", "record", "schedule_item"}


def __getattr__(name: str):
    if name in _LAZY_DEMO_ATTRS:
        from wormlab import demonstrations

        return getattr(demonstrations, name)
    if name == "library":
        from wormlab import library

        return library
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    _populate_record_parser(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0
    return _data_main(["record", *args])


if __name__ == "__main__":
    raise SystemExit(main())
