"""Write a set of episodes as a LeRobot v3 dataset (``wormlab.lerobot_export/3``), and read it back to check it.

Compatibility wrapper forwarding to ``wormlab.cli.data`` (``python -m wormlab.cli data export``).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wormlab.cli.data import (
    DEFAULT_THREADS,
    VIDEO,
    _populate_export_parser,
    check,
    main as _data_main,
    roi_rgb,
    shown,
    verify_export_dir,
    write,
)

__all__ = [
    "DEFAULT_THREADS",
    "ROOT",
    "VIDEO",
    "build_parser",
    "check",
    "main",
    "roi_rgb",
    "shown",
    "verify_export_dir",
    "write",
]


def __getattr__(name: str):
    if name == "exporting":
        from wormlab import exporting

        return exporting
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    _populate_export_parser(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0
    return _data_main(["export", *args])


if __name__ == "__main__":
    raise SystemExit(main())
