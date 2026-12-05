"""The data, evaluation and state pages in the window: the tools run from their buttons, and what they leave is shown.

Demonstrations are recorded into a folder of their own, looked at again, set aside and taken back, divided into a set and,
where the training environment is installed, exported. A part of the benchmark and a short trial of the scripted stand-in
are run and their reports shown. The state page shows a request that was turned down.
"""
# 兼容转发入口：底层实现已统一迁入 wormlab.cli._ops.verify_data_entry
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import verify_data_entry as _impl

verify = _impl.verify
main = _impl.main
ROOT = _impl.ROOT

__all__ = ["verify", "main", "ROOT"]


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    return _impl.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
