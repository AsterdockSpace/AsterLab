"""The policy panel of the window: a policy is picked from the list and drives the free end to the selected anchor; a trained checkpoint is loaded and served first."""
# 兼容转发入口：底层实现已统一迁入 wormlab.cli._ops.verify_policy_entry
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import verify_policy_entry as _impl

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
