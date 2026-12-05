"""How much of what the program shows in Chinese is routed through ``i18n.tr`` and has an English entry."""
# 兼容转发入口：底层实现位于 wormlab.cli._ops.i18n_coverage（python -m wormlab.cli ops i18n）
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import i18n_coverage as _impl

survey = _impl.survey
texts = _impl.texts
TIERS = _impl.TIERS
ROOT = _impl.ROOT

__all__ = ["survey", "texts", "TIERS", "ROOT", "main"]


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    return _impl.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
