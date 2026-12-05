"""Turn the Markdown documents listed below into web pages beside them.

A Markdown file is the document; this only lays it out as one web page with
a table of contents. It reads the subset of Markdown those files use and needs
nothing beyond the standard library. `--check` reports whether the pages on
disk are what the Markdown gives, without writing.
"""
# 兼容转发入口：底层实现已统一迁入 wormlab.cli._ops.build_tech_doc
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import build_tech_doc as _impl

DOCUMENTS = _impl.DOCUMENTS
STYLE = _impl.STYLE
SCRIPT = _impl.SCRIPT
page = _impl.page
main = _impl.main
ROOT = _impl.ROOT

__all__ = ["DOCUMENTS", "STYLE", "SCRIPT", "page", "main", "ROOT"]


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    return _impl.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
