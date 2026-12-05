"""Browse the tool asset catalog, audit manifest & UI copy, and run scoped verification checks.

    ./.venv/bin/python tools/run_checks.py --list
    ./.venv/bin/python tools/run_checks.py --validate-manifest
    ./.venv/bin/python tools/run_checks.py --scope anchors,docs
    ./.venv/bin/python tools/run_checks.py --copy-audit

Reads ``tools/manifest.json`` (``wormlab.tools-catalog/1``) so every script in
``tools/`` is accounted for and scoped verification follows ``AGENTS.md``
without ad-hoc scratch scripts.
"""
# 兼容转发入口：底层实现已统一迁入 wormlab.cli._ops.run_checks
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import run_checks as _impl

load_catalog = _impl.load_catalog
validate_manifest = _impl.validate_manifest
extract_ui_strings = _impl.extract_ui_strings
run_scopes = _impl.run_scopes
print_catalog = _impl.print_catalog
MANIFEST = _impl.MANIFEST
ROOT = _impl.ROOT
CJK = _impl.CJK
main = _impl.main

__all__ = ["load_catalog", "validate_manifest", "extract_ui_strings", "run_scopes", "print_catalog", "MANIFEST", "ROOT", "CJK", "main"]


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    return _impl.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
