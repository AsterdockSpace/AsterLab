"""Write the four placeholder spacecraft into assets/satellites.

Compatibility forwarding entry for ``python -m wormlab.cli asset placeholder-satellites``.
"""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    from wormlab.cli.asset import main as _asset_main

    args = sys.argv[1:] if argv is None else list(argv)
    return _asset_main(["placeholder-satellites", *args])


def _load_impl():
    mod = import_module("wormlab.cli._asset_placeholder_satellites")
    for k, v in vars(mod).items():
        if not k.startswith("__") and k != "main":
            globals().setdefault(k, v)
    return mod


def __getattr__(name: str):
    mod = _load_impl()
    if name == "__all__":
        return [k for k in vars(mod) if not k.startswith("_")]
    try:
        return getattr(mod, name)
    except AttributeError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc


def __dir__() -> list[str]:
    mod = _load_impl()
    return sorted(set(globals()) | set(dir(mod)))


if __name__ == "__main__":
    raise SystemExit(main())
