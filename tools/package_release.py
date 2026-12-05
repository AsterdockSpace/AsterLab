"""Build the release packages: one for Windows, one for macOS and Linux.

Both are source packages. They hold the same application; they differ in the
scripts that set it up and start it. The user installs Python and runs the
setup script once, which needs the network; after that the application runs
offline. Nothing bound to this machine goes in: no virtual environment, no
local settings, no outputs other than the acceptance report.
"""
# 兼容转发入口：底层实现已统一迁入 wormlab.cli._ops.package_release
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import package_release as _impl

kept_files = _impl.kept_files
digest = _impl.digest
build = _impl.build
DIRECTORIES = _impl.DIRECTORIES
FILES = _impl.FILES
REPORT = _impl.REPORT
MANIFEST = _impl.MANIFEST
PLATFORMS = _impl.PLATFORMS
main = _impl.main
ROOT = _impl.ROOT

__all__ = ["kept_files", "digest", "build", "DIRECTORIES", "FILES", "REPORT", "MANIFEST", "PLATFORMS", "main", "ROOT"]


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    return _impl.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
