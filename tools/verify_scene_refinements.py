"""Verify rectangular surfaces, all scene cycles and native logo docking."""
# 兼容转发入口：底层实现已统一迁入 wormlab.cli._ops.verify_scene_refinements
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import verify_scene_refinements as _impl

attachment_error = _impl.attachment_error
visible_mount_gap = _impl.visible_mount_gap
verify_physics = _impl.verify_physics
verify_ui = _impl.verify_ui
main = _impl.main
ROOT = _impl.ROOT

__all__ = ["attachment_error", "visible_mount_gap", "verify_physics", "verify_ui", "main", "ROOT"]


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    return _impl.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
