"""Serve a LeRobot policy (Diffusion Policy, ACT, SmolVLA, etc.) over ``wormlab.policy/3``.

兼容转发入口：核心逻辑已统一收纳至 ``wormlab.cli.train``（``python -m wormlab.cli train serve``）。
采用 PEP 562 模块级 ``__getattr__`` 按需加载依赖，保留原 CLI 参数、``serving.py`` 子进程调用契约及 ``Trained`` 等公开符号重导出。
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

__all__ = [
    "Policy",
    "ROOT",
    "Trained",
    "build_parser",
    "exporting",
    "main",
    "resolve_checkpoint_path",
    "serve",
    "serve_lerobot_checkpoint",
    "unpack",
    "unpack_depth",
]


def __getattr__(name: str):
    if name == "exporting":
        from wormlab import exporting

        globals()["exporting"] = exporting
        return exporting
    if name in ("Policy", "serve", "unpack", "unpack_depth"):
        from wormlab import policy as _policy

        for sym in ("Policy", "serve", "unpack", "unpack_depth"):
            globals()[sym] = getattr(_policy, sym)
        return globals()[name]
    if name in (
        "Trained",
        "build_parser",
        "resolve_checkpoint_path",
        "run_lerobot_server_cli",
        "serve_lerobot_checkpoint",
    ):
        from wormlab.cli import _train_server

        mapping = {
            "Trained": _train_server.Trained,
            "build_parser": _train_server.build_lerobot_server_parser,
            "resolve_checkpoint_path": _train_server.resolve_checkpoint_path,
            "run_lerobot_server_cli": _train_server.run_lerobot_server_cli,
            "serve_lerobot_checkpoint": _train_server.serve_lerobot_checkpoint,
        }
        globals().update(mapping)
        return mapping[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def main(argv: list[str] | None = None) -> int:
    from wormlab.cli import train as _train_cli

    args = list(sys.argv[1:] if argv is None else argv)
    return _train_cli.main(["serve", *args])


if __name__ == "__main__":
    raise SystemExit(main())
