"""Stand a stand-in policy up as a policy server, in a process of its own.

兼容转发入口：核心逻辑已统一收纳至 ``wormlab.cli.train``（``python -m wormlab.cli train serve-scripted``）。
采用 PEP 562 模块级 ``__getattr__`` 按需加载重型依赖，保留原 CLI 参数与 ``LOCAL``、``serve`` 等公开符号重导出。
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

__all__ = [
    "LOCAL",
    "ROOT",
    "build_parser",
    "main",
    "policies",
    "serve",
    "serve_scripted_policy",
]


def __getattr__(name: str):
    if name in ("LOCAL", "policies"):
        from wormlab.policy import LOCAL

        try:
            from wormlab import policies as _policies
        except ImportError:  # pragma: no cover - .venv-train 无 scipy 时仍允许导入与跨环境转发
            _policies = None
        globals()["LOCAL"] = LOCAL
        globals()["policies"] = _policies
        return LOCAL if name == "LOCAL" else _policies
    if name == "serve":
        from wormlab.policy import serve

        globals()["serve"] = serve
        return serve
    if name == "build_parser":
        from wormlab.cli._train_server import build_scripted_server_parser

        globals()["build_parser"] = build_scripted_server_parser
        return build_scripted_server_parser
    if name == "serve_scripted_policy":
        from wormlab.cli._train_server import serve_scripted_policy

        globals()["serve_scripted_policy"] = serve_scripted_policy
        return serve_scripted_policy
    if name == "run_scripted_server_cli":
        from wormlab.cli._train_server import run_scripted_server_cli

        globals()["run_scripted_server_cli"] = run_scripted_server_cli
        return run_scripted_server_cli
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def main(argv: list[str] | None = None) -> int:
    from wormlab.cli import train as _train_cli

    args = list(sys.argv[1:] if argv is None else argv)
    return _train_cli.main(["serve-scripted", *args])


if __name__ == "__main__":
    raise SystemExit(main())
