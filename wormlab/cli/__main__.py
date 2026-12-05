"""WormLab 统一命令行路由入口：``python -m wormlab.cli <domain> <command> [options]``。"""
from __future__ import annotations

import importlib
from pathlib import Path
import sys

from . import DOMAINS

_CLI_DIR = Path(__file__).resolve().parent
_HELP_FLAGS = {"-h", "--help"}


def _domain_summary(domain: str, fallback: str) -> str:
    if not (_CLI_DIR / f"{domain}.py").is_file():
        return f"{fallback}（待加载）"
    return fallback


def format_root_help() -> str:
    lines = [
        "用法: python -m wormlab.cli <domain> <command> [options]",
        "",
        "WormLab 统一模块化命令行工具入口。",
        "",
        "可用领域 (<domain>):",
    ]
    width = max(len(name) for name in DOMAINS)
    for domain, default_summary in DOMAINS.items():
        summary = _domain_summary(domain, default_summary)
        lines.append(f"  {domain:<{width}}  {summary}")
    lines.extend(
        [
            "",
            "选项:",
            "  -h, --help  显示本帮助信息并退出",
            "",
            "示例:",
            "  python -m wormlab.cli <domain> --help",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in _HELP_FLAGS:
        print(format_root_help())
        return 0

    domain, rest = args[0], args[1:]
    if domain not in DOMAINS:
        valid = ", ".join(DOMAINS)
        print(
            f"错误：未知领域 '{domain}'。可选领域：{valid}（运行 'python -m wormlab.cli --help' 查看用法）。",
            file=sys.stderr,
        )
        return 2

    module_name = f"wormlab.cli.{domain}"
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            print(f"错误：领域模块 '{module_name}' 尚未加载。", file=sys.stderr)
            return 2
        raise

    rc = mod.main(rest)
    return 0 if rc is None else int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
