"""WormLab 统一命令行路由入口：``python -m wormlab.cli [--lang zh|en] <domain> <command> [options]``。"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

from . import DOMAINS
from .. import i18n
from ..i18n import tr

_CLI_DIR = Path(__file__).resolve().parent
_HELP_FLAGS = {"-h", "--help"}


def _domain_summary(domain: str, fallback: str) -> str:
    if not (_CLI_DIR / f"{domain}.py").is_file():
        return tr("{fallback}（待加载）", fallback=tr(fallback))
    return tr(fallback)


def format_root_help() -> str:
    lines = [
        tr("用法: python -m wormlab.cli <domain> <command> [options]"),
        "",
        tr("WormLab 统一模块化命令行工具入口。"),
        "",
        tr("可用领域 (<domain>):"),
    ]
    width = max(len(name) for name in DOMAINS)
    for domain, default_summary in DOMAINS.items():
        summary = _domain_summary(domain, default_summary)
        lines.append(f"  {domain:<{width}}  {summary}")
    lines.extend(
        [
            "",
            tr("选项:"),
            tr("  -h, --help  显示本帮助信息并退出"),
            tr("  --lang {languages}  界面语言（默认 zh），也可用环境变量 {env} 设定", languages="{" + ",".join(i18n.LANGUAGES) + "}", env=i18n.ENV),
            "",
            tr("示例:"),
            "  python -m wormlab.cli <domain> --help",
        ]
    )
    return "\n".join(lines)


def _take_language(args: list[str]) -> list[str]:
    """Take a leading ``--lang`` off the arguments, and speak that language here and in the processes started from here."""
    while args and (args[0] == "--lang" or args[0].startswith("--lang=")):
        if args[0] == "--lang":
            if len(args) < 2:
                raise ValueError(tr("--lang 需要一个语言：{languages}", languages="、".join(i18n.LANGUAGES)))
            language, args = args[1], args[2:]
        else:
            language, args = args[0].split("=", 1)[1], args[1:]
        os.environ[i18n.ENV] = i18n.use(language)
    return args


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        args = _take_language(args)
    except ValueError as exc:
        print(tr("错误：{exc}", exc=tr(exc)), file=sys.stderr)
        return 2
    if not args or args[0] in _HELP_FLAGS:
        print(format_root_help())
        return 0

    domain, rest = args[0], args[1:]
    if domain not in DOMAINS:
        valid = ", ".join(DOMAINS)
        print(
            tr("错误：未知领域 '{domain}'。可选领域：{valid}（运行 'python -m wormlab.cli --help' 查看用法）。", domain=domain, valid=valid),
            file=sys.stderr,
        )
        return 2

    module_name = f"wormlab.cli.{domain}"
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            print(tr("错误：领域模块 '{module_name}' 尚未加载。", module_name=module_name), file=sys.stderr)
            return 2
        raise

    rc = mod.main(rest)
    return 0 if rc is None else int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
