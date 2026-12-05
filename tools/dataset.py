"""List the recorded episodes, say something about one, and make a versioned set out of them.

Compatibility wrapper forwarding to ``wormlab.cli.data`` (``python -m wormlab.cli data``).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wormlab.cli.data import main as _data_main, wanted

__all__ = ["ROOT", "build_parser", "main", "wanted"]


def __getattr__(name: str):
    if name == "library":
        from wormlab import library

        return library
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("index", help="列出片段库并写出 index.json")
    listing.add_argument("root")
    listing.add_argument("--check", action="store_true", help="逐条校验（要打开每一张图）")

    stats = commands.add_parser("stats", help="按条件统计片段库摘要")
    stats.add_argument("root")
    stats.add_argument("where", nargs="*")

    stages = commands.add_parser("stages", help="按控制器阶段切分单条片段")
    stages.add_argument("episode")

    label = commands.add_parser("label", help="修改片段旁挂 labels.json 标注")
    label.add_argument("episode")
    label.add_argument("--discard", action="store_true")
    label.add_argument("--keep", action="store_true")
    label.add_argument("--reason")
    label.add_argument("--tag", action="append")

    build = commands.add_parser("build", help="按整条片段、目标网格或场景划分数据集清单")
    build.add_argument("root")
    build.add_argument("where", nargs="*")
    build.add_argument("--name", required=True)
    build.add_argument("--version", required=True)
    build.add_argument("--by", default="episode", choices=("episode", "target", "scene"))
    build.add_argument("--shares", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--note", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0
    return _data_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
