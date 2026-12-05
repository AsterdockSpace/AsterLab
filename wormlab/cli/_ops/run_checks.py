"""Browse the tool asset catalog, audit manifest & UI copy, and run scoped verification checks.

    ./.venv/bin/python tools/run_checks.py --list
    ./.venv/bin/python tools/run_checks.py --validate-manifest
    ./.venv/bin/python tools/run_checks.py --scope anchors,docs
    ./.venv/bin/python tools/run_checks.py --copy-audit

Reads ``tools/manifest.json`` (``wormlab.tools-catalog/1``) so every script in
``tools/`` is accounted for and scoped verification follows ``AGENTS.md``
without ad-hoc scratch scripts.
"""

import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from wormlab.cli import ROOT
MANIFEST = ROOT / "tools" / "manifest.json"
CJK = re.compile(r"[\u4e00-\u9fff]")


def load_catalog() -> dict:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if data.get("schema") != "wormlab.tools-catalog/1":
        raise ValueError("不支持的工具清单版本")
    return data


def validate_manifest() -> dict:
    data = load_catalog()
    cat_ids = {c["id"] for c in data["categories"]}
    listed_paths = [entry["path"] for entry in data["tools"]]
    actual_paths = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tools").rglob("*.py"))

    missing_on_disk = [p for p in listed_paths if not (ROOT / p).is_file()]
    unindexed = [p for p in actual_paths if p not in set(listed_paths)]
    duplicate = sorted({p for p in listed_paths if listed_paths.count(p) > 1})
    bad_cat = [entry["id"] for entry in data["tools"] if entry.get("category") not in cat_ids]

    bad_scope_targets = []
    for scope, spec in data.get("scopes", {}).items():
        for cmd in spec["commands"]:
            if cmd[0] == "-m" and len(cmd) >= 3 and cmd[1] == "pytest":
                for arg in cmd[2:]:
                    if not arg.startswith("-") and not (ROOT / arg).exists():
                        bad_scope_targets.append(f"{scope}:{arg}")
            elif not cmd[0].startswith("-") and not (ROOT / cmd[0]).is_file():
                bad_scope_targets.append(f"{scope}:{cmd[0]}")

    ok = not (missing_on_disk or unindexed or duplicate or bad_cat or bad_scope_targets)
    return {
        "valid": ok,
        "tool_count": len(actual_paths),
        "scope_count": len(data.get("scopes", {})),
        "missing_on_disk": missing_on_disk,
        "unindexed_scripts": unindexed,
        "duplicates": duplicate,
        "invalid_categories": bad_cat,
        "missing_scope_targets": bad_scope_targets,
    }


def extract_ui_strings() -> dict:
    """Extract non-docstring Chinese literals across Workbench UI modules."""
    targets = sorted((ROOT / "wormlab").glob("workbench*.py")) + [ROOT / "wormlab" / "hud.py"]
    summary = {}
    total = 0
    for path in targets:
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docs = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
                    docs.add(id(first.value))
        items = sorted(
            (node.lineno, node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and CJK.search(node.value) and id(node) not in docs
        )
        summary[path.relative_to(ROOT).as_posix()] = len(items)
        total += len(items)
    return {"files": summary, "total_strings": total}


def run_scopes(scopes: list[str], *, dry_run: bool = False) -> int:
    data = load_catalog()
    available = data["scopes"]
    unknown = [s for s in scopes if s not in available]
    if unknown:
        raise SystemExit(f"未知检查范围：{', '.join(unknown)}（可选：{', '.join(sorted(available))}）")

    ordered_scopes = list(dict.fromkeys(scopes))
    pytest_targets: list[str] = []
    other_commands: list[list[str]] = []
    seen_other: set[tuple[str, ...]] = set()

    for scope in ordered_scopes:
        spec = available[scope]
        print(f"=== [{scope}] {spec['description']} ===", flush=True)
        for args in spec["commands"]:
            if len(args) >= 2 and args[0] == "-m" and args[1] == "pytest":
                for arg in args[2:]:
                    if not arg.startswith("-") and arg not in pytest_targets:
                        pytest_targets.append(arg)
            else:
                key = tuple(args)
                if key not in seen_other:
                    seen_other.add(key)
                    other_commands.append(list(args))

    planned_commands: list[list[str]] = []
    if pytest_targets:
        planned_commands.append(["-m", "pytest", *pytest_targets, "-q"])
    planned_commands.extend(other_commands)

    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    failures = 0
    for args in planned_commands:
        cmd = [sys.executable, *args]
        print("  $", " ".join(cmd), flush=True)
        if dry_run:
            continue
        res = subprocess.run(cmd, cwd=ROOT, env=env)
        if res.returncode != 0:
            failures += 1
            print(f"  [失败] 退出码 {res.returncode}", flush=True)
    return 1 if failures else 0


def print_catalog(category: str | None = None) -> None:
    data = load_catalog()
    titles = {c["id"]: c["title"] for c in data["categories"]}
    for cid, title in titles.items():
        if category and cid != category:
            continue
        items = [t for t in data["tools"] if t["category"] == cid]
        print(f"\n[{cid}] {title}（{len(items)} 项）")
        for item in items:
            gui = f"  [窗口入口: {item['gui_entry']}]" if item.get("gui_entry") else ""
            print(f"  - {item['path']:40s} ({item['env']}){gui}\n      {item['summary']}")
    if not category:
        print("\n[scopes] 分级回归检查范围")
        for sname, spec in data["scopes"].items():
            print(f"  - {sname:14s} {spec['description']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="按分类列出全部工具资产与检查范围")
    parser.add_argument("--category", help="配合 --list 仅显示指定分类")
    parser.add_argument("--validate-manifest", action="store_true", help="校验 tools/ 下全部脚本与 manifest.json 一一对应")
    parser.add_argument("--copy-audit", action="store_true", help="审计界面中文字符串分布并校验核心文档 HTML 同步")
    parser.add_argument("--scope", help="按 AGENTS.md 执行指定范围的检查（逗号分隔，如 anchors,docs）")
    parser.add_argument("--dry-run", action="store_true", help="配合 --scope 仅打印待执行命令")
    args = parser.parse_args(argv)

    if args.validate_manifest:
        res = validate_manifest()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["valid"] else 1

    if args.copy_audit:
        ui_info = extract_ui_strings()
        doc_res = subprocess.run([sys.executable, str(ROOT / "tools" / "build_tech_doc.py"), "--check"], cwd=ROOT, capture_output=True, text=True)
        report = {
            "ui_strings": ui_info,
            "docs_in_sync": doc_res.returncode == 0,
            "docs_output": (doc_res.stdout + doc_res.stderr).strip().splitlines(),
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["docs_in_sync"] else 1

    if args.scope:
        chosen = [s.strip() for s in args.scope.split(",") if s.strip()]
        return run_scopes(chosen, dry_run=args.dry_run)

    print_catalog(args.category)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())