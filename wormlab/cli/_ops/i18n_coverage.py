"""How much of what the program shows in Chinese is routed through ``i18n.tr`` and has an entry in another language.

    python -m wormlab.cli ops i18n                    # each tier and file: Chinese texts, routed, with an entry, remaining
    python -m wormlab.cli ops i18n --missing          # also list each text still without an entry or not routed
    python -m wormlab.cli ops i18n --check            # exit 1 when a routed text has no entry

A text is a string literal with Chinese in it (an f-string counts once, as
the template it fills in); docstrings are not texts. Each falls in one of:

- ``tr``: given to ``tr(...)`` where it is shown;
- ``N_``: kept in a table and marked with ``N_(...)``, translated where it is shown;
- ``message``: a message kept in Chinese and translated where it is shown: given to
  the window's ``log``, ``error`` or ``notify``, or in a module whose texts are
  messages (tier 3) and shown as ``tr(c.message)``, ``tr(refusal)``;
- ``compared``: compared, indexed, used as a key or as a separator in code, so not shown as such;
- ``kept``: on a line marked ``# i18n: keep``, deliberately left as it is;
- ``remaining``: none of the above.

Tier 1 counts only the command line's help (argparse help, descriptions and
metavars, the root usage, and the errors printed to stderr); what commands
print as they run is not in it.
"""
from __future__ import annotations

import argparse
import ast
import json
import keyword
from pathlib import Path
import re
import sys

from wormlab.cli import ROOT
from wormlab.i18n import tr

CJK = re.compile(r"[　-〿㐀-䶿一-鿿＀-￯]")
#: argparse calls and the keywords of theirs that are shown in help.
HELP_CALLS = {"add_argument", "add_parser", "ArgumentParser", "add_argument_group", "add_subparsers", "add_mutually_exclusive_group"}
HELP_KEYWORDS = {"help", "description", "epilog", "title", "metavar", "usage"}
#: String methods whose arguments are matched against text rather than shown.
MATCHING = {"startswith", "endswith", "removeprefix", "removesuffix", "split", "rsplit", "partition", "rpartition",
            "replace", "count", "find", "rfind", "index", "rindex", "strip", "lstrip", "rstrip", "get", "pop", "setdefault", "join"}
PRAGMA = re.compile(r"#\s*i18n:\s*keep\b")
#: The window's calls that translate what they are given where they show it: the event log, the error line and the notice over the view.
SINKS = {"log", "error", "notify"}


def _glob(*patterns):
    found = []
    for pattern in patterns:
        found.extend(sorted(ROOT.glob(pattern)))
    return [path for path in found if path.is_file() and "__pycache__" not in path.parts]


#: The tiers, in the order they are done: a name, the files, and which of their texts count.
TIERS = {
    1: ("命令行帮助", lambda: _glob("wormlab/__main__.py", "wormlab/cli/*.py", "wormlab/cli/_ops/*.py"), "help"),
    2: ("主窗口", lambda: _glob("wormlab/hud.py", "wormlab/workbench.py", "wormlab/workbench_*.py", "wormlab/interaction.py"), "all"),
    3: ("运行时消息", lambda: _glob(*MESSAGE_MODULES), "messages"),
    4: ("wormcontrol 界面", lambda: _glob("wormcontrol/ui/*.py", "wormcontrol/app.py"), "all"),
}
#: Modules whose Chinese texts are messages shown in the window: kept as they are, translated where shown.
MESSAGE_MODULES = (
    "wormlab/controller.py", "wormlab/intent.py", "wormlab/routes.py", "wormlab/tasks.py", "wormlab/templates.py",
    "wormlab/skills/*.py", "wormlab/backend/*.py", "wormlab/planning.py", "wormlab/planner_process.py", "wormlab/posture.py",
    "wormlab/kinematics.py", "wormlab/scene.py", "wormlab/objects.py", "wormlab/world_model.py", "wormlab/reaction.py",
    "wormlab/shadow.py", "wormlab/camera_safety.py", "wormlab/perception.py", "wormlab/rendering.py", "wormlab/catalog.py",
    "wormlab/scenarios.py", "wormlab/environment.py", "wormlab/config.py", "wormlab/assets.py", "wormlab/surfaces.py",
    "wormlab/calibration.py", "wormlab/surveying.py", "wormlab/tooling.py", "wormlab/settings.py", "wormlab/recording.py",
    "wormlab/library.py", "wormlab/demonstrations.py", "wormlab/evaluation.py", "wormlab/serving.py", "wormlab/policy.py",
    "wormlab/jobs.py", "wormlab/handheld.py", "wormlab/gamepad.py", "wormlab/spacemouse.py", "wormlab/i18n.py",
)


def chinese(text):
    return isinstance(text, str) and CJK.search(text) is not None


def field_name(node, taken):
    """A readable name for the value an f-string fills in, unique among the names a template already has."""
    def guess(expr):
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.Attribute):
            return expr.attr
        if isinstance(expr, ast.Subscript):
            index = expr.slice
            if isinstance(index, ast.Constant) and isinstance(index.value, str):
                return index.value
            return guess(expr.value)
        if isinstance(expr, ast.Call):
            if expr.args:
                return guess(expr.args[0])
            return guess(expr.func)
        if isinstance(expr, ast.BinOp):
            return guess(expr.left)
        if isinstance(expr, ast.UnaryOp):
            return guess(expr.operand)
        if isinstance(expr, ast.IfExp):
            return guess(expr.body)
        return "value"
    name = re.sub(r"\W", "_", guess(node).strip("_") or "value", flags=re.ASCII).lower() or "value"
    if name[0].isdigit():
        name = "v" + name
    if keyword.iskeyword(name) or name in {"self", "text", "true", "false", "none"}:
        name += "_"
    source = ast.unparse(node)
    if taken.get(name, source) == source:
        taken[name] = source
        return name
    n = 2
    while taken.get(f"{name}{n}", source) != source:
        n += 1
    taken[f"{name}{n}"] = source
    return f"{name}{n}"


def template(node, taken=None):
    """The template an f-string fills in, with each field named, and the expression of each field by name; None for other strings."""
    if not isinstance(node, ast.JoinedStr):
        return None
    out, fields = [], {}
    taken = {} if taken is None else taken
    for part in node.values:
        if isinstance(part, ast.Constant):
            out.append(str(part.value).replace("{", "{{").replace("}", "}}"))
            continue
        if not isinstance(part, ast.FormattedValue):
            return None
        name = field_name(part.value, taken)
        fields[name] = part.value
        spec = ""
        if part.format_spec is not None:
            if not all(isinstance(v, ast.Constant) for v in part.format_spec.values):
                return None
            spec = ":" + "".join(str(v.value) for v in part.format_spec.values)
        conversion = "" if part.conversion == -1 else "!" + chr(part.conversion)
        out.append("{" + name + conversion + spec + "}")
    return "".join(out), fields


def chain(node):
    """The template a concatenation of strings and values fills in, or None when it is not one."""
    parts = []

    def walk(expr):
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            return walk(expr.left) and walk(expr.right)
        parts.append(expr)
        return True
    walk(node)
    if not any(isinstance(p, ast.Constant) and isinstance(p.value, str) for p in parts):
        return None
    out, taken = [], {}
    for part in parts:
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            out.append(part.value.replace("{", "{{").replace("}", "}}"))
        elif isinstance(part, ast.JoinedStr):
            made = template(part, taken)
            if made is None:
                return None
            out.append(made[0])
        else:
            out.append("{" + field_name(part, taken) + "}")
    return "".join(out)


def _docstrings(tree):
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, (ast.Constant, ast.JoinedStr)):
                found.add(id(first.value))
    return found


def _call_name(call):
    func = call.func
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None


def texts(path):
    """Every Chinese text in a file: line, key, the call it is routed through (if any), and how it is used."""
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    lines = source.splitlines()
    docs = _docstrings(tree)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
    found = []
    for node in ast.walk(tree):
        if id(node) in docs:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if isinstance(parents.get(id(node)), (ast.JoinedStr, ast.FormattedValue)) or not chinese(node.value):
                continue
            key = node.value
        elif isinstance(node, ast.JoinedStr):
            if isinstance(parents.get(id(node)), ast.FormattedValue):
                continue
            if not any(isinstance(v, ast.Constant) and chinese(v.value) for v in node.values):
                continue
            made = template(node)
            key = made[0] if made else ast.unparse(node)
        else:
            continue
        # Climb to see how the text is used.
        routed = None; help_text = False; compared = False; sink = False; top = node; child = node
        parent = parents.get(id(child))
        while parent is not None:
            if isinstance(parent, ast.Call):
                name = _call_name(parent)
                if name in ("tr", "N_") and parent.args and parent.args[0] is child and routed is None:
                    routed = name
                    if name == "tr" and isinstance(node, ast.JoinedStr):
                        routed = "tr(f-string)"
                if name in SINKS and parent.args and parent.args[0] is child and routed is None:
                    sink = True
                if name in HELP_CALLS and any(kw.value is child for kw in parent.keywords if kw.arg in HELP_KEYWORDS):
                    help_text = True
                # A command line's usage errors: the lines starting 错误 it prints to stderr when it is called wrongly.
                if name == "print" and child in parent.args and any(kw.arg == "file" and ast.unparse(kw.value) == "sys.stderr" for kw in parent.keywords):
                    help_text = help_text or key.startswith("错误")
                # The first argument of a string method that matches, or of a lookup, is a pattern or a key; what is joined is shown.
                if isinstance(parent.func, ast.Attribute) and name in MATCHING and name != "join" and parent.args and parent.args[0] is child and routed is None:
                    compared = True
                # A pattern the code matches text against is not shown.
                if isinstance(parent.func, ast.Attribute) and isinstance(parent.func.value, ast.Name) and parent.func.value.id == "re" and routed is None:
                    compared = True
            elif isinstance(parent, ast.Attribute) and parent.value is child and parent.attr in MATCHING and routed is None:
                compared = True
            elif isinstance(parent, ast.Compare) and routed is None:
                compared = True
            elif isinstance(parent, ast.Subscript) and parent.slice is child and routed is None:
                compared = True
            elif isinstance(parent, ast.Dict) and any(k is child for k in parent.keys) and routed is None:
                compared = True
            elif isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Add) and routed is None:
                top = parent
            elif isinstance(parent, (ast.stmt, ast.Lambda, ast.comprehension)):
                if not isinstance(parent, ast.Expr) and not isinstance(parent, ast.Return):
                    pass
            if isinstance(parent, ast.stmt) and routed is None and not help_text:
                # Statements end the climb, except a function's body inside tr(...), which cannot happen.
                break
            child = parent
            parent = parents.get(id(child))
        if top is not node and routed is None:
            joined = chain(top)
            if joined is not None:
                key = joined
        line = node.lineno
        kept = any(PRAGMA.search(lines[i - 1]) for i in range(line, (getattr(node, "end_lineno", line) or line) + 1) if 0 < i <= len(lines))
        found.append({"line": line, "key": key, "routed": routed, "help": help_text, "compared": compared, "kept": kept, "sink": sink})
    found.sort(key=lambda item: item["line"])
    return found


def classify(item, mode, path):
    routed = item["routed"]
    if routed in ("tr", "N_"):
        return routed
    if mode == "help" and not (item["help"] or path.parent.name == "cli" and path.name in ("__main__.py", "__init__.py")):
        return "outside"
    if routed == "tr(f-string)":
        return "remaining"
    if item["sink"]:
        return "message"
    if item["compared"]:
        return "compared"
    if item["kept"]:
        return "kept"
    if mode == "messages":
        return "message"
    return "remaining"


def load_entries(language):
    path = ROOT / "wormlab" / "locale" / f"{language}.json"
    if not path.is_file():
        return {}
    return {key: value for key, value in json.loads(path.read_text(encoding="utf-8")).get("texts", {}).items() if value}


def survey(language="en", tiers=None):
    """Counts by tier and file, and the texts in each tier still without an entry or not routed."""
    entries = load_entries(language)
    used = set()
    report = {"language": language, "entries": len(entries), "tiers": {}}
    seen = set()
    for number, (title, files, mode) in TIERS.items():
        if tiers and number not in tiers:
            continue
        tier = {"title": title, "files": {}, "missing": [], "remaining": []}
        totals = dict.fromkeys(("texts", "routed", "tr", "N_", "message", "translated", "compared", "kept", "remaining", "outside"), 0)
        for path in files():
            relative = path.relative_to(ROOT).as_posix()
            if relative in seen and mode != "help":
                continue
            seen.add(relative)
            counts = dict.fromkeys(totals, 0)
            for item in texts(path):
                kind = classify(item, mode, path)
                counts[kind] = counts.get(kind, 0) + 1
                if kind == "outside":
                    continue
                counts["texts"] += 1
                if kind in ("tr", "N_", "message"):
                    counts["routed"] += 1
                    used.add(item["key"])
                    if item["key"] in entries:
                        counts["translated"] += 1
                    else:
                        tier["missing"].append(f"{relative}:{item['line']}  {item['key']}")
                elif kind == "remaining":
                    tier["remaining"].append(f"{relative}:{item['line']}  {item['key']}")
            if counts["texts"] or counts["outside"]:
                tier["files"][relative] = counts
                for key in totals:
                    totals[key] += counts[key]
        tier["totals"] = totals
        report["tiers"][number] = tier
    report["unused_entries"] = sorted(set(entries) - used) if not tiers else []
    return report


def print_report(report, *, missing=False):
    print(f"语言 {report['language']}：目录共 {report['entries']} 条")
    header = f"  {'文件':46s} {'中文':>5s} {'已接入':>6s} {'有译文':>6s} {'比较':>5s} {'保留':>5s} {'剩余':>5s}"
    for number, tier in report["tiers"].items():
        t = tier["totals"]
        print(f"\n第 {number} 层 {tier['title']}：中文 {t['texts']} 处，经 tr/N_/消息接入 {t['routed']} 处"
              f"（tr {t['tr']}、N_ {t['N_']}、消息 {t['message']}），其中有译文 {t['translated']} 处；"
              f"比较或用作键 {t['compared']} 处，保留 {t['kept']} 处，剩余 {t['remaining']} 处"
              + (f"；命令运行输出 {t['outside']} 处不在本层" if t["outside"] else ""))
        print(header)
        for relative, c in tier["files"].items():
            if c["texts"]:
                print(f"  {relative:46s} {c['texts']:5d} {c['routed']:6d} {c['translated']:6d} {c['compared']:5d} {c['kept']:5d} {c['remaining']:5d}")
        if missing:
            for title, rows in (("没有译文", tier["missing"]), ("未接入", tier["remaining"])):
                if rows:
                    print(f"  -- {title}（{len(rows)}）")
                    for row in rows:
                        print("     " + row)
    if report["unused_entries"]:
        print(f"\n目录中未被代码用到的条目 {len(report['unused_entries'])} 条" + ("：" if missing else "（加 --missing 列出）"))
        if missing:
            for key in report["unused_entries"]:
                print("     " + key)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m wormlab.cli ops i18n", description=tr("统计界面中文接入翻译的情况：各层各文件的中文文案、经 tr 接入、已有译文与剩余"))
    parser.add_argument("--language", default="en", help=tr("对照的语言目录（默认 en）"))
    parser.add_argument("--tier", type=int, action="append", choices=sorted(TIERS), help=tr("只看这一层（可重复）"))
    parser.add_argument("--missing", action="store_true", help=tr("逐条列出没有译文或未接入的文案"))
    parser.add_argument("--json", action="store_true", help=tr("输出 JSON"))
    parser.add_argument("--check", action="store_true", help=tr("有已接入却没有译文的文案时以退出码 1 结束"))
    args = parser.parse_args(argv)
    report = survey(args.language, set(args.tier or ()))
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_report(report, missing=args.missing)
    if args.check and any(tier["missing"] for tier in report["tiers"].values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
