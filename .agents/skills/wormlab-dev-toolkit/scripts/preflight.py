"""Infer affected verification scopes from git status and run preflight checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wormlab.cli._ops import run_checks


RULES = (
    (
        (
            "wormlab/anchor_layout.py",
            "wormlab/cli/asset.py",
            "wormlab/cli/_asset_",
            "assets/satellites/",
            "tools/layout_anchors.py",
            "tools/import_step.py",
        ),
        "anchors",
    ),
    (
        (
            "wormlab/catalog.py",
            "wormlab/assets.py",
            "wormlab/workbench_library.py",
            "wormlab/cli/_ops/verify_library_entry.py",
            "config/robots/",
        ),
        "assets",
    ),
    (
        (
            "wormlab/kinematics.py",
            "wormlab/posture.py",
            "wormlab/planning.py",
            "wormlab/scene.py",
            "wormlab/scenarios.py",
            "scenes/",
        ),
        "planning",
    ),
    (
        (
            "wormlab/assist.py",
            "wormlab/gamepad.py",
            "wormlab/workbench_input.py",
            "wormlab/cli/_ops/verify_assist_entry.py",
        ),
        "assist",
    ),
    (
        (
            "wormlab/skills/",
            "wormlab/tasks.py",
            "wormlab/templates.py",
            "wormlab/workbench_tasks.py",
            "wormlab/cli/_ops/run_task.py",
            "wormlab/cli/_ops/verify_task_entry.py",
            "scenes/examples/",
            "tasks/",
        ),
        "tasks",
    ),
    (
        (
            "wormlab/calibration.py",
            "wormlab/space.py",
            "wormlab/backend/bench.py",
            "wormlab/workbench_calibration.py",
            "wormlab/cli/_ops/calibrate_bench.py",
            "wormlab/cli/_ops/verify_calibration_entry.py",
        ),
        "calibration",
    ),
    (
        (
            "wormlab/recording.py",
            "wormlab/demonstrations.py",
            "wormlab/library.py",
            "wormlab/exporting.py",
            "wormlab/workbench_history.py",
            "wormlab/workbench_data.py",
            "wormlab/cli/data.py",
            "wormlab/cli/_ops/verify_review_entry.py",
            "wormlab/cli/_ops/verify_data_entry.py",
        ),
        "data",
    ),
    (
        (
            "wormlab/policy.py",
            "wormlab/policies.py",
            "wormlab/serving.py",
            "wormlab/evaluation.py",
            "wormlab/workbench_evaluation.py",
            "wormlab/cli/train.py",
            "wormlab/cli/_train_",
            "wormlab/cli/eval.py",
            "wormlab/cli/_ops/verify_policy_entry.py",
        ),
        "policy",
    ),
    (
        (
            "wormlab/hud.py",
            "wormlab/workbench.py",
            "wormlab/cli/_ops/verify_hud_",
            "wormlab/cli/_ops/verify_ui_controls.py",
            "wormlab/cli/_ops/verify_manual_controls.py",
        ),
        "ui",
    ),
    (
        (
            "docs/",
            "wormlab/cli/__init__.py",
            "wormlab/cli/__main__.py",
            "wormlab/cli/ops.py",
            "wormlab/cli/_ops/build_",
            "wormlab/cli/_ops/package_release.py",
            "wormlab/cli/_ops/run_checks.py",
            ".agents/skills/",
        ),
        "docs",
    ),
    (("wormcontrol/", "config/wormcontrol/", "tests/wormcontrol/", "tools/wormcontrol/"), "wormcontrol"),
)


def changed_files() -> list[str]:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    files = []
    for line in out.splitlines():
        if len(line) > 3:
            entry = line[3:].strip()
            if " -> " in entry:
                entry = entry.split(" -> ", 1)[1]
            files.append(entry)
    return sorted(set(files))


def infer_scopes(files: list[str]) -> list[str]:
    scopes = []
    for f in files:
        for prefixes, scope in RULES:
            if any(f == p or f.startswith(p) for p in prefixes):
                if scope not in scopes:
                    scopes.append(scope)
    return scopes


def main() -> int:
    parser = argparse.ArgumentParser(description="WormLab 改动范围自动预检与工具资产清单校验")
    parser.add_argument("--plan", action="store_true", help="仅输出变更文件、清单校验结果与推荐检查范围")
    parser.add_argument("--run", action="store_true", help="执行清单校验与推导出的范围检查")
    parser.add_argument("--scope", help="手动覆盖要执行的范围（逗号分隔）")
    args = parser.parse_args()

    manifest_check = run_checks.validate_manifest()
    files = changed_files()
    scopes = [s.strip() for s in args.scope.split(",") if s.strip()] if args.scope else infer_scopes(files)

    plan = {
        "manifest_valid": manifest_check["valid"],
        "tool_count": manifest_check["tool_count"],
        "changed_files_count": len(files),
        "recommended_scopes": scopes,
        "recommended_cli": (
            f"python -m wormlab.cli ops checks --scope {','.join(scopes)}"
            if scopes
            else "python -m wormlab.cli ops checks --validate-manifest"
        ),
    }
    if not manifest_check["valid"]:
        plan["manifest_errors"] = manifest_check
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if not manifest_check["valid"]:
        return 1
    if args.run and scopes:
        return run_checks.run_scopes(scopes, dry_run=False)
    if args.plan and scopes:
        return run_checks.run_scopes(scopes, dry_run=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
