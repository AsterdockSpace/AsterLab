"""End-to-end spacecraft STEP onboarding and multi-robot anchor adaptation pipeline.

Delegates every operation to ``python -m wormlab.cli asset`` and ``wormlab.anchor_layout``
so there is only one implementation path and ``--help`` stays instant in any environment.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_asset_cli(cli_args: list[str]) -> tuple[int, str]:
    from wormlab.cli import asset as asset_cli

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = asset_cli.main(cli_args)
    return int(rc), buf.getvalue()


def cmd_onboard(args: argparse.Namespace) -> int:
    out_dir = Path(args.out) if args.out else ROOT / "assets" / "imported" / args.id
    imp_rc, imp_out = _run_asset_cli(
        [
            "import-step",
            str(args.source),
            "--id",
            args.id,
            "--name",
            args.name,
            "--class",
            args.kind,
            "--out",
            str(out_dir),
            "--faces",
            str(args.faces),
            "--mass-kg",
            str(args.mass_kg),
            "--tolerance-mm",
            str(args.tolerance_mm),
            "--profile",
            args.profile,
            "--anchors",
            args.anchors,
            "--robot",
            args.robot,
            "--max-anchors",
            str(args.max_anchors),
        ]
    )
    if imp_rc != 0:
        sys.stderr.write(imp_out)
        return imp_rc
    built = json.loads(imp_out)

    with tempfile.TemporaryDirectory() as tmp:
        audit_file = Path(tmp) / "audit.json"
        _run_asset_cli(
            [
                "audit",
                str(out_dir),
                "--robot",
                args.audit_robots or args.robot,
                "--max-legs",
                str(args.max_legs),
                "--out",
                str(audit_file),
            ]
        )
        audit = json.loads(audit_file.read_text(encoding="utf-8"))

    _, insp_out = _run_asset_cli(["inspect", str(out_dir), "--robot", args.robot])
    visual = json.loads(insp_out)

    summary = {
        "stage": "onboard",
        "import": built,
        "audit_passed": audit["passed"],
        "surfaces": audit["surfaces"],
        "robots": [
            {
                "robot": r["robot"],
                "passed": r["passed"],
                "corridor_ok": f"{r['corridor_ok_count']}/{audit['anchor_count']}",
                "plans": f"{r['route_legs_passed']}/{r['route_legs_checked']}",
            }
            for r in audit["robots"]
        ],
        "inspection": visual["outputs"],
        "task_offers": visual["task_offers"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if audit["passed"] and visual["start_clearance_valid"] else 1


def cmd_adapt(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if not args.in_place and not args.out:
        raise SystemExit("请通过 --out 指定输出路径或传入 --in-place")

    layout_cmd = [
        "layout",
        str(target),
        "--robot",
        args.robot,
        "--surfaces",
        args.surfaces,
        "--max-anchors",
        str(args.max_anchors),
        "--no-verify",
    ]
    if args.in_place:
        layout_cmd.append("--in-place")
    else:
        layout_cmd.extend(["--out", str(args.out)])

    lay_rc, lay_out = _run_asset_cli(layout_cmd)
    if lay_rc != 0:
        sys.stderr.write(lay_out)
        return lay_rc
    laid = json.loads(lay_out)
    written = laid.get("asset") or laid.get("scene")

    with tempfile.TemporaryDirectory() as tmp:
        audit_file = Path(tmp) / "audit.json"
        _run_asset_cli(
            [
                "audit",
                str(written),
                "--robot",
                args.audit_robots or args.robot,
                "--max-legs",
                str(args.max_legs),
                "--out",
                str(audit_file),
            ]
        )
        audit = json.loads(audit_file.read_text(encoding="utf-8"))

    _, insp_out = _run_asset_cli(["inspect", str(written), "--robot", args.robot])
    visual = json.loads(insp_out)

    smoke = None
    if args.walk_legs > 0:
        from wormlab import catalog
        from wormlab.anchor_layout import resolve_robot_config
        from wormlab.controller import Controller
        from wormlab.scenarios import load_scene
        from wormlab.skills import Runner, make

        cfg = resolve_robot_config(args.robot)
        scene = catalog.stand_if_needed(load_scene(written, config=cfg), cfg)
        c = Controller(config=cfg, scene=scene)
        legs = scene.route[: args.walk_legs]
        runner = Runner(c, make("walk", {"route": legs}))
        runner.start()
        ok = runner.run(sim_s=600.0)
        smoke = {
            "requested_legs": legs,
            "completed": bool(ok and runner.failure is None),
            "final_anchor": c.anchor_ids[c.support],
            "sim_seconds": round(float(c.time), 2),
            "failure": runner.failure,
        }

    summary = {
        "stage": "adapt",
        "layout": laid,
        "audit_passed": audit["passed"],
        "surfaces": audit["surfaces"],
        "inspection": visual["outputs"],
        "smoke_walk": smoke,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    ok_all = audit["passed"] and visual["start_clearance_valid"] and (smoke is None or smoke["completed"])
    return 0 if ok_all else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="航天器 STEP 接入与跨平面锚点适配流水线")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_on = sub.add_parser("onboard", help="导入 STEP 模型、生成多表面锚点、校核通道并输出八宫格巡检图")
    p_on.add_argument("source", help="STEP 模型文件路径")
    p_on.add_argument("--id", required=True, help="资产 ID")
    p_on.add_argument("--name", required=True, help="资产中文名称")
    p_on.add_argument("--class", dest="kind", default="", help="航天器类别")
    p_on.add_argument("--out", help="输出资产目录（默认 assets/imported/<id>）")
    p_on.add_argument("--faces", type=int, default=30000)
    p_on.add_argument("--mass-kg", type=float, default=0.0)
    p_on.add_argument("--tolerance-mm", type=float, default=2.0)
    p_on.add_argument("--profile", choices=("auto", "generic", "t5"), default="auto")
    p_on.add_argument("--anchors", choices=("multi", "single"), default="multi")
    p_on.add_argument("--robot", default="default", help="目标机械臂型号")
    p_on.add_argument("--audit-robots", default="", help="额外一并校核的机械臂型号列表（逗号分隔）")
    p_on.add_argument("--max-anchors", type=int, default=20)
    p_on.add_argument("--max-legs", type=int, default=8)

    p_ad = sub.add_parser("adapt", help="将既有资产或场景重排为适配指定机械臂的多表面锚点并验证")
    p_ad.add_argument("target", help="既有资产目录或场景 JSON")
    p_ad.add_argument("--robot", required=True, help="目标机械臂型号 ID 或配置路径")
    p_ad.add_argument("--audit-robots", default="", help="校核机械臂型号列表（默认同 --robot）")
    p_ad.add_argument("--surfaces", choices=("multi", "single"), default="multi")
    p_ad.add_argument("--max-anchors", type=int, default=20)
    p_ad.add_argument("--max-legs", type=int, default=8)
    p_ad.add_argument("--walk-legs", type=int, default=0, help="重排后执行闭环物理行走冒烟的步数")
    p_ad.add_argument("--out", help="输出资产目录或场景 JSON")
    p_ad.add_argument("--in-place", action="store_true", help="原地更新目标资产或场景")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cmd_onboard(args) if args.cmd == "onboard" else cmd_adapt(args)


if __name__ == "__main__":
    raise SystemExit(main())
