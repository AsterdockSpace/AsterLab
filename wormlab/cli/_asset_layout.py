"""Synthesize multi-surface spacecraft anchor layouts and audit 80 mm docking corridors.

    ./.venv/bin/python tools/layout_anchors.py audit assets/imported/t5_envelope --robot default,worm_2_0_077
    ./.venv/bin/python tools/layout_anchors.py layout assets/satellites/geo_box --robot worm_2_0_077 --out outputs/geo_box_v2
    ./.venv/bin/python tools/layout_anchors.py layout assets/imported/custom_sat --robot worm_2_0_047 --in-place

``audit`` checks whether one or more robot models (or ``--all-robots``) can
stand on the starting anchor, dock along the 80 mm axial corridor of every
surveyed anchor, reach all anchors via ``navigation_route``, and plan the route
legs without self-collision or obstacle penetration.

``layout`` discovers standable structural faces (excluding thin solar panels
and open optical cavities when CAD STL meshes are present), places 80–130 mm
zero-torsion convex-edge bridges across 90° outer corners, populates interior
and task-adjacent stations, and writes a verified closed-loop single-step route.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import ROOT

from wormlab.anchor_layout import (
    apply_layout_to_asset,
    apply_layout_to_scene,
    audit_anchor_layout,
)
from ..i18n import tr


def _cmd_audit(args) -> int:
    robots = "all" if args.all_robots else args.robot
    workers = max(1, int(getattr(args, "workers", 1) or 1))
    as_json = bool(getattr(args, "json", False))
    report = audit_anchor_layout(
        args.target,
        configs=robots,
        check_plans=not args.fast,
        max_plan_legs=args.max_legs,
        workers=workers,
    )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    progress_stream = sys.stderr if as_json else sys.stdout
    for row in report["robots"]:
        mark = "通过" if row["passed"] else "未过"
        legs = f"，路线规划 {row['route_legs_passed']}/{row['route_legs_checked']}" if not args.fast else ""
        print(
            f"{mark}  {row['robot']:16s}（臂展 {row['reach_m']*1000:4.0f} mm）"
            f"  起始就位={'是' if row['stand_ok'] else '否'}"
            f"  通道通过={row['corridor_ok_count']}/{report['anchor_count']}{legs}",
            file=progress_stream,
            flush=True,
        )
        if not row["stand_ok"] and row["stand_error"]:
            print(f"      起始失败：{row['stand_error']}", file=progress_stream, flush=True)
        for fail in row["corridor_failures"][:5]:
            print(f"      通道受阻 {fail['anchor']}：{fail['reason']}", file=progress_stream, flush=True)
        for leg in row["route_plans"]:
            if not leg["success"]:
                print(f"      路线第 {leg['leg']} 段 {leg['from']}→{leg['to']} 失败：{leg['message']}", file=progress_stream, flush=True)
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({k: v for k, v in report.items() if k != "robots"}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


def _cmd_layout(args) -> int:
    target = Path(args.target)
    if not args.in_place and not args.out:
        raise SystemExit("请指定 --out <输出路径> 或显式传入 --in-place 原地更新资产/场景")
    out = None if args.in_place else Path(args.out)
    is_asset = target.is_dir() or target.name == "manifest.json"
    if is_asset:
        result = apply_layout_to_asset(
            target,
            config=args.robot,
            mode=args.surfaces,
            max_anchors=args.max_anchors,
            out_folder=out,
            verify_corridor=not args.no_verify,
        )
        written = result["asset"]
    else:
        result = apply_layout_to_scene(
            target,
            config=args.robot,
            mode=args.surfaces,
            max_anchors=args.max_anchors,
            out_path=out,
            verify_corridor=not args.no_verify,
        )
        written = result["scene"]
    if not args.no_verify:
        audit = audit_anchor_layout(written, configs=args.robot, check_plans=True, max_plan_legs=args.max_legs)
        result["audit_passed"] = audit["passed"]
        result["route_legs_passed"] = audit["robots"][0]["route_legs_passed"]
        result["route_legs_checked"] = audit["robots"][0]["route_legs_checked"]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if (args.no_verify or result.get("audit_passed", False)) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help=tr("校核场景或航天器资产上的多表面锚点通道与路线可达性"))
    p_audit.add_argument("target", help=tr("场景 JSON 文件，或航天器资产文件夹 / manifest.json"))
    p_audit.add_argument("--robot", default="default", help=tr("机器人型号 ID 或配置路径，多个用逗号分隔（如 default,worm_2_0_077）"))
    p_audit.add_argument("--all-robots", action="store_true", help=tr("对目录中登记的全部机器人型号逐一校核"))
    p_audit.add_argument("--fast", action="store_true", help=tr("仅校核起始姿态、80mm 通道与选路连通性，跳过全路线轨迹规划"))
    p_audit.add_argument("--max-legs", type=int, default=0, help=tr("全路线规划最多检查前若干段（0 为全部）"))
    p_audit.add_argument("--workers", type=int, default=1, help=tr("多机型并行校核工作进程数（默认 1）"))
    p_audit.add_argument("--json", action="store_true", help=tr("在标准输出仅打印完整 JSON（含 robots 明细）"))
    p_audit.add_argument("--out", help=tr("将完整 JSON 报告写入指定路径"))

    p_layout = sub.add_parser("layout", help=tr("按指定机器人型号在航天器资产或场景上自动重排多表面跨平面锚点"))
    p_layout.add_argument("target", help=tr("场景 JSON 文件，或航天器资产文件夹 / manifest.json"))
    p_layout.add_argument("--robot", default="default", help=tr("目标机器人型号 ID 或配置路径（默认 default）"))
    p_layout.add_argument("--surfaces", choices=("multi", "single"), default="multi", help=tr("多表面跨平面布设或单最大面布设"))
    p_layout.add_argument("--max-anchors", type=int, default=20, help=tr("锚点数量上限（2–32，默认 20）"))
    p_layout.add_argument("--out", help=tr("输出资产文件夹或场景 JSON 路径"))
    p_layout.add_argument("--in-place", action="store_true", help=tr("原地覆盖目标资产的 interfaces.json 或目标场景 JSON"))
    p_layout.add_argument("--no-verify", action="store_true", help=tr("仅按几何规则生成，跳过运动学通道复检"))
    p_layout.add_argument("--max-legs", type=int, default=8, help=tr("生成后抽检路线规划的段数（默认 8）"))

    args = parser.parse_args()
    return _cmd_audit(args) if args.command == "audit" else _cmd_layout(args)


if __name__ == "__main__":
    raise SystemExit(main())
