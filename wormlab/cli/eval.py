"""WormLab 统一评测与基准领域命令行入口（``python -m wormlab.cli eval``）。

收纳策略无辅助闭环评测、五项机构专项技能评测、规划耗时基准与卫星整星多任务基准：
- ``policy``：未见布置下策略与规划基线闭环对照评测（严禁开启 ``--assist`` 充当模型成绩）
- ``assist``：脚本操作员有无对接辅助对比与整轮行走评测
- ``observe``：内置场景逐锚点抵近观察可达性与成像评测（同场景复用离屏 OpenGL View）
- ``grasp``：多位姿模块抓取、提起与放回评测
- ``insert``：插座偏移下有无接触力柔顺插拔评测
- ``wing``：多卡滞角与脱开力矩下太阳翼背面推展评测
- ``planning``：固定规划输入集串行耗时基准复测
- ``benchmark``：四型占位卫星 13 用例整星并行基准与末态静止校核（支持 ``--list`` 毫秒级速查）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from wormlab.benchmark import CASES as _RAW_BENCHMARK_CASES, REST_DEG_S
from wormlab.cli import DOMAINS, ROOT
from wormlab.evaluation import CATEGORIES as _EVAL_CATEGORIES
from wormlab.i18n import N_, tr

DOMAIN: str = "eval"
SUMMARY: str = DOMAINS.get(DOMAIN, N_("策略与专项技能评测、规划耗时基准与整星多任务基准"))

# 单一真源：直接自 wormlab.evaluation.CATEGORIES 派生（两模块顶层均零 mujoco/scipy 导入）
POLICY_CATEGORIES: tuple[str, ...] = tuple(_EVAL_CATEGORIES.keys())

# 专项评测常数（无重型依赖，支持静态导出）
PLACES: tuple[tuple[float, float], ...] = ((0.35, -0.3), (0.35, 0.3), (0.5, -0.25), (0.25, 0.35))
YAWS_DEG: tuple[int, ...] = (0, 45, 90, 135)
OFFSETS_MM: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
DIRECTIONS_DEG: tuple[int, ...] = (0, 90, 225)
ANGLES_DEG: tuple[int, ...] = (20, 35, 50, 65)
TORQUES_NM: tuple[float, ...] = (0.3, 0.6, 1.2, 2.4, 4.8)

# 规划基准输入与输出目录
DATA: Path = ROOT / "docs" / "records" / "planning_benchmark_v036"
OUT: Path = ROOT / "outputs" / "performance_v036"

_BENCHMARK_CASE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "walk_leo_flat": ("沿路线全流程自主行走", "完成（卫星静止）"),
    "walk_geo_box": ("跨平面多面行走巡航", "完成（卫星静止）"),
    "walk_ir_scope": ("异形红外望远镜星体行走", "完成（卫星静止）"),
    "walk_compute_large": ("大型超算卫星桁架长距离行走", "完成（卫星静止）"),
    "walk_geo_box_anchor_failed": ("行走过程动态避开故障锚点", "完成（成功重规划并绕行）"),
    "patrol_leo_flat": ("平板星体表面全锚点巡检", "完成（巡检成像正常）"),
    "patrol_leo_flat_cell_damage": ("太阳翼电池片微损伤巡检识别", "完成（检出损伤靶点）"),
    "patrol_geo_box_anchor_failed": ("含失效锚点场景多点巡检", "完成（避开失效锚点）"),
    "replace_module_leo_flat": ("标准有效载荷模块更换全流程", "完成（夹取放回成功）"),
    "replace_module_leo_flat_module_fault": ("模块故障工况下的维护更换", "完成（安全替换）"),
    "deploy_leo_flat": ("太阳翼释放后自主顺利展开", "完成（自主锁紧）"),
    "deploy_leo_flat_wing_stuck": ("轻度卡滞下机械臂背面推展", "完成（推过后成功锁定）"),
    "deploy_leo_flat_wing_jammed": ("重度卡滞下安全触力限幅保护", "停下并说明：无法推动（安全停机）"),
}


def _format_fault_item(fault: dict[str, Any]) -> str:
    kind = str(fault.get("kind", ""))
    if kind == "anchor_failed":
        return f"anchor_failed ({fault.get('anchor')})"
    if kind == "cell_damage":
        return f"cell_damage ({fault.get('id')})"
    if kind == "module_fault":
        return f"module_fault ({fault.get('object')})"
    if kind == "wing_stuck":
        return f"wing_stuck ({fault.get('at_deg')}°, {fault.get('torque_nm')}N·m)"
    return kind


def _build_benchmark_cases(raw_cases: tuple[tuple[Any, ...], ...]) -> tuple[tuple[str, str, str, str, str, str], ...]:
    built: list[tuple[str, str, str, str, str, str]] = []
    for cid, asset, what, faults, expected in raw_cases:
        task_str = f"walk to {what[1]}" if what[0] == "walk" and len(what) > 1 else str(what[0])
        fault_str = "、".join(_format_fault_item(f) for f in faults) if faults else "无"
        default_exp = "完成（卫星静止）" if expected == "done" else f"停下并说明：{expected}"
        desc, exp_str = _BENCHMARK_CASE_DESCRIPTIONS.get(cid, (task_str, default_exp))
        built.append((cid, asset, task_str, desc, fault_str, exp_str))
    return tuple(built)


# 单一真源：直接自 wormlab.benchmark.CASES 派生，用于 --list 毫秒级速查
BENCHMARK_CASES: tuple[tuple[str, str, str, str, str, str], ...] = _build_benchmark_cases(_RAW_BENCHMARK_CASES)


def _run_ordered_pool(workers: int, fn: Any, items: list[Any], on_item: Any = None) -> list[Any]:
    """Run ``fn`` over ``items`` serially or in a ``spawn`` process pool, preserving exact item order."""
    if not items:
        return []
    if workers <= 1 or len(items) <= 1:
        results = []
        for item in items:
            res = fn(item)
            results.append(res)
            if on_item is not None:
                on_item(res)
        return results

    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp

    completed: dict[int, Any] = {}
    next_idx = 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(int(workers), len(items)), mp_context=ctx) as pool:
        future_map = {pool.submit(fn, item): idx for idx, item in enumerate(items)}
        for future in as_completed(future_map):
            idx = future_map[future]
            completed[idx] = future.result()
            while next_idx in completed:
                if on_item is not None:
                    on_item(completed[next_idx])
                next_idx += 1
    return [completed[i] for i in range(len(items))]


# ---------------------------------------------------------------------------
# 1. 策略评测 (policy)
# ---------------------------------------------------------------------------

def build_policy_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN} policy",
        description=tr("未见布置下策略与规划基线闭环对照评测。记录成功率、末端对接偏差、仿真用时、安全拒绝数与响应延迟。"),
    )
    parser.add_argument("--policy", help=tr("local:<名称> 或策略服务的地址；不给时只跑规划基线"))
    parser.add_argument("--checkpoint", help=tr("LeRobot 检查点：评测期间自己起服务、评完关掉（与 --policy 只给一个）"))
    parser.add_argument("--serve", help=tr("配合 --checkpoint 传给推理服务的参数，整体加引号，如 \"--steps 4 --fp16\""))
    parser.add_argument("--seeds", help=tr("种子：范围或单个数，多段用逗号隔开，如 100-111 或 3001,3007-3010（与 --dataset 互斥）"))
    parser.add_argument("--dataset", help=tr("数据集清单路径，取其测试部分评测（与 --seeds 互斥）"))
    parser.add_argument("--part", default="test", help=tr("数据集清单划分分区（默认 test）"))
    parser.add_argument("--privileged", action="store_true", help=tr("观测包内包含目标位姿真值，仅供无视觉脚本替身验证链路使用"))
    parser.add_argument(
        "--assist",
        action="store_true",
        help=tr("开着对接辅助执行策略（警告：评估模型真实能力时严禁开启 --assist，辅助会强行纠正末端姿态并掩盖策略缺陷！）"),
    )
    parser.add_argument("--budget", type=float, default=180.0, help=tr("每次尝试的时间预算，仿真秒（默认 180.0）"))
    parser.add_argument("--no-baseline", action="store_true", help=tr("不运行规划器对照基线"))
    parser.add_argument("--record", help=tr("录制策略的每次尝试，存放于该目录（相对仓库根目录）"))
    parser.add_argument(
        "--category",
        default="new_position",
        choices=POLICY_CATEGORIES,
        help=tr("测试类别：new_position（已见技能新位置）、unseen_scene（墙面场景，训练集含墙面时不算未见场景）、support_b（B端支撑对接）"),
    )
    parser.add_argument("--workers", type=int, default=1, help=tr("多进程并发评测工作进程数（默认 1）"))
    parser.add_argument("--robot", default=None, help=tr("机器人型号 ID（如 worm_2_0_077）或配置文件路径；不给时用默认型号"))
    parser.add_argument("--json", action="store_true", help=tr("进度输出至 stderr，stdout 仅输出纯净 JSON"))
    parser.add_argument("--out", help=tr("结果报告保存路径或输出目录（默认 outputs/evaluation/policy_<name>.json）"))
    return parser


def seeds_listed(text: str) -> list[int]:
    """The seeds a ``--seeds`` argument names: ranges and single numbers separated by commas, each seed once, in the order given. ValueError if it is not written so."""
    seeds: list[int] = []
    for part in text.split(","):
        found = re.fullmatch(r"\s*(\d+)(?:-(\d+))?\s*", part)
        if not found or int(found[2] or found[1]) < int(found[1]):
            raise ValueError(text)
        seeds += [seed for seed in range(int(found[1]), int(found[2] or found[1]) + 1) if seed not in seeds]
    return seeds


def _run_name(model: Path) -> str:
    """The training run a ``pretrained_model`` folder belongs to (``<run>/checkpoints/<step>/pretrained_model``)."""
    return model.parents[2].name if model.parent.parent.name == "checkpoints" else model.name


def _run_policy_subcommand(args: argparse.Namespace) -> int:
    from wormlab import evaluation

    workers = getattr(args, "workers", 1)
    as_json = bool(getattr(args, "json", False))
    if workers < 1:
        print(tr("错误：--workers 须不小于 1"), file=sys.stderr)
        return 2

    if bool(args.seeds) == bool(args.dataset):
        print(tr("错误：--seeds 与 --dataset 给且只给一个"), file=sys.stderr)
        return 2

    if args.seeds:
        try:
            seeds = seeds_listed(args.seeds)
        except ValueError:
            print(tr("错误：种子写成 起-止 或单个数，多段用逗号隔开，如 100-111 或 3001,3007-3010"), file=sys.stderr)
            return 2
    else:
        dataset_path = Path(args.dataset) if Path(args.dataset).is_absolute() else ROOT / args.dataset
        seeds = evaluation.seeds_of(dataset_path, args.part)

    log_stream = sys.stderr if as_json else sys.stdout

    def said(row: dict[str, Any]) -> None:
        error = "" if row["position_error_mm"] is None else f"  对接前偏差 {row['position_error_mm']:.2f} mm / {row['orientation_error_deg']:.2f}°"
        failure_msg = "" if row["success"] else "  " + str(row["failure"])[:50]
        print(
            f"{row['driver']:<16} 种子 {row['seed']:5d}  {'成功' if row['success'] else '失败'}  {row['sim_seconds']:6.1f} s{error}  被拒 {row['refused']}{failure_msg}",
            file=log_stream,
            flush=True,
        )

    record_path = ROOT / args.record if args.record else None
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint and args.policy:
        print(tr("错误：--checkpoint 与 --policy 只给一个"), file=sys.stderr)
        return 2

    def run(policy):
        return evaluation.evaluate(
            seeds,
            policy,
            privileged=args.privileged,
            assist=args.assist,
            budget_s=args.budget,
            baseline=not args.no_baseline,
            said=said,
            category=args.category,
            record=record_path,
            workers=workers,
            robot=args.robot,
        )

    if checkpoint:
        # The checkpoint is served for this evaluation alone, as the window and the serving check stand one up.
        import shlex

        from wormlab import serving
        from wormlab.cli._train_server import resolve_checkpoint_path

        path = resolve_checkpoint_path(checkpoint)
        options = shlex.split(args.serve or "")
        try:
            with serving.served(path, options, log=f"eval_{_run_name(path)}.log", patience_s=600.) as host:
                report = run(host.address)
        except serving.Refused as failure:
            print(tr("错误：{failure}", failure=tr(failure)), file=sys.stderr)
            return 1
        report["checkpoint"], report["serve_options"] = str(checkpoint), options
    else:
        report = run(args.policy)
    report["test_set"] = {"seeds": args.seeds} if args.seeds else {"dataset": args.dataset, "part": args.part}

    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.policy or (_run_name(resolve_checkpoint_path(checkpoint)) if checkpoint else evaluation.PLANNER))
    if args.category != "new_position":
        name += "_" + args.category

    if getattr(args, "out", None):
        out_target = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
        if out_target.suffix == ".json":
            out_file = out_target
        else:
            out_target.mkdir(parents=True, exist_ok=True)
            out_file = out_target / f"policy_{name}.json"
    else:
        out_dir = ROOT / "outputs" / "evaluation"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"policy_{name}.json"

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "policy": report["policy"],
                "category": report["category"],
                "summary": report["summary"],
                "baseline": report["baseline"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def policy_main(argv: list[str] | None = None) -> int:
    parser = build_policy_parser(
        prog="tools/evaluate_policy.py" if (sys.argv and sys.argv[0].endswith("evaluate_policy.py")) else None
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    return _run_policy_subcommand(args)


_run_policy_subcommand_alias = _run_policy_subcommand


# ---------------------------------------------------------------------------
# 2. 对接辅助与行走评测 (assist)
# ---------------------------------------------------------------------------

def build_assist_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN} assist",
        description=tr("评测脚本操作员在有无对接辅助下的对接成功率、耗时与拒绝数，以及全场景整轮行走路线完成度。"),
    )
    parser.add_argument("--hands", type=int, default=4, help=tr("每个场景、每种设置下换几只“手”（随机种子数，默认 4）"))
    parser.add_argument("--only", nargs="*", default=[], help=tr("仅评测指定场景（如 01_ground 02_wall）"))
    parser.add_argument("--skip-walking", action="store_true", help=tr("跳过整轮行走评测，仅执行对接对比"))
    parser.add_argument("--workers", type=int, default=1, help=tr("多进程并发评测工作进程数（默认 1）"))
    parser.add_argument("--json", action="store_true", help=tr("进度输出至 stderr，stdout 仅输出纯净 JSON"))
    parser.add_argument("--out", help=tr("结果报告保存路径（默认 outputs/evaluation/assist.json）"))
    return parser


def scenes(only: list[str] | None = None) -> list[Path]:
    paths = sorted((ROOT / "scenes").glob("*.json"))
    return [path for path in paths if not only or path.stem in only]


def first(c: Any) -> str:
    """机械臂未占用的路线上首个对接锚点。"""
    return next(anchor for anchor in c.scene.route if anchor != c.anchor_ids[c.support])


def docking(path: Path, hand: int, assisted: bool) -> dict[str, Any]:
    from wormlab.controller import Controller
    from wormlab.operators import dock_by_hand
    from wormlab.scenarios import load_scene

    c = Controller(scene=load_scene(path))
    c.set_assist(assisted)
    started = time.perf_counter()
    anchor = first(c)
    result = dock_by_hand(c, anchor, seed=hand)
    return {
        "scene": path.stem,
        "anchor": anchor,
        "hand": hand,
        "assist": assisted,
        "docked": result["docked"],
        "seconds": round(result["seconds"], 1),
        "refused_moves": result["blocked"],
        "refused_presses": result["refused_presses"],
        "holds": [e["reason"] for e in c.events if e["kind"] == "hold"],
        "wall_seconds": round(time.perf_counter() - started, 2),
    }


def walking(path: Path) -> dict[str, Any]:
    from wormlab.controller import Controller
    from wormlab.operators import dock_by_hand
    from wormlab.scenarios import load_scene

    c = Controller(scene=load_scene(path))
    c.set_assist(True)
    started = time.perf_counter()
    legs = []
    for anchor in c.scene.route:
        if anchor == c.anchor_ids[c.support]:
            continue
        result = dock_by_hand(c, anchor, seed=len(legs))
        legs.append({"anchor": anchor, "docked": result["docked"], "seconds": round(result["seconds"], 1), "refused_moves": result["blocked"]})
        if not result["docked"]:
            break
    wanted = sum(1 for index, anchor in enumerate(c.scene.route) if index or anchor != c.scene.start_anchor)
    return {
        "scene": path.stem,
        "legs_wanted": wanted,
        "legs_done": sum(leg["docked"] for leg in legs),
        "whole_route": len(legs) == wanted and all(leg["docked"] for leg in legs),
        "sim_seconds": round(float(c.time), 1),
        "holds": [e["reason"] for e in c.events if e["kind"] == "hold"],
        "legs": legs,
        "wall_seconds": round(time.perf_counter() - started, 2),
    }


def _assist_job(spec: tuple[str, str, int, bool]) -> tuple[str, dict[str, Any]]:
    kind, path_str, hand, assisted = spec
    if kind == "dock":
        return "dock", docking(Path(path_str), hand, assisted)
    return "walk", walking(Path(path_str))


def _run_assist_subcommand(args: argparse.Namespace) -> int:
    workers = getattr(args, "workers", 1)
    as_json = bool(getattr(args, "json", False))
    if workers < 1:
        print(tr("错误：--workers 须不小于 1"), file=sys.stderr)
        return 2

    import numpy as np
    from wormlab.assist import settings
    from wormlab.controller import Controller
    from wormlab.operators import DEFAULTS

    log_stream = sys.stderr if as_json else sys.stdout
    chosen = scenes(args.only)

    specs: list[tuple[str, str, int, bool]] = []
    for assisted in (True, False):
        for path in chosen:
            for hand in range(args.hands):
                specs.append(("dock", str(path), hand, assisted))
    if not args.skip_walking:
        for path in chosen:
            specs.append(("walk", str(path), 0, True))

    def _log_assist(item: tuple[str, dict[str, Any]]) -> None:
        kind, row = item
        if kind == "dock":
            assist_str = "开辅助" if row["assist"] else "不开  "
            dock_str = "对接成功" if row["docked"] else "未对接  "
            hold_str = ("  " + row["holds"][0][:24]) if row["holds"] else ""
            print(
                f"对接  {assist_str}  {row['scene']:<24} 手 {row['hand']}  {dock_str}  {row['seconds']:6.1f} s  被拒 {row['refused_moves']:3d} 次{hold_str}",
                file=log_stream,
                flush=True,
            )
        else:
            whole_str = "走完整条路线" if row["whole_route"] else "未走完"
            hold_str = ("  " + row["holds"][0][:24]) if row["holds"] else ""
            print(
                f"行走  开辅助  {row['scene']:<24} {row['legs_done']}/{row['legs_wanted']} 段  {whole_str}  仿真 {row['sim_seconds']:.0f} s{hold_str}",
                file=log_stream,
                flush=True,
            )

    combined = _run_ordered_pool(workers, _assist_job, specs, on_item=_log_assist)
    trials = [row for kind, row in combined if kind == "dock"]
    routes = [row for kind, row in combined if kind == "walk"]

    def side(assisted: bool) -> dict[str, Any]:
        rows = [row for row in trials if row["assist"] == assisted]
        docked = [row for row in rows if row["docked"]]
        return {
            "trials": len(rows),
            "docked": len(docked),
            "rate": round(len(docked) / len(rows), 3) if rows else None,
            "mean_seconds_when_docked": round(float(np.mean([row["seconds"] for row in docked])), 1) if docked else None,
            "held": sum(1 for row in rows if row["holds"]),
            "refused_moves": sum(row["refused_moves"] for row in rows),
        }

    summary = {
        "operator": "scripted (wormlab/operators.py); a model, not a person",
        "operator_settings": DEFAULTS,
        "docking": {"with_assist": side(True), "without_assist": side(False)},
        "walking_with_assist": {
            "scenes": len(routes),
            "whole_routes": [row["scene"] for row in routes if row["whole_route"]],
            "legs_done": sum(row["legs_done"] for row in routes),
            "legs_wanted": sum(row["legs_wanted"] for row in routes),
        },
        "assist_settings": settings(Controller().config),
        "assist_settings_status": "placeholder_pending_operator_trials",
    }
    out_file = Path(args.out) if getattr(args, "out", None) else ROOT / "outputs" / "evaluation" / "assist.json"
    if not out_file.is_absolute():
        out_file = ROOT / out_file
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"summary": summary, "docking": trials, "walking": routes}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key not in ("assist_settings", "operator_settings")}, ensure_ascii=False, indent=2))
    return 0


def assist_main(argv: list[str] | None = None) -> int:
    parser = build_assist_parser(
        prog="tools/evaluate_assist.py" if (sys.argv and sys.argv[0].endswith("evaluate_assist.py")) else None
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    return _run_assist_subcommand(args)


# ---------------------------------------------------------------------------
# 3. 抵近观察评测 (observe)
# ---------------------------------------------------------------------------

def build_observe_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN} observe",
        description=tr("评估内置场景下机械臂行走到各锚点并执行抵近观察的可达性与画面成像质量。"),
    )
    parser.add_argument("targets", nargs="*", help=tr("指定场景或特定目标（如 01_ground 或 07:t4，不给时测试全部内置场景）"))
    parser.add_argument("--workers", type=int, default=1, help=tr("按场景并发评测的工作进程数（默认 1）"))
    parser.add_argument("--json", action="store_true", help=tr("进度输出至 stderr，stdout 仅输出纯净 JSON"))
    parser.add_argument("--out", help=tr("结果报告保存路径（默认 outputs/evaluation/observe.json 或 observe_partial.json）"))
    return parser


def picture_agrees(
    c: Any,
    anchor_id: str,
    pixel: list[float] | tuple[float, float],
    *,
    view: Any = None,
) -> float | None:
    """被画出的目标插座中心与上报像素位置的像素偏差 px；未在视野内则返回 None。"""
    import numpy as np
    from wormlab.rendering import View

    slot = next(i for i, a in enumerate(c.scene.anchors) if a.id == anchor_id)
    model = c.physics.model
    own_view = view is None
    active_view = View(c.physics, 320, 240) if own_view else view
    try:
        objects = active_view.first_person_segmentation(c.free_end)[:, :, 0]
    finally:
        if own_view:
            active_view.close()
    wanted = [g for g in range(model.ngeom) if model.body(int(model.geom_bodyid[g])).name == f"anchor_slot_{slot}"]
    rows, columns = np.nonzero(np.isin(objects, wanted))
    return None if len(rows) < 20 else float(np.hypot(columns.mean() + 0.5 - pixel[0], rows.mean() + 0.5 - pixel[1]))


def observe_case(
    path: Path,
    target: str,
    *,
    controller: Any = None,
    view: Any = None,
) -> dict[str, Any]:
    import numpy as np
    from wormlab.controller import Controller
    from wormlab.scenarios import load_scene
    from wormlab.skills import Runner, navigation_route
    from wormlab.tasks import Task

    if controller is None:
        scene = load_scene(path)
        c = Controller(scene=scene)
    else:
        c = controller
        c.reset()
        c.events.clear()
        scene = c.scene

    started = time.perf_counter()
    row: dict[str, Any] = {"scene": scene.id, "target": target}
    try:
        way = navigation_route(c.scene, scene.start_anchor, target)
        stand = way[-2] if len(way) > 1 else scene.start_anchor
        steps = ([{"skill": "walk", "params": {"to": stand}}] if stand != scene.start_anchor else []) + [{"skill": "observe", "params": {"target": target}}]
        task = Task(name=f"观察 {target}", steps=steps)
        runner = Runner(c, task)
        runner.start()
        runner.run()
        row.update(stand=stand, success=runner.failure is None, failure=runner.failure)
        seen = next((e for e in reversed(c.events) if e["kind"] == "observed"), None)
        if seen:
            row.update(
                viewpoint=seen["viewpoint"],
                offset=seen["offset"],
                distance_m=seen["distance_m"],
                off_axis_deg=float(np.rad2deg(seen["off_axis_rad"])),
                blocked_by=seen["blocked_by"],
            )
            if seen.get("pixel"):
                row["picture_error_px"] = picture_agrees(c, target, seen["pixel"], view=view)
    except Exception as failure:
        row.update(success=False, failure=str(failure))
    row.update(sim_seconds=round(float(c.time), 2), wall_seconds=round(time.perf_counter() - started, 2))
    return row


def _observe_scene_batch(spec: tuple[str, list[str]]) -> tuple[str, list[dict[str, Any]]]:
    """Run all observation targets in one scene reusing a single Controller + offscreen OpenGL View."""
    from wormlab.controller import Controller
    from wormlab.rendering import View
    from wormlab.scenarios import load_scene

    path = Path(spec[0])
    station_ids = spec[1]
    if not station_ids:
        return path.stem, []
    scene = load_scene(path)
    c = Controller(scene=scene)
    view = View(c.physics, 320, 240)
    try:
        out = [observe_case(path, sid, controller=c, view=view) for sid in station_ids]
    finally:
        view.close()
    return path.stem, out


def _run_observe_subcommand(args: argparse.Namespace) -> int:
    workers = getattr(args, "workers", 1)
    as_json = bool(getattr(args, "json", False))
    if workers < 1:
        print(tr("错误：--workers 须不小于 1"), file=sys.stderr)
        return 2

    from wormlab.controller import Controller
    from wormlab.scenarios import load_scene
    from wormlab.viewing import settings

    log_stream = sys.stderr if as_json else sys.stdout
    targets = getattr(args, "targets", [])
    names = [target.partition(":") for target in targets]

    scene_specs: list[tuple[str, list[str]]] = []
    for path in sorted((ROOT / "scenes").glob("*.json")):
        wanted = [target for prefix, _, target in names if path.stem.startswith(prefix)]
        if names and not wanted:
            continue
        scene = load_scene(path)
        station_ids = [
            station.id
            for station in scene.anchors
            if not (station.id == scene.start_anchor or (wanted and all(wanted) and station.id not in wanted))
        ]
        if station_ids:
            scene_specs.append((str(path), station_ids))

    def _log_scene_batch(batch_res: tuple[str, list[dict[str, Any]]]) -> None:
        stem, batch_rows = batch_res
        for row in batch_rows:
            info = (
                f"偏心 {row['offset']:.3f} 距离 {row['distance_m']*1000:.0f}mm 位姿#{row['viewpoint']} 画面差 {row.get('picture_error_px', float('nan')) or float('nan'):.2f}px"
                if row.get("offset") is not None
                else str(row["failure"])
            )
            print(f"{stem:24s} {row['target']:6s} {'通过' if row['success'] else '未过'}  {info}", file=log_stream, flush=True)

    batches = _run_ordered_pool(workers, _observe_scene_batch, scene_specs, on_item=_log_scene_batch)
    rows = [row for _, batch_rows in batches for row in batch_rows]

    limits = settings(Controller().config)
    passed = [r for r in rows if r["success"]]
    drawn = [r["picture_error_px"] for r in passed if r.get("picture_error_px") is not None]
    summary = {
        "cases": len(rows),
        "passed": len(passed),
        "failures": sorted({str(r["failure"]) for r in rows if not r["success"]}),
        "max_offset": max((r["offset"] for r in passed), default=None),
        "max_distance_error_m": max((abs(r["distance_m"] - limits["distance_m"]) for r in passed), default=None),
        "pictures_checked": len(drawn),
        "max_picture_error_px": max(drawn, default=None),
        "criteria": limits,
        "criteria_status": "placeholder_pending_process_input",
    }
    if getattr(args, "out", None):
        out_file = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    else:
        out_file = ROOT / "outputs" / "evaluation" / ("observe_partial.json" if names else "observe.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def observe_main(argv: list[str] | None = None) -> int:
    parser = build_observe_parser(
        prog="tools/evaluate_observe.py" if (sys.argv and sys.argv[0].endswith("evaluate_observe.py")) else None
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    return _run_observe_subcommand(args)


# ---------------------------------------------------------------------------
# 4. 模块抓取与放回评测 (grasp)
# ---------------------------------------------------------------------------

def build_grasp_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN} grasp",
        description=tr("评测机械臂在多种基座/模块布置与偏航角下的夹取、提起、保持与放回能力。"),
    )
    parser.add_argument("--workers", type=int, default=1, help=tr("多进程并发评测工作进程数（默认 1）"))
    parser.add_argument("--json", action="store_true", help=tr("进度输出至 stderr，stdout 仅输出纯净 JSON"))
    parser.add_argument("--out", help=tr("结果报告保存路径（默认 outputs/evaluation/grasp.json）"))
    return parser


def grasp_case(x: float, y: float, yaw: float) -> dict[str, Any]:
    import numpy as np
    from wormlab.controller import Controller
    from wormlab.kinematics import transform
    from wormlab.scenarios import SceneSpec, load_scene
    from wormlab.skills import GraspObject, PlaceObject, Runner

    scene = load_scene(ROOT / "scenes" / "01_ground.json")
    turn = np.deg2rad(yaw)
    rotation = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1.0]])
    scene.obstacles = list(scene.obstacles) + [{"name": "pedestal", "type": "box", "position": [x, y, 0.1], "size": [0.08, 0.07, 0.1]}]
    scene.objects = [
        {
            "id": "m1",
            "name": "模块 1",
            "pose": transform(rotation, [x, y, 0.23]).tolist(),
            "size_m": [0.12, 0.10, 0.06],
            "mass_kg": 0.4,
            "handle": {"pose": transform(np.diag([1.0, -1.0, -1.0]), [0, 0, 0.05]).tolist(), "width_m": 0.02},
        }
    ]
    scene.tools["B"] = "gripper"
    c = Controller(scene=SceneSpec.from_dict(scene.to_dict()))
    started = time.perf_counter()
    row: dict[str, Any] = {"x_m": x, "y_m": y, "yaw_deg": yaw, "success": False, "failure": None}
    try:
        grasp = Runner(c, GraspObject(object="m1"))
        grasp.start()
        grasp.run()
        if grasp.failure:
            row["failure"] = "抓取：" + grasp.failure
        else:
            lifted = next(e for e in reversed(c.events) if e["kind"] == "object_lifted")
            gripped = next(e for e in reversed(c.events) if e["kind"] == "object_gripped")
            row.update(
                grip_force_n=gripped["force_n"],
                grip_offset_m=float(np.hypot(gripped["along_m"], gripped["across_m"])),
                slip_m=lifted["slip_m"],
                lift_m=lifted["seat_error_m"],
            )
            place = Runner(c, PlaceObject())
            place.start()
            place.run()
            if place.failure:
                row["failure"] = "放回：" + place.failure
            else:
                row.update(success=True, seat_error_m=c.object_status("m1")["seat_error_m"])
    except Exception as failure:
        row["failure"] = str(failure)
    row.update(sim_seconds=round(float(c.time), 2), wall_seconds=round(time.perf_counter() - started, 2))
    return row


def _grasp_job(spec: tuple[float, float, int]) -> dict[str, Any]:
    return grasp_case(spec[0], spec[1], spec[2])


def _run_grasp_subcommand(args: argparse.Namespace) -> int:
    workers = getattr(args, "workers", 1)
    as_json = bool(getattr(args, "json", False))
    if workers < 1:
        print(tr("错误：--workers 须不小于 1"), file=sys.stderr)
        return 2

    from wormlab import tooling
    from wormlab.controller import Controller
    from wormlab.objects import grasp_settings

    log_stream = sys.stderr if as_json else sys.stdout
    specs = [(x, y, yaw) for x, y in PLACES for yaw in YAWS_DEG]

    def _log_grasp(row: dict[str, Any]) -> None:
        info = (
            f"夹持力 {row['grip_force_n']:.1f} N 滑移 {row['slip_m']*1000:.2f} mm 放回偏差 {row['seat_error_m']*1000:.2f} mm"
            if row["success"]
            else str(row["failure"])
        )
        print(f"({row['x_m']:.2f}, {row['y_m']:.2f}) {int(row['yaw_deg']):3d}°  {'通过' if row['success'] else '未过'}  {info}", file=log_stream, flush=True)

    rows = _run_ordered_pool(workers, _grasp_job, specs, on_item=_log_grasp)

    passed = [r for r in rows if r["success"]]
    limits = grasp_settings(Controller().config)
    summary = {
        "cases": len(rows),
        "passed": len(passed),
        "failures": sorted({str(r["failure"]) for r in rows if not r["success"]}),
        "max_slip_m": max((r["slip_m"] for r in passed), default=None),
        "max_seat_error_m": max((r["seat_error_m"] for r in passed), default=None),
        "criteria": limits,
        "jaw": tooling.catalogue()["tools"]["gripper"]["jaw"],
        "criteria_status": "placeholder_pending_process_input",
    }
    out_file = Path(args.out) if getattr(args, "out", None) else ROOT / "outputs" / "evaluation" / "grasp.json"
    if not out_file.is_absolute():
        out_file = ROOT / out_file
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key not in ("criteria", "jaw")}, ensure_ascii=False, indent=2))
    return 0


def grasp_main(argv: list[str] | None = None) -> int:
    parser = build_grasp_parser(
        prog="tools/evaluate_grasp.py" if (sys.argv and sys.argv[0].endswith("evaluate_grasp.py")) else None
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    return _run_grasp_subcommand(args)


# ---------------------------------------------------------------------------
# 5. 柔顺插拔评测 (insert)
# ---------------------------------------------------------------------------

def build_insert_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN} insert",
        description=tr("评测插座位置偏差下有无侧向柔顺让位的插拔能力与峰值接触力。"),
    )
    parser.add_argument("--workers", type=int, default=1, help=tr("多进程并发评测工作进程数（默认 1）"))
    parser.add_argument("--json", action="store_true", help=tr("进度输出至 stderr，stdout 仅输出纯净 JSON"))
    parser.add_argument("--out", help=tr("结果报告保存路径（默认 outputs/evaluation/insert.json）"))
    return parser


def insert_case(offset_mm: float, direction_deg: float, yielding: bool) -> dict[str, Any]:
    import numpy as np
    import wormlab.skills.inserting as inserting
    from wormlab.controller import Controller
    from wormlab.kinematics import transform
    from wormlab.scenarios import SceneSpec, load_scene
    from wormlab.skills import Extract, Insert, Runner

    real_guard = inserting._guard
    turn = np.deg2rad(direction_deg)
    off = [offset_mm / 1000 * np.cos(turn), offset_mm / 1000 * np.sin(turn)]
    scene = load_scene(ROOT / "scenes" / "01_ground.json")
    scene.obstacles = list(scene.obstacles) + [{"name": "panel", "type": "box", "position": [0.35, -0.3, 0.105], "size": [0.08, 0.07, 0.105]}]
    scene.sockets = [{"id": "s1", "name": "插座 1", "pose": transform(np.diag([1.0, -1.0, -1.0]), [0.35, -0.3, 0.25]).tolist(), "depth_m": 0.03, "misplaced_m": off}]
    scene.tools["B"] = "plug"
    c = Controller(scene=SceneSpec.from_dict(scene.to_dict()))
    started = time.perf_counter()
    inserting._guard = real_guard if yielding else (lambda limits, stop: {**real_guard(limits, stop), "comply_n_s_per_m": None})
    row: dict[str, Any] = {"offset_mm": offset_mm, "direction_deg": direction_deg, "yielding": yielding, "success": False, "failure": None}
    try:
        skill = Insert(socket="s1")
        push = Runner(c, skill)
        push.start()
        push.run()
        if skill.pushed:
            row.update(peak_force_n=skill.pushed["peak_force_n"], yielded_m=skill.pushed["yielded_m"], stopped_by_force=skill.pushed["stopped_by_force"])
        if skill.status:
            row.update(depth_m=skill.status["depth_m"], latched=skill.status["latched"])
        if push.failure:
            row["failure"] = "插入：" + push.failure
        else:
            pull = Runner(c, Extract(socket="s1"))
            pull.start()
            pull.run()
            if pull.failure:
                row["failure"] = "拔出：" + pull.failure
            else:
                row["success"] = True
        row["faults"] = [e["reason"] for e in c.events if e["kind"] == "hold"]
    except Exception as failure:
        row["failure"] = str(failure)
    finally:
        inserting._guard = real_guard
    row.update(sim_seconds=round(float(c.time), 2), wall_seconds=round(time.perf_counter() - started, 2))
    return row


def _insert_job(spec: tuple[int, int, bool]) -> dict[str, Any]:
    return insert_case(spec[0], spec[1], spec[2])


def _run_insert_subcommand(args: argparse.Namespace) -> int:
    workers = getattr(args, "workers", 1)
    as_json = bool(getattr(args, "json", False))
    if workers < 1:
        print(tr("错误：--workers 须不小于 1"), file=sys.stderr)
        return 2

    from wormlab.controller import Controller
    from wormlab.objects import insert_settings

    log_stream = sys.stderr if as_json else sys.stdout
    specs = [
        (offset, direction, yielding)
        for yielding in (True, False)
        for offset in OFFSETS_MM
        for direction in (DIRECTIONS_DEG[:1] if offset == 0 else DIRECTIONS_DEG)
    ]

    def _log_insert(row: dict[str, Any]) -> None:
        yielding_str = "柔顺" if row["yielding"] else "刚性"
        force_str = f"最大接触力 {row['peak_force_n']:.1f} N 让位 {row['yielded_m']*1000:.1f} mm" if "peak_force_n" in row else ""
        fail_str = ("  " + str(row["failure"])[:40]) if not row["success"] else ""
        print(f"{yielding_str}  偏 {int(row['offset_mm'])} mm @ {int(row['direction_deg']):3d}°  {'通过' if row['success'] else '未过'}  {force_str}{fail_str}", file=log_stream, flush=True)

    rows = _run_ordered_pool(workers, _insert_job, specs, on_item=_log_insert)

    def reach(yielding: bool) -> int | None:
        best = None
        for offset in OFFSETS_MM:
            if all(r["success"] for r in rows if r["yielding"] == yielding and r["offset_mm"] == offset):
                best = offset
            else:
                break
        return best

    summary = {
        "cases": len(rows),
        "passed": sum(r["success"] for r in rows),
        "largest_offset_all_passed_mm": {"yielding": reach(True), "stiff": reach(False)},
        "peak_force_n": {
            "yielding": max((r["peak_force_n"] for r in rows if r["yielding"] and r["success"]), default=None),
            "stiff": max((r.get("peak_force_n", 0) for r in rows if not r["yielding"]), default=None),
        },
        "faults": sum(len(r.get("faults", [])) for r in rows),
        "criteria": insert_settings(Controller().config),
        "criteria_status": "placeholder_pending_process_input",
    }
    out_file = Path(args.out) if getattr(args, "out", None) else ROOT / "outputs" / "evaluation" / "insert.json"
    if not out_file.is_absolute():
        out_file = ROOT / out_file
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "criteria"}, ensure_ascii=False, indent=2))
    return 0


def insert_main(argv: list[str] | None = None) -> int:
    parser = build_insert_parser(
        prog="tools/evaluate_insert.py" if (sys.argv and sys.argv[0].endswith("evaluate_insert.py")) else None
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    return _run_insert_subcommand(args)


# ---------------------------------------------------------------------------
# 6. 太阳翼推展评测 (wing)
# ---------------------------------------------------------------------------

def build_wing_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN} wing",
        description=tr("评测太阳翼在多种卡滞角与阻力矩下的自主展开与机械臂推展辅助能力。"),
    )
    parser.add_argument("--workers", type=int, default=1, help=tr("多进程并发评测工作进程数（默认 1）"))
    parser.add_argument("--json", action="store_true", help=tr("进度输出至 stderr，stdout 仅输出纯净 JSON"))
    parser.add_argument("--out", help=tr("结果报告保存路径（默认 outputs/evaluation/wing.json）"))
    return parser


def wing_case(at_deg: float | None, torque_nm: float) -> dict[str, Any]:
    import numpy as np
    from wormlab.controller import Controller
    from wormlab.kinematics import transform
    from wormlab.scenarios import SceneSpec, load_scene
    from wormlab.skills import AssistWing, DeployWing, Runner

    scene = load_scene(ROOT / "scenes" / "01_ground.json")
    x, y, z = 0.35, -0.32, 0.30
    scene.obstacles = list(scene.obstacles) + [{"name": "mast", "type": "box", "position": [x, y + 0.03, z / 2 - 0.02], "size": [0.03, 0.02, z / 2 - 0.02]}]
    scene.wings = [
        {
            "id": "w1",
            "name": "太阳翼 1",
            "hinge": transform(np.column_stack(([0, 0, 1.0], [0, -1.0, 0], [1.0, 0, 0])), [x, y, z]).tolist(),
            "stuck": None if at_deg is None else {"at_deg": at_deg, "torque_nm": torque_nm},
        }
    ]
    scene.tools["B"] = "plug"
    c = Controller(scene=SceneSpec.from_dict(scene.to_dict()))
    started = time.perf_counter()
    row: dict[str, Any] = {"stuck_at_deg": at_deg, "torque_nm": torque_nm, "outcome": None, "failure": None}
    try:
        alone = Runner(c, DeployWing(wing="w1"))
        alone.start()
        alone.run()
        if alone.failure is None:
            row["outcome"] = "自行展开"
        else:
            row["stopped_at_deg"] = c.wing_status("w1")["angle_deg"]
            skill = AssistWing(wing="w1")
            helped = Runner(c, skill)
            helped.start()
            helped.run()
            if skill.pushed:
                row.update(peak_force_n=skill.pushed["peak_force_n"], stopped_by_force=skill.pushed["stopped_by_force"])
            row["outcome"] = "推过后展开" if helped.failure is None else "无法推动" if (helped.failure or "").startswith("无法推动") else "未完成"
            row["failure"] = helped.failure
        status = c.wing_status("w1")
        row.update(angle_deg=status["angle_deg"], latched=status["latched"], faults=[e["reason"] for e in c.events if e["kind"] == "hold"])
    except Exception as failure:
        row.update(outcome="未完成", failure=str(failure))
    row.update(sim_seconds=round(float(c.time), 2), wall_seconds=round(time.perf_counter() - started, 2))
    return row


def _wing_job(spec: tuple[int | None, float]) -> dict[str, Any]:
    return wing_case(spec[0], spec[1])


def _run_wing_subcommand(args: argparse.Namespace) -> int:
    workers = getattr(args, "workers", 1)
    as_json = bool(getattr(args, "json", False))
    if workers < 1:
        print(tr("错误：--workers 须不小于 1"), file=sys.stderr)
        return 2

    from wormlab.controller import Controller
    from wormlab.objects import wing_settings

    log_stream = sys.stderr if as_json else sys.stdout
    specs: list[tuple[int | None, float]] = [(None, 0.0)] + [(angle, torque) for angle in ANGLES_DEG for torque in TORQUES_NM]

    def _log_wing(row: dict[str, Any]) -> None:
        if row["stuck_at_deg"] is None:
            print(f"无卡滞  {row['outcome']}  {row.get('angle_deg', 0):.1f}°", file=log_stream, flush=True)
            return
        stopped_str = f"停在 {row['stopped_at_deg']:.0f}° " if "stopped_at_deg" in row else ""
        push_str = f"推力峰值 {row['peak_force_n']:.1f} N " if "peak_force_n" in row else ""
        print(
            f"卡在 {int(row['stuck_at_deg'])}° 阻力矩 {row['torque_nm']:.1f} N·m  {row['outcome']}  {stopped_str}{push_str}最后 {row.get('angle_deg', 0):.1f}°",
            file=log_stream,
            flush=True,
        )

    rows = _run_ordered_pool(workers, _wing_job, specs, on_item=_log_wing)

    counts: dict[str, int] = {}
    for row in rows:
        outcome = str(row["outcome"])
        counts[outcome] = counts.get(outcome, 0) + 1

    summary = {
        "cases": len(rows),
        "outcomes": counts,
        "opened": sum(bool(r.get("latched")) for r in rows),
        "largest_torque_pushed_past_nm": max((r["torque_nm"] for r in rows if r["outcome"] == "推过后展开"), default=None),
        "peak_force_n": max((r["peak_force_n"] for r in rows if r["outcome"] == "推过后展开" and "peak_force_n" in r), default=None),
        "faults": sum(len(r.get("faults", [])) for r in rows),
        "criteria": wing_settings(Controller().config),
        "criteria_status": "placeholder_pending_process_input",
    }
    out_file = Path(args.out) if getattr(args, "out", None) else ROOT / "outputs" / "evaluation" / "wing.json"
    if not out_file.is_absolute():
        out_file = ROOT / out_file
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "criteria"}, ensure_ascii=False, indent=2))
    return 0


def wing_main(argv: list[str] | None = None) -> int:
    parser = build_wing_parser(
        prog="tools/evaluate_wing.py" if (sys.argv and sys.argv[0].endswith("evaluate_wing.py")) else None
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    return _run_wing_subcommand(args)


# ---------------------------------------------------------------------------
# 7. 规划耗时基准 (planning)
# ---------------------------------------------------------------------------

def build_planning_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN} planning",
        description=tr("固定规划输入集串行耗时基准复测，不使用轨迹缓存。"),
    )
    parser.add_argument("--capture", action="store_true", help=tr("从当前场景采集规划测试基准输入并覆盖 inputs.json"))
    parser.add_argument("--source", type=Path, help=tr("自定义 wormlab 源码根目录（用于跨分支规划器性能对比）"))
    parser.add_argument("--name", default="optimized", help=tr("报告名称（默认 optimized，生成 outputs/performance_v036/<name>.json）"))
    parser.add_argument("--repeats", type=int, default=3, help=tr("每个用例重复规划测量次数（默认 3）"))
    parser.add_argument("--json", action="store_true", help=tr("过程进度输出至 stderr，stdout 仅输出完整纯净 JSON 报告"))
    parser.add_argument("--out", help=tr("结果保存目录或文件路径（默认 outputs/performance_v036）"))
    return parser


def planning_case(c: Any, name: str, station: str) -> dict[str, Any]:
    return {
        "name": name,
        "scene": c.scene.to_dict(),
        "q0": c.physics.q.tolist(),
        "support": c.support,
        "anchor": c.anchor.tolist(),
        "target": c.scene.anchor(station).mate(c.free_end).tolist(),
    }


def run_planning_benchmark(
    capture: bool = False,
    source: Path | str | None = None,
    name: str = "optimized",
    repeats: int = 3,
    out: Path | str | None = None,
    *,
    as_json: bool = False,
) -> int:
    import hashlib
    import platform
    import statistics

    if source:
        sys.path.insert(0, str(source))
    else:
        sys.path.insert(0, str(ROOT))
    import wormlab.config as configuration

    configuration.ROOT = ROOT
    import numpy as np
    from wormlab.config import RobotConfig
    from wormlab.controller import Controller
    from wormlab.kinematics import Kinematics, pose_error
    from wormlab.planning import plan
    from wormlab.scenarios import SceneSpec, load_scene

    out_dir = Path(out) if out else OUT
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    if out_dir.suffix == ".json":
        out_dir.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    if capture:
        cases = []
        for filename in ("01_ground.json", "02_wall.json", "04_obstacles.json", "07_floor_wall_return.json", "09_cylinder.json"):
            c = Controller(scene=load_scene(ROOT / "scenes" / filename))
            target = next(x for x in c.scene.route if x != c.scene.start_anchor)
            cases.append(planning_case(c, c.scene.id + "_first", target))
            if c.scene.id == "ground":
                c.select_anchor(target)
                p = c.plan_target()
                assert p.success, p.message
                c.execute(p)
                for _ in range(int((p.trajectory.duration + 5) / 0.002)):
                    c.step()
                    if c.phase != "MOVING":
                        break
                assert c.phase == "IDLE"
                c.request_transfer(target)
                while c.phase == "TRANSFER":
                    c.step()
                cases.append(planning_case(c, "ground_next_with_withdrawal", "g2"))
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / "inputs.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")

    data = (DATA / "inputs.json").read_bytes()
    cases = json.loads(data)
    rows = []
    config = RobotConfig()
    log_stream = sys.stderr if as_json else sys.stdout
    for item in cases:
        scene = SceneSpec.from_dict(item["scene"])
        samples = []
        last = None
        for _ in range(repeats):
            start = time.perf_counter()
            last = plan(config, np.asarray(item["q0"]), np.asarray(item["target"]), item["support"], np.asarray(item["anchor"]), scene=scene)
            elapsed = time.perf_counter() - start
            assert last.success, (item["name"], last.message)
            p, r = pose_error(Kinematics(config).free_pose(last.trajectory.points[-1], item["support"], np.asarray(item["anchor"])), np.asarray(item["target"]))
            samples.append({
                "seconds": elapsed,
                "position_error_m": p,
                "orientation_error_rad": r,
                "statistics": last.diagnostics["computations"],
                "method": last.method,
            })
        row = {"name": item["name"], "samples": samples, "median_seconds": statistics.median(x["seconds"] for x in samples)}
        rows.append(row)
        print(json.dumps({"name": row["name"], "median_seconds": row["median_seconds"], "success": True}), file=log_stream, flush=True)

    report = {
        "name": name,
        "input_sha256": hashlib.sha256(data).hexdigest(),
        "python": platform.python_version(),
        "repeats": repeats,
        "cases": rows,
        "all_completed": len(rows) == len(cases),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(sys.modules["wormlab.planning"].__file__).parent.glob("*.py")},
    }
    target_json = out_dir if out_dir.suffix == ".json" else out_dir / (name + ".json")
    target_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _run_planning_subcommand(args: argparse.Namespace) -> int:
    return run_planning_benchmark(
        capture=args.capture,
        source=args.source,
        name=args.name,
        repeats=args.repeats,
        out=args.out,
        as_json=bool(getattr(args, "json", False)),
    )


def planning_main(argv: list[str] | None = None) -> int:
    parser = build_planning_parser(
        prog="tools/benchmark_planning.py" if (sys.argv and sys.argv[0].endswith("benchmark_planning.py")) else None
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    return _run_planning_subcommand(args)


# ---------------------------------------------------------------------------
# 8. 整星多任务基准 (benchmark)
# ---------------------------------------------------------------------------

def build_benchmark_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN} benchmark",
        description=tr("四型占位卫星 13 用例并行基准评测及末态静止校核。结束时航天器姿态角速度必须小于 0.05°/s 方为通过。"),
    )
    parser.add_argument("--list", action="store_true", help=tr("快速打印全部 13 个基准用例清单与说明后退出（无需启动仿真）"))
    parser.add_argument("--only", help=tr("只跑名称以此开头的用例（如 patrol、walk、replace_module、deploy）"))
    parser.add_argument("--workers", type=int, default=3, help=tr("同时运行的进程数（默认 3）"))
    parser.add_argument("--json", action="store_true", help=tr("进度输出至 stderr，stdout 仅输出纯净 JSON"))
    parser.add_argument("--out", help=tr("报告输出目录（默认 outputs/benchmark）"))
    return parser


def print_benchmark_list() -> None:
    lines = [
        f"WormLab 卫星整星多任务评测基准用例清单 (共 {len(BENCHMARK_CASES)} 个用例)：",
        "=" * 118,
        f"{'用例 ID':<38} {'卫星资产':<16} {'任务模板':<20} {'注入故障':<24} {'预期判定'}",
        "-" * 118,
    ]
    for cid, asset, task, _desc, faults, expected in BENCHMARK_CASES:
        lines.append(f"{cid:<38} {asset:<16} {task:<20} {faults:<24} {expected}")
    lines.extend([
        "-" * 118,
        "说明与硬性判据：",
        f"  1. 末态静止判据 (动量守恒)：所有用例结束时航天器角速度须低于 {REST_DEG_S}°/s (REST_DEG_S)，残留转速超标直接判失败。",
        "  2. 故障注入与容错：失效锚点仅允许产生一次 hold 并触发绕路；太阳翼重度卡滞 (4.8 N·m) 预期安全停机保护并报告“无法推动”。",
        "  3. 过滤运行示例：",
        "     python -m wormlab.cli eval benchmark --only patrol",
        "     python -m wormlab.cli eval benchmark --only deploy --workers 2",
        "=" * 118,
    ])
    print("\n".join(lines))


def run_benchmark_cmd(
    only: str | None = None,
    workers: int = 3,
    out: Path | str | None = None,
    *,
    as_json: bool = False,
) -> int:
    if workers < 1:
        print(tr("错误：--workers 须不小于 1"), file=sys.stderr)
        return 2

    from wormlab.benchmark import run

    rows = run(only=only, workers=workers, out=out)
    log_stream = sys.stderr if as_json else sys.stdout
    for row in rows:
        sim_sec = str(row.get("sim_seconds", "-"))
        status = "完成" if row.get("success") else "停下：" + str(row.get("failure"))[:50]
        print(f"{'通过' if row['passed'] else '未过'}  {row['case']:40s} {sim_sec:>7} s  {status}", file=log_stream, flush=True)
    passed_count = sum(row["passed"] for row in rows)
    total_count = len(rows)
    if out is None:
        report_hint = "outputs/benchmark/report.md"
    else:
        target = Path(out)
        report_hint = str(target.with_suffix(".md") if target.suffix == ".json" else target / "report.md")
    print(f"{passed_count} / {total_count} 符合预期；报告在 {report_hint}", file=log_stream)
    if as_json:
        print(json.dumps({"passed": passed_count, "total": total_count, "cases": rows}, ensure_ascii=False, indent=2))
    return 0 if all(row["passed"] for row in rows) else 1


def _run_benchmark_subcommand(args: argparse.Namespace) -> int:
    if getattr(args, "list", False):
        print_benchmark_list()
        return 0
    return run_benchmark_cmd(
        only=args.only,
        workers=args.workers,
        out=getattr(args, "out", None),
        as_json=bool(getattr(args, "json", False)),
    )


def benchmark_main(argv: list[str] | None = None) -> int:
    parser = build_benchmark_parser(
        prog="tools/run_benchmark.py" if (sys.argv and sys.argv[0].endswith("run_benchmark.py")) else None
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    return _run_benchmark_subcommand(args)


# ---------------------------------------------------------------------------
# 顶层统一参数解析与路由入口
# ---------------------------------------------------------------------------

def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN}",
        description=tr("WormLab 统一评测与基准领域命令行入口（策略评测、专项技能评测、规划耗时基准与卫星多任务基准）。"),
    )
    subparsers = parser.add_subparsers(dest="subcommand", metavar="<command>", help=tr("评测子命令"))

    sub_parsers = [
        ("policy", build_policy_parser(prog=f"python -m wormlab.cli {DOMAIN} policy")),
        ("assist", build_assist_parser(prog=f"python -m wormlab.cli {DOMAIN} assist")),
        ("observe", build_observe_parser(prog=f"python -m wormlab.cli {DOMAIN} observe")),
        ("grasp", build_grasp_parser(prog=f"python -m wormlab.cli {DOMAIN} grasp")),
        ("insert", build_insert_parser(prog=f"python -m wormlab.cli {DOMAIN} insert")),
        ("wing", build_wing_parser(prog=f"python -m wormlab.cli {DOMAIN} wing")),
        ("planning", build_planning_parser(prog=f"python -m wormlab.cli {DOMAIN} planning")),
        ("benchmark", build_benchmark_parser(prog=f"python -m wormlab.cli {DOMAIN} benchmark")),
    ]

    for name, sub in sub_parsers:
        subparsers.add_parser(
            name,
            parents=[sub],
            conflict_handler="resolve",
            help=sub.description.split("。")[0].split(". ")[0] if sub.description else None,
            description=sub.description,
        )

    return parser


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()

    if not args_list or args_list[0] in ("-h", "--help"):
        parser.print_help()
        return 0

    subcommand = args_list[0]
    dispatch = {
        "policy": (build_policy_parser(), _run_policy_subcommand),
        "assist": (build_assist_parser(), _run_assist_subcommand),
        "observe": (build_observe_parser(), _run_observe_subcommand),
        "grasp": (build_grasp_parser(), _run_grasp_subcommand),
        "insert": (build_insert_parser(), _run_insert_subcommand),
        "wing": (build_wing_parser(), _run_wing_subcommand),
        "planning": (build_planning_parser(), _run_planning_subcommand),
        "benchmark": (build_benchmark_parser(), _run_benchmark_subcommand),
    }

    if subcommand in dispatch:
        sub_parser, handler = dispatch[subcommand]
        sub_args = args_list[1:]
        try:
            parsed = sub_parser.parse_args(sub_args)
        except SystemExit as exc:
            return 0 if exc.code is None else int(exc.code)
        return handler(parsed)

    try:
        parsed = parser.parse_args(args_list)
    except SystemExit as exc:
        return 0 if exc.code is None else int(exc.code)

    sub = getattr(parsed, "subcommand", None)
    if not sub or sub not in dispatch:
        print(tr("错误：未知评测子命令 '{subcommand}'。运行 'python -m wormlab.cli eval --help' 查看可用子命令。", subcommand=subcommand), file=sys.stderr)
        return 2

    _, handler = dispatch[sub]
    return handler(parsed)


if __name__ == "__main__":
    raise SystemExit(main())
