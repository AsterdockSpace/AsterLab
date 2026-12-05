"""A fixed set of scenes, tasks and faults, run the same way every time.

Each case puts the robot on a spacecraft, puts in the faults it names, makes
a task from a template, and carries it out with nobody at the controls. A
case passes when it ends as it is expected to: most are expected to succeed,
and one is expected to stop and say why. The report gives what was measured
on the way, and lists every figure in the assets and the settings that is a
placeholder, so that nothing here is read as more than it is.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SATELLITES = ROOT / "assets" / "satellites"
#: How slowly the spacecraft must be turning at the end of a case for it to count as at rest, °/s.
REST_DEG_S = .05

#: name, asset, what to do, faults, and how it is expected to end: "done", or the words its failure begins with.
CASES = (
    ("walk_leo_flat", "leo_flat", ("route",), (), "done"),
    ("walk_geo_box", "geo_box", ("route",), (), "done"),
    ("walk_ir_scope", "ir_scope", ("route",), (), "done"),
    ("walk_compute_large", "compute_large", ("route",), (), "done"),
    ("walk_geo_box_anchor_failed", "geo_box", ("walk", "a3"), ({"kind": "anchor_failed", "anchor": "a2"},), "done"),
    ("patrol_leo_flat", "leo_flat", ("patrol",), (), "done"),
    ("patrol_leo_flat_cell_damage", "leo_flat", ("patrol",), ({"kind": "cell_damage", "id": "d1", "point": [.5, .3, 0], "normal": [0, 0, 1]},), "done"),
    ("patrol_geo_box_anchor_failed", "geo_box", ("patrol", ["a3", "a9", "a7"]), ({"kind": "anchor_failed", "anchor": "a2"},), "done"),
    ("replace_module_leo_flat", "leo_flat", ("replace_module",), (), "done"),
    ("replace_module_leo_flat_module_fault", "leo_flat", ("replace_module",), ({"kind": "module_fault", "object": "m1"},), "done"),
    ("deploy_leo_flat", "leo_flat", ("assist_deployment",), (), "done"),
    ("deploy_leo_flat_wing_stuck", "leo_flat", ("assist_deployment",), ({"kind": "wing_stuck", "wing": "w1", "at_deg": 35, "torque_nm": .6},), "done"),
    ("deploy_leo_flat_wing_jammed", "leo_flat", ("assist_deployment",), ({"kind": "wing_stuck", "wing": "w1", "at_deg": 35, "torque_nm": 4.8},), "无法推动"),
)


def __getattr__(name: str) -> Any:
    if name in ("templates", "tooling"):
        import importlib

        return importlib.import_module(f".{name}", __package__)
    if name == "load_asset":
        from .assets import load_asset

        return load_asset
    if name == "RobotConfig":
        from .config import RobotConfig

        return RobotConfig
    if name == "Controller":
        from .controller import Controller

        return Controller
    if name in ("SceneSpec", "load_scene"):
        from . import scenarios

        return getattr(scenarios, name)
    if name == "Runner":
        from .skills import Runner

        return Runner
    if name == "Task":
        from .tasks import Task

        return Task
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _plan(scene, what):
    from . import templates

    kind = what[0]
    if kind == "route":
        return {"name": "沿路线行走", "steps": [{"skill": "demonstrate", "params": {"loop": False}}]}
    if kind == "walk":
        return {"name": "行走", "steps": [{"skill": "walk", "params": {"to": what[1]}, "retries": 1}]}
    if kind == "patrol":
        return templates.patrol(scene, *what[1:])
    return templates.TEMPLATES[kind](scene)


def run_case(name):
    """Carry one case out and measure it."""
    import numpy as np
    from . import config as _cfg
    from .controller import Controller
    from .scenarios import SceneSpec, load_scene
    from .skills import Runner
    from .tasks import Task

    satellites = _cfg.ROOT / "assets" / "satellites"
    _, asset, what, faults, expected = next(case for case in CASES if case[0] == name)
    scene = SceneSpec.from_dict({**load_scene(satellites / asset).to_dict(), "faults": list(faults)})
    row = {"case": name, "asset": asset, "task": what[0], "faults": [fault["kind"] for fault in faults], "expected": expected}
    started = time.perf_counter()
    try:
        plan = _plan(scene, what)
        c = Controller(scene=scene)
        task = Task(**plan)
        runner = Runner(c, task)
        runner.start()
        runner.run()
        events = c.events
        failure = runner.failure
        row.update(
            steps=[step["skill"] for step in plan["steps"]],
            outcomes=[outcome["outcome"] for outcome in task.outcomes],
            success=failure is None,
            failure=failure,
            sim_seconds=round(float(c.time), 1),
            legs=len(runner.completed_legs),
            holds=[event["reason"] for event in events if event["kind"] == "hold"],
            retries=sum(event["kind"] == "skill_retry" for event in events),
            skipped=sum(event["kind"] == "skill_skipped" for event in events),
            peak_contact_force_n=max((leg.get("peak_force_n", 0.) for leg in runner.completed_legs), default=0.),
            host_turn_deg=float(np.rad2deg(np.linalg.norm(c.host_offset()))),
            host_rate_deg_s=float(np.rad2deg(np.linalg.norm(c.snapshot()["host"]["angular_velocity_rad_s"]))),
            anchors_failed=sorted(c.bad_anchors),
            findings=sorted({found for event in events if event["kind"] == "observed" for found in event.get("findings", [])}),
            observed=sum(event["kind"] == "observed" for event in events),
            wings={wing["id"]: c.wing_status(wing["id"])["latched"] for wing in scene.wings},
            modules={item["id"]: item["slot"] for item in c.scene.objects},
            tools=c.tools,
            final_anchor=c.anchor_ids[c.support],
        )
        # An anchor that fails holds the robot once, and that is how it is found: nothing else may.
        allowed = sum(fault["kind"] == "anchor_failed" for fault in faults)
        unexpected = [reason for reason in row["holds"] if "夹紧失败" not in reason]
        # With everything at rest again the spacecraft must be at rest too: if it is left turning, something pushed it that is not there.
        row["at_rest"] = row["host_rate_deg_s"] < REST_DEG_S
        row["passed"] = bool(failure is None if expected == "done" else failure is not None and expected in failure) and not unexpected and len(row["holds"]) <= allowed and row["at_rest"]
    except Exception as failure:
        row.update(success=False, failure=str(failure), passed=False)
    row["wall_seconds"] = round(time.perf_counter() - started, 1)
    return row


def placeholders():
    """Every figure the benchmark rests on that is a placeholder, by where it is kept."""
    from . import config as _cfg, tooling
    from .assets import load_asset
    from .config import RobotConfig

    satellites = _cfg.ROOT / "assets" / "satellites"
    listed = []
    for asset in sorted({case[1] for case in CASES}):
        loaded = load_asset(satellites / asset)
        for part in ("shape", "mass", "interfaces", "moving"):
            if loaded[part]["status"] == "placeholder":
                listed.append({
                    "where": f"assets/satellites/{asset}/{part}.json",
                    "what": {"shape": "外形", "mass": "质量特性", "interfaces": "锚点与接口", "moving": "活动部件"}[part],
                    "source": loaded[part]["source"],
                })
    for key, value in RobotConfig().raw.items():
        if isinstance(value, dict) and str(value.get("status", "")).startswith("placeholder"):
            listed.append({"where": f"config/robot.json: {key}", "what": "判据与设置", "source": value["status"]})
    catalogue = tooling.catalogue()
    for name, tool in catalogue["tools"].items():
        if tool.get("status") == "placeholder":
            listed.append({"where": f"config/tools.json: {name}", "what": "作业部 " + tool["title"], "source": "演示用占位"})
    return listed


def report(rows):
    """The measurements as a document: what passed, what each case did, and what is a placeholder."""
    passed = sum(row["passed"] for row in rows)
    lines = [
        "# WormLab 评测基准报告",
        "",
        f"共 {len(rows)} 个用例，{passed} 个符合预期。仿真总时长 {sum(row.get('sim_seconds', 0) for row in rows):.0f} s，实际用时 {sum(row['wall_seconds'] for row in rows):.0f} s。",
        "",
        "所有用例都在占位资产上运行，判据数值也都是占位。这份报告说明流程和接口是通的，不说明任何真实航天器上的性能。",
        "",
        "| 用例 | 资产 | 任务 | 注入的故障 | 预期 | 结果 | 仿真 s | 重试 | 跳过 | 接触力峰值 N | 基座偏转 ° |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        ended = "完成" if row.get("success") else "停下：" + str(row.get("failure"))[:40]
        lines.append(
            f"| `{row['case']}` | {row['asset']} | {row['task']} | {'、'.join(row['faults']) or '无'} | {'完成' if row['expected'] == 'done' else '停下并说明：' + row['expected']} | "
            f"{'✓' if row['passed'] else '✗'} {ended} | {row.get('sim_seconds', '-')} | {row.get('retries', '-')} | {row.get('skipped', '-')} | {row.get('peak_contact_force_n', 0):.1f} | {row.get('host_turn_deg', 0):.3f} |"
        )
    lines += ["", "## 各用例里发生了什么", ""]
    for row in rows:
        notes = []
        if row.get("anchors_failed"):
            notes.append("判为失效并绕开的锚点：" + "、".join(row["anchors_failed"]))
        if row.get("findings"):
            notes.append("巡检看到的损伤：" + "、".join(row["findings"]))
        if row.get("observed"):
            notes.append(f"抵近观察 {row['observed']} 次")
        if row.get("wings"):
            notes.append("太阳翼锁定：" + "、".join(f"{name} {'是' if latched else '否'}" for name, latched in row["wings"].items()))
        if row.get("modules") and row["task"] == "replace_module":
            notes.append("模块所在槽位：" + "、".join(f"{name} 在 {slot}" for name, slot in row["modules"].items()))
        if row.get("holds"):
            notes.append("进入保持：" + "；".join(row["holds"]))
        if "at_rest" in row and not row["at_rest"]:
            notes.append(f"结束时基座还在以 {row['host_rate_deg_s']:.2f}°/s 转动，不符合动量守恒")
        if not row.get("success"):
            notes.append("停下的原因：" + str(row.get("failure")))
        lines.append(f"- `{row['case']}`：" + ("；".join(notes) if notes else "按计划完成") + "。")
    lines += ["", "## 占位参数", "", "下面这些数据和设置都是占位，结果随它们而变。", "", "| 位置 | 内容 | 说明 |", "| --- | --- | --- |"]
    lines += [f"| `{item['where']}` | {item['what']} | {item['source']} |" for item in placeholders()]
    return "\n".join(lines) + "\n"


def run(only=None, workers=3, out: Path | str | None = None):
    """Run the cases, all or those whose names begin with ``only``, and write the report. Returns the rows.

    When ``out`` is provided, writes ``report.json`` and ``report.md`` directly to
    ``out`` (or ``<stem>.json`` / ``<stem>.md`` when ``out`` ends with ``.json``)
    without touching the shared default ``outputs/benchmark/`` directory.
    """
    from . import config as _cfg

    names = [case[0] for case in CASES if only is None or case[0].startswith(only)]
    if workers > 1 and len(names) > 1:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing

        with ProcessPoolExecutor(max_workers=min(workers, len(names)), mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = list(pool.map(run_case, names))
    else:
        rows = [run_case(name) for name in names]

    if out is None:
        out_dir = _cfg.ROOT / "outputs" / "benchmark"
        json_file = out_dir / "report.json"
        md_file = out_dir / "report.md"
    else:
        target = Path(out)
        if not target.is_absolute():
            target = _cfg.ROOT / target
        if target.suffix == ".json":
            json_file = target
            md_file = target.with_suffix(".md")
        else:
            json_file = target / "report.json"
            md_file = target / "report.md"

    json_file.parent.mkdir(parents=True, exist_ok=True)
    json_file.write_text(
        json.dumps({"passed": sum(row["passed"] for row in rows), "cases": rows, "placeholders": placeholders()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_file.write_text(report(rows), encoding="utf-8")
    return rows


run_benchmark = run
