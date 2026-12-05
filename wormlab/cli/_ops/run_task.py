"""Carry a task out without a window and print what became of each step.

    ./.venv/bin/python tools/run_task.py tasks/取回展示牌.json --scene scenes/03_transition.json
    ./.venv/bin/python tools/run_task.py "走到 地面 3，然后走到 地面 1" --scene scenes/01_ground.json

The first argument is a task file, or a sentence taken apart by the fixed rules.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from wormlab.cli import ROOT
from wormlab.i18n import tr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task", help=tr("任务文件，或一句话"))
    parser.add_argument("--scene", default=str(ROOT / "scenes" / "01_ground.json"), help=tr("场景文件，或资产的文件夹"))
    parser.add_argument("--robot", default="default", help=tr("机器人型号 ID 或配置路径（默认 default）"))
    parser.add_argument(
        "--faults",
        default="[]",
        help=tr('注入的故障，JSON 列表，例如 \'[{"kind":"wing_stuck","wing":"w1","at_deg":35,"torque_nm":0.6}]\''),
    )
    parser.add_argument("--out", help=tr("结果保存路径 (JSON)"))
    args = parser.parse_args(argv)

    from wormlab import catalog
    from wormlab.anchor_layout import resolve_robot_config
    from wormlab.controller import Controller
    from wormlab.scenarios import SceneSpec, load_scene
    from wormlab.skills import Runner
    from wormlab.tasks import Task, decompose, load_task

    cfg = resolve_robot_config(args.robot)
    scene = load_scene(args.scene, config=cfg)
    scene.faults = json.loads(args.faults)
    prepared = catalog.stand_if_needed(SceneSpec.from_dict(scene.to_dict()), cfg)
    c = Controller(config=cfg, scene=prepared)
    task = load_task(args.task) if Path(args.task).suffix == ".json" else Task(name=args.task, steps=decompose(args.task, c.scene))
    runner = Runner(c, task)
    started = time.perf_counter()
    runner.start()
    runner.run()
    shown = ("skill_started", "skill_completed", "skill_failed", "skill_retry", "skill_skipped", "task_failed", "task_completed")
    for event in c.events:
        if event["kind"] in shown:
            print(
                f"{event['sim_time_s']:8.2f}s  {'  ' * (event.get('depth', 1) - 1)}{event['kind']}  "
                + json.dumps({k: v for k, v in event.items() if k not in ("sim_time_s", "kind", "depth", "params")}, ensure_ascii=False)
            )
    out_dict = {
        "task": task.args.get("name"),
        "success": runner.failure is None,
        "failure": runner.failure,
        "outcomes": task.outcomes,
        "legs": len(runner.completed_legs),
        "support_anchor": c.anchor_ids[c.support],
        "sim_seconds": round(c.time, 2),
        "wall_seconds": round(time.perf_counter() - started, 2),
    }
    if getattr(args, "out", None):
        Path(args.out).write_text(json.dumps(out_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out_dict, ensure_ascii=False, indent=2))
    return 0 if runner.failure is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
