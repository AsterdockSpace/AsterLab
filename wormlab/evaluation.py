"""Trying a policy on the first task, and the planner beside it.

One attempt is one setting, drawn from a seed as a demonstration's is: the
robot stands ready, the policy or the planner is asked to dock the free end
to the anchor, and what comes of it is measured. The planner is the
baseline: the same settings, the same measures.

The measures are fixed here and are the same whoever drives:

- whether the support was handed over to the anchor, within the time allowed;
- how far the end was from the mating pose when the lock was asked for;
- how long it took, in simulated time;
- how many actions the controller's checks refused, and how many times a
  person took over;
- how long the policy took to answer.

Which settings a policy is tried on is decided before it is tried: the test
part of a set, which it was not trained on, or a range of seeds.

The attempts are of several kinds, reported apart: the task as it was
demonstrated with the anchor in places not seen; the same on a surface not
seen; and with the other end holding. What each kind is, is laid down in
``CATEGORIES`` and does not follow what a model happens to manage.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

for _blas_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_env, "1")

SCHEMA = "wormlab.evaluation/1"
#: Who drives when no policy is named.
PLANNER = "planner"
#: The kinds of attempt: on which built-in scene the setting is made, which end holds, and what else is varied beyond a demonstration's
#: ranges. The first three are the benchmark as it was first laid down (the wall is in the training mix since funnel-2.3, so its name is
#: older than what it tests); the last two were added with the second version and do not change the first three.
CATEGORIES = {
    "new_position": {"about": "已见技能的新位置", "base": "01_ground", "support": "A"},
    "unseen_scene": {"about": "墙面场景", "base": "02_wall", "support": "A"},
    "support_b": {"about": "B 端支撑", "base": "01_ground", "support": "B"},
    "unseen_base": {"about": "训练未见的场景（地面折返墙面）", "base": "07_floor_wall_return", "support": "A"},
    "tag_lost": {"about": "二维码读数成段丢失（四分之一的半秒时段读不到，画面照常）", "base": "01_ground", "support": "A", "ranges": {"tag_lost": .25}},
}
#: Which version of the benchmark the categories make up.
BENCHMARK = 2
#: The exam (``exporting.EXAM_SEEDS``) is never mined; attempts recorded to go back into are tried in these instead.
PRACTICE_SEEDS = range(6000, 6200)

ROOT = Path(__file__).resolve().parent.parent


def __getattr__(name: str) -> Any:
    if name in ("INSTRUCTIONS", "RANGES", "TASK", "prepare", "recording", "setting"):
        from . import demonstrations

        return getattr(demonstrations, name)
    if name in ("Runner", "make"):
        from . import skills

        return getattr(skills, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def seeds_of(manifest, part="test"):
    """The seeds of the episodes in one part of a set: the settings a policy trained on the rest has not seen."""
    listed = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if listed.get("kind") != "dataset":
        raise ValueError("这不是数据集清单")
    seeds = [item["seed"] for item in listed["episodes"] if item["part"] == part]
    if not seeds or any(seed is None for seed in seeds):
        raise ValueError(f"清单的 {part} 部分没有带种子的片段")
    return sorted(seeds)


def attempt(seed, policy=None, *, privileged=False, assist=False, budget_s=180., work=None, category="new_position", record=None, robot=None):
    """One attempt of a kind in the setting of a seed, by a policy or, with none named, by the planner. Returns its measures.

    With ``record`` the attempt is kept as an episode there, like a demonstration: what the policy did, what was refused, and where a person took over, sample by sample.
    """
    if category not in CATEGORIES:
        raise ValueError("没有这一类测试：" + str(category))

    import numpy as np
    from . import config as _cfg
    from .demonstrations import INSTRUCTIONS, prepare, recording, setting
    from .skills import Runner, make

    kind = CATEGORIES[category]
    work = Path(work) if work else _cfg.ROOT / "outputs" / "evaluation" / ".stage" / f"{category}_{seed}_{os.getpid()}"
    c, view, target, variation, reached = prepare(seed, work, kind.get("ranges"), base=kind["base"], support=kind["support"], robot=robot)
    c.set_assist(assist)
    started = c.time
    first = len(c.events)
    recorder, sample = recording(c, view, record, INSTRUCTIONS[kind["support"]], operator=policy or PLANNER) if record else (None, None)
    skill = (
        make("dock", {"anchor": target})
        if policy is None
        else make(
            "follow_policy",
            {
                "policy": policy,
                "anchor": target,
                "instruction": INSTRUCTIONS[kind["support"]],
                "budget_s": float(budget_s),
                "privileged": bool(privileged),
            },
        )
    )
    runner = Runner(c, skill)
    asked = {}

    def watch():
        # How the end stood to the mating pose the last time before the lock was asked for.
        if c.phase != "TRANSFER" and c.anchor_ids[c.support] != target:
            status = c.docking_status(target)
            asked.update(position_error_m=status["position_error_m"], orientation_error_deg=float(np.rad2deg(status["orientation_error_rad"])))

    def each():
        watch()
        if sample:
            sample()

    runner.start()
    watch()
    if sample:
        sample(True)
    runner.run(each=each, sim_s=budget_s + 120)
    events = c.events[first:]
    if sample:
        sample(True)
    view.close()
    handed = c.anchor_ids[c.support] == target
    report = getattr(skill, "report", None) or {}
    locked = any(event["kind"] == "intent" and event.get("intent") == "Transfer" and event.get("accepted") for event in events) or handed
    row = {
        "seed": int(seed),
        "category": category,
        "driver": PLANNER if policy is None else c.intent_source or policy,
        "success": bool(handed and runner.failure is None),
        "handover": bool(handed),
        "lock_asked": bool(locked),
        "sim_seconds": round(float(c.time - started), 2),
        "position_error_mm": round(asked["position_error_m"] * 1000, 3) if locked and asked else None,
        "orientation_error_deg": round(asked["orientation_error_deg"], 3) if locked and asked else None,
        "refused": int(report.get("refused", 0)),
        "transfer_refused": int(report.get("transfer_refused", 0)),
        "takeovers": sum(event["kind"] == "takeover_started" for event in events),
        "holds": [event["reason"] for event in events if event["kind"] == "hold"],
        "queries": int(report.get("queries", 0)),
        "actions": int(report.get("actions", 0)),
        "latency_ms": None
        if not report.get("latency_s")
        else {
            "mean": round(float(np.mean(report["latency_s"])) * 1000, 2),
            "max": round(float(np.max(report["latency_s"])) * 1000, 2),
        },
        "failure": runner.failure,
        "target_position_m": c.scene.anchor(target).pose[:3, 3].round(4).tolist(),
        "assist": bool(assist),
    }
    if recorder:
        recorder.metadata.update(
            operator=row["driver"],
            demonstration=setting(target, variation, reached, row["driver"], kind["base"], kind["support"], runner.failure, robot),
            evaluation={
                "schema": SCHEMA,
                "category": category,
                "policy": policy or PLANNER,
                "privileged": bool(privileged),
                "assist": bool(assist),
                "measures": dict(row),
            },
        )
        row["episode"] = str(recorder.close(events, outcome="success" if row["success"] else "failure"))
    return row


def summarise(rows):
    """What a series of attempts amounts to."""
    import numpy as np

    done = [row for row in rows if row["success"]]
    mean = lambda key, among: None if not among else round(float(np.mean([row[key] for row in among])), 3)
    answered = [row["latency_ms"] for row in rows if row["latency_ms"]]
    return {
        "attempts": len(rows),
        "succeeded": len(done),
        "success_rate": round(len(done) / len(rows), 3) if rows else None,
        "handovers": sum(row["handover"] for row in rows),
        "mean_sim_seconds_when_succeeded": mean("sim_seconds", done),
        "mean_position_error_mm": mean("position_error_mm", [row for row in rows if row["position_error_mm"] is not None]),
        "mean_orientation_error_deg": mean("orientation_error_deg", [row for row in rows if row["orientation_error_deg"] is not None]),
        "refused": sum(row["refused"] for row in rows),
        "takeovers": sum(row["takeovers"] for row in rows),
        "held": sum(bool(row["holds"]) for row in rows),
        "latency_ms": None
        if not answered
        else {
            "mean": round(float(np.mean([item["mean"] for item in answered])), 2),
            "max": round(float(np.max([item["max"] for item in answered])), 2),
        },
    }


def _can_parallelize_policy(policy: Any) -> bool:
    """Return True when ``policy`` can be reconstructed identically inside spawned worker processes."""
    if policy is None:
        return True
    if not isinstance(policy, str):
        return False
    if policy.startswith(("http://", "https://")):
        return True
    if policy.startswith("local:"):
        from . import policies as _policies  # noqa: F401
        from .policy import LOCAL

        maker = LOCAL.get(policy[6:])
        return maker is not None and getattr(maker, "__module__", "") == "wormlab.policies"
    return False


def _run_attempt_job(spec: dict[str, Any]) -> dict[str, Any]:
    for _blas_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_blas_env, "1")
    return attempt(
        spec["seed"],
        spec["policy"],
        privileged=spec["privileged"],
        assist=spec["assist"],
        budget_s=spec["budget_s"],
        work=spec["work"],
        category=spec["category"],
        record=spec["record"],
        robot=spec.get("robot"),
    )


def evaluate(
    seeds,
    policy=None,
    *,
    privileged=False,
    assist=False,
    budget_s=180.,
    baseline=True,
    said=None,
    category="new_position",
    record=None,
    workers: int = 1,
    robot=None,
):
    """Try a policy, and the planner beside it, in the settings of these seeds, all of one kind. Returns the report.

    With ``record`` every attempt of the one tried (not the planner's beside it) is kept as an episode in that directory.
    ``robot`` names the model of robot to try it on, as the demonstrations do; the report says which, and how many worked at once.
    When ``workers > 1`` and ``policy`` is serializable across processes (``None``, ``"local:<builtin>"``, or ``"http(s)://..."``),
    attempts are evaluated in parallel via a ``spawn`` process pool and reassembled in exact seed order.
    """
    if workers < 1:
        raise ValueError("workers 须不小于 1")
    if category not in CATEGORIES:
        raise ValueError("没有这一类测试：" + str(category))

    from .demonstrations import RANGES, TASK, _robot_config_sha256

    seed_list = [int(seed) for seed in seeds]
    run_baseline = bool(baseline and policy is not None)
    total_jobs = len(seed_list) * (2 if run_baseline else 1)

    if workers > 1 and total_jobs > 1 and _can_parallelize_policy(policy):
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing as mp

        with tempfile.TemporaryDirectory(prefix="wormlab_eval_") as stage_root:
            stage_base = Path(stage_root)
            specs: list[dict[str, Any]] = []
            for seed in seed_list:
                specs.append(
                    {
                        "seed": seed,
                        "policy": policy,
                        "privileged": bool(privileged),
                        "assist": bool(assist),
                        "budget_s": float(budget_s),
                        "work": str(stage_base / f"tried_{category}_{seed}"),
                        "category": category,
                        "record": str(Path(record) / f"{TASK['id']}_{category}_{seed:05d}") if record else None,
                        "robot": robot,
                    }
                )
            if run_baseline:
                for seed in seed_list:
                    specs.append(
                        {
                            "seed": seed,
                            "policy": None,
                            "privileged": False,
                            "assist": False,
                            "budget_s": float(budget_s),
                            "work": str(stage_base / f"base_{category}_{seed}"),
                            "category": category,
                            "record": None,
                            "robot": robot,
                        }
                    )

            completed: dict[int, dict[str, Any]] = {}
            next_idx = 0
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=min(int(workers), len(specs)), mp_context=ctx) as pool:
                future_map = {pool.submit(_run_attempt_job, spec): idx for idx, spec in enumerate(specs)}
                for future in as_completed(future_map):
                    idx = future_map[future]
                    completed[idx] = future.result()
                    while next_idx in completed:
                        if said:
                            said(completed[next_idx])
                        next_idx += 1

            n = len(seed_list)
            tried = [completed[i] for i in range(n)]
            beside = [completed[n + i] for i in range(n)] if run_baseline else []
    else:
        tried = []
        beside = []
        for seed in seed_list:
            row = attempt(
                seed,
                policy,
                privileged=privileged,
                assist=assist,
                budget_s=budget_s,
                category=category,
                record=Path(record) / f"{TASK['id']}_{category}_{seed:05d}" if record else None,
                robot=robot,
            )
            tried.append(row)
            if said:
                said(row)
        if run_baseline:
            for seed in seed_list:
                row = attempt(seed, None, budget_s=budget_s, category=category, robot=robot)
                beside.append(row)
                if said:
                    said(row)

    return {
        "schema": SCHEMA,
        "task": TASK,
        "category": {"id": category, **CATEGORIES[category]},
        "robot": robot or "default",
        "robot_config_sha256": _robot_config_sha256(robot),
        "workers": int(workers),
        "policy": policy or PLANNER,
        "privileged": bool(privileged),
        "assist": bool(assist),
        "budget_s": float(budget_s),
        "seeds": seed_list,
        "ranges_status": RANGES["status"],
        "summary": summarise(tried),
        "baseline": summarise(beside) if beside else None,
        "attempts": tried,
        "baseline_attempts": beside,
    }
