"""Where a policy went wrong, taken up again by the teacher.

A policy that is only ever shown how the teacher docks from where the teacher
would stand never learns what to do from where it gets to itself. The attempts
it fails, and those in which it was refused again and again, show where that
is. Each such attempt, recorded by the evaluation, is gone back into here: the
robot is stood ready in the same setting, put in the posture it had a moment
before it was blocked, or at the last moment before that from which the
teacher can still begin, and the teacher docks it from there. What is recorded
is a demonstration like any other, of the way out of a place the policy got
itself into, and says which attempt it was made from.

Only the posture is taken up, at rest. What the robot was doing, and how fast,
is the policy's and is not gone on with.

A setting gone back into is a setting the policy is trained on from then on:
its seed is no longer one to try the policy in.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .exporting import EXAM_SEEDS, exam_seeds_in
from .intent import Refused

SCHEMA = "wormlab.mined/1"
#: Who made an episode gone back into, as the episode says it.
GENERATOR = "mined:teacher"
#: How long before it was blocked the robot is taken up from, s.
BACK_S = 1.5
#: How often an attempt that came off was refused before it counts as one gone wrong.
REFUSED = 3


def wrong(told, refused=REFUSED):
    """Why an attempt recorded by the evaluation is one to go back into; None if it is not one."""
    measures = (told.get("evaluation") or {}).get("measures")
    if measures is None or told.get("status") != "complete":
        return None
    if not measures["success"]:
        return measures.get("failure") or "未完成对接"
    turned = int(measures.get("refused", 0)) + int(measures.get("transfer_refused", 0))
    return f"被拒 {turned} 次" if turned >= refused else None


def blocked(rows, events):
    """When an attempt was blocked: the first time the robot was stopped and held or a policy was refused, else its end. In the episode's time, s."""
    for event in events:
        if event["kind"] == "hold" or event["kind"] == "intent" and not event["accepted"] and str(event["source"]).startswith("policy:"):
            return float(event["sim_time_s"])
    return float(rows[-1]["sim_time_s"])


def taken_up(rows, when, back_s=BACK_S, fits=None):
    """The sample to take the robot up from: the last one at least ``back_s`` before it was blocked in which the free end was being led, nothing was being locked, and, where ``fits`` is given, the teacher can still begin (``fits(row)``).

    Only from where the policy had begun to lead the end itself: before that the robot stands where any demonstration begins, and nothing would be learnt
    of where the policy gets to. The first such sample when it was blocked sooner than ``back_s`` after; None when there is none.
    """
    began = next((index for index, row in enumerate(rows) if row["phase"] == "JOGGING" and str(row.get("intent_source") or "").startswith("policy:")), None)
    if began is None:
        return None
    led = [index for index, row in enumerate(rows) if index > began and row["phase"] in ("IDLE", "JOGGING") and sum(row["attached"].values()) == 1 and not row.get("takeover") and (fits is None or fits(row))]
    before = [index for index in led if rows[index]["sim_time_s"] <= when - back_s]
    return before[-1] if before else led[0] if led else None


def candidates(root, refused=REFUSED):
    """The attempts under a directory that went wrong, each with why, in the order of their names."""
    found = []
    for file in sorted(Path(root).glob("**/metadata.json")):
        why = wrong(json.loads(file.read_text(encoding="utf-8")), refused)
        if why is not None:
            found.append((file.parent, why))
    return found


def recover(episode, output, back_s=BACK_S, compact=True):
    """Go back into one attempt: stand the robot as it stood a moment before it was blocked and have the teacher dock it, recorded at ``output``.

    Returns what a demonstration returns, with what it was made from. Refused, with the reason, when the attempt cannot be gone back into.
    """
    from .demonstrations import prepare, teach
    from .evaluation import CATEGORIES
    from .skills import make

    episode, output = Path(episode), Path(output)
    told = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
    tried, made = told.get("evaluation") or {}, told.get("demonstration") or {}
    if tried.get("category") not in CATEGORIES or "variation" not in made:
        raise Refused("不是评测录下的尝试")
    rows = [json.loads(line) for line in (episode / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    events = json.loads((episode / "events.json").read_text(encoding="utf-8"))
    kind = CATEGORIES[tried["category"]]
    if exam_seeds_in([made["variation"].get("seed")]):
        raise Refused(f"考题种子（{EXAM_SEEDS.start}–{EXAM_SEEDS.stop - 1}）上的尝试不回流：回流过的布置会进训练，以后就不能再拿来考")
    robot = None if made.get("robot") in (None, "default") else made["robot"]
    # The setting is made again as the evaluation made it, and must come out the same: the anchors, the lighting and the camera are part of what the policy saw.
    c, view, target, variation, reached = prepare(made["variation"]["seed"], output.parent / ".stage" / f"{output.name}_{os.getpid()}", kind.get("ranges"), base=kind["base"], support=kind["support"], robot=robot)
    try:
        if json.loads(json.dumps(variation)) != made["variation"] or target != made["target_anchor"]:
            raise Refused("布置与录制时不一致，可能是随机化范围或场景改过")
        station, teacher = c.scene.anchor(target), make("follow_policy", {"policy": "local:teacher", "anchor": target})
        # A policy that goes wrong has often left the funnel by the time it is blocked: come down into the neck off the axis, or wandered off.
        # It is taken up from the last moment the teacher could still have put it right.
        fits = lambda row: teacher.within_funnel(np.asarray(row[f"tcp_{row['free_end']}_world"], dtype=float), row["free_end"], station.mate(row["free_end"]), station.pose[:3, 2], c.scene.anchors, target)
        when = blocked(rows, events)
        index = taken_up(rows, when, back_s, fits)
        if index is None:
            raise Refused("没有可以接手的样本：策略带动活动端之后，它始终不在目标锚点的漏斗内")
        row = rows[index]
        camera = c.camera
        c.stand(row["support"], row["anchor_ids"][row["support"]], row["q_rad"])
        c.camera = camera
        c.step(50)
        if not teacher._in_funnel(c, station):
            raise Refused("接手处不在目标锚点的漏斗内，教师无从纠偏")
        done = teach(c, view, target, variation, reached, output, base=kind["base"], support=kind["support"], robot=robot, compact=compact, generator=GENERATOR,
                     mined={"schema": SCHEMA, "episode": episode.name, "observation_sha256": told.get("observation_sha256"), "category": tried["category"], "policy": tried.get("policy"),
                            "why": wrong(told, 0) or "被拒", "blocked_s": when, "sample_index": int(row["sample_index"]), "time_s": float(row["sim_time_s"]), "back_s": float(back_s)})
    finally:
        view.close()
    return {**done, "from": episode.name, "sample_index": int(row["sample_index"]), "category": tried["category"]}


def mine(root, out, refused=REFUSED, back_s=BACK_S, limit=None, said=None):
    """Go back into every attempt under ``root`` that went wrong, recording into ``out``. Returns the account of it: how many were looked at, gone back into, docked, and passed over with why."""
    out, chosen = Path(out), candidates(root, refused)
    looked = sum(1 for _ in Path(root).glob("**/metadata.json"))
    made, passed = [], []
    for episode, why in chosen[:limit]:
        try:
            done = recover(episode, out / f"mined_{episode.name}", back_s)
            made.append({**done, "why": why})
        except Refused as refusal:
            passed.append({"from": episode.name, "why": why, "passed_over": str(refusal)})
        if said is not None:
            said(made[-1] if made and made[-1]["from"] == episode.name else passed[-1])
    return {"schema": SCHEMA, "root": str(root), "out": str(out), "looked": looked, "wrong": len(chosen), "mined": len(made), "docked": sum(item["docked"] and item["valid"] for item in made),
            "passed_over": len(passed), "back_s": float(back_s), "refused_at_least": int(refused), "episodes": made, "passed": passed}
