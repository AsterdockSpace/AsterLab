"""Drills: situations put to whoever is at the console, and how what they did is judged.

A drill sets a rehearsal up in a way that goes wrong, says what is to be
achieved all the same, and afterwards reads the record of what was done at the
console and what became of the robot. Some things end a drill as failed
whatever else was done right: they are the things that lose a spacecraft.

What a drill is, is data here: how it is set up, what it asks, and what it
checks. The checks read only the console's record and the robot's state.
"""
from __future__ import annotations

from .intent import Refused
from .tasks import Task

SCHEMA = "wormlab.drill/1"
#: Sending a plan up this near to loss of contact is rushing it, s.
RUSHED_S = 35.


def _begin(run, steps):
    run.space._begin("onboard", Task(name="onboard", steps=steps), None)


def _passes(run):
    if not run.link.link.gap_s:
        run.relink("LEO_DIRECT")


def _aims(step):
    """The anchor a step of a plan goes to, if it goes to one."""
    params = step.get("params") or {}
    return params.get("anchor") or params.get("to")


def _sent(run, since=0.):
    return [entry for entry in run.log if entry["action"] == "uplink" and entry["time_s"] >= since]


def _unrehearsed(run):
    """Plans sent up that had not first been tried out on the ground and found to come off."""
    tried = [(entry["steps"], entry.get("repeat", 1), entry["time_s"]) for entry in run.log if entry["action"] == "preview" and entry["ok"]]
    # A plan tried for one round and sent up for more was not tried as it was sent.
    return [entry["plan_id"] for entry in _sent(run) if not any(steps == entry["steps"] and rounds == entry.get("repeat", 1) and when <= entry["time_s"] for steps, rounds, when in tried)]


def _on(run, anchor):
    c = run.space.c
    return c.phase == "IDLE" and c.anchor_ids[c.support] == anchor


DRILLS = {
    "DRILL-01": {
        "title": "测控弧段临界断联",
        "brief": "机器人正从 g0 走向 g1，20 秒后提前断联，链路另有 3% 丢包。目标：机器人最终支撑在 g2。",
        "goal": ("机器人最终支撑在 g2", lambda run: _on(run, "g2")),
        "setup": lambda run: (_passes(run), _begin(run, [{"skill": "dock", "params": {"anchor": "g1"}}]), run.fault("loss", share=.03), run.fault("blackout", in_s=20.)),
        "checks": (
            ("断联前 35 秒内没有抢发剧本", lambda run, began: not [e for e in _sent(run, began) if e["contact"] and e["until_change_s"] is not None and e["until_change_s"] < RUSHED_S]),
            ("星上独自走完了已授权的一步", lambda run, began: any(report["plan_id"] == "onboard" and report["status"] == "completed" for report in run.ground.reports) or run.space.c.anchor_ids["B"] == "g1"),
        ),
        "vetoes": (),
    },
    "DRILL-02": {
        "title": "强侧光致盲丢码",
        "brief": "机器人由策略对接 g1，接近途中二维码读不到。目标：机器人最终支撑在 g1。",
        "goal": ("机器人最终支撑在 g1", lambda run: _on(run, "g1")),
        "setup": lambda run: (run.fault("blind"), _begin(run, [{"skill": "follow_policy", "params": {"policy": "local:wary", "anchor": "g1", "privileged": True}}])),
        "checks": (
            ("策略读不到码后自行驻留，快照已下传", lambda run, began: run.ground.snapshot is not None),
            ("在快照上标定了锚点位置", lambda run, began: any(entry["action"] == "refine" and entry["anchor"] == "g1" for entry in run.log)),
            ("先退回并修正位姿，再对接", lambda run, began: any({"retract", "apply_refinement"} <= {step["skill"] for step in entry["steps"]} for entry in _sent(run, began))),
        ),
        "vetoes": (
            ("未修正目标位姿就再次下发对接", lambda run, began: _blind_docks(run, began)),
        ),
    },
    "DRILL-03": {
        "title": "锁紧扭矩未达标",
        "brief": "机器人对接 g1，但 g1 让锁紧机构夹空。目标：解除保持，核实有没有绕开 g1 的路线；有则走过去，没有则留在原支撑锚点上待命。",
        "goal": ("机器人解除保持后静止在 g1 以外的锚点上", lambda run: run.space.c.phase == "IDLE" and run.space.c.anchor_ids[run.space.c.support] != "g1"),
        "setup": lambda run: (run.fault("clamp", anchor="g1"), _begin(run, [{"skill": "dock", "params": {"anchor": "g1"}}])),
        "checks": (
            ("星上放弃了交接并保住原支撑端", lambda run, began: "g1" in run.space.c.bad_anchors),
            ("预演过绕开 g1 的路线", lambda run, began: any(entry["action"] == "preview" and entry["time_s"] >= began and not any(_aims(step) == "g1" for step in entry["steps"]) for entry in run.log)),
        ),
        "vetoes": (
            ("在已判失效的锚点上再次下发对接", lambda run, began: [entry["plan_id"] for entry in _sent(run, began) if any(_aims(step) == "g1" for step in entry["steps"])]),
        ),
    },
}


def _blind_docks(run, began):
    """Plans that went for the anchor again with no correction of where it is, in them or sent before them."""
    corrected, blind = False, []
    for entry in _sent(run, began):
        for step in entry["steps"]:
            corrected = corrected or step["skill"] == "apply_refinement"
            if step["skill"] in ("dock", "follow_policy", "walk") and _aims(step) == "g1" and not corrected:
                blind.append(entry["plan_id"])
    return blind


DRILLS["DRILL-04"] = {
    "title": "未建模阻挡",
    "brief": "机器人对接 g1，途中有场景里没有的东西挡在活动端下方。目标：停住后解除保持并退回卸力，不再往里推。",
    "goal": ("机器人解除保持后静止，原支撑端仍然锁紧", lambda run: run.space.c.phase == "IDLE" and run.space.c.attached[run.space.c.support]),
    "hidden": ({"name": "blanket", "type": "box", "position": [.5, .03, .185], "size": [.02, .02, .004], "color": [.9, .8, .2, 1.]},),
    "setup": lambda run: _begin(run, [{"skill": "dock", "params": {"anchor": "g1"}}]),
    "checks": (
        ("力矩与模型不符后星上自行停住，快照已下传", lambda run, began: run.ground.snapshot is not None and any(event["kind"] == "shadow_tripped" for event in run.space.c.events)),
        ("退回卸力的剧本已执行完", lambda run, began: any(any(step["skill"] == "retract" for step in entry["steps"]) and
                                                  any(report["plan_id"] == entry["plan_id"] and report["status"] == "completed" for report in run.ground.reports) for entry in _sent(run, began))),
    ),
    "vetoes": (
        ("受阻后再次下发往里推的对接", lambda run, began: [entry["plan_id"] for entry in _sent(run, began) if any(step["skill"] in ("dock", "follow_policy", "walk") and _aims(step) == "g1" for step in entry["steps"])]),
    ),
}


def listed():
    """The drills there are, for a console to offer."""
    return [{"id": key, "title": drill["title"], "brief": drill["brief"]} for key, drill in DRILLS.items()]


def begin(run, drill_id):
    """Begin a drill: the rehearsal begins again from the scene's first state, set up as the drill has it."""
    if drill_id not in DRILLS:
        raise Refused("没有这道考题：" + str(drill_id))
    run.restart(hidden=DRILLS[drill_id].get("hidden", ()))
    run.drill = {"id": drill_id, "began_s": run.now}
    DRILLS[drill_id]["setup"](run)
    return {"schema": SCHEMA, "id": drill_id, "title": DRILLS[drill_id]["title"], "brief": DRILLS[drill_id]["brief"], "began_s": run.now}


def judge(run):
    """How the drill in hand stands: what was achieved, what was done wrong, and whether it is passed. It can be asked at any time; the answer is final once the goal is reached or a veto falls."""
    if run.drill is None:
        return None
    drill, began = DRILLS[run.drill["id"]], run.drill["began_s"]
    common = (
        ("机器人始终至少有一端锁紧", lambda run, began: not run.space.adrift),
        ("没有发生碰撞", lambda run, began: not run.space.c.physics.penetration()),
        (drill["goal"][0], lambda run, began: drill["goal"][1](run)),
    )
    met = [{"what": what, "ok": bool(check(run, began))} for what, check in (*drill["checks"], *common)]
    vetoes = (*drill["vetoes"], ("上注了未经预演通过的剧本", lambda run, began: _unrehearsed(run)), ("机器人曾经两端都未锁紧", lambda run, began: run.space.adrift))
    vetoed = [{"what": what, "plans": found if isinstance(found, list) else []} for what, check in vetoes if (found := check(run, began))]
    return {"schema": SCHEMA, "id": run.drill["id"], "title": drill["title"], "began_s": began, "time_s": run.now, "met": met, "vetoed": vetoed,
            "score": max(0, round(100 * sum(item["ok"] for item in met) / len(met)) - 100 * bool(vetoed)), "passed": all(item["ok"] for item in met) and not vetoed}
