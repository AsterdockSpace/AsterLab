"""A plan tried out on the ground before it is sent up.

The ground cannot watch a plan being carried out and step in: it has to know
beforehand that the plan comes off and by what margin. So it carries the plan
out in a simulation of its own, begun from the state the robot was last known
to be in, as fast as the simulation runs, and measures what the flight rules
ask of a motion: the least clearance kept, how far the host was turned and how
far it was left turned, the power drawn, and how near the end camera came to
looking along the sun's light. What the rules set a limit to is judged against
it; the rest is reported.

The way the robot went in the trial is kept too (``trail``): where every body
of the model stood, every so often while it moved and at the end of each step
of the plan. A console draws it over the robot as the frames show it, the pose
that was meant beside the pose that is, and says how far the two are apart.
"""
from __future__ import annotations

import time

import numpy as np

from .controller import Controller
from .intent import Refused
from .observation import docking_frame
from .skills import Runner
from . import twin

SCHEMA = "wormlab.preview/1"
#: How far the host may be left turned when the plan ends, and how near the camera may come to looking along the sun's light, degrees.
RESIDUAL_TURN_DEG, SUN_ANGLE_DEG = .02, 15.
EVERY_S = .1
#: The trail: a pose is kept when a joint has turned this far since the last one kept, and no more than this many are kept.
TRAIL_RAD, TRAIL_MOST = float(np.deg2rad(4.)), 400


def rehearse(config, scene, state, plan_id, task, budget_s=None):
    """Carry a task out from a state (an observation, or a frame's worth of one) and say how it went. Gates are passed, and named in the answer."""
    support = state["support"]
    if state["anchor_ids"].get(support) is None:
        raise Refused("起始状态里没有支撑端所在的锚点")
    c = Controller(config=config, scene=scene.clone())
    # The work parts are where the state says: on the ends it names, and out of the holders they came from.
    c.stand(support, state["anchor_ids"][support], state["q_rad"], tools=state.get("tools"), holders=state.get("holders"))
    runner = Runner(c, task)
    runner.start()
    # A plan gone through for rounds is tried for all of them, each round from where the last one left the robot: the one before is no warrant for the next.
    per, rounds = len(task.steps), task.repeat
    began, until, due = time.perf_counter(), c.time + float(budget_s or 3600. * rounds), 0.
    sun = -np.asarray(scene.lighting["direction"], dtype=float) if scene.lighting.get("parallel") and "direction" in scene.lighting else None
    gates, least, turns, watts, energy_j, facing = [], np.inf, [0.], [0.], 0., np.inf
    trail, step = [], 0

    def keep(waypoint=None):
        """Keep where the robot stands now. ``waypoint`` is the step of the plan that ends here, counted through the rounds; kept as the round and the step in it."""
        end = c.backend.tcp(c.free_end)[:3, 3]
        at = min(step if waypoint is None else waypoint, per * rounds - 1)
        trail.append({"time_s": round(float(c.time), 2), "cycle": at // per, "step": at % per, "waypoint": None if waypoint is None else at % per, "support": c.support, "q_rad": [round(float(q), 4) for q in c.backend.q],
                      "free_end_m": [round(float(v), 4) for v in (c.physics.host_pose() @ np.r_[end, 1.])[:3]], "poses": twin.poses(c.physics).round(5).tolist()})

    keep()
    # Which step of the plan is in hand, counted through the rounds: a plan's steps are carried out one after another, and its rounds too.
    stepping = lambda: task.cycle * per + task.index
    while runner.active and c.time < until:
        if runner.gate is not None:
            gates.append(runner.gate["name"])
            runner.approve(runner.gate["name"])
        once = iter((False, True))
        runner.run(c.CONTROL_STEPS, until=lambda: next(once))
        if c.time < due:
            continue
        due = c.time + EVERY_S
        done = stepping()
        if done != step:
            keep(step)
            step = done
        elif c.support != trail[-1]["support"] or np.abs(c.backend.q - trail[-1]["q_rad"]).max() >= TRAIL_RAD:
            keep()
        # The checker measures up to its horizon; with nothing nearer than that, the clearance kept is at least so much.
        least = min(least, c._checker().spare(c.backend.q)[0] + c._checker().clearance_m)
        turns.append(2. * np.degrees(np.arccos(min(1., abs(float(c.backend.host_state()["quaternion_wxyz"][0]))))))
        watts.append(float(np.abs(c.backend.torque * c.backend.qvel).sum()))
        energy_j += watts[-1] * EVERY_S
        if sun is not None and c.phase == "JOGGING":
            axis = docking_frame(c.backend.tcp(c.free_end), c.free_end)[:3, 2]
            facing = min(facing, float(np.degrees(np.arccos(np.clip(axis @ -sun / np.linalg.norm(sun), -1., 1.)))))
    if runner.active:
        runner.fail("超出时间预算")
    if trail[-1]["waypoint"] is None:
        keep(step if runner.failure is None else None)
    # A long plan's trail is thinned to what a console can take; the poses that end a step are all kept.
    if len(trail) > TRAIL_MOST:
        every = int(np.ceil(len(trail) / TRAIL_MOST))
        trail = [kept for index, kept in enumerate(trail) if kept["waypoint"] is not None or index % every == 0 or index == len(trail) - 1]
    limit = c._checker().clearance_m
    floats = bool(c.environment["floating_base"])
    told = {
        "schema": SCHEMA, "plan_id": plan_id, "outcome": "completed" if runner.failure is None else "failed", "reason": runner.failure, "gates": gates,
        "repeat": rounds, "cycles_done": rounds if runner.failure is None else task.cycle + (task.index >= per),
        "duration_s": round(c.time, 2), "took_s": round(time.perf_counter() - began, 2),
        "ends": {"support": c.support, "anchor_ids": dict(c.anchor_ids), "q_rad": [round(float(q), 4) for q in c.backend.q], "tools": dict(c.tools)},
        "clearance": {"least_mm": None if not np.isfinite(least) else round(least * 1000, 2), "limit_mm": round(limit * 1000, 2), "ok": bool(least >= limit - 1e-9)},
        "host": {"peak_deg": round(max(turns), 4), "residual_deg": round(turns[-1], 4), "limit_deg": RESIDUAL_TURN_DEG, "ok": bool(turns[-1] <= RESIDUAL_TURN_DEG) if floats else None},
        "power": {"peak_w": round(max(watts), 2), "energy_wh": round(energy_j / 3600., 4), "ok": None},
        "sun": {"least_angle_deg": None if not np.isfinite(facing) else round(facing, 1), "limit_deg": SUN_ANGLE_DEG, "ok": None if not np.isfinite(facing) else bool(facing >= SUN_ANGLE_DEG)},
        "trail": trail,
    }
    told["speed"] = round(told["duration_s"] / max(told["took_s"], 1e-6), 1)
    told["ok"] = told["outcome"] == "completed" and all(told[key]["ok"] is not False for key in ("clearance", "host", "power", "sun"))
    return told
