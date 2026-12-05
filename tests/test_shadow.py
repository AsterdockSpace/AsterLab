"""The shadow: a model of the arm as it should be, against the arm as it is."""
from pathlib import Path

import numpy as np
import pytest

from wormlab.backend import SimBackend
from wormlab.config import RobotConfig
from wormlab.controller import Controller
from wormlab.scenarios import SceneSpec, load_scene
from wormlab.shadow import Shadow
from wormlab.skills import Runner
from wormlab.tasks import Task

ROOT = Path(__file__).resolve().parent.parent
DOCK = [{"skill": "dock", "params": {"anchor": "g1"}}]


def robot(hidden=None, shifted=None, limits=None, **environment):
    """A robot whose scene is the drawing, in a world that may hold something the drawing does not, or have an anchor elsewhere than drawn."""
    config, drawn = RobotConfig(), load_scene(ROOT / "scenes" / "01_ground.json")
    world = drawn.to_dict()
    world["obstacles"] = world.get("obstacles", []) + (hidden or [])
    for anchor in world["anchors"]:
        if shifted and anchor["id"] in shifted:
            anchor["pose"] = (np.asarray(anchor["pose"], dtype=float) + np.pad(np.reshape(shifted[anchor["id"]], (3, 1)), ((0, 1), (3, 0)))).tolist()
    c = Controller(config=config, scene=drawn, backend=SimBackend(config, SceneSpec.from_dict(world)), environment=environment or None)
    shadow = Shadow(config, drawn)
    shadow.limits.update(limits or {})
    c.watch_shadow(shadow)
    return c


def follows(c, seen=None, **params):
    from wormlab.skills import make

    runner = Runner(c, make("follow_policy", {"policy": "local:teacher", "anchor": "g1", "privileged": True, **params}))
    runner.start()
    done = runner.run(each=None if seen is None else lambda: seen.append(dict(c.shadow.residuals)), sim_s=150)
    return runner, done


def test_an_arm_moving_freely_gives_what_the_model_says_it_must():
    c = robot()
    runner = Runner(c, Task(name="dock", steps=DOCK))
    runner.start()
    seen = []
    assert runner.run(each=lambda: seen.append(None if c.shadow.residual is None else float(np.abs(c.shadow.residual).max())))
    judged = [value for value in seen if value is not None]
    # Judged while it moved on one end; not while both ends were locked, where the joints strain against each other.
    # What is left over is a few tenths of a newton metre at most, a twentieth of what stops the arm.
    assert len(judged) > 50 and None in seen and max(judged) < .2 * c.shadow.hold_nm and np.median(judged) < .05 * c.shadow.hold_nm
    assert not [event for event in c.events if event["kind"] == "shadow_tripped"] and c.anchor_ids[c.support] == "g1"
    # Held by the other end, on the next step along, it is judged the same.
    onward = Runner(c, Task(name="on", steps=[{"skill": "dock", "params": {"anchor": "g2"}}]))
    onward.start()
    seen.clear()
    assert onward.run(each=lambda: seen.append(None if c.shadow.residual is None else float(np.abs(c.shadow.residual).max()))) and c.support == "A"
    assert len([value for value in seen if value is not None]) > 50 and max(value for value in seen if value is not None) < .2 * c.shadow.hold_nm


def test_something_the_scene_does_not_show_stops_the_arm_before_it_is_pushed_hard():
    plate = {"name": "blanket", "type": "box", "position": [.5, .03, .185], "size": [.02, .02, .004], "color": [.9, .8, .2, 1.]}
    c = robot([plate])
    runner = Runner(c, Task(name="dock", steps=DOCK))
    runner.start()
    assert not runner.run()
    tripped = [event for event in c.events if event["kind"] == "shadow_tripped"]
    assert len(tripped) == 1 and c.phase == "HELD" and "场景里没有的东西" in runner.failure and c.attached[c.support]
    at_stop = max(abs(value) for value in tripped[0]["residual_nm"])
    assert c.shadow.hold_nm < at_stop < 2. * c.shadow.hold_nm and tripped[0]["by"] == "torque" and tripped[0]["residuals"]["torque"] == pytest.approx(at_stop, abs=.01)
    # Without the shadow the same motion is stopped too, by the watch on how far the end is off its line, but later and having pushed harder.
    blind = robot([plate])
    beside, blind.shadow = blind.shadow, None
    pushing, worst = Runner(blind, Task(name="dock", steps=DOCK)), [0.]

    def measure():
        beside.watch(blind)
        if beside.residual is not None:
            worst[0] = max(worst[0], float(np.abs(beside.residual).max()))

    pushing.start()
    assert not pushing.run(each=measure) and "跟踪偏差" in pushing.failure
    assert tripped[0]["sim_time_s"] < blind.time and worst[0] > 1.3 * at_stop


def test_an_arm_that_ran_into_something_is_taken_back_the_way_it_came_before_it_is_held():
    from wormlab.intent import JointDelta, Stop

    plate = {"name": "blanket", "type": "box", "position": [.5, .03, .185], "size": [.02, .02, .004], "color": [.9, .8, .2, 1.]}
    c = robot([plate])
    runner = Runner(c, Task(name="dock", steps=DOCK))
    runner.start()
    seen, refused = [], []

    def each():
        seen.append((c.time, c.phase, c.shadow.residuals["torque"], c.backend.tcp(c.free_end)[:3, 3].copy(), c._retreat is not None))
        if c._retreat is not None and not refused:
            # On the way back nothing else is asked of it.
            refused.append(c.submit(JointDelta("panel", [0.] * 7)))

    assert not runner.run(each=each)
    (tripped,), (held,) = [e for e in c.events if e["kind"] == "shadow_tripped"], [e for e in c.events if e["kind"] == "hold"]
    assert "已沿来路退回" in held["reason"] and held["reason"].startswith("关节力矩与模型不符") and .2 < held["sim_time_s"] - tripped["sim_time_s"] < c.shadow.retreat_s + 1.
    assert refused and not refused[0].accepted and refused[0].refused and "正在沿来路退回" in refused[0].reason
    back = [item for item in seen if item[4]]
    at_trip = next(item for item in seen if item[0] >= tripped["sim_time_s"])
    # It went back some millimetres, towards where it came from, and what pushed on it let go: the joints give what the model says again.
    assert len(back) > 5 and all(phase == "JOGGING" for _, phase, *_ in back) and .003 < np.linalg.norm(seen[-1][3] - at_trip[3]) < .03
    assert back[-1][2] < .1 * c.shadow.hold_nm and c.phase == "HELD" and c.attached[c.support] and not c.attached[c.free_end]
    # Told to stop on the way back, it stops there and then.
    c = robot([plate])
    runner = Runner(c, Task(name="dock", steps=DOCK))
    runner.start()
    runner.run(until=lambda: c._retreat is not None)
    assert c._retreat is not None and c.submit(Stop("panel", "操作员停止")) and c.phase == "HELD" and c._retreat is None


def test_an_end_held_back_is_noticed_by_how_far_it_lags_when_the_torque_is_not_watched():
    plate = {"name": "blanket", "type": "box", "position": [.5, .03, .185], "size": [.02, .02, .004], "color": [.9, .8, .2, 1.]}
    c = robot([plate], limits={"torque": np.inf})
    runner = Runner(c, Task(name="dock", steps=DOCK))
    runner.start()
    assert not runner.run()
    tripped, = [event for event in c.events if event["kind"] == "shadow_tripped"]
    assert tripped["by"] == "lag" and c.shadow.limits["lag"] < tripped["residuals"]["lag"] < 3 * c.shadow.limits["lag"] and "落后指令" in runner.failure and "已沿来路退回" in runner.failure
    # Moving freely the end is behind its command by a tenth of that at most.
    free, seen = robot(), []
    assert follows(free, seen)[1] and max(item["lag"] for item in seen if item["lag"] is not None) < .15 * free.shadow.limits["lag"]


def test_an_anchor_that_is_not_where_it_was_drawn_is_noticed_by_what_the_camera_reads():
    # The camera reads the tag where the anchor truly stands; the model has it where the drawing does.
    near, seen = robot(shifted={"g1": [.002, 0., 0.]}), []
    assert follows(near, seen)[1] and not [event for event in near.events if event["kind"] == "shadow_tripped"]
    read = [item["visual"] for item in seen if item["visual"] is not None]
    assert len(read) > 50 and np.median(read) == pytest.approx(.002, abs=.0004) and max(read) < near.shadow.limits["visual"]
    far = robot(shifted={"g1": [.004, 0., 0.]})
    runner, done = follows(far)
    tripped, = [event for event in far.events if event["kind"] == "shadow_tripped"]
    assert not done and tripped["by"] == "visual" and max(abs(value) for value in tripped["residual_nm"]) < .2 * far.shadow.hold_nm and tripped["residuals"]["visual"] == pytest.approx(.004, abs=.0008)
    # What the camera found is kept as the correction it comes to, in the anchor's own frame, for whoever decides to apply it.
    drawn = far.scene.anchor("g1").pose
    assert tripped["measured"]["anchor"] == "g1" and tripped["measured"]["delta"][2:] == [0.] * 4
    assert np.allclose(tripped["measured"]["delta"][:2], (drawn[:3, :3].T @ [.004, 0., 0.])[:2], atol=.0006)
    askew = robot(shifted={"g1": [.002, -.003, 0.]}, limits={"visual": np.inf})
    assert follows(askew)[1] is not None and np.allclose(askew.shadow.measured["delta"][:2], (drawn[:3, :3].T @ [.002, -.003, 0.])[:2], atol=.0006)
    # Nothing was run into: it is held where it stands, and the reason says what the camera found.
    held, = [event for event in far.events if event["kind"] == "hold"]
    assert "相机读到的锚点位置与图纸相差" in runner.failure and "退回" not in held["reason"] and held["sim_time_s"] == tripped["sim_time_s"]
    # With nothing looked for, or nothing read, there is nothing to judge by.
    plain = robot()
    runner = Runner(plain, Task(name="dock", steps=DOCK))
    runner.start()
    assert runner.run() and plain.shadow.residuals["visual"] is None


def test_on_a_host_that_floats_the_model_is_under_the_same_sky_and_a_push_from_outside_shows_in_the_angular_momentum():
    # In free fall and on a light host the joints give what the model says, as on the ground: the model is told the gravity and the host.
    c = robot(microgravity=True, floating_base=True, host_mass_kg=50.)
    runner = Runner(c, Task(name="dock", steps=DOCK))
    runner.start()
    seen = []
    assert runner.run(each=lambda: seen.append(dict(c.shadow.residuals)))
    judged = [item for item in seen if item["torque"] is not None]
    assert len(judged) > 50 and max(item["torque"] for item in judged) < .1 * c.shadow.hold_nm and not [event for event in c.events if event["kind"] == "shadow_tripped"]
    # Whatever the arm does by itself, arm and host together keep the angular momentum they had.
    assert max(item["momentum"] for item in judged) < .1 * c.shadow.limits["momentum"]
    # A torque on the host from outside, as of a thruster stuck on, changes it, and the arm is stopped.
    pushed = robot(microgravity=True, floating_base=True, host_mass_kg=50.)
    physics = pushed.backend.physics
    runner = Runner(pushed, Task(name="dock", steps=DOCK))
    runner.start()

    def push():
        physics.data.xfrc_applied[physics.host_body, 3:] = [0., 0., .2] if pushed.phase == "MOVING" else 0.

    assert not runner.run(each=push)
    tripped, = [event for event in pushed.events if event["kind"] == "shadow_tripped"]
    assert tripped["by"] == "momentum" and tripped["residuals"]["momentum"] > pushed.shadow.limits["momentum"] and "总角动量" in runner.failure
    # On a host that is held there is no such sum to keep.
    assert robot().shadow.limits["momentum"] > 0 and all(item["momentum"] is None for item in [dict(robot().shadow.residuals)])
