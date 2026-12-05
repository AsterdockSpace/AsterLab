"""A mission rehearsed: the robot on board, the ground that has only what the link brings, and the service a console is the face of."""
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from wormlab import mission, preview, twin
from wormlab.cli._ops import rehearse
from wormlab.config import RobotConfig
from wormlab.link import Link
from wormlab.mission import Rehearsal
from wormlab.scenarios import load_scene
from wormlab.tasks import Task

ROOT = Path(__file__).resolve().parent.parent


def rehearsal(link="LOCAL_BENCH", task=None):
    return Rehearsal(RobotConfig(), load_scene(ROOT / "scenes" / "01_ground.json"), link, task)


def apart(run):
    """How far the ground's model stands from where the robot truly is, over the bodies of the arm, m."""
    arm = [index for index in range(run.ground.physics.model.nbody) if run.ground.physics.model.body(index).name.startswith(("gripper_", "link_"))]
    return float(np.abs(twin.poses(run.ground.physics)[arm, :3] - twin.poses(run.space.c.physics)[arm, :3]).max())


def test_a_robot_at_rest_from_the_start_reports_the_torques_it_holds_with():
    """A robot that rests is not stepped; one never stepped at all would report its joints at their torque limits."""
    run = rehearsal()
    run.advance(3.)
    limit = float(np.abs(run.space.c.physics.model.actuator_forcerange[:7]).max())
    torque = np.abs(run.state()["frame"]["actuator_torque_nm"])
    assert run.space.resting and limit > 20. and torque.max() < .5 * limit and torque.max() > .5


def test_the_ground_stands_its_model_by_frames_alone_and_follows_a_change_of_support():
    run = rehearsal(task=Task(name="换到 g1", steps=[{"skill": "dock", "params": {"anchor": "g1"}}]))
    assert run.state()["frame"] is None or run.state()["received"] <= 1
    run.advance(2.)
    seen = run.state()
    assert seen["schema"] == mission.SCHEMA and seen["frame"]["support"] == "A" and 0. <= seen["age_s"] <= 1.01 and seen["link"]["contact"]
    # The room the arm has comes down with the state: at least what the checks ask, and here far more.
    assert seen["frame"]["clearance_m"] >= .005 and seen["frame"]["refused"] == 0
    assert len(seen["poses"]) == run.ground.physics.model.nbody and json.loads(json.dumps(seen, allow_nan=False)) == seen
    ages, rates = [], set()
    while not run.space.resting and run.now < 300.:
        before = run.ground.received
        run.advance(1.)
        ages.append(run.state()["age_s"])
        rates.add(run.ground.received - before)
    # In motion a frame a second comes down; through the change of support, five.
    assert run.space.runner.failure is None and run.space.c.anchor_ids[run.space.c.support] == "g1" and max(ages) <= 1.01 and {1, 5} <= rates
    run.advance(3.)
    seen = run.state()
    assert seen["frame"]["support"] == run.space.c.support == "B" and seen["frame"]["anchor_ids"] == run.space.c.anchor_ids and seen["frame"]["attached"]["B"]
    # At rest the ground's model is where the robot is, to what a frame's steps and the give of a clamp allow; the lock gears too.
    assert apart(run) < 1.5e-3
    gears = [index for index in range(run.ground.physics.model.nbody) if run.ground.physics.model.body(index).name.endswith(("_motor", "_idler", "_ring"))]
    np.testing.assert_allclose(twin.poses(run.ground.physics)[gears], twin.poses(run.space.c.physics)[gears], atol=2e-3)


def test_through_a_gap_the_ground_grows_stale_and_at_contact_has_the_newest_first():
    run = rehearsal(Link("pass", "过顶", down_s=.4, contact_s=60., gap_s=4800., down_bps=16e3))
    began = time.perf_counter()
    run.advance(50.)
    assert run.state()["age_s"] <= 1.41 and run.space.resting
    run.advance(1000.)
    stale = run.state()
    assert not stale["link"]["contact"] and 940. < stale["age_s"] < 1000. and stale["link"]["waiting"] > 900 and stale["received"] < 62
    with pytest.raises(Exception, match="测控盲区"):
        run.link.uplink(run.now, b"plan")
    run.to_contact()
    assert run.now == pytest.approx(4860.) and run.link.in_contact(run.now)
    run.advance(1.)
    fresh = run.state()
    # The first thing down is the state as it is now, not the oldest of what waited.
    assert fresh["age_s"] < 1.5 and fresh["frame"]["sim_time_s"] > 4859. and fresh["link"]["waiting"] > 4000
    run.advance(58.)
    # The channel carries twelve and a half frames a second: a minute's pass brings down some seven hundred of the past, while the present keeps coming first.
    drained = fresh["link"]["waiting"] - run.state()["link"]["waiting"]
    assert 550 < drained < 750 and run.state()["frame"]["sim_time_s"] > 4917. and run.state()["age_s"] < 1.5 and run.ground.damaged == 0
    # Hours of rest are not simulated step by step.
    assert time.perf_counter() - began < 20. and run.space.c.time < 1.


def test_a_rehearsal_is_served_to_a_console():
    run = rehearsal()
    server = rehearse.serve(run)

    def ask(path, sent=None):
        request = urllib.request.Request(server.address + path, data=None if sent is None else json.dumps(sent).encode("utf-8"), method="GET" if sent is None else "POST")
        with urllib.request.urlopen(request, timeout=20) as reply:
            return json.loads(reply.read().decode("utf-8"), parse_constant=lambda name: pytest.fail("not JSON: " + name))

    try:
        assert [item["id"] for item in ask("/drills")["drills"]][:1] == ["DRILL-01"]
        first = ask("/state")
        assert first["drill"] is None
        assert first["schema"] == mission.SCHEMA and first["rate"] == 1. and first["link"]["link"] == "LOCAL_BENCH" and first["link"]["until_change_s"] is None
        stopped = ask("/clock", {"rate": 0})
        time.sleep(.3)
        assert ask("/state")["now_s"] == stopped["now_s"] and ask("/state")["rate"] == 0.
        later = ask("/clock", {"advance_s": 30.})
        assert later["now_s"] == pytest.approx(stopped["now_s"] + 30.) and later["frame"]["phase"] == "IDLE" and later["received"] >= 30
        relay = ask("/link", {"preset": "LEO_DIRECT"})
        assert relay["link"]["link"] == "LEO_DIRECT" and relay["link"]["contact"] and relay["link"]["until_change_s"] == pytest.approx(600.)
        gone = ask("/clock", {"advance_s": 700.})
        assert not gone["link"]["contact"]
        back = ask("/clock", {"to_contact": True})
        assert back["link"]["contact"] and back["now_s"] == pytest.approx(relay["now_s"] + 5400.)
        ask("/clock", {"rate": 4})
        time.sleep(.5)
        assert ask("/state")["now_s"] > back["now_s"] + 1.
        for path, sent in (("/link", {"preset": "NOWHERE"}), ("/clock", {"rate": -1}), ("/clock", {"advance_s": "x"}), ("/nothing", {})):
            with pytest.raises(urllib.error.HTTPError) as refused:
                ask(path, sent)
            assert refused.value.code in (400, 404)
        # Plans, approvals and faults go the same way: the service says what was sent, or why nothing was.
        ask("/clock", {"rate": 0})
        seen = ask("/state")
        plan = {"schema": mission.PLAN, "plan_id": "served", "precondition": seen["expects"],
                "steps": [{"skill": "gate", "params": {"name": "go"}}, {"skill": "dock", "params": {"anchor": "g1"}}]}
        tried = ask("/preview", plan)["preview"]
        assert tried["ok"] and tried["gates"] == ["go"] and tried["ends"]["support"] == "B"
        # The ground keeps its trial of the plan, for a console to draw beside the way the plan goes; of a plan it never tried it has none.
        assert ask("/preview?plan=served")["preview"]["trail"] == tried["trail"] and seen["steps"] is None and seen["tried"] is None
        with pytest.raises(urllib.error.HTTPError) as unknown:
            ask("/preview?plan=nobody")
        assert unknown.value.code == 404
        sent = ask("/uplink", plan)["sent"]
        assert sent["sent"] == "plan" and sent["plan_id"] == "served" and sent["arrives_s"] > seen["now_s"]
        waiting = ask("/clock", {"advance_s": 3.})
        assert waiting["plan"]["status"] == "gate" and waiting["plan"]["gate"]["name"] == "go" and ask("/snapshot") == {"snapshot": None}
        # Of the plan reported on, the ground says the steps it sent and that it has the trial.
        assert waiting["steps"] == plan["steps"] and waiting["tried"] is True
        assert ask("/approve", {"gate": "go"})["sent"]["gate"] == "go"
        moving = ask("/clock", {"advance_s": 6.})
        assert moving["plan"]["status"] == "running" and moving["frame"]["phase"] in ("MOVING", "TRANSFER")
        ask("/stop", {"reason": "演练"})
        ask("/clock", {"advance_s": 40.})
        kept = ask("/snapshot")["snapshot"]
        assert kept["schema"] == mission.SNAPSHOT and len(kept["mechanics"]["rows"]) == 50 and [picture["name"] for picture in kept["pictures"]] == ["end", "overview"]
        assert ask("/resume", {})["sent"]["sent"] == "resume" and ask("/fault", {"kind": "blackout", "in_s": 2.})["fault"]["kind"] == "blackout"
        ask("/clock", {"advance_s": 5.})
        for path, sent, code, kind in (("/uplink", plan, 409, "blackout"), ("/fault", {"kind": "storm"}, 400, "refused")):
            with pytest.raises(urllib.error.HTTPError) as refused:
                ask(path, sent)
            assert refused.value.code == code and json.loads(refused.value.read().decode("utf-8"))["kind"] == kind
        ask("/clock", {"to_contact": True})
        with pytest.raises(urllib.error.HTTPError) as refused:
            ask("/uplink", {**plan, "plan_id": "stale", "precondition": {"support": "B"}})
        answer = json.loads(refused.value.read().decode("utf-8"))
        assert refused.value.code == 409 and answer["kind"] == "differs" and answer["differs"][0]["what"] == "support"
    finally:
        server.shutdown()


def plan_for(run, plan_id, steps, **more):
    return {"schema": mission.PLAN, "plan_id": plan_id, "precondition": mission.expects(run.space.c.snapshot()), "steps": steps, **more}


def test_a_plan_is_begun_only_in_the_state_it_was_made_for_and_reports_come_down_first():
    run = rehearsal(Link("relay", "中继", up_s=.5, down_s=.4, down_bps=16e3))
    run.advance(3.)
    walk = [{"skill": "gate", "params": {"name": "release", "summary": "核对 g1 的锁紧力矩"}}, {"skill": "dock", "params": {"anchor": "g1"}}]
    sent = run.uplink(plan_for(run, "p1", walk, budget_s=200.))
    assert sent["sent"] == "plan" and sent["plan_id"] == "p1" and sent["arrives_s"] == pytest.approx(run.now + .5) and sent["bytes"] < 4000
    run.advance(.3)
    assert run.space.plan is None and run.state()["plan"] is None                # still on its way up
    run.advance(1.)
    # It arrived half a second after it was sent, and the robot stopped at once at the gate; the report of that is down before the next frame of state.
    assert run.space.runner.gate["name"] == "release" and run.space.resting
    told = run.state()["plan"]
    assert (told["plan_id"], told["status"], told["step"], told["steps"], told["skill"]) == ("p1", "gate", 0, 2, "gate") and told["gate"]["summary"] == "核对 g1 的锁紧力矩"
    assert told["time_s"] == pytest.approx(sent["arrives_s"], abs=.02) and [report["status"] for report in run.state()["reports"]] == ["running", "gate"]
    # The same plan heard again is not begun again; another while this one is in hand is refused.
    run.uplink(plan_for(run, "p1", walk))
    run.uplink(plan_for(run, "p2", [{"skill": "dock", "params": {"anchor": "g1"}}]))
    run.advance(1.5)
    refused = run.state()["plan"]
    assert (refused["plan_id"], refused["status"]) == ("p2", "refused") and "p1" in refused["reason"] and run.space.plan["plan_id"] == "p1"
    # A wrong gate is not passed; the right one is, and the plan goes through to its end.
    run.approve("elsewhere")
    run.advance(1.5)
    assert run.space.runner.gate is not None and run.state()["plan"]["status"] == "refused"
    run.approve("release")
    while run.space.plan is not None and run.now < 300.:
        run.advance(1.)
    run.advance(2.)
    done = run.state()
    assert (done["plan"]["plan_id"], done["plan"]["status"]) == ("p1", "completed") and done["frame"]["anchor_ids"]["B"] == "g1" and done["frame"]["support"] == "B"
    assert [event["kind"] for event in run.space.c.events if event["kind"].startswith("gate")] == ["gate_reached", "gate_approved"]
    # A plan made before that change of support is for a state the robot is no longer in: the ground sees it and does not send it;
    stale = {"schema": mission.PLAN, "plan_id": "p3", "precondition": {"support": "A", "anchor_ids": {"A": "g0", "B": None}}, "steps": walk[1:]}
    with pytest.raises(mission.Differs) as differs:
        run.uplink(stale)
    assert [item["what"] for item in differs.value.differs] == ["support", "anchor_ids"]
    # and one that reaches the robot all the same, as after a long delay, is refused on board with what differs.
    run.link.uplink(run.now, json.dumps(stale).encode("utf-8"), "plan")
    run.advance(1.5)
    late = run.state()["plan"]
    assert (late["plan_id"], late["status"]) == ("p3", "refused") and [item["what"] for item in late["differs"]] == ["support", "anchor_ids"] and run.space.c.phase == "IDLE"


def test_a_plan_out_of_time_or_out_of_form_and_the_order_to_stop():
    run = rehearsal()
    run.advance(1.)
    for wrong, why in (({"schema": "x"}, "不是"), ({"schema": mission.PLAN, "plan_id": "a", "steps": []}, "没有步骤"), ({"schema": mission.PLAN, "steps": [{"skill": "dock"}]}, "plan_id"),
                       ({"schema": mission.PLAN, "plan_id": "a", "steps": [{"skill": "fly"}]}, "fly"), (plan_for(run, "a", [{"skill": "dock", "params": {"anchor": "g1"}}], on_abort="DRIFT"), "SAFE_HOLD"),
                       (plan_for(run, "a", [{"skill": "dock", "params": {"anchor": "g1"}}], budget_s=-1), "时间预算")):
        with pytest.raises(Exception, match=why):
            run.uplink(wrong)
    run.uplink(plan_for(run, "slow", [{"skill": "dock", "params": {"anchor": "g1"}}], budget_s=4.))
    run.advance(8.)
    out = run.state()
    # Out of time, the plan is given up and the robot is left stopped and holding.
    assert (out["plan"]["status"], out["frame"]["phase"]) == ("failed", "HELD") and "时间预算" in out["plan"]["reason"] and run.space.plan is None
    run.uplink(plan_for(run, "next", [{"skill": "dock", "params": {"anchor": "g1"}}]))
    run.advance(1.)
    assert run.state()["plan"]["status"] == "refused" and "HELD" in run.state()["plan"]["reason"]
    run.resume()
    run.advance(1.)
    assert run.space.c.phase == "IDLE"
    run.uplink(plan_for(run, "again", [{"skill": "dock", "params": {"anchor": "g1"}}]))
    run.advance(3.)
    assert run.state()["plan"]["status"] == "running" and run.state()["frame"]["phase"] == "MOVING"
    run.stop("演练中止")
    run.advance(2.)
    assert run.state()["frame"]["phase"] == "HELD" and run.state()["plan"]["status"] == "failed"


def test_stopped_and_holding_the_robot_sends_down_a_snapshot_of_the_moment():
    run = rehearsal(Link("narrow", "窄带", down_s=2.3, down_bps=8e3))
    run.advance(1.)
    run.uplink(plan_for(run, "walk", [{"skill": "dock", "params": {"anchor": "g1"}}]))
    run.advance(6.)
    assert run.state()["snapshot"] is None and run.space.view is None           # no picture is taken while all is well
    run.stop("演练中止")
    run.advance(1.)
    assert run.space.c.phase == "HELD" and run.state()["snapshot"] is None
    going = run.state()["link"]["sending"]
    assert going["kind"] == "snapshot" and 8_000 < going["bytes"] <= mission.MOST_BYTES and 0. < going["sent"] < .2
    took = going["bytes"] * 8 / 8e3
    run.advance(took + 3.)
    told = run.state()["snapshot"]
    assert told["reason"] and told["plan_id"] is None or told["plan_id"] == "walk"
    assert told["bytes"] == going["bytes"] and told["received_s"] - told["time_s"] == pytest.approx(took + 2.3, abs=1.2)
    seen = run.ground.snapshot_seen()
    assert json.loads(json.dumps(seen, allow_nan=False)) == seen and seen["schema"] == mission.SNAPSHOT and seen["mechanics"]["samples"] == mission.KEPT
    rows = np.array(seen["mechanics"]["rows"], dtype=float)
    # Five seconds at ten samples a second, up to the moment of stopping; the arm was moving in them.
    assert rows.shape == (50, 36) and np.allclose(np.diff(rows[:, 0]), .1, atol=.011) and rows[-1, 0] == pytest.approx(told["time_s"], abs=.11) and np.ptp(rows[:, 1:8], axis=0).max() > .01
    import base64
    import io

    from PIL import Image

    assert [picture["name"] for picture in seen["pictures"]] == ["end", "overview"]
    for picture in seen["pictures"]:
        image = Image.open(io.BytesIO(base64.b64decode(picture["base64"])))
        assert image.size == (picture["width"], picture["height"]) == (480, 320) and np.asarray(image).std() > 5.


def test_faults_put_in_for_a_drill():
    run = rehearsal("LEO_DIRECT")
    run.advance(5.)
    assert run.fault("blackout", in_s=20.) == {"kind": "blackout", "in_s": 20.} and run.state()["link"]["until_change_s"] == pytest.approx(20.)
    run.advance(21.)
    assert not run.state()["link"]["contact"]
    with pytest.raises(Exception, match="测控盲区"):
        run.uplink(plan_for(run, "late", [{"skill": "dock", "params": {"anchor": "g1"}}]))
    with pytest.raises(Exception, match="通联"):
        run.fault("blackout", in_s=5.)
    run.fault("loss", share=.5)
    assert run.link.link.loss == .5 and run.link.link.name == "LEO_DIRECT"
    bench = rehearsal()
    bench.space.c.seek("anchor", "g1")
    bench.fault("blind")
    bench.advance(2.)
    assert bench.state()["frame"]["fiducial_local"] == [0.] * 8
    bench.fault("blind", on=False)
    # An anchor that gives a lock nothing to bear on: the change of support is given up and the robot keeps the support it had.
    bench.fault("clamp", anchor="g1")
    bench.uplink(plan_for(bench, "dock", [{"skill": "dock", "params": {"anchor": "g1"}}]))
    bench.advance(1.)
    while bench.space.plan is not None and bench.now < 400.:
        bench.advance(2.)
    bench.advance(2.)
    ended = bench.state()
    assert ended["plan"]["status"] == "failed" and ended["frame"]["support"] == "A" and ended["frame"]["attached"]["A"] and "g1" in ended["frame"]["anchors_failed"]
    for wrong in (("loss", {"share": 2}), ("blackout", {"in_s": 1.}), ("clamp", {"anchor": "nowhere"}), ("storm", {})):
        with pytest.raises(Exception):
            bench.fault(wrong[0], **wrong[1])


def test_an_anchor_moved_from_where_it_was_drawn_stops_the_arm_by_what_its_camera_reads():
    run = rehearsal()
    drawn = run.space.c.scene.anchor("g1").pose.copy()
    assert run.fault("offset", anchor="g1", shift_m=[.005, 0., 0.]) == {"kind": "offset", "anchor": "g1", "shift_m": [.005, 0., 0.]}
    # The world has it elsewhere now; the drawing the robot and the ground go by is as it was.
    c = run.space.c
    assert np.allclose(c.backend.physics.scene.anchor("g1").pose[:3, 3] - drawn[:3, 3], [.005, 0., 0.]) and np.array_equal(c.scene.anchor("g1").pose, drawn)
    assert np.array_equal(run.ground.scene.anchor("g1").pose, drawn)
    run.uplink(plan_for(run, "by sight", [{"skill": "follow_policy", "params": {"policy": "local:teacher", "anchor": "g1", "privileged": True}}]))
    run.advance(1.)
    while run.space.plan is not None and run.now < 200.:
        run.advance(2.)
    run.advance(3.)
    ended = run.state()
    assert ended["plan"]["status"] == "failed" and ended["frame"]["phase"] == "HELD" and "相机读到的锚点位置与图纸相差" in ended["plan"]["reason"]
    seen = run.ground.snapshot_seen()
    assert seen["tripped_by"] == "visual" and seen["residuals"]["visual"] == pytest.approx(.005, abs=.001) and max(abs(value) for value in seen["residual_nm"]) < 1.
    # What the robot measured comes down with the snapshot as a correction ready to send back up: applied, the drawing has the anchor where it truly is, and the end docks.
    found = seen["measured"]
    assert found["anchor"] == "g1" and np.allclose(found["delta"][:2], (drawn[:3, :3].T @ [.005, 0., 0.])[:2], atol=.0008)
    run.resume()
    run.advance(3.)
    run.uplink(plan_for(run, "as measured", [{"skill": "retract", "params": {"distance_m": .02}}, {"skill": "apply_refinement", "params": {"anchor": "g1", "delta": found["delta"]}},
                                            {"skill": "follow_policy", "params": {"policy": "local:teacher", "anchor": "g1", "privileged": True}}]))
    run.advance(1.)
    while run.space.plan is not None and run.now < 500.:
        run.advance(2.)
    run.advance(3.)
    assert run.state()["plan"]["status"] == "completed" and run.state()["frame"]["anchor_ids"]["B"] == "g1" and run.state()["frame"]["attached"]["B"]
    assert np.linalg.norm(c.scene.anchor("g1").pose[:3, 3] - c.backend.physics.scene.anchor("g1").pose[:3, 3]) < .001
    # The anchor the robot is locked to now is not one to move; nor is any moved far, or by less than three numbers.
    for wrong in ({"anchor": "g1", "shift_m": [.002, 0., 0.]}, {"anchor": "g2", "shift_m": [.05, 0., 0.]}, {"anchor": "g2", "shift_m": [0., 0.]}, {"anchor": "nowhere", "shift_m": [0., 0., .001]}):
        with pytest.raises(Exception):
            run.fault("offset", **wrong)


def test_stopped_while_a_lock_is_closing_the_robot_comes_out_of_the_hold_when_told_to():
    run = rehearsal()
    run.advance(1.)
    run.uplink(plan_for(run, "dock", [{"skill": "dock", "params": {"anchor": "g1"}}]))
    while run.space.c.transfer_stage != "clamping" and run.now < 200.:
        run.advance(.5)
    run.advance(1.)
    run.stop("地面指令")
    run.advance(1.)
    lock = lambda: run.space.c.backend.clamps[run.space.c.free_end]
    # Stopped, the lock stays as it is, half closed, for as long as nothing is asked; hours of that are still rest.
    assert run.space.c.phase == "HELD" and lock()["state"] == "stopped" and lock()["travel_rad"] > .1 and run.space.resting
    run.advance(3600.)
    assert lock()["state"] == "stopped" and run.space.c.time < 30.
    # Told once to resume, the robot opens the lock and then leaves the hold: the time that takes is simulated, not passed over.
    run.resume()
    run.advance(30.)
    told = run.state()
    assert run.space.c.phase == "IDLE" and lock()["state"] == "released" and told["plan"]["status"] == "resumed" and set(told["plan"]) >= {"step", "steps", "skill", "gate", "differs"}
    run.uplink(plan_for(run, "again", [{"skill": "dock", "params": {"anchor": "g1"}}]))
    run.advance(1.)
    while run.space.plan is not None and run.now < 4000.:
        run.advance(2.)
    run.advance(2.)
    assert run.state()["plan"]["status"] == "completed" and run.state()["frame"]["support"] == "B"
    # A hold there is no leaving is said to be so, after a while of trying.
    run.stop()
    run.advance(1.)
    run.space.c.submit = lambda intent: type("No", (), {"reason": "演练：不许恢复", "__bool__": lambda self: False})()
    run.resume()
    run.advance(mission.REGAIN_S + 3.)
    assert run.state()["plan"]["status"] == "refused" and "不许恢复" in run.state()["plan"]["reason"]


def test_an_anchor_marked_on_a_snapshot_is_corrected_and_docked_to():
    from scipy.spatial.transform import Rotation

    from wormlab.kinematics import inverse, transform
    from wormlab.viewing import camera_pose

    run = rehearsal()
    c = run.space.c
    end = c.free_end
    # The anchor truly stands 5 mm and 2 degrees from where the drawing, which is all the ground has, puts it.
    drawn = c.scene.anchor("g1").pose.copy()
    truly = drawn @ transform(Rotation.from_euler("z", 2., degrees=True).as_matrix(), [.004, -.003, 0.])
    c.scene.anchor("g1").pose = truly.copy()
    hover = drawn @ transform(position=[0., 0., .09])
    if end == "B":
        hover = hover @ transform(np.diag([1., -1., -1.]))
    solved = c.physics.kin.solve(hover, c.backend.q, c.support, c.anchor)
    assert solved.success
    c.backend.physics.place(solved.q, c.support, c.anchor)
    c.backend.desired = solved.q.copy()
    run.advance(1.)
    with pytest.raises(Exception, match="快照"):
        run.ground.refinement("g1", [240, 160], [300, 160])
    run.stop("看不清")
    run.advance(8.)
    assert run.state()["snapshot"] is not None
    # Where the true centre and a point on the true X axis fall in the end camera's picture is what a person would mark.
    eye = camera_pose(c.config, end, c.backend.tcp(end))
    spot = lambda point: (92.376 * (inverse(eye) @ np.r_[point, 1.])[:2] / (inverse(eye) @ np.r_[point, 1.])[2] + [240., 160.]).tolist()
    found = run.ground.refinement("g1", spot(truly[:3, 3]), spot((truly @ np.array([.03, 0., 0., 1.]))[:3]))
    assert found["anchor"] == "g1" and abs(found["shift_mm"] - 5.) < .4 and abs(found["turn_deg"] - 2.) < .4
    np.testing.assert_allclose(found["delta"][:2], [.004, -.003], atol=4e-4)
    assert abs(found["delta"][2]) < 1e-6 and abs(found["delta"][5] - np.deg2rad(2.)) < .007
    for wrong in (([240, 160], [241, 160]), ([1, 2, 3], [4, 5])):
        with pytest.raises(Exception):
            run.ground.refinement("g1", *wrong)
    # On board the scene still has the drawing: put that back, then send up the way out as a plan.
    c.scene.anchor("g1").pose = drawn.copy()
    run.resume()
    run.advance(3.)
    run.uplink(plan_for(run, "rescue", [{"skill": "retract", "params": {"distance_m": .02}}, {"skill": "apply_refinement", "params": {"anchor": "g1", "delta": found["delta"]}},
                                         {"skill": "dock", "params": {"anchor": "g1"}}]))
    run.advance(1.)
    while run.space.plan is not None and run.now < 4000.:
        run.advance(2.)
    run.advance(2.)
    assert run.state()["plan"]["status"] == "completed" and run.state()["frame"]["support"] == end
    np.testing.assert_allclose(c.scene.anchor("g1").pose[:3, 3], truly[:3, 3], atol=5e-4)


def test_a_plan_is_tried_out_on_the_ground_before_it_is_sent():
    run = rehearsal()
    with pytest.raises(Exception, match="遥测帧"):
        run.ground.preview(plan_for(run, "early", [{"skill": "dock", "params": {"anchor": "g1"}}]))
    run.advance(2.)
    walk = [{"skill": "gate", "params": {"name": "go"}}, {"skill": "dock", "params": {"anchor": "g1"}}]
    plan = {"schema": mission.PLAN, "plan_id": "p", "precondition": run.state()["expects"], "steps": walk}
    tried = run.ground.preview(plan)
    assert json.loads(json.dumps(tried, allow_nan=False)) == tried and tried["schema"] == "wormlab.preview/1" and tried["plan_id"] == "p"
    assert tried["ok"] and tried["outcome"] == "completed" and tried["gates"] == ["go"] and tried["ends"]["support"] == "B" and tried["ends"]["anchor_ids"]["B"] == "g1"
    # Many times faster than the plan takes; and what the rules set no limit to, or does not arise here, is reported and not judged.
    assert tried["duration_s"] > 30. and tried["speed"] > 5. and tried["clearance"]["ok"] and tried["clearance"]["least_mm"] >= tried["clearance"]["limit_mm"] == 5.
    assert tried["host"]["ok"] is None and tried["power"]["ok"] is None and tried["power"]["energy_wh"] > 0. and tried["sun"]["ok"] is None
    # The way the robot went in the trial is kept: from the state it began in to the state it ended in, every body of the model at each pose, the last pose of each step marked.
    trail = tried["trail"]
    assert trail[0]["time_s"] == 0. and trail[0]["q_rad"] == pytest.approx(plan["precondition"]["q_rad"], abs=1e-3) and trail[-1]["q_rad"] == tried["ends"]["q_rad"]
    assert [kept["waypoint"] for kept in trail if kept["waypoint"] is not None] == [0, 1] and trail[-1]["waypoint"] == 1 and [kept["step"] for kept in trail] == sorted(kept["step"] for kept in trail)
    assert {kept["support"] for kept in trail} == {"A", "B"} and all(len(kept["poses"]) == run.ground.physics.model.nbody and len(kept["free_end_m"]) == 3 for kept in trail)
    assert 3 < len(trail) <= preview.TRAIL_MOST and max(np.abs(np.subtract(after["q_rad"], before["q_rad"])).max() for before, after in zip(trail, trail[1:]) if after["waypoint"] is None) < 2 * preview.TRAIL_RAD
    # Nothing of this reached the robot.
    assert run.space.plan is None and run.space.c.anchor_ids["B"] is None
    # Sent up and carried out, the plan ends where the preview said it would.
    run.uplink(plan)
    run.advance(1.)
    run.approve("go")
    while run.space.plan is not None and run.now < 400.:
        run.advance(2.)
    run.advance(2.)
    seen = run.state()
    assert seen["plan"]["status"] == "completed" and seen["frame"]["support"] == tried["ends"]["support"]
    # Carried out, the robot ends on the last pose of the trail: the arm's bodies as the ground has them stand where the trial left them.
    arm = [index for index in range(run.ground.physics.model.nbody) if run.ground.physics.model.body(index).name.startswith(("gripper_", "link_"))]
    assert np.abs(np.asarray(seen["poses"])[arm, :3] - np.asarray(trail[-1]["poses"])[arm, :3]).max() < .01
    np.testing.assert_allclose(seen["frame"]["q_rad"], tried["ends"]["q_rad"], atol=.02)
    # From there, on one end where the scene did not begin, the next plan can be tried out too; one given too little time is said to fail.
    onward = {"schema": mission.PLAN, "plan_id": "q", "precondition": seen["expects"], "steps": [{"skill": "dock", "params": {"anchor": "g2"}}]}
    assert run.ground.preview(onward)["ends"]["anchor_ids"]["A"] == "g2"
    short = run.ground.preview({**onward, "plan_id": "r", "budget_s": 3.})
    assert not short["ok"] and short["outcome"] == "failed" and "时间预算" in short["reason"]
    with pytest.raises(mission.Differs):
        run.ground.preview({**onward, "precondition": {"support": "A"}})


def test_a_plan_gone_through_for_rounds_is_tried_for_all_of_them_and_says_which_round_it_is_in():
    run = rehearsal()
    run.advance(2.)
    c = run.space.c
    here = np.asarray(c.snapshot()[f"tcp_{c.free_end}_world"])
    there = here.copy()
    there[:3, 3] += [0., .06, -.05]
    out_and_back = [{"skill": "reach", "params": {"pose": there.tolist(), "label": "外"}}, {"skill": "reach", "params": {"pose": here.tolist()}}]
    plan = {"schema": mission.PLAN, "plan_id": "loop", "precondition": run.state()["expects"], "repeat": 3, "steps": out_and_back}
    tried = run.preview(plan)
    assert json.loads(json.dumps(tried, allow_nan=False)) == tried and tried["ok"] and (tried["repeat"], tried["cycles_done"]) == (3, 3)
    # Every round is tried, each from where the one before left the robot: the trail marks the end of each step of each round.
    assert [(kept["cycle"], kept["waypoint"]) for kept in tried["trail"] if kept["waypoint"] is not None] == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    assert [(kept["cycle"], kept["step"]) for kept in tried["trail"]] == sorted((kept["cycle"], kept["step"]) for kept in tried["trail"])
    np.testing.assert_allclose(tried["ends"]["q_rad"], plan["precondition"]["q_rad"], atol=.02)
    # One plan sent up once goes through all three rounds; the reports say which round beside which step.
    run.uplink(plan)
    told = []
    while run.now < 200.:
        run.advance(1.)
        for report in run.state()["reports"]:
            if report["plan_id"] == "loop" and (report["status"], report["cycle"], report["step"]) not in told:
                told.append((report["status"], report["cycle"], report["step"]))
        if run.space.plan is None:
            break
    run.advance(1.)
    done = run.state()["plan"]
    assert (done["status"], done["cycle"], done["cycles"], done["step"], done["steps"]) == ("completed", 2, 3, 1, 2)
    assert told == [("running", cycle, step) for cycle in range(3) for step in range(2)] + [("completed", 2, 1)]
    assert [event["cycle"] for event in c.events if event["kind"] == "task_cycle_completed"] == [0, 1]
    assert len([event for event in c.events if event["kind"] == "reached"]) == 6 and run.state()["frame"]["support"] == "A"


def test_a_plan_whose_rounds_do_not_join_up_is_refused_or_stops_before_the_next_round():
    run = rehearsal()
    run.advance(2.)
    expects = run.state()["expects"]
    dock = [{"skill": "dock", "params": {"anchor": "g1"}}]
    for repeat in (0, 21, "2", True, 1.5):
        with pytest.raises(Exception, match="repeat"):
            mission.check_plan(plan_for(run, "r", dock, repeat=repeat))
    assert mission.check_plan(plan_for(run, "r", dock)).repeat == 1
    # Where the steps say outright that a round ends on another anchor, the plan is refused as it is written;
    with pytest.raises(Exception, match="起始锚点 g0.*停在 g1"):
        run.preview({"schema": mission.PLAN, "plan_id": "away", "precondition": expects, "repeat": 2, "steps": dock})
    # where they do not, the trial stops at the end of the round that does not come back, and says what differs.
    tried = run.preview({"schema": mission.PLAN, "plan_id": "away", "precondition": {}, "repeat": 2, "steps": dock})
    assert not tried["ok"] and tried["cycles_done"] == 1 and "第 1 轮结束时的状态与开始时不同" in tried["reason"] and "支撑端 应为 A，实为 B" in tried["reason"]
    # Over and back again, on the same end, joins up: both rounds are tried.
    back = run.preview({"schema": mission.PLAN, "plan_id": "back", "precondition": expects, "repeat": 2, "steps": dock + [{"skill": "dock", "params": {"anchor": "g0"}}]})
    assert back["ok"] and back["cycles_done"] == 2 and back["ends"]["support"] == "A" and back["ends"]["anchor_ids"]["A"] == "g0"
    assert [kept["support"] for kept in back["trail"] if kept["waypoint"] is not None] == ["B", "A", "B", "A"]


def test_the_free_end_is_sent_to_a_pose_given_outright_and_a_pose_it_cannot_take_up_is_said_to_be_so():
    run = rehearsal()
    run.advance(2.)
    c = run.space.c
    here = np.asarray(c.snapshot()[f"tcp_{c.free_end}_world"])
    reach = lambda pose: {"schema": mission.PLAN, "plan_id": "reach", "precondition": run.state()["expects"], "steps": [{"skill": "reach", "params": {"pose": pose}}]}
    mirrored, skewed, bottom = here.copy(), here.copy(), here.copy()
    mirrored[:3, 0] *= -1
    skewed[0, 1] += .01
    bottom[3, 0] = .1
    for pose, why in ((None, "需要给出目标位姿"), (here[:3].tolist(), "4×4"), ("eye", "数值矩阵"), ([[1, 2], [3]], "数值矩阵"), (np.where(np.eye(4) > 0, np.nan, 0.).tolist(), "非有限"),
                      (skewed.tolist(), "正交"), (mirrored.tolist(), "行列式为负"), (bottom.tolist(), "末行")):
        with pytest.raises(Exception, match=why):
            mission.check_plan(reach(pose) if pose is not None else {**reach(None), "steps": [{"skill": "reach"}]})
    # A rotation written out to a few places is taken and set right.
    there = here.copy()
    there[:3, 3] += [0., .06, -.05]
    tried = run.preview(reach(np.round(there, 4).tolist()))
    assert tried["ok"] and [kept["waypoint"] for kept in tried["trail"] if kept["waypoint"] is not None] == [0] and tried["trail"][-1]["q_rad"] == tried["ends"]["q_rad"]
    assert np.linalg.norm(np.asarray(tried["trail"][-1]["free_end_m"]) - there[:3, 3]) < .005
    # Beyond the arm's reach, into the ground, or onto an anchor's docking pose: the trial says why not.
    far, under, docking = there.copy(), there.copy(), c.scene.anchor("g1").mate(c.free_end)
    far[:3, 3] += [3., 0., 0.]
    under[:3, 3] = [0., 0., -.3]
    for pose, why in ((far, "超出机械臂可达范围"), (under, "无法到达目标位姿"), (docking, "对接请用 dock")):
        tried = run.preview(reach(pose.tolist()))
        assert not tried["ok"] and why in tried["reason"]
    # Sent up, the end goes there and the plan reports the skill by name.
    run.uplink(reach(there.tolist()))
    while run.now < 60.:
        run.advance(1.)
        if run.space.plan is None:
            break
    run.advance(1.)
    done = run.state()["plan"]
    assert (done["status"], done["skill"], done["cycle"], done["cycles"]) == ("completed", "reach", 0, 1)
    np.testing.assert_allclose(np.asarray(c.snapshot()[f"tcp_{c.free_end}_world"])[:3, 3], there[:3, 3], atol=.005)
