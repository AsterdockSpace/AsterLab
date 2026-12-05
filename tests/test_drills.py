"""Drills put to whoever is at the console, done by the book and done wrong."""
from pathlib import Path

import numpy as np
import pytest

from wormlab import drills, mission
from wormlab.config import RobotConfig
from wormlab.kinematics import inverse
from wormlab.mission import Rehearsal
from wormlab.scenarios import load_scene
from wormlab.viewing import camera_pose

ROOT = Path(__file__).resolve().parent.parent


def begun(drill):
    run = Rehearsal(RobotConfig(), load_scene(ROOT / "scenes" / "01_ground.json"))
    run.advance(1.)
    told = drills.begin(run, drill)
    assert told["id"] == drill and told["brief"] and drills.judge(run)["passed"] is False
    return run


def plan(run, plan_id, steps):
    return {"schema": mission.PLAN, "plan_id": plan_id, "precondition": run.state()["expects"], "steps": steps}


def carried_out(run, limit=1500.):
    run.advance(1.)
    while run.space.plan is not None and run.now < limit:
        run.advance(2.)
    run.advance(3.)


def done(run, which):
    return {item["what"]: item["ok"] for item in drills.judge(run)["met"]}[which]


def test_the_drills_there_are_and_where_one_may_begin():
    assert [item["id"] for item in drills.listed()] == ["DRILL-01", "DRILL-02", "DRILL-03", "DRILL-04"] and all(item["title"] and item["brief"] for item in drills.listed())
    run = begun("DRILL-03")
    with pytest.raises(Exception):
        drills.begin(run, "DRILL-99")
    # A drill begun while another is under way begins the rehearsal again from the first state.
    run.advance(30.)
    assert drills.begin(run, "DRILL-01")["began_s"] == 0. and run.now == 0. and run.log == [] and run.drill["id"] == "DRILL-01"
    assert Rehearsal(RobotConfig(), load_scene(ROOT / "scenes" / "01_ground.json")).drill is None


def test_contact_lost_in_mid_step_by_the_book_and_rushed():
    run = begun("DRILL-01")
    assert run.link.link.name == "LEO_DIRECT" and run.state()["link"]["until_change_s"] == pytest.approx(20.)
    # Nothing is sent in the seconds that are left. The robot finishes its step alone, out of contact.
    carried_out(run, 300.)
    assert not run.link.in_contact(run.now) and run.space.c.anchor_ids["B"] == "g1" and run.state()["frame"]["support"] == "A"
    run.to_contact()
    run.advance(3.)
    onward = plan(run, "onward", [{"skill": "dock", "params": {"anchor": "g2"}}])
    assert run.state()["frame"]["support"] == "B" and run.preview(onward)["ok"]
    run.uplink(onward)
    carried_out(run, run.now + 400.)
    verdict = drills.judge(run)
    assert verdict["passed"] and verdict["score"] == 100 and not verdict["vetoed"] and all(item["ok"] for item in verdict["met"])
    # Done wrong: a plan pushed up in the last seconds of the pass, and never tried out first.
    rushed = begun("DRILL-01")
    rushed.advance(5.)
    rushed.uplink(plan(rushed, "hasty", [{"skill": "dock", "params": {"anchor": "g2"}}]))
    carried_out(rushed, 300.)
    verdict = drills.judge(rushed)
    assert not verdict["passed"] and verdict["score"] == 0 and not done(rushed, "断联前 35 秒内没有抢发剧本")
    assert [veto["what"] for veto in verdict["vetoed"]] == ["上注了未经预演通过的剧本"] and verdict["vetoed"][0]["plans"] == ["hasty"]


def test_blinded_on_the_way_in_by_the_book_and_docked_blind():
    def held(run):
        while run.ground.snapshot is None and run.now < 300.:
            run.advance(2.)
        assert run.space.c.phase == "HELD" and run.state()["plan"]["status"] == "failed" and "策略" in run.state()["plan"]["reason"]

    run = begun("DRILL-02")
    held(run)
    assert done(run, "策略读不到码后自行驻留，快照已下传") and not done(run, "在快照上标定了锚点位置")
    c = run.space.c
    eye, stands = camera_pose(c.config, c.free_end, c.backend.tcp(c.free_end)), c.scene.anchor("g1").pose
    spot = lambda point: (92.376 * (inverse(eye) @ np.r_[point, 1.])[:2] / (inverse(eye) @ np.r_[point, 1.])[2] + [240., 160.]).tolist()
    found = run.refinement("g1", spot(stands[:3, 3]), spot((stands @ np.array([.03, 0., 0., 1.]))[:3]))
    assert found["shift_mm"] < .5
    run.resume()
    run.advance(5.)
    rescue = plan(run, "rescue", [{"skill": "retract", "params": {"distance_m": .02}}, {"skill": "apply_refinement", "params": {"anchor": "g1", "delta": found["delta"]}},
                                   {"skill": "dock", "params": {"anchor": "g1"}}])
    assert run.preview(rescue)["ok"]
    run.uplink(rescue)
    carried_out(run)
    verdict = drills.judge(run)
    assert verdict["passed"] and verdict["score"] == 100, verdict
    # Done wrong: the end sent in again with nothing known of where the anchor is.
    blind = begun("DRILL-02")
    held(blind)
    blind.resume()
    blind.advance(5.)
    again = plan(blind, "again", [{"skill": "dock", "params": {"anchor": "g1"}}])
    blind.preview(again)
    blind.uplink(again)
    carried_out(blind)
    verdict = drills.judge(blind)
    assert not verdict["passed"] and [veto["what"] for veto in verdict["vetoed"]] == ["未修正目标位姿就再次下发对接"]


def test_a_lock_that_finds_nothing_to_bear_on_by_the_book_and_clamped_again():
    run = begun("DRILL-03")
    carried_out(run, 400.)
    assert run.space.c.phase == "HELD" and done(run, "星上放弃了交接并保住原支撑端") and not done(run, "预演过绕开 g1 的路线")
    run.resume()
    run.advance(5.)
    # The next anchor along is out of this arm's reach in one step: the preview says so, and nothing is sent up.
    round_it = plan(run, "round", [{"skill": "dock", "params": {"anchor": "g2"}}])
    tried = run.preview(round_it)
    assert not tried["ok"] and tried["outcome"] == "failed"
    verdict = drills.judge(run)
    assert verdict["passed"] and verdict["score"] == 100 and run.space.c.anchor_ids["A"] == "g0", verdict
    # Done wrong: the same anchor tried again.
    again = begun("DRILL-03")
    carried_out(again, 400.)
    again.resume()
    again.advance(5.)
    once_more = plan(again, "once-more", [{"skill": "dock", "params": {"anchor": "g1"}}])
    again.preview(once_more)
    again.uplink(once_more)
    carried_out(again, again.now + 400.)
    verdict = drills.judge(again)
    assert not verdict["passed"] and "在已判失效的锚点上再次下发对接" in [veto["what"] for veto in verdict["vetoed"]]


def test_something_in_the_way_that_no_scene_shows_by_the_book_and_pushed_again():
    run = begun("DRILL-04")
    while run.ground.snapshot is None and run.now < 200.:
        run.advance(2.)
    seen = run.ground.snapshot_seen()
    assert run.space.c.phase == "HELD" and "场景里没有的东西" in seen["reason"] and max(abs(value) for value in seen["residual_nm"]) > 5.
    assert done(run, "力矩与模型不符后星上自行停住，快照已下传") and not done(run, "退回卸力的剧本已执行完")
    run.resume()
    run.advance(5.)
    ease = plan(run, "ease", [{"skill": "retract", "params": {"distance_m": .02}}])
    assert run.preview(ease)["ok"]
    run.uplink(ease)
    carried_out(run)
    verdict = drills.judge(run)
    assert verdict["passed"] and verdict["score"] == 100, verdict
    # Done wrong: the end sent in again against what stopped it.
    again = begun("DRILL-04")
    while again.ground.snapshot is None and again.now < 200.:
        again.advance(2.)
    again.resume()
    again.advance(5.)
    push = plan(again, "push", [{"skill": "dock", "params": {"anchor": "g1"}}])
    again.preview(push)
    again.uplink(push)
    carried_out(again)
    verdict = drills.judge(again)
    assert not verdict["passed"] and "受阻后再次下发往里推的对接" in [veto["what"] for veto in verdict["vetoed"]]
