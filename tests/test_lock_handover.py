import numpy as np
import pytest

from wormlab.backend.lock import LockRing
from wormlab.config import RobotConfig
from wormlab.controller import Controller,Refused
from wormlab.intent import Resume,Stop,Transfer
from wormlab.scenarios import load_scene,scene_paths


def docked():
    """The first scene with the free end brought onto its first anchor, ready to hand over."""
    c=Controller(scene=load_scene(scene_paths()[0]));c.step(20)
    station=c.scene.anchor(c.scene.route[0]);c.select_anchor(station.id)
    result=c.plan_target(station.mate(c.free_end));assert result.success
    c.execute(result)
    while c.phase=="MOVING":c.step(50)
    assert c.phase=="IDLE"
    return c,station


def run(c,while_true,limit_s=250):
    start=c.backend.time
    while while_true() and c.backend.time-start<limit_s:c.step(25)
    return c.backend.time-start


def test_robot_has_nine_axes_and_the_lock_follows_the_real_clamp_procedure():
    config=RobotConfig()
    assert [config.anchor_axes[end]["name"] for end in "AB"]==["L0","L8"] and len(config.names)==7
    ring=LockRing(config,"B");assert ring.state=="released" and not ring.engaged and ring.torque_nm==0
    t=0.;phases=[];ring.close(t)
    while ring.state=="clamping" and t<200:
        ring.advance(.002,t);t+=.002
        if not phases or phases[-1]!=ring.detail:phases.append(ring.detail)
    limits=config.clamp
    # Fast through the free travel, creep to the stop torque, back off into the holding window.
    assert phases[:5]==["fast","slow","settle_stop","backoff","settle_ok"] and ring.state=="clamped" and ring.engaged
    assert limits["torque_hold_lo_nm"]<=ring.torque_nm<=limits["torque_hold_hi_nm"]
    assert abs(ring.travel_deg-abs(ring.clamp_deg-ring.release_deg))<limits["tol_deg"] and 25<t<40
    start=t;ring.open()
    while ring.state=="releasing":ring.advance(.002,t);t+=.002
    assert ring.state=="released" and not ring.engaged and abs(t-start-ring.contact_deg/limits["release_speed_deg_s"])<2


def test_handover_clamps_confirms_then_opens_the_old_support():
    c,station=docked();old,new=c.support,c.free_end
    assert c.snapshot()["clamp"][old]["state"]=="clamped" and c.snapshot()["clamp"][new]["state"]=="released"
    assert c.submit(Transfer("panel",station.id))
    seen=[];held_at={}
    while c.phase=="TRANSFER":
        c.step(25);state=(c.transfer_stage,c.support,c.attached[old],c.attached[new])
        if not seen or seen[-1]!=state:seen.append(state)
    assert seen==[("clamping",old,True,False),("clamping",old,True,True),("confirming",old,True,True),("releasing",new,True,True),("releasing",new,False,True),(None,new,False,True)]
    kinds=[e["kind"] for e in c.events if e["kind"] in ("attachment_requested","support_confirmed","support_transferred")]
    assert kinds==["attachment_requested","support_confirmed","support_transferred"]
    confirmed=next(e for e in c.events if e["kind"]=="support_confirmed");limits=c.config.clamp
    assert limits["torque_hold_lo_nm"]<=confirmed["hold_torque_nm"]<=limits["torque_hold_hi_nm"]
    locks=c.snapshot()["clamp"]
    assert locks[new]["state"]=="clamped" and locks[old]["state"]=="released" and c.phase=="IDLE" and c.snapshot()["transfer_stage"] is None
    # The freed end can move again.
    pose=c.target.copy();pose[:3,3]+=[0,0,.004];assert c.jog_to(pose)


def test_an_end_that_finds_nothing_to_lock_onto_does_not_take_the_support():
    c,station=docked();old,new=c.support,c.free_end
    c.backend.rings[new].present=False
    c.request_transfer(station.id);run(c,lambda:c.phase=="TRANSFER")
    assert c.phase=="HELD" and "夹紧失败" in c.message and "没有夹到" in c.message
    assert c.support==old and c.attached=={old:True,new:False}
    assert [e for e in c.events if e["kind"]=="clamp_failed"][0]["end"]==new
    assert not [e for e in c.events if e["kind"] in ("support_confirmed","support_transferred")]


def test_a_handover_stopped_half_way_resumes_only_after_the_lock_has_opened():
    c,station=docked();old,new=c.support,c.free_end
    c.request_transfer(station.id);run(c,lambda:not c.attached[new])
    assert c.transfer_stage=="clamping" and all(c.attached.values())
    assert c.submit(Stop("panel")) and c.phase=="HELD" and c.backend.clamps[new]["state"]=="stopped"
    refused=c.submit(Resume("panel"))
    assert not refused and "正在松开" in refused.reason and c.backend.clamps[new]["state"]=="releasing"
    run(c,lambda:c.backend.clamps[new]["state"]!="released")
    assert c.attached=={old:True,new:False} and c.submit(Resume("panel")) and c.phase=="IDLE" and c.support==old
    # And the same handover can be asked for again.
    c.request_transfer(station.id);run(c,lambda:c.phase=="TRANSFER")
    assert c.phase=="IDLE" and c.support==new


def test_the_free_end_does_not_move_while_its_lock_is_part_closed():
    c,station=docked();new=c.free_end
    c.backend.rings[new].close(c.backend.time);c.step(500)
    assert c.backend.clamps[new]["state"]=="clamping" and c.phase=="IDLE"
    with pytest.raises(Refused,match="尚未完全松开"):c.jog_to(c.target)
    with pytest.raises(Refused,match="尚未完全松开"):c.jog_joints(c.backend.q)
    result=c.plan_target(c.scene.anchor(c.scene.route[1]).mate(new))
    with pytest.raises(Refused,match="尚未完全松开"):c.execute(result)


def test_history_keeps_the_locks_with_the_rest_of_the_state():
    c,station=docked();new=c.free_end
    c.request_transfer(station.id);c.step(6000);past=c.capture();before=c.backend.clamps
    c.step(4000);assert c.backend.clamps[new]["angle_rad"]!=before[new]["angle_rad"]
    c.restore(past);assert c.backend.clamps==before
