"""The docking assist, the scripted operator it is tried with, the gamepad, and the posture kept while the end is led by hand."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wormcontrol.input.fake import FakeBackend
from wormcontrol.input.xinput import BUTTON_NAMES,PadState
from wormlab import assist
from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.gamepad import ESTOP_HOLD_S,Gamepad,check_table,load_table
from wormlab.intent import EndPose,EndTwist,Refused
from wormlab.kinematics import pose_error,transform
from wormlab.observation import FIELDS
from wormlab.operators import dock_by_hand
from wormlab.posture import Posture,outward
from wormlab.scene import CollisionChecker
from wormlab.scenarios import load_scene

LIMITS=assist.DEFAULTS
MATE=np.eye(4)
UP=np.array([0,0,1.])


def at(x,y,z,yaw_deg=0.):
    return transform(Rotation.from_euler("z",yaw_deg,degrees=True).as_matrix(),[x,y,z])


def ground():
    return Controller(scene=load_scene(ROOT/"scenes"/"01_ground.json"))


def test_a_level_or_rising_hand_above_the_neck_is_left_alone():
    for asked in (at(.03,0,.15),at(.03,.01,.16,20)):
        assert np.allclose(assist.shape(LIMITS,asked,at(0,0,.15),MATE,UP),asked)


def test_the_wall_is_a_floor_and_pressing_on_it_draws_the_target_in():
    # 30 mm off the axis at 150 mm the target is below the wall of the funnel: pressed down 5 mm it goes in 5 mm and no lower.
    shaped=assist.shape(LIMITS,at(.03,0,.145),at(.03,0,.15),MATE,UP)
    assert shaped[2,3]==pytest.approx(.15) and shaped[0,3]==pytest.approx(.025)
    # Inside the funnel it goes down as asked, and is drawn in no further than the wall stands.
    inside=assist.shape(LIMITS,at(.02,0,.2),at(.02,0,.205),MATE,UP)
    assert inside[2,3]==pytest.approx(.2) and inside[0,3]==pytest.approx(.02)
    # Pressed on, it comes onto the axis and then goes down.
    target=at(.03,0,.15)
    for _ in range(40):
        asked=target.copy();asked[2,3]-=.005;target=assist.shape(LIMITS,asked,target,MATE,UP)
    assert abs(target[0,3])<=LIMITS["neck_radius_m"]+1e-9 and target[2,3]<.1


def test_in_the_neck_the_target_stays_on_the_axis_and_close_ahead_of_the_end():
    end=at(0,0,.05)
    aside=assist.shape(LIMITS,at(.01,0,.05),at(0,0,.05),MATE,UP,end)
    assert np.linalg.norm(aside[:2,3])<=LIMITS["neck_radius_m"]+1e-9
    # Asked down or up faster than the end follows, it leads the end by no more than the lead.
    down=assist.shape(LIMITS,at(0,0,.02),at(0,0,.05),MATE,UP,end);up=assist.shape(LIMITS,at(0,0,.09),at(0,0,.05),MATE,UP,end)
    assert down[2,3]==pytest.approx(.05-LIMITS["lead_m"]) and up[2,3]==pytest.approx(.05+LIMITS["lead_m"])
    # Out of the top of the neck, a hand that rises is free again.
    assert np.allclose(assist.shape(LIMITS,at(.02,0,.13),at(0,0,.12),MATE,UP,at(0,0,.12)),at(.02,0,.13))


def test_the_target_waits_at_the_gate_until_the_end_itself_is_on_the_axis():
    held=assist.shape(LIMITS,at(0,0,.055),at(0,0,.062),MATE,UP,at(.003,0,.063))
    assert held[2,3]==pytest.approx(LIMITS["gate_height_m"])
    passed=assist.shape(LIMITS,at(0,0,.050),at(0,0,.062),MATE,UP,at(.0005,0,.063))
    assert passed[2,3]==pytest.approx(.063-LIMITS["lead_m"])          # through the gate, and close ahead of the end


def test_pressing_down_turns_the_target_to_the_mating_attitude_before_it_goes_below_the_alignment_height():
    target=at(0,0,.13,30);angle=lambda pose:np.rad2deg(np.linalg.norm(Rotation.from_matrix(pose[:3,:3]).as_rotvec()))
    asked=target.copy();asked[2,3]-=.005;once=assist.shape(LIMITS,asked,target,MATE,UP)
    assert angle(once)==pytest.approx(30-LIMITS["align_deg_per_m"]*.005) and once[2,3]==pytest.approx(.125)
    for _ in range(30):
        asked=target.copy();asked[2,3]-=.005;target=assist.shape(LIMITS,asked,target,MATE,UP)
        assert target[2,3]>=LIMITS["align_height_m"]-1e-9 or angle(target)<=LIMITS["aligned_deg"]+1e-6
    assert angle(target)<1e-6 and target[2,3]<LIMITS["align_height_m"]
    # Below that height a target that has the attitude keeps it, whatever the hand turns.
    kept=assist.shape(LIMITS,at(0,0,.08,10),at(0,0,.08),MATE,UP)
    assert angle(kept)<1e-6


def test_the_turn_goes_the_long_way_round_when_the_roll_joint_has_no_room_for_the_short_way():
    target=at(0,0,.2,30);asked=at(0,0,.195,30)       # the mating attitude is 30° back about the axis
    spin=lambda pose:Rotation.from_matrix(pose[:3,:3] @ target[:3,:3].T).as_rotvec()[2]
    assert spin(assist.shape(LIMITS,asked,target,MATE,UP))<0
    assert spin(assist.shape(LIMITS,asked,target,MATE,UP,room=(UP,np.deg2rad(-90),np.deg2rad(90))))<0
    # The joint can turn only 10° that way and almost a whole turn the other.
    assert spin(assist.shape(LIMITS,asked,target,MATE,UP,room=(UP,np.deg2rad(-10),np.deg2rad(350))))>0


def test_the_assist_is_a_setting_of_the_controller_and_is_recorded():
    c=ground();hover=c.target.copy();station=c.scene.anchor(c.scene.route[0])
    assert "assist" in FIELDS and c.snapshot()["assist"]=={"on":False,"anchor":None} and c.alignment() is None
    aside=hover.copy();aside[:3,3]+=[.004,0,-.004]
    assert c.submit(EndPose("test",aside)) and np.allclose(c.target,aside) and c.assist_anchor is None
    c.reset();c.set_assist(True)
    assert c.events[-1]["kind"]=="assist_changed" and c.events[-1]["on"] is True
    assert c.submit(EndPose("test",aside)) and c.assist_anchor==station.id and not np.allclose(c.target,aside)
    assert c.snapshot()["assist"]=={"on":True,"anchor":station.id}
    error=c.alignment()
    assert error["anchor"]==station.id and error["height_m"]>.05 and error["across_m"]<.01
    # It stays on through a reset, and is gone from the anchor once a handover is asked for.
    c.reset();assert c.assist_on and c.assist_anchor is None


def test_the_scripted_operator_docks_with_the_assist():
    c=ground();c.set_assist(True);anchor=c.scene.route[0]
    helped=dock_by_hand(c,anchor,seed=0)
    assert helped["docked"] and c.anchor_ids[c.support]==anchor and c.intent_source=="operator" and not [e for e in c.events if e["kind"]=="hold"]


def test_easing_slides_along_the_spare_freedom_towards_a_better_posture():
    c=ground();kin=c.physics.kin;q=c.backend.desired.copy();q[2]+=.5
    target=kin.free_pose(q,c.support,c.anchor);posture=Posture(kin,c.support,c.anchor,q,[outward(c.anchor,c.support)])
    eased=posture.ease(target,q,True)
    assert posture.cost(eased)<posture.cost(q) and np.max(np.abs(eased-q))<=.2
    assert pose_error(kin.free_pose(eased,c.support,c.anchor),target)[0]<1e-6
    # A joint past half a turn stays where it is, not a whole turn away.
    wound=q.copy();wound[6]=np.deg2rad(185);there=kin.free_pose(wound,c.support,c.anchor)
    assert abs(Posture(kin,c.support,c.anchor,wound,[outward(c.anchor,c.support)]).ease(there,wound,True)[6]-wound[6])<.2


def test_an_end_led_by_hand_keeps_its_posture_away_from_anchors_and_holds_it_on_the_line_into_one():
    c=ground();kin=c.physics.kin;away=c.target.copy();away[:3,3]+=[0,.2,.15]
    for _ in range(40):
        assert c.submit(EndTwist("test",[0,.05,.04],[0,0,0],.1));c.step(100)
    posture=Posture(kin,c.support,c.anchor,c.backend.desired,[outward(c.anchor,c.support)])
    plain=kin.solve(c.target,c.backend.desired,c.support,c.anchor,max_attempts=1,max_evaluations=45,local=True)
    assert plain.success and posture.cost(c._jog_goal)<posture.cost(plain.q)
    # Close over an anchor the goal is the nearest solution and nothing more.
    c=ground();low=c.scene.anchor(c.scene.route[0]).mate(c.free_end);low[:3,3]+=[0,0,.09]
    assert c.submit(EndPose("test",low))
    plain=kin.solve(c.target,c.backend.desired,c.support,c.anchor,max_attempts=1,max_evaluations=45,local=True)
    assert np.allclose(c._jog_goal,plain.q)


def test_the_gamepad_table_is_data_and_back_cannot_be_given_another_meaning():
    table=load_table();raw=json.loads((ROOT/"config"/"gamepad.json").read_text(encoding="utf-8"))
    assert table["buttons"]["a"]=="dock" and "back" not in table["buttons"] and raw["format"]=="wormlab.gamepad/1"
    for change in ({"buttons":{"back":"dock"}},{"buttons":{"a":"fly"}},{"sticks":{"left_x":"move_w"}},{"format":"other"},{"deadzone":0}):
        with pytest.raises(Refused):check_table({**raw,**change})


def test_the_gamepad_asks_through_the_same_entry_as_every_other_source():
    c=ground();pad=Gamepad(backend=FakeBackend());start=c.target.copy()
    assert pad.open() and pad.poll(c,0.,.1)=={"connected":False,"stopped":False,"submitted":[]}
    assert not pad.feed(c,PadState(left_y=.1),0.,.1)["submitted"]            # inside the dead zone
    done=pad.feed(c,PadState(left_y=1.),.1,.1);intent,verdict=done["submitted"][0]
    assert isinstance(intent,EndTwist) and intent.source=="gamepad" and verdict and c.intent_source=="gamepad" and c.phase=="JOGGING"
    assert np.allclose(intent.linear,[pad.table["speed_m_s"],0,0]) and c.target[0,3]>start[0,3]
    # Held buttons change what the sticks do; pressed ones act once.
    fine=pad.feed(c,PadState(buttons=BUTTON_NAMES["rb"],left_y=1.),.2,.1)["submitted"][0][0]
    turning=pad.feed(c,PadState(buttons=BUTTON_NAMES["lb"],left_x=1.),.3,.1)["submitted"][0][0]
    assert np.allclose(fine.linear,[pad.table["speed_m_s"]*pad.table["fine"],0,0]) and not np.any(turning.linear) and turning.angular[0]>0
    pad.feed(c,PadState(buttons=BUTTON_NAMES["x"]),.4,.1);pad.feed(c,PadState(buttons=BUTTON_NAMES["x"]),.5,.1)
    assert c.assist_on                                                          # held down, it toggles once
    pad.feed(c,PadState(),.6,.1);pad.feed(c,PadState(buttons=BUTTON_NAMES["start"]),.7,.1)
    assert pad.frame=="end"
    tilted=pad.feed(c,PadState(right_y=1.),.8,.1)["submitted"][0][0]
    assert np.allclose(tilted.linear,c.target[:3,2]*pad.table["speed_m_s"],atol=2e-3)   # up the end's own axis


def test_back_held_on_the_gamepad_brakes_and_holds_and_silences_everything_else():
    c=ground();pad=Gamepad(backend=FakeBackend());back=PadState(buttons=BUTTON_NAMES["back"]|BUTTON_NAMES["a"],left_y=1.)
    pad.feed(c,PadState(left_y=1.),0.,.1);c.step(50)
    early=pad.feed(c,back,.1,.1)
    assert not early["submitted"] and not early["stopped"] and c.phase=="JOGGING"
    late=pad.feed(c,back,.1+ESTOP_HOLD_S,.1)
    assert late["stopped"] and c.phase=="HELD" and c.intent_source=="gamepad" and [type(i).__name__ for i,_ in late["submitted"]]==["Stop"]
    assert not pad.feed(c,back,2.,.1)["submitted"]                                 # once, not every frame
    pad.feed(c,PadState(),2.1,.1);resumed=pad.feed(c,PadState(buttons=BUTTON_NAMES["y"]),2.2,.1)
    assert [type(i).__name__ for i,_ in resumed["submitted"]]==["Resume"] and c.phase=="IDLE"


def test_the_dock_button_means_the_anchor_the_assist_has_the_target_on():
    c=ground();pad=Gamepad(backend=FakeBackend());station=c.scene.anchor(c.scene.route[0])
    assert pad.dock_target(c) is None                                              # hanging well above, with no assist
    c.set_assist(True);low=c.target.copy();low[2,3]-=.01
    assert c.submit(EndPose("test",low)) and pad.dock_target(c)==station.id
    refused=pad.feed(c,PadState(buttons=BUTTON_NAMES["a"]),0.,.1)["submitted"]
    assert refused and type(refused[0][0]).__name__=="Transfer" and refused[0][0].anchor_id==station.id and not refused[0][1]


def docked_by_plan():
    c=ground();c.execute(c.plan_target(c.scene.anchors[1].mate(c.free_end)))
    while c.phase not in ("IDLE","HELD"):c.step(20)
    return c


@pytest.mark.parametrize("speed",[.02,.3])
def test_an_end_seated_in_an_anchor_is_lifted_out_by_hand_at_any_pace(speed):
    c=docked_by_plan();seat=c.scene.anchors[1].mate(c.free_end)[:3,3]
    for _ in range(80):
        c.jog_twist([0,0,speed]);c.step(50)
    assert c.phase!="HELD" and c.backend.tcp(c.free_end)[2,3]-seat[2]>.1


def test_in_the_channel_of_an_anchor_a_hand_moves_the_end_along_the_axis_only_and_is_told_so():
    c=docked_by_plan();seat=c.scene.anchors[1].mate(c.free_end);before=c.backend.desired.copy()
    # Pushed sideways or tilted, the target stays on the axis facing along it, and the end where it is.
    assert c.jog_twist([.05,0,0],[0,.5,0]) and "沿锚点轴线进出" in c.message and pose_error(c.target,seat)[0]<1e-6 and pose_error(c.target,seat)[1]<1e-6
    c.step(200);assert np.allclose(c.backend.desired,before,atol=1e-6)
    turned=before.copy();turned[3]+=np.deg2rad(2)
    assert not c.jog_joints(turned) and "退出" in c.message and c.phase=="IDLE" and np.allclose(c.backend.desired,before,atol=1e-6)
    # Pushed up and sideways at once, the part along the axis is taken until the end is clear of the anchor.
    assert c.jog_twist([.03,0,.05]) and np.linalg.norm(c.target[:2,3]-seat[:2,3])<1e-6 and c.target[2,3]>seat[2,3]+.001
    # Set down on the seat a little turned about the axis, the target is the mating pose itself, so that the lock does not have to wrench the end there.
    c=docked_by_plan();c.jog_twist([0,0,.02]);c.step(400);turned=c.target.copy();turned[:3,:3]=Rotation.from_euler("z",2,degrees=True).as_matrix() @ turned[:3,:3]
    assert c.jog_to(turned) and pose_error(c.target,seat)[1]>np.deg2rad(1.9)
    for _ in range(40):
        c.jog_twist([0,0,-.05]);c.step(50)
    assert pose_error(c.target,seat)[1]<1e-6 and pose_error(c.backend.tcp(c.free_end),seat)[1]<np.deg2rad(.2)
    # An anchor that is only drawn has no channel: where it really stands is for the hand to find.
    c.scene.anchors[1].surveyed=False;aside=c.target.copy();aside[0,3]+=.003
    assert np.allclose(c.within_reach(aside),aside)


@pytest.mark.parametrize("speed",[.06,.3])
def test_a_hand_leads_the_end_out_of_an_anchor_and_back_in_along_a_straight_line_without_the_assist(speed):
    c=docked_by_plan();station=c.scene.anchors[1];seat=station.mate(c.free_end)[:3,3];axis=station.pose[:3,2];strayed=0.

    def lead(way,until):
        nonlocal strayed
        for _ in range(600):
            c.submit(EndTwist("gamepad",way*speed*axis,(0,0,0),.03));c.step(15)
            offset=c.backend.tcp(c.free_end)[:3,3]-seat;along=float(offset @ axis)
            if along<.1:strayed=max(strayed,float(np.linalg.norm(offset-along*axis)))
            if until(along):return True
        return False

    assert lead(1,lambda along:along>.11) and strayed<.0005
    # Lowered again from the open space above, where the target runs further ahead: it is on the line well before the anchor is near, and nothing stops it.
    assert lead(-1,lambda along:along<.0005) and strayed<CollisionChecker.ON_AXIS_M
    assert c.phase in ("IDLE","JOGGING") and not [e for e in c.events if e["kind"] in ("hold","jog_blocked")]


def test_a_target_led_by_hand_is_kept_by_the_controller_no_further_ahead_than_the_end_can_follow():
    c=ground();tcp=c.backend.tcp(c.free_end);far=tcp.copy();far[:3,3]+=[.1,0,.1]
    assert c.submit(EndPose("mouse",far,led=True)) and np.linalg.norm(c.target[:3,3]-tcp[:3,3])==pytest.approx(c.FOLLOW_LEAD_M)
    # Asked for again and again, as a held handle does, the end comes all the way there.
    for _ in range(500):
        c.submit(EndPose("mouse",far,led=True));c.step(15)
    assert pose_error(c.backend.tcp(c.free_end),far)[0]<.001 and c.phase=="IDLE"


def test_a_run_of_poses_each_due_at_a_time_is_followed_at_an_even_pace_without_falling_behind():
    c=ground();kin=c.physics.kin;start=kin.free_pose(c.backend.desired,c.support,c.anchor);behind=0.
    for step in range(30):
        pose=kin.free_pose(c.backend.desired,c.support,c.anchor);pose[:3,3]+=[0,0,.0015]
        assert c.submit(EndPose("policy:test",pose,within_s=.1));c.step(50)
        # Once it is up to pace: the first steps are spent getting there.
        if step>=3:behind=max(behind,pose_error(kin.free_pose(c.backend.desired,c.support,c.anchor),pose)[0])
    # Each pose is a step from the pose commanded, so what is not reached of one is lost: thirty steps of 1.5 mm come to 45 mm only if each is reached.
    assert behind<.0002 and kin.free_pose(c.backend.desired,c.support,c.anchor)[2,3]-start[2,3]>.043


def test_a_hand_led_motion_that_comes_too_close_stops_where_it_is_and_can_be_led_away_at_once():
    c=docked_by_plan()
    for _ in range(60):
        c.jog_twist([0,0,.3]);c.step(50)
    for _ in range(200):
        c.jog_twist([.02,0,-.3]);c.step(50)
    assert c.phase in ("IDLE","JOGGING") and c.jog_twist([0,0,.05])
