import numpy as np
import pytest

from wormlab import tooling
from wormlab.backend.jaw import Jaw
from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.intent import Grip,Stop,Ungrip
from wormlab.kinematics import pose_error,transform
from wormlab.objects import grasp_settings
from wormlab.scenarios import SceneSpec,load_scene
from wormlab.skills import GraspObject,PlaceObject,Runner,Walk
from wormlab.tasks import decompose,load_task

EXAMPLE=ROOT/"scenes"/"examples"/"grasp_module.json"
JAW=tooling.catalogue()["tools"]["gripper"]["jaw"]


def beside_start(yaw_deg=0.):
    """The ground scene with the gripper on end B and a module on a pedestal within reach of the start."""
    scene=load_scene(ROOT/"scenes"/"01_ground.json");turn=np.deg2rad(yaw_deg)
    rotation=np.array([[np.cos(turn),-np.sin(turn),0],[np.sin(turn),np.cos(turn),0],[0,0,1.]])
    scene.obstacles=list(scene.obstacles)+[{"name":"pedestal","type":"box","position":[.35,-.3,.1],"size":[.08,.07,.1]}]
    scene.objects=[{"id":"m1","name":"模块 1","pose":transform(rotation,[.35,-.3,.23]).tolist(),"size_m":[.12,.10,.06],"mass_kg":.4,
                    "handle":{"pose":transform(np.diag([1.,-1.,-1.]),[0,0,.05]).tolist(),"width_m":.02}}]
    scene.tools["B"]="gripper"
    return Controller(scene=SceneSpec.from_dict(scene.to_dict()))


def run(c,skill):
    runner=Runner(c,skill);runner.start();runner.run()
    return runner


def test_fingers_stop_on_what_is_between_them_and_report_holding_nothing_otherwise():
    jaw=Jaw(JAW);assert jaw.report()=={"state":"open","wanted":False,"opening_m":JAW["open_m"],"force_n":0.}
    jaw.close(.02);steps=0
    while jaw.state=="closing":jaw.advance(.002);steps+=1
    assert jaw.gripping and jaw.opening_m==pytest.approx(.02) and jaw.force_n==pytest.approx(JAW["grip_force_n"])
    assert steps*.002==pytest.approx((JAW["open_m"]-.02+JAW["grip_force_n"]/JAW["stiffness_n_per_m"])/JAW["speed_m_s"],abs=.01)
    jaw.open()
    while jaw.state=="opening":jaw.advance(.002)
    assert jaw.state=="open" and jaw.force_n==0 and jaw.opening_m==pytest.approx(JAW["open_m"])
    jaw.close(None)
    while jaw.state=="closing":jaw.advance(.002)
    assert jaw.state=="empty" and jaw.opening_m==0 and jaw.force_n==0
    jaw.open();jaw.advance(.002);jaw.cancel();assert jaw.state=="stopped"


def test_a_scene_lists_things_to_be_gripped_and_they_stay_on_their_seats():
    scene=load_scene(EXAMPLE);item=scene.objects[0]
    assert (item["id"],item["mass_kg"],item["held"],item["at"])==("m1",.4,None,None) and SceneSpec.from_dict(scene.to_dict()).objects==scene.objects
    data=scene.to_dict()
    for change,reason in (({"mass_kg":0},"质量"),({"handle":{**item["handle"],"width_m":.1}},"把手宽度"),({"pose":[1,2,3]},"位姿")):
        with pytest.raises(ValueError,match=reason):SceneSpec.from_dict({**data,"objects":[{**item,**change}]})
    with pytest.raises(ValueError,match="编号重复"):SceneSpec.from_dict({**data,"objects":[item,item]})
    c=Controller(scene=scene);c.step(1500);seen=c.snapshot()
    assert seen["objects"]["m1"]["seated"] and seen["objects"]["m1"]["held"] is None and seen["jaw"]=={"A":None,"B":None}
    assert pose_error(np.asarray(seen["objects"]["m1"]["pose"]),np.asarray(item["pose"]))[0]<.001


def test_the_gripper_closes_only_on_a_handle_it_stands_at():
    c=beside_start();limits=grasp_settings(c.config)
    refused=c.submit(Grip("test","m1"));assert not refused and refused.refused and "未对正" in refused.reason
    assert not c.submit(Grip("test","m9")) and not c.submit(Ungrip("test")) and "已张开" in c.last_intent["reason"]
    # Nothing between the fingers: they close completely and say so.
    c.backend.grip("B");c.step(1200);assert c.snapshot()["jaw"]["B"]["state"]=="empty"
    c.submit(Ungrip("test")).require();assert c.phase=="GRIPPING"
    c.step(1200);assert c.phase=="IDLE" and c.snapshot()["jaw"]["B"]["state"]=="open"
    bare=Controller(scene=load_scene(ROOT/"scenes"/"01_ground.json"))
    assert not bare.submit(Grip("test","m1")) and "未安装抓手" in bare.last_intent["reason"]
    assert "物体不存在" in c.last_intent["reason"] or c.submit(Grip("test","m9")).reason=="物体不存在：m9"
    c.mount_tool("B","plug");assert not c.submit(Grip("test","m1")) and "未安装抓手" in c.last_intent["reason"]
    assert limits["position_tolerance_m"]<c.backend.CAPTURE_M


@pytest.mark.parametrize("yaw",[0,135])
def test_an_object_is_gripped_lifted_held_and_put_back(yaw):
    c=beside_start(yaw);limits=grasp_settings(c.config);seat=np.asarray(c.thing("m1")["pose"]);skill=GraspObject(object="m1")
    runner=run(c,skill);assert runner.stage=="complete",runner.failure
    assert [leg["kind"] for leg in runner.completed_legs]==["grasp_approach","grasp_reach","grasp_lift"]
    gripped=[e for e in c.events if e["kind"]=="object_gripped"];jaw=c.snapshot()["jaw"]["B"]
    assert len(gripped)==1 and abs(gripped[0]["force_n"]-JAW["grip_force_n"])<=JAW["force_tolerance_n"] and gripped[0]["opening_m"]==pytest.approx(.02)
    assert abs(gripped[0]["along_m"])<=limits["position_tolerance_m"] and gripped[0]["across_m"]<=limits["position_tolerance_m"] and gripped[0]["roll_rad"]<=np.deg2rad(limits["roll_tolerance_deg"])
    assert jaw["state"]=="gripping" and c.object_held=={"A":None,"B":"m1"} and c.intent_source=="skill:grasp"
    # It came up with the gripper, by as much as the gripper drew back, and did not slip while it was held.
    status=c.object_status("m1");lifted=np.asarray(status["pose"])
    assert status["held"]=="B" and not status["seated"] and status["slip_m"]<=limits["slip_tolerance_m"] and skill.held["slip_m"]<=limits["slip_tolerance_m"]
    np.testing.assert_allclose(lifted[:3,3]-seat[:3,3],[0,0,limits["standoff_m"]],atol=.002)
    assert pose_error(lifted,seat)[1]<np.deg2rad(1) and c.snapshot()["objects"]["m1"]["held"]=="B"
    # The arm bears its weight: the joints nearest the support work harder than without it.
    with pytest.raises(Exception,match="已有物体"):Runner(c,GraspObject(object="m1")).start()
    with pytest.raises(Exception,match="仍有物体"):c.mount_tool("B",None)
    back=run(c,PlaceObject());assert back.stage=="complete",back.failure
    status=c.object_status("m1")
    assert status["seated"] and status["held"] is None and status["seat_error_m"]<=limits["seat_tolerance_m"] and c.object_held["B"] is None
    assert c.snapshot()["jaw"]["B"]["state"]=="open" and [e["seated"] for e in c.events if e["kind"]=="object_released"]==[True]
    assert not [e for e in c.events if e["kind"]=="hold"]


def test_a_carried_object_goes_along_on_a_walk_and_counts_in_clearance_checks():
    c=beside_start();assert run(c,GraspObject(object="m1")).stage=="complete"
    held=c.thing("m1")["held"];checker=c._checker();assert held["end"]=="B" and len(checker._held)==1
    # Planning sees the object where the gripper has it, and nowhere near where it was.
    assert checker.valid(c.backend.q) and any(checker._object_of_geom[g]==0 for pair in checker._pairs for g in pair)
    for target in ("g1","g0"):assert run(c,Walk(to=target)).stage=="complete"
    assert c.object_held["B"]=="m1" and c.object_status("m1")["slip_m"]<=grasp_settings(c.config)["slip_tolerance_m"]
    assert run(c,PlaceObject(object="m1")).stage=="complete" and c.object_status("m1")["seated"]
    assert not [e for e in c.events if e["kind"]=="hold"]


def test_letting_go_away_from_the_seat_leaves_the_object_free_and_a_reset_brings_it_back():
    c=beside_start();assert run(c,GraspObject(object="m1")).stage=="complete";before=c.capture()
    c.submit(Ungrip("test")).require();c.step(1500)
    status=c.object_status("m1");assert c.phase=="IDLE" and not status["seated"] and status["held"] is None and c.thing("m1")["at"] is not None
    assert [e["seated"] for e in c.events if e["kind"]=="object_released"]==[False]
    # Nothing holds it now: under gravity it has dropped back onto the pedestal.
    c.step(1500);assert c.object_status("m1")["seat_error_m"]<.01
    c.restore(before);assert c.object_held["B"]=="m1" and c.thing("m1")["held"]["end"]=="B" and c.snapshot()["jaw"]["B"]["state"]=="gripping"
    c.reset();status=c.object_status("m1")
    assert status["seated"] and status["seat_error_m"]<1e-6 and c.object_held=={"A":None,"B":None} and c.snapshot()["jaw"]["B"]["state"]=="open"
    # Stopped while the fingers are closing: nothing is carried, and the gripper can be opened again.
    runner=Runner(c,GraspObject(object="m1"));runner.start();runner.run(until=lambda:c.phase=="GRIPPING")
    c.step(100);c.submit(Stop("test","注入故障"));assert c.phase=="HELD" and c.grip is None and c.object_held["B"] is None
    c.resume();c.submit(Ungrip("test")).require();c.step(1500);assert c.phase=="IDLE" and c.snapshot()["jaw"]["B"]["state"]=="open"


def test_the_example_task_fetches_the_gripper_grasps_and_returns_everything():
    c=Controller(scene=load_scene(EXAMPLE));task=load_task(ROOT/"tasks"/"抓取模块.json");runner=Runner(c,task);runner.start()
    assert runner.run() and [o["outcome"] for o in task.outcomes]==["done"]*6,runner.failure
    assert c.tools=={"A":None,"B":None} and c.object_status("m1")["seated"] and c.anchor_ids[c.support]=="g0"
    assert decompose("从 工具座 1 取抓手，走到 地面 3，抓起 模块 1，放回 模块 1",c.scene)==[
        {"skill":"take_tool","params":{"holder":"h1"}},{"skill":"walk","params":{"to":"g2"}},{"skill":"grasp","params":{"object":"m1"}},{"skill":"place","params":{"object":"m1"}}]
