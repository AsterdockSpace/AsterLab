import numpy as np
import pytest

from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.intent import ReleaseWing
from wormlab.kinematics import transform
from wormlab.objects import wing_pose,wing_settings
from wormlab.scenarios import SceneSpec,load_scene
from wormlab.skills import AssistWing,DeployWing,Failed,Runner,Skill,Wait
from wormlab.tasks import decompose,load_task

EXAMPLE=ROOT/"scenes"/"examples"/"solar_wing.json"


def beside_start(stuck=None,tool="plug"):
    """The ground scene with the plug tool on end B and a wing on a mast within reach of the start, stowed pointing up."""
    scene=load_scene(ROOT/"scenes"/"01_ground.json");x,y,z=.35,-.32,.30
    scene.obstacles=list(scene.obstacles)+[{"name":"mast","type":"box","position":[x,y+.03,z/2-.02],"size":[.03,.02,z/2-.02]}]
    scene.wings=[{"id":"w1","name":"太阳翼 1","hinge":transform(np.column_stack(([0,0,1.],[0,-1.,0],[1.,0,0])),[x,y,z]).tolist(),"stuck":stuck}]
    scene.tools["B"]=tool
    return Controller(scene=SceneSpec.from_dict(scene.to_dict()))


def run(c,skill):
    runner=Runner(c,skill);runner.start();runner.run()
    return runner


def test_a_scene_lists_wings_and_a_wing_stays_stowed_until_it_is_let_go():
    scene=load_scene(EXAMPLE);wing=scene.wings[0]
    assert (wing["id"],wing["deployed_deg"],wing["stuck"],wing["angle_deg"])==("w1",90.,{"at_deg":35.,"torque_nm":.6},0.) and SceneSpec.from_dict(scene.to_dict()).wings==scene.wings
    data=scene.to_dict()
    for change,reason in (({"deployed_deg":300},"展开角"),({"stuck":{"at_deg":120,"torque_nm":1}},"卡滞点"),({"hinge":[1]},"铰链位姿"),({"mass_kg":-1},"正数")):
        with pytest.raises(ValueError,match=reason):SceneSpec.from_dict({**data,"wings":[{**wing,**change}]})
    # Stowed, the panel points along the hinge's X; unfolding turns it about the hinge's Z towards its Y.
    np.testing.assert_allclose(wing_pose(wing,0)[:3,0],np.asarray(wing["hinge"])[:3,0]);np.testing.assert_allclose(wing_pose(wing,90)[:3,0],np.asarray(wing["hinge"])[:3,1],atol=1e-12)
    c=beside_start();c.step(1500);seen=c.snapshot()["wings"]["w1"]
    assert abs(seen["angle_rad"])<np.deg2rad(.2) and not seen["released"] and not seen["latched"] and not c.wing_status("w1")["stalled"]
    assert not c.submit(ReleaseWing("test","w9")) and "太阳翼不存在" in c.last_intent["reason"]
    c.submit(ReleaseWing("test","w1")).require();assert c.events[-2]["kind"]=="wing_released" and not c.submit(ReleaseWing("test","w1")) and "已经释放" in c.last_intent["reason"]


def test_a_wing_let_go_unfolds_by_its_spring_and_latches():
    c=beside_start(tool=None);skill=DeployWing(wing="w1");runner=run(c,skill);limits=wing_settings(c.config)
    assert runner.stage=="complete" and not runner.completed_legs and c.intent_source=="skill:deploy_wing",runner.failure
    c.step(1500);status=c.wing_status("w1")
    assert status["latched"] and abs(status["angle_deg"]-90)<=limits["angle_tolerance_deg"] and c.snapshot()["wings"]["w1"]["latched"]
    assert [e["assisted"] for e in c.events if e["kind"]=="wing_deployed"]==[False]
    # Planning goes round the wing where it now stands, not where it was stowed.
    assert c.scene.wings[0]["angle_deg"]==pytest.approx(status["angle_deg"],abs=1.1)
    with pytest.raises(Exception,match="已展开并锁定"):Runner(c,DeployWing(wing="w1")).start()
    before=c.capture();c.reset();assert c.wing_status("w1")["angle_deg"]<.5 and not c.wing_status("w1")["released"] and c.scene.wings[0]["angle_deg"]==0
    c.restore(before);c.step(5);assert c.wing_status("w1")["latched"] and c.scene.wings[0]["angle_deg"]>85


def test_a_wing_that_sticks_stops_short_and_a_push_from_behind_takes_it_past():
    c=beside_start({"at_deg":35,"torque_nm":.6});limits=wing_settings(c.config)
    stuck=run(c,DeployWing(wing="w1"));assert stuck.stage=="failed" and stuck.failure.startswith("展开卡滞：停于 35°")
    status=c.wing_status("w1");assert status["stalled"] and not status["latched"] and abs(status["angle_deg"]-35)<1 and c.phase=="IDLE"
    skill=AssistWing(wing="w1");runner=run(c,skill);assert runner.stage=="complete",runner.failure
    assert [leg["kind"] for leg in runner.completed_legs]==["wing_approach","wing_push","wing_retreat"] and c.intent_source=="skill:assist_wing"
    # It took about the force the catch gives way at, at the arm the pusher has; then the panel went on by itself and left the pusher behind.
    arm=c.wing("w1")["length_m"]*2/3+.012
    assert .6/arm*.8<skill.peak_force_n<.6/arm*1.5 and skill.peak_force_n<limits["peak_force_n"] and not skill.pushed["stopped_by_force"] and skill.pushes==1 and abs(skill.stuck_at-35)<1
    status=c.wing_status("w1");assert status["latched"] and abs(status["angle_deg"]-90)<=limits["angle_tolerance_deg"]
    done=[e for e in c.events if e["kind"]=="wing_deployed"];assert len(done)==1 and done[0]["assisted"] and done[0]["pushes"]==1 and done[0]["stuck_at_deg"]==pytest.approx(skill.stuck_at)
    assert c.snapshot()["tool_force_n"]["B"]==[0.,0.,0.] and not [e for e in c.events if e["kind"]=="hold"]


def test_a_wing_stuck_too_hard_is_not_forced():
    c=beside_start({"at_deg":35,"torque_nm":6.});limits=wing_settings(c.config)
    assert run(c,DeployWing(wing="w1")).stage=="failed"
    skill=AssistWing(wing="w1");runner=run(c,skill)
    assert runner.stage=="failed" and runner.failure.startswith("无法推动：") and skill.pushed["stopped_by_force"] and skill.pushed["contact_force_n"]>=limits["stop_force_n"]
    # It stopped on the force, drew back, and left the wing where it was: no fault, nothing forced.
    assert skill.pushed["peak_force_n"]<limits["abort_force_n"] and not c.wing_status("w1")["latched"] and c.phase=="IDLE" and not [e for e in c.events if e["kind"]=="hold"]
    assert [leg["kind"] for leg in runner.completed_legs]==["wing_approach","wing_push","wing_retreat"]
    for tool,reason in ((None,"无法推动太阳翼"),("gripper","无法推动太阳翼")):
        other=beside_start({"at_deg":35,"torque_nm":.6},tool=tool);other.submit(ReleaseWing("test","w1")).require()
        with pytest.raises(Exception,match=reason):Runner(other,AssistWing(wing="w1")).start()
    with pytest.raises(Exception,match="尚未释放"):Runner(beside_start(),AssistWing(wing="w1")).start()


def test_a_body_can_wait_for_something_outside_the_robot_or_give_up_on_it():
    class Patient(Skill):
        name="patient"
        def run(self,c):
            self.first=yield Wait(lambda c:c.time>=1.,5.,"waiting")
            self.second=yield Wait(lambda c:False,.5,"waiting")
            if not self.second:raise Failed("没有等到")
    c=beside_start(tool=None);skill=Patient();runner=Runner(c,skill);runner.start();runner.run(until=lambda:runner.stage=="waiting")
    assert runner.active and runner.run() is False and skill.first is True and skill.second is False and runner.failure=="没有等到" and 1.4<c.time<1.7


def test_the_example_task_turns_to_helping_when_the_wing_sticks():
    c=Controller(scene=load_scene(EXAMPLE));task=load_task(ROOT/"tasks"/"展开太阳翼.json");runner=Runner(c,task);runner.start()
    assert runner.run() and [o["outcome"] for o in task.outcomes]==["done","done","skipped","done","done"],runner.failure
    assert c.wing_status("w1")["latched"] and c.tools=={"A":None,"B":None} and c.anchor_ids[c.support]=="g0"
    recovery=[e for e in c.events if e["kind"]=="skill_started" and e["recovery"]];assert [e["skill"] for e in recovery]==["task"]
    assert [e["assisted"] for e in c.events if e["kind"]=="wing_deployed"]==[True]
    assert decompose("展开 太阳翼 1，然后辅助展开 太阳翼 1",c.scene)==[{"skill":"deploy_wing","params":{"wing":"w1"}},{"skill":"assist_wing","params":{"wing":"w1"}}]
