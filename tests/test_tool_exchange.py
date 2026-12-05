import numpy as np
import pytest

from wormlab import tooling
from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.intent import StowTool as Stow,TakeTool as Take,Trajectory
from wormlab.kinematics import pose_error
from wormlab.scenarios import SceneSpec,load_scene
from wormlab.skills import AimTool,Runner,StowTool,TakeTool
from wormlab.tasks import decompose,load_task

EXAMPLE=ROOT/"scenes"/"examples"/"tool_holders.json"


def example():
    return Controller(scene=load_scene(EXAMPLE))


def run(c,skill):
    runner=Runner(c,skill);runner.start();runner.run()
    return runner


def test_a_scene_says_where_work_parts_are_kept():
    scene=load_scene(EXAMPLE)
    assert [(h["id"],h["tool"]) for h in scene.holders]==[("h1","gripper"),("h2","plug")] and scene.tools=={"A":None,"B":None}
    assert SceneSpec.from_dict(scene.to_dict()).holders==scene.holders and load_scene(ROOT/"scenes"/"01_ground.json").holders==[]
    data=scene.to_dict()
    for change,reason in (({"holders":data["holders"]*3},"最多"),({"holders":[{**data["holders"][0],"tool":"hammer"}]},"作业部类型不存在"),
                          ({"holders":[data["holders"][0]]*2},"编号重复"),({"holders":[{"id":"h1"}]},"位姿")):
        with pytest.raises(ValueError,match=reason):SceneSpec.from_dict({**data,**change})
    # The parts kept are drawn in their holders; an empty holder shows none.
    c=example();model=c.physics.model
    shown=lambda body:bool((model.geom_group[np.flatnonzero(model.geom_bodyid==model.body(body).id)]==0).all())
    assert shown("stored_0_gripper") and shown("stored_1_plug") and not shown("stored_0_plug") and not shown("stored_1_gripper")
    assert c.snapshot()["holders"]=={"h1":"gripper","h2":"plug"}


def test_a_joint_can_be_held_and_a_move_can_be_kept_straight():
    c=Controller(scene=load_scene(ROOT/"scenes"/"01_ground.json"));q=c.backend.q.copy();kin=c.physics.kin
    target=c.backend.tcp("B").copy();target[:3,3]+=[.05,.1,.15]
    for held in (6,0):
        result=c.plan_target(target,lock=held);assert result.success
        np.testing.assert_allclose(result.trajectory.points[:,held],q[held],atol=1e-6)
        assert pose_error(kin.free_pose(result.trajectory.points[-1],"A",c.anchor),target)[0]<1e-6
    assert np.ptp(c.plan_target(target).trajectory.points[:,6])>np.deg2rad(1)
    up=c.backend.tcp("B").copy();up[:3,3]+=[0,0,.08];line=c.plan_target(up,lock=6,line=True)
    assert line.success and line.method=="直线进退" and line.diagnostics["max_planned_lateral_error_m"]<=1e-3
    for point in line.trajectory.points:
        pose=kin.free_pose(point,"A",c.anchor);offset=pose[:3,3]-c.backend.tcp("B")[:3,3]
        assert np.linalg.norm(offset[:2])<1.2e-3 and -1e-3<=offset[2]<=.081 and pose_error(pose,up)[1]<np.deg2rad(.6)
    refused=c.plan_target(target @ np.diag([-1.,-1.,1.,1.]),line=True);assert not refused.success and "姿态保持不变" in refused.message


def test_a_holder_is_an_obstacle_except_along_its_own_axis():
    c=example();c.mount_tool("B","plug");checker=c._checker();kin=c.physics.kin;q=c.backend.q
    def standing(pose,held):
        solved=kin.solve(pose,q,c.support,c.anchor,max_attempts=8,lock=(held,q[held]));assert solved.success
        return checker.check(solved.q)
    # Out on the axis with the carried part already reaching into the holder: let near. A little to the side: not.
    out,held=c.coupling("h1",.1);assert standing(out,held).valid
    aside=out.copy();aside[:3,3]+=[.012,0,0];blocked=standing(aside,held)
    assert not blocked.valid and "holder_solid_0" in blocked.reason and "tool_B_plug" in blocked.reason


def test_a_part_changes_hands_only_with_the_flange_seated_on_the_holder():
    c=example();arm=lambda:float(c.physics.model.body_subtreemass[c.physics.model.body("gripper_A").id]);bare=arm();roll=c.backend.q[6]
    refused=c.submit(Take("test","h1"));assert not refused and refused.refused and "未对正" in refused.reason
    assert not c.submit(Stow("test","h1")) and "未安装作业部" in c.last_intent["reason"] and not c.submit(Take("test","h9"))
    runner=run(c,TakeTool(holder="h1"));assert runner.stage=="complete",runner.failure
    assert [leg["kind"] for leg in runner.completed_legs]==["tool_approach","tool_couple","tool_withdraw"]
    assert c.tools=={"A":None,"B":"gripper"} and c.snapshot()["holders"]=={"h1":None,"h2":"plug"} and c.intent_source=="skill:take_tool"
    assert arm()-bare==pytest.approx(tooling.catalogue()["tools"]["gripper"]["mass_kg"])
    taken=[e for e in c.events if e["kind"]=="tool_taken"];limits=tooling.coupling_settings(c.config)
    assert len(taken)==1 and taken[0]["tool"]=="gripper" and abs(taken[0]["along_m"])<=limits["position_tolerance_m"] and taken[0]["across_m"]<=limits["position_tolerance_m"]
    assert taken[0]["roll_rad"]<=np.deg2rad(limits["roll_tolerance_deg"]) and taken[0]["axis_rad"]<=np.deg2rad(limits["axis_tolerance_deg"])
    methods=[e["method"] for e in c.events if e["kind"]=="execution_started"];assert methods[-2:]==["直线进退","直线进退"]
    # The joint that only turns the docking interface was left alone throughout.
    assert abs(c.backend.q[6]-roll)<np.deg2rad(.2)
    # It came out far enough to be clear of the holder, and cannot be put where a part already is.
    assert c.coupling_status("h1")["along_m"]<-tooling.catalogue()["tools"]["gripper"]["tip_m"]
    with pytest.raises(Exception,match="已有作业部"):Runner(c,StowTool(holder="h2")).start()
    with pytest.raises(Exception,match="已安装作业部"):Runner(c,TakeTool(holder="h2")).start()
    assert run(c,AimTool(target="g1")).stage=="complete"
    back=run(c,StowTool(holder="h1"));assert back.stage=="complete",back.failure
    assert c.tools=={"A":None,"B":None} and c.snapshot()["holders"]=={"h1":"gripper","h2":"plug"} and arm()==pytest.approx(bare)
    assert [e["tool"] for e in c.events if e["kind"]=="tool_stowed"]==["gripper"]


def test_the_example_task_fetches_uses_and_returns_a_part_and_a_reset_puts_parts_back():
    c=example();task=load_task(ROOT/"tasks"/"取作业部并对准.json");runner=Runner(c,task);runner.start()
    assert runner.run() and [o["outcome"] for o in task.outcomes]==["done"]*4,runner.failure
    assert c.anchor_ids[c.support]=="g1" and c.tools=={"A":None,"B":None} and not [e for e in c.events if e["kind"]=="hold"]
    assert decompose("从 工具座 1 取作业部，对准 地面 2，把它放回 工具座 1",c.scene)==[
        {"skill":"take_tool","params":{"holder":"h1"}},{"skill":"aim_tool","params":{"target":"g1"}},{"skill":"stow_tool","params":{"holder":"h1"}}]
    c=example();assert run(c,TakeTool(holder="h2")).stage=="complete" and c.tools["B"]=="plug"
    before=c.capture();c.reset()
    assert c.tools=={"A":None,"B":None} and c.snapshot()["holders"]=={"h1":"gripper","h2":"plug"}
    c.restore(before);assert c.tools["B"]=="plug" and c.snapshot()["holders"]["h2"] is None


def test_a_plan_is_tried_out_from_a_state_in_which_an_end_carries_a_work_part():
    from wormlab import preview
    from wormlab.intent import Refused
    from wormlab.tasks import Task

    c=example()
    assert run(c,TakeTool(holder="h1")).failure is None
    state=c.snapshot()
    carried=dict(state["tools"]);end=next(end for end,name in carried.items() if name)
    assert carried[end]=="gripper" and state["holders"]=={"h1":None,"h2":"plug"}
    back=lambda:Task(name="放回",steps=[{"skill":"stow_tool","params":{"holder":"h1"}}])
    # The state as the robot observes it, and as a frame of telemetry has it, which says nothing of the holders: the part an end carries came out of the holder the scene keeps it in.
    for told in (state,{key:state[key] for key in ("support","anchor_ids","q_rad","tools")}):
        tried=preview.rehearse(c.config,load_scene(EXAMPLE),told,"p1",back())
        assert tried["outcome"]=="completed" and tried["ok"] and tried["ends"]["tools"]=={"A":None,"B":None} and tried["clearance"]["ok"]
    # Carrying one part, the other cannot be taken, and the preview says so as the robot would.
    other=preview.rehearse(c.config,load_scene(EXAMPLE),state,"p2",Task(name="再取",steps=[{"skill":"take_tool","params":{"holder":"h2"}}]))
    assert other["outcome"]=="failed" and not other["ok"] and other["ends"]["tools"]==carried
    # Stood so, the model draws the part on the end and the holder it came from empty.
    stood=Controller(scene=load_scene(EXAMPLE))
    stood.stand(state["support"],state["anchor_ids"][state["support"]],state["q_rad"],tools=carried)
    assert stood.tools==carried and stood.snapshot()["holders"]=={"h1":None,"h2":"plug"} and np.allclose(stood.backend.q,state["q_rad"],atol=1e-6)
    with pytest.raises(Refused,match="作业部类型不存在"):
        stood.stand(state["support"],state["anchor_ids"][state["support"]],state["q_rad"],tools={end:"hammer"})
