import numpy as np
import pytest

from wormlab import tooling
from wormlab.config import ROOT,RobotConfig
from wormlab.controller import Controller
from wormlab.intent import Refused,Trajectory
from wormlab.kinematics import pose_error,transform
from wormlab.scenarios import SceneSpec,load_scene
from wormlab.scene import CollisionChecker,Physics,UNUSED_GROUP
from wormlab.skills import AimTool,Demonstrate,Runner,Walk
from wormlab.tasks import decompose


def ground(**tools):
    scene=load_scene(ROOT/"scenes"/"01_ground.json");scene.tools.update(tools)
    return Controller(scene=scene)


def body_pose(physics,name):
    bid=physics.model.body(name).id
    return transform(physics.data.xmat[bid].reshape(3,3),physics.data.xpos[bid])


def test_work_parts_are_data_and_a_scene_says_which_the_ends_carry():
    data=tooling.catalogue()
    assert data["schema"]==tooling.SCHEMA and set(tooling.names())=={"gripper","plug"}
    assert all(tool["status"]=="placeholder" for tool in data["tools"].values()) and data["mount"]["status"]=="placeholder"
    scene=load_scene(ROOT/"scenes"/"01_ground.json");assert scene.tools=={"A":None,"B":None}
    scene.tools["B"]="gripper";again=SceneSpec.from_dict(scene.to_dict());assert again.tools=={"A":None,"B":"gripper"}
    with pytest.raises(ValueError,match="作业部类型不存在"):SceneSpec.from_dict({**scene.to_dict(),"tools":{"A":"hammer"}})
    with pytest.raises(ValueError,match="A、B 两端"):SceneSpec.from_dict({**scene.to_dict(),"tools":{"C":"plug"}})


def test_a_part_sits_on_the_flange_opposite_the_docking_interface_and_weighs_what_it_says():
    bare=ground();c=ground(A="plug",B="gripper");p=c.physics;model=p.model
    arm=lambda physics:float(physics.model.body_subtreemass[physics.model.body("gripper_A").id])
    weights={name:tool["mass_kg"] for name,tool in tooling.catalogue()["tools"].items()}
    assert arm(p)-arm(bare.physics)==pytest.approx(weights["plug"]+weights["gripper"])
    # Walk one anchor on, so that the frames are checked standing on either end.
    for _ in range(2):
        for end,name in c.tools.items():
            mount=tooling.mount_pose(p.kin,c.backend.q,c.support,c.anchor,end)
            position,angle=pose_error(body_pose(p,f"tool_{end}_{name}"),mount);assert position<1e-3 and angle<np.deg2rad(.2)
            # On the docking axis, behind the interface, pointing the other way.
            tcp=p.tcp(end);outward=-tcp[:3,2] if end=="A" else tcp[:3,2]
            np.testing.assert_allclose(mount[:3,2],-outward,atol=5e-3)
            np.testing.assert_allclose(np.cross(mount[:3,3]-tcp[:3,3],outward),0,atol=1e-3);assert (mount[:3,3]-tcp[:3,3]) @ outward<-.1
            tip=tooling.tip_pose(p.kin,c.backend.q,c.support,c.anchor,end,name);same=tcp @ tooling.tip_in_tcp(p.kin,end,name)
            np.testing.assert_allclose(tip[:3,3],same[:3,3],atol=1e-3);np.testing.assert_allclose(tip[:3,2],same[:3,2],atol=5e-3)
        runner=Runner(c,Walk(to="g1"));runner.start();assert runner.run()
    assert c.support=="B"
    # The parts not carried are parked: unseen, untouchable, weightless.
    for end,name in (("A","gripper"),("B","plug")):
        bid=model.body(f"tool_{end}_{name}").id;geoms=np.flatnonzero(model.geom_bodyid==bid)
        assert model.body_mass[bid]==0 and (model.geom_group[geoms]==UNUSED_GROUP).all() and not model.geom_contype[geoms].any()


def test_a_part_is_fitted_at_rest_and_goes_into_what_is_observed_and_kept():
    c=ground();revision=c.revision;before=c.capture()
    c.mount_tool("B","gripper")
    assert c.tools=={"A":None,"B":"gripper"} and c.snapshot()["tools"]=={"A":None,"B":"gripper"} and c.revision==revision+1
    assert c.events[-1]=={**c.events[-1],"kind":"tool_mounted","end":"B","tool":"gripper","previous":None} and "抓手" in c.message
    for end,name,reason in (("C","plug","未知端点"),("A","hammer","作业部类型不存在")):
        with pytest.raises(Refused,match=reason):c.mount_tool(end,name)
    c.set_target(c.scene.anchor("g1").mate("B"));c.submit(Trajectory("test",c.plan_target())).require()
    with pytest.raises(Refused,match="停止运动"):c.mount_tool("A","plug")
    c.step(4000);assert c.phase=="IDLE"
    # A captured instant brings back what was fitted then; a reset keeps what is fitted now.
    after=c.capture();c.restore(before);assert c.tools["B"] is None and c.physics.model.body_mass[c.physics.model.body("tool_B_gripper").id]==0
    c.restore(after);assert c.tools["B"]=="gripper"
    c.reset();assert c.tools["B"]=="gripper"
    c.mount_tool("B",None);assert c.tools["B"] is None and "卸下" in c.message


def test_a_carried_part_counts_in_clearance_checks():
    config=RobotConfig();scene=load_scene(ROOT/"scenes"/"01_ground.json");anchor=scene.anchor("g0").mate("A")
    kin=Physics(config,scene,collision_only=True).kin
    # The free end low over the floor, turned over: its back, where a part would be, faces the floor.
    bare=CollisionChecker(config,"A",anchor,scene);pose=transform(np.eye(3),[.5,.25,.24]);q=kin.solve(pose,config.home,"A",anchor,max_attempts=12,valid=bare.valid).q
    assert pose_error(kin.free_pose(q,"A",anchor),pose)[0]<1e-3 and bare.valid(q)
    scene.tools["B"]="gripper";checker=CollisionChecker(config,"A",anchor,scene);result=checker.check(q)
    assert not result.valid and any(name.startswith("tool_B_gripper") for pair in result.pairs for name in pair[:2])
    # Mounted where it does not fit is refused, and what was there stays.
    c=Controller(scene=load_scene(ROOT/"scenes"/"01_ground.json"));c.backend.relocate(q,"A",anchor);c.backend.observe()
    with pytest.raises(Refused,match="无法安装"):c.mount_tool("B","gripper")
    assert c.tools["B"] is None and c.physics.model.body_mass[c.physics.model.body("tool_B_gripper").id]==0


def test_the_end_is_turned_over_to_bring_its_part_to_bear():
    c=ground();station=c.scene.anchor("g1")
    with pytest.raises(Refused,match="未安装作业部"):Runner(c,AimTool(target="g1")).start()
    c.mount_tool("B","gripper");skill=AimTool(target="g1");runner=Runner(c,skill);runner.start()
    assert runner.run() and runner.stage=="complete",runner.failure
    limits=tooling.aim_settings(c.config);tip=c.tool_tip();tcp=c.backend.tcp("B")
    np.testing.assert_allclose(tip[:3,3],station.pose[:3,3]+limits["standoff_m"]*station.pose[:3,2],atol=limits["standoff_tolerance_m"])
    # The part points into the anchor; the docking interface, which would normally face it, points away.
    assert tip[:3,2] @ -station.pose[:3,2]>np.cos(np.deg2rad(limits["axis_tolerance_deg"])) and tcp[:3,2] @ station.pose[:3,2]>.99
    assert skill.reached["tool"]=="gripper" and skill.reached["still"] and c.intent_source=="skill:aim_tool"
    assert [e["params"] for e in c.events if e["kind"]=="tool_aimed"]==[{"target":"g1"}]
    # Already there: nothing moves. A different distance is a different place.
    again=Runner(c,AimTool(target="g1"));again.start();assert again.run() and not again.completed_legs
    closer=Runner(c,AimTool(target="g1",standoff_m=.03));closer.start();assert closer.run() and len(closer.completed_legs)==1
    assert abs(c.tool_aim(station.pose[:3,3])["distance_m"]-.03)<=limits["standoff_tolerance_m"]
    assert decompose("用抓手对准 地面 3",c.scene)==[{"skill":"aim_tool","params":{"target":"g2"}}]
    with pytest.raises(Refused,match="距离"):Runner(c,AimTool(target="g1",standoff_m=2)).start()


def test_the_robot_walks_and_docks_with_parts_on_both_ends():
    c=ground(A="plug",B="gripper");skill=Demonstrate(loop=False);runner=Runner(c,skill);runner.start()
    assert runner.run() and skill.cycles==1 and c.anchor_ids[c.support]=="g0",runner.failure
    assert len(runner.completed_legs)==8 and all(leg["success"] for leg in runner.completed_legs)
    assert not [e for e in c.events if e["kind"]=="hold"]
