import numpy as np
import pytest

from wormlab import templates
from wormlab.benchmark import CASES,placeholders,report,run_case
from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.intent import Refused
from wormlab.scenarios import SceneSpec,load_scene
from wormlab.skills import GraspObject,PlaceObject,Runner,Walk,navigation_route
from wormlab.tasks import Task

SATELLITES=ROOT/"assets"/"satellites"


def spacecraft(name,*faults,tools=None):
    data=load_scene(SATELLITES/name).to_dict();data["faults"]=list(faults)
    if tools:data["tools"]=tools
    return Controller(scene=SceneSpec.from_dict(data))


def run(c,skill):
    runner=Runner(c,skill);runner.start();runner.run()
    return runner


def test_faults_are_checked_and_a_wing_fault_makes_the_wing_stick():
    data=load_scene(SATELLITES/"leo_flat").to_dict()
    for fault,reason in (({"kind":"meteor"},"不认识的故障"),({"kind":"anchor_failed","anchor":"a99"},"不存在的锚点"),({"kind":"module_fault","object":"m9"},"不存在的物体"),
                         ({"kind":"wing_stuck","wing":"w9","at_deg":30,"torque_nm":1},"不存在的太阳翼"),({"kind":"cell_damage","point":[0,0]},"点和法线")):
        with pytest.raises(ValueError,match=reason):SceneSpec.from_dict({**data,"faults":[fault]})
    scene=SceneSpec.from_dict({**data,"faults":[{"kind":"wing_stuck","wing":"w1","at_deg":35,"torque_nm":.6},{"kind":"module_fault","object":"m1"},{"kind":"cell_damage","id":"d1","point":[.5,.3,0]}]})
    assert scene.wings[0]["stuck"]=={"at_deg":35.,"torque_nm":.6} and scene.objects[0]["faulty"] and not scene.objects[1]["faulty"] and load_scene(SATELLITES/"leo_flat").wings[0]["stuck"] is None
    c=Controller(scene=scene);assert c.snapshot()["objects"]["m1"]["faulty"] and c.snapshot()["anchors_failed"]==[] and c.physics.model.geom("damage_d1").id>=0
    assert SceneSpec.from_dict(scene.to_dict()).faults==scene.faults


def test_an_anchor_that_fails_holds_the_robot_once_and_is_walked_round_from_then_on():
    c=spacecraft("geo_box",{"kind":"anchor_failed","anchor":"a2"})
    assert navigation_route(c.scene,"a1","a3")==["a2","a3"] and navigation_route(c.scene,"a1","a3",avoid={"a2"})==["a5","a3"]
    with pytest.raises(Refused,match="已判为失效"):navigation_route(c.scene,"a1","a2",avoid={"a2"})
    task=Task(steps=[{"skill":"walk","params":{"to":"a3"},"retries":1}]);runner=run(c,task)
    assert runner.stage=="complete" and c.anchor_ids[c.support]=="a3" and [leg["anchor_id"] for leg in runner.completed_legs]==["a2","a5","a3"],runner.failure
    # The lock turned its whole travel and met nothing; the robot held, opened it again, and went another way.
    failed=[e for e in c.events if e["kind"]=="clamp_failed"];holds=[e for e in c.events if e["kind"]=="hold"]
    assert len(failed)==1 and failed[0]["anchor_id"]=="a2" and len(holds)==1 and "夹紧失败" in holds[0]["reason"] and c.snapshot()["anchors_failed"]==["a2"]
    with pytest.raises(Refused,match="已判为失效"):Runner(c,Walk(to="a2")).start()
    with pytest.raises(Refused,match="经过已判为失效"):Runner(c,Walk(route=["a6","a2"])).start()
    # Without a second try laid down, the walk stops there and says why.
    again=spacecraft("geo_box",{"kind":"anchor_failed","anchor":"a2"});stopped=run(again,Walk(to="a3"))
    assert stopped.stage=="failed" and "夹紧失败" in stopped.failure
    c.reset();assert c.bad_anchors==set()


def test_a_walk_can_end_beside_an_anchor_wherever_that_can_still_be_done():
    c=spacecraft("geo_box");runner=run(c,Walk(beside="a9"))
    assert runner.stage=="complete" and np.linalg.norm(c.scene.anchor(c.anchor_ids[c.support]).pose[:3,3]-c.scene.anchor("a9").pose[:3,3])<=Walk.BESIDE_M and c.anchor_ids[c.support]!="a9"
    already=run(c,Walk(beside="a9"));assert already.stage=="complete" and not already.completed_legs
    with pytest.raises(Refused,match="之一"):Runner(c,Walk(beside="a9",to="a1")).start()


def test_a_module_is_moved_from_slot_to_slot_and_sits_either_way_round():
    c=spacecraft("leo_flat",tools={"B":"gripper"});assert run(c,Walk(to="a5")).stage=="complete"
    assert c.slot_holder("bay")=="m1" and c.slot_holder("spare")=="m2" and c.slot_holder("park") is None
    assert run(c,GraspObject(object="m1")).stage=="complete"
    with pytest.raises(Exception,match="已有物体"):Runner(c,PlaceObject(slot="spare")).start()
    with pytest.raises(Exception,match="槽位不存在"):Runner(c,PlaceObject(slot="roof")).start()
    assert run(c,PlaceObject(slot="park")).stage=="complete"
    status=c.object_status("m1");assert status["slot"]=="park" and status["seated"] and status["seat_error_m"]<.004 and c.slot_holder("bay") is None
    seated=[e for e in c.events if e["kind"]=="object_seated"];assert len(seated)==1 and seated[0]["slot"]=="park"
    # The spare goes into the bay the first came out of, turned whichever way the arm can reach.
    assert run(c,GraspObject(object="m2")).stage=="complete" and run(c,PlaceObject(object="m2",slot="bay")).stage=="complete"
    assert c.object_status("m2")["slot"]=="bay" and c.snapshot()["objects"]["m2"]["seated"]
    bay=np.asarray(c.slot("bay")["pose"]);now=np.asarray(c.object_status("m2")["pose"])
    np.testing.assert_allclose(now[:3,3],bay[:3,3],atol=.004);assert abs(abs(now[:3,0] @ bay[:3,0])-1)<.01
    # It stays where it was put, and so does the spacecraft, also when the model's constants are worked out afresh,
    # as they are whenever a work part or the host's mass changes.
    c.step(1500);assert c.object_status("m2")["seat_error_m"]<.004 and not [e for e in c.events if e["kind"]=="hold"]
    c.set_environment(host_mass_kg=300.);c.step(500);host=c.snapshot()["host"]
    assert np.rad2deg(np.linalg.norm(host["angular_velocity_rad_s"]))<.05 and c.object_status("m1")["seat_error_m"]<.004 and c.object_status("m2")["seat_error_m"]<.004
    c.reset();assert c.slot_holder("bay")=="m1" and c.slot_holder("spare")=="m2" and c.object_status("m1")["seat_error_m"]<1e-6


def test_templates_make_tasks_for_the_scene_they_are_given():
    scene=load_scene(SATELLITES/"leo_flat")
    assert templates.standing_place(scene,[1.35,0,0],tool_end=True)=="a5" and templates.standing_place(scene,[.35,-.32,.3],tool_end=True)=="a3"
    with pytest.raises(Refused,match="无可达该位置"):templates.standing_place(scene,[0,3.,0])
    rounds=templates.patrol(scene,["a2","a4"]);assert [(step["skill"],*step["params"].values()) for step in rounds["steps"]]==[("walk","a2"),("observe","a2"),("walk","a4"),("observe","a4"),("walk","a1")]
    swap=templates.replace_module(SceneSpec.from_dict({**scene.to_dict(),"faults":[{"kind":"module_fault","object":"m2"}]}))
    assert [(step["skill"],*step["params"].values()) for step in swap["steps"]]==[("take_tool","h1"),("walk","a5"),("grasp","m2"),("place","m2","park"),("grasp","m1"),("place","m1","spare"),("walk","a1"),("stow_tool","h1")]
    wing=templates.assist_deployment(scene);assert [step["skill"] for step in wing["steps"]]==["take_tool","walk","deploy_wing","walk","stow_tool"] and wing["steps"][2]["on_failure"]["steps"][0]["skill"]=="assist_wing"
    # What a template writes is a task like any other: it is checked as one.
    for plan in (rounds,swap,wing):assert Task(**plan).steps
    bare=load_scene(SATELLITES/"geo_box")
    with pytest.raises(Refused,match="无位于槽位内"):templates.replace_module(bare)
    with pytest.raises(Refused,match="无该太阳翼"):templates.assist_deployment(bare)


@pytest.mark.parametrize("name",["patrol_leo_flat_cell_damage","replace_module_leo_flat_module_fault","deploy_leo_flat_wing_stuck","deploy_leo_flat_wing_jammed","patrol_geo_box_anchor_failed"])
def test_a_benchmark_case_ends_as_it_is_expected_to(name):
    row=run_case(name);assert row["passed"] and row["at_rest"] and row["host_turn_deg"]<3,row
    if name=="patrol_leo_flat_cell_damage":assert row["findings"]==["d1"] and row["observed"]==4
    if name=="replace_module_leo_flat_module_fault":assert row["modules"]=={"m1":"park","m2":"bay"} and row["tools"]=={"A":None,"B":None}
    if name=="deploy_leo_flat_wing_stuck":assert row["wings"]=={"w1":True} and row["skipped"]==1 and 0<row["peak_contact_force_n"]<20
    if name=="deploy_leo_flat_wing_jammed":assert not row["success"] and "无法推动" in row["failure"] and row["wings"]=={"w1":False} and not row["holds"]
    if name=="patrol_geo_box_anchor_failed":assert row["anchors_failed"]==["a2"] and len(row["holds"])==1 and row["observed"]==3


def test_the_report_lists_every_case_and_every_placeholder():
    rows=[{"case":case[0],"asset":case[1],"task":case[2][0],"faults":[fault["kind"] for fault in case[3]],"expected":case[4],"passed":True,"success":case[4]=="done","failure":None if case[4]=="done" else case[4],"wall_seconds":1.} for case in CASES]
    text=report(rows);listed=placeholders()
    assert len(CASES)==13 and all(f"`{case[0]}`" in text for case in CASES) and "占位参数" in text
    # Three templates, each with no fault and with at least one.
    for task in ("patrol","replace_module","assist_deployment"):
        with_fault=[case for case in CASES if case[2][0]==task and case[3]];without=[case for case in CASES if case[2][0]==task and not case[3]]
        assert with_fault and without,task
    assert {case[1] for case in CASES}=={"leo_flat","geo_box","ir_scope","compute_large"}
    assert any("leo_flat/mass.json" in item["where"] for item in listed) and any("robot.json: wing" in item["where"] for item in listed) and any("tools.json: gripper" in item["where"] for item in listed)
    assert all(f"`{item['where']}`" in text for item in listed)


def test_what_is_offered_in_a_scene_follows_what_the_scene_has_and_what_the_robot_carries():
    from wormlab.templates import offers,where_to
    said=lambda scene,**state:[item["title"] for item in offers(scene,**state)]
    plain=load_scene(ROOT/"scenes"/"01_ground.json");module=load_scene(ROOT/"scenes"/"examples"/"grasp_module.json");outlet=load_scene(ROOT/"scenes"/"examples"/"plug_socket.json")
    assert said(plain)==["按场景路线行走","巡检全部锚点"] and said(plain,selected="g2",standing="g0")[2:]==["走到 地面 3","抵近观察 地面 3"]
    # With nothing carried the gripper is fetched first; with the module in hand it is offered to be put back, and nothing else to be grasped.
    grasp=next(item for item in offers(module) if item["title"]=="抓取 模块 1")
    assert [step["skill"] for step in grasp["task"]["steps"]]==["take_tool","walk","grasp"] and "取抓手（工具座 1）" in said(module)
    assert "放回 模块 1" in said(module,tools={"A":None,"B":"gripper"},held={"B":"m1"}) and "抓取 模块 1" not in said(module,tools={"A":None,"B":"plug"})
    assert "向 插座 1 插入插头" in said(outlet) and said(outlet,tools={"A":None,"B":"plug"},plugged=("s1",))[-1]=="自 插座 1 拔出插头"
    assert where_to([plain,module],"replace_module") is None and where_to([plain],"patrol") is plain


def test_key_module_inspection_template_offers_and_multi_surface_standing():
    from wormlab.scenarios import Anchor
    from wormlab.tasks import decompose
    base=load_scene(ROOT/"scenes"/"01_ground.json").to_dict()
    # Add an opposite-face anchor directly underneath g2: standing_place must reject opposite-side anchors.
    under=Anchor("under","背面",np.array([[-1.,0,0,1.],[0,1.,0,0.],[0,0,-1.,-.2],[0,0,0,1.]]),"asset").to_dict()
    base["anchors"].append(under)
    base["inspections"]=[{"id":"ir_cam","name":"大口径红外相机","point":[.52,.15,0.],"normal":[0.,0.,1.],"distance_m":.26}]
    base["faults"]=[{"kind":"cell_damage","id":"flaw_ir_cam","point":[.52,.15,0.],"normal":[0.,0.,1.]}]
    sc=SceneSpec.from_dict(base)
    assert templates.standing_place(sc,[1.0,.25,0.])!="under"
    titles=[item["title"] for item in templates.offers(sc)]
    assert "关键模块巡检探伤" in titles and "探伤检查 大口径红外相机" in titles
    plan=templates.inspect_modules(sc)
    c=Controller(scene=sc);runner=run(c,Task(**plan))
    assert runner.stage=="complete" and c.anchor_ids[c.support]=="g0",runner.failure
    seen=[e for e in c.events if e["kind"]=="observed"]
    assert len(seen)==1 and seen[0]["findings"]==["flaw_ir_cam"] and seen[0]["params"]["label"]=="大口径红外相机"
    parsed=decompose("检查 大口径红外相机",sc)
    assert [step["skill"] for step in parsed]==["walk","observe"] and parsed[1]["params"]["label"]=="大口径红外相机"
