import numpy as np
import pytest

import wormlab.skills.inserting as inserting
from wormlab import tooling
from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.intent import Refused,Trajectory
from wormlab.kinematics import transform
from wormlab.objects import insert_settings,true_pose
from wormlab.scenarios import SceneSpec,load_scene
from wormlab.skills import Extract,Insert,Runner
from wormlab.tasks import decompose,load_task

EXAMPLE=ROOT/"scenes"/"examples"/"plug_socket.json"


def beside_start(misplaced=(0,0),tool="plug"):
    """The ground scene with the plug tool on end B and a socket facing up on a panel within reach of the start."""
    scene=load_scene(ROOT/"scenes"/"01_ground.json")
    scene.obstacles=list(scene.obstacles)+[{"name":"panel","type":"box","position":[.35,-.3,.105],"size":[.08,.07,.105]}]
    scene.sockets=[{"id":"s1","name":"插座 1","pose":transform(np.diag([1.,-1.,-1.]),[.35,-.3,.25]).tolist(),"depth_m":.03,"misplaced_m":list(misplaced)}]
    scene.tools["B"]=tool
    return Controller(scene=SceneSpec.from_dict(scene.to_dict()))


def run(c,skill):
    runner=Runner(c,skill);runner.start();runner.run()
    return runner


def over(c,point):
    """Bring the plug, pointing down, to a point, by an ordinary planned move."""
    tip=transform(np.diag([1.,-1.,-1.]),point);pose=tooling.tcp_for_mount(c.physics.kin,"B",tip @ transform(position=[0,0,-tooling.catalogue()["tools"]["plug"]["tip_m"]]),c.backend.q)
    c.submit(Trajectory("test",c.plan_target(pose,lock=6))).require()
    while c.phase=="MOVING":c.step(50)
    assert c.phase=="IDLE"
    return pose


def test_a_scene_lists_sockets_and_says_how_far_each_really_is_from_where_it_is_drawn():
    scene=load_scene(EXAMPLE);socket=scene.sockets[0]
    assert (socket["id"],socket["depth_m"],socket["misplaced_m"])==("s1",.03,[.003,0]) and SceneSpec.from_dict(scene.to_dict()).sockets==scene.sockets
    np.testing.assert_allclose(true_pose(socket)[:3,3]-np.asarray(socket["pose"])[:3,3],[.003,0,0],atol=1e-12)
    data=scene.to_dict()
    for change,reason in (({"depth_m":.2},"深度"),({"misplaced_m":[.02,0]},"偏移"),({"pose":[0]},"位姿")):
        with pytest.raises(ValueError,match=reason):SceneSpec.from_dict({**data,"sockets":[{**socket,**change}]})
    # The contact geometry stands where the socket really is; the clearance model where the scene says.
    c=Controller(scene=scene);real=c.physics.body_pose(c.physics.model.body("outlet_0").id);drawn=c._checker().physics.model.body_pos[c._checker().physics.model.body("outlet_0").id]
    np.testing.assert_allclose(real[:3,3],true_pose(socket)[:3,3],atol=1e-9);np.testing.assert_allclose(drawn,np.asarray(socket["pose"])[:3,3],atol=1e-9)
    assert c.snapshot()["sockets"]=={"s1":{"depth_m":None,"across_m":None,"latched":False}} and c.snapshot()["tool_force_n"]=={"A":None,"B":None}


def test_the_work_part_reports_the_force_of_what_it_touches():
    c=beside_start();assert c.snapshot()["tool_force_n"]["B"]==[0.,0.,0.]
    # Command the joints to put the tip 3 mm into the panel beside the socket: the panel pushes back, upwards.
    start=over(c,[.40,-.3,.23]);down=start.copy();down[:3,3]+=[0,0,-.023]
    goal=c.physics.kin.solve(down,c.backend.q,c.support,c.anchor,local=True,lock=(6,c.backend.q[6])).q;q=c.backend.q.copy()
    for step in range(1,301):
        c.backend.desired=q+(goal-q)*step/300;c.backend.advance()
    for _ in range(500):c.backend.advance()
    c.backend.observe();force=c.backend.tool_force("B")
    assert force[2]>5 and abs(c.tool_tip()[2,3]-.21)<.001 and c.snapshot()["tool_force_n"]["B"][2]==pytest.approx(force[2])


def test_a_move_that_feels_its_way_stops_on_the_force_against_it():
    c=beside_start();start=over(c,[.40,-.3,.24]);down=start.copy();down[:3,3]+=[0,0,-.03]
    # The plan may not go into the panel: only a move that is to feel its way is let try, and only a straight one.
    line=c.plan_target(down,lock=6,line=True);assert not line.success
    up=start.copy();up[:3,3]+=[0,0,.03];line=c.plan_target(up,lock=6,line=True,pace=.25);assert line.success
    quick=c.plan_target(up,lock=6,line=True);assert line.trajectory.duration>2*quick.trajectory.duration
    with pytest.raises(Refused,match="没有这些设置"):c.submit(Trajectory("test",line,guard={"speed":1})).require()
    with pytest.raises(Refused,match="直线进退"):c.submit(Trajectory("test",c.plan_target(up,lock=6),guard={})).require()
    # Up through free air: nothing is met, and the move ends where it was planned to.
    c.submit(Trajectory("test",line,guard={"stop_force_n":5.})).require()
    while c.phase=="MOVING":c.step(50)
    done=c.last_execution;assert done["guarded"] and not done["stopped_by_force"] and done["peak_force_n"]==0 and abs(done["travel_m"]-.03)<.001 and len(done["force_curve"])>10
    bare=beside_start(tool=None);bare_line=bare.plan_target(bare.backend.tcp("B") @ transform(position=[0,0,-.02]),line=True)
    with pytest.raises(Refused,match="感知接触力"):bare.submit(Trajectory("test",bare_line,guard={})).require()


def test_a_plug_goes_home_into_a_socket_that_is_where_the_scene_says():
    c=beside_start();skill=Insert(socket="s1");runner=run(c,skill);limits=insert_settings(c.config)
    assert runner.stage=="complete",runner.failure
    assert [leg["kind"] for leg in runner.completed_legs]==["insert_approach","insert_push"] and c.intent_source=="skill:insert"
    status=c.insertion_status("s1");found=c.snapshot()["sockets"]["s1"]
    assert abs(status["depth_m"]-.029)<=limits["depth_tolerance_m"] and status["latched"] and found["latched"] and abs(found["depth_m"]-.029)<.001
    assert skill.pushed["peak_force_n"]<1 and skill.pushed["yielded_m"]<5e-4 and not skill.pushed["stopped_by_force"]
    assert [e["latched"] for e in c.events if e["kind"]=="plug_inserted"]==[True]
    with pytest.raises(Exception,match="已在该插座内"):Runner(c,Insert(socket="s1")).start()
    # In the socket the end cannot be taken straight to the side: the socket is in the way.
    aside=c.backend.tcp("B").copy();aside[:3,3]+=[.05,0,0]
    there=c.physics.kin.solve(aside,c.backend.q,c.support,c.anchor,local=True,lock=(6,c.backend.q[6])).q;assert not c._checker().edge(c.backend.q,there)
    out=run(c,Extract(socket="s1"));assert out.stage=="complete",out.failure
    status=c.insertion_status("s1");assert status["depth_m"]<-limits["standoff_m"]/2 and not status["latched"]
    with pytest.raises(Exception,match="不在该插座内"):Runner(c,Extract(socket="s1")).start()
    assert not [e for e in c.events if e["kind"]=="hold"]


@pytest.mark.parametrize("misplaced",[(.003,.003),(.005,0)])
def test_the_funnel_and_yielding_sideways_lead_a_plug_into_a_socket_that_is_not_where_the_scene_says(misplaced):
    c=beside_start(misplaced);skill=Insert(socket="s1");runner=run(c,skill);limits=insert_settings(c.config)
    assert runner.stage=="complete",runner.failure
    pushed=skill.pushed;found=c.snapshot()["sockets"]["s1"]
    # It was pushed aside by about as much as the socket was out, less the play in the bore, and met only a few newtons.
    assert .5*np.hypot(*misplaced)<pushed["yielded_m"]<=limits["comply_limit_m"]+1e-9 and 1<pushed["peak_force_n"]<limits["stop_force_n"]
    assert found["latched"] and found["across_m"]<=limits["latch_across_m"] and abs(found["depth_m"]-.029)<.0015
    # The force against it along the way is kept: nothing until the mouth, then the funnel.
    curve=np.asarray(pushed["force_curve"]);assert len(curve)>50 and abs(curve[curve[:,0]<.02,1]).max()<.2 and curve[:,1].max()>.3
    assert run(c,Extract(socket="s1")).stage=="complete"


def test_without_yielding_the_same_plug_sticks_and_is_drawn_out_again(monkeypatch):
    real=inserting._guard
    monkeypatch.setattr(inserting,"_guard",lambda limits,stop:{**real(limits,stop),"comply_n_s_per_m":None})
    c=beside_start((.005,0));skill=Insert(socket="s1");runner=run(c,skill);limits=insert_settings(c.config)
    assert runner.stage=="failed" and runner.failure.startswith("卡阻：") and skill.pushed["stopped_by_force"]
    assert skill.pushed["contact_force_n"]>=limits["stop_force_n"] and skill.status["depth_m"]<.02 and not skill.status["latched"]
    # Stopped by the force, not by a fault, and left standing clear of the socket.
    assert [leg["kind"] for leg in runner.completed_legs]==["insert_approach","insert_push","insert_withdraw"]
    assert c.phase=="IDLE" and c.insertion_status("s1")["depth_m"]<-limits["standoff_m"]/2 and not [e for e in c.events if e["kind"]=="hold"]


def test_the_example_task_plugs_in_and_out_and_returns_the_tool():
    c=Controller(scene=load_scene(EXAMPLE));task=load_task(ROOT/"tasks"/"插拔.json");runner=Runner(c,task);runner.start()
    assert runner.run() and [o["outcome"] for o in task.outcomes]==["done"]*6,runner.failure
    assert c.tools=={"A":None,"B":None} and c.anchor_ids[c.support]=="g0" and [e["latched"] for e in c.events if e["kind"]=="plug_inserted"]==[True]
    assert decompose("从 工具座 2 取插拔工具，走到 地面 3，插入 插座 1，拔出 插座 1",c.scene)==[
        {"skill":"take_tool","params":{"holder":"h2"}},{"skill":"walk","params":{"to":"g2"}},{"skill":"insert","params":{"socket":"s1"}},{"skill":"extract","params":{"socket":"s1"}}]
