import numpy as np
import pytest

from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.intent import Refused
from wormlab.rendering import View
from wormlab.scenarios import load_scene
from wormlab.skills import Observe,Runner
from wormlab.tasks import Task,decompose
from wormlab.viewing import IMAGE,camera_pose,candidates,measure,settings


def scene(name="01_ground"):
    return Controller(scene=load_scene(ROOT/"scenes"/f"{name}.json"))


def observe(c,**params):
    skill=Observe(**params);runner=Runner(c,skill);runner.start();runner.run()
    return runner,skill


def test_the_camera_is_where_the_model_has_it():
    c=scene();p=c.physics
    for end in "AB":
        cid=p.model.camera(f"eye_{end}").id;pose=camera_pose(c.config,end,p.tcp(end))
        np.testing.assert_allclose(pose[:3,3],p.data.cam_xpos[cid],atol=1e-9)
        np.testing.assert_allclose(pose[:3,:3],p.data.cam_xmat[cid].reshape(3,3) @ np.diag([1,-1,-1]),atol=1e-9)


def test_observation_poses_look_straight_at_the_point_from_the_set_distance():
    c=scene();point=np.array([.4,.1,.3]);camera=camera_pose(c.config,"B",c.physics.tcp("B"));tilts=[]
    for tilt,pose in candidates(c.config,"B",point,[0,0,-1],camera,.2):
        seen=measure(c.config,camera_pose(c.config,"B",pose),point);tilts.append(tilt)
        assert seen["in_view"] and seen["offset"]<1e-6 and abs(seen["distance_m"]-.2)<1e-9
        line=camera_pose(c.config,"B",pose)[:3,2]
        assert abs(np.rad2deg(np.arccos(np.clip(line @ [0,0,-1],-1,1)))-tilt)<1e-6
    assert tilts==sorted(tilts) and tilts[0]==0 and max(tilts)==settings(c.config)["tilt_max_deg"]
    assert measure(c.config,camera,camera[:3,3]-camera[:3,2])["in_view"] is False


def test_an_anchor_is_brought_into_the_middle_of_the_picture():
    c=scene();runner,skill=observe(c,target="g1");limits=settings(c.config)
    assert runner.stage=="complete" and c.phase=="IDLE" and c.intent_source=="skill:observe"
    seen=skill.seen
    assert seen["in_view"] and seen["offset"]<=limits["centre_tolerance"] and abs(seen["distance_m"]-limits["distance_m"])<=limits["distance_tolerance_m"]
    assert seen["blocked_by"] is None and seen["still"] and seen["end"]=="B"
    event=[e for e in c.events if e["kind"]=="observed"]
    assert len(event)==1 and event[0]["params"]=={"target":"g1"} and event[0]["viewpoint"]==0
    # The rendered picture agrees: the anchor's socket is drawn around the pixel the point was said to fall on.
    view=View(c.physics,320,240)
    try:
        objects=view.first_person_segmentation("B")[:,:,0];model=c.physics.model
        socket=np.array([[model.body(int(model.geom_bodyid[g])).name=="anchor_slot_1" if g>=0 else False for g in row] for row in objects])
    finally:view.close()
    rows,columns=np.nonzero(socket);assert len(rows)>200
    np.testing.assert_allclose([columns.mean()+.5,rows.mean()+.5],seen["pixel"],atol=1.)
    assert objects.shape==IMAGE[::-1]
    # Looking again finds it already in view and moves nothing.
    again,_=observe(c,target="g1");assert again.stage=="complete" and not again.completed_legs
    assert len(runner.completed_legs)==1 and runner.completed_legs[0]["kind"]=="observe"


def test_a_point_on_an_obstacle_is_looked_at_face_on_and_what_hides_a_point_is_named():
    c=scene("04_obstacles");runner,skill=observe(c,point=[.38,-.065,.5],normal=[0,-1,0])
    assert runner.stage=="complete",runner.failure
    camera=camera_pose(c.config,c.free_end,c.physics.tcp(c.free_end))
    np.testing.assert_allclose(camera[:3,2],[0,1,0],atol=.02);np.testing.assert_allclose(camera[:3,3],[.38,-.315,.5],atol=.005)
    behind=c.sight([.38,.2,.5])
    assert behind["in_view"] and behind["blocked_by"]=="pillar_1"
    assert Observe(point=[.38,.2,.5],distance_m=behind["distance_m"])._judge(c,behind)=="视线被 pillar_1 遮挡"


def test_out_of_reach_and_ill_formed_targets_are_turned_down_with_the_reason():
    c=scene();runner,_=observe(c,target="g3")
    assert runner.stage=="failed" and runner.failure=="机械臂无法到达可观察目标的位姿" and c.phase=="IDLE"
    for params,reason in (({"target":"g0"},"支撑端所在的锚点"),({},"锚点或目标点之一"),({"target":"g1","point":[0,0,0]},"锚点或目标点之一"),
                          ({"point":[0,0]},"三个有限坐标"),({"point":[0,0,0],"normal":[0,0,0]},"法线"),({"target":"g1","distance_m":3},"观察距离"),({"target":"nowhere"},"锚点不存在")):
        with pytest.raises(Refused,match=reason):Runner(c,Observe(**params)).start()


def test_another_view_is_tried_when_no_path_leads_to_the_first():
    c=scene();skill=Observe(target="g1");runner=Runner(c,skill);runner.start();turned_down=1
    while runner.active:
        if runner.needs_plan and runner.request():
            if turned_down:turned_down-=1;runner.reject("注入规划失败")
            else:runner.accept(runner.solve())
        if not runner.active:break
        c.step(25);runner.update()
    # The next view is from another side, not the same one rolled differently.
    assert runner.stage=="complete" and skill.viewpoint==6 and skill.seen["offset"]<=settings(c.config)["centre_tolerance"]


def test_walking_and_observing_are_put_together_in_a_task():
    c=scene();requests=decompose("走到 地面 2，观察 地面 3，回到 地面 1",c.scene)
    assert requests==[{"skill":"walk","params":{"to":"g1"}},{"skill":"observe","params":{"target":"g2"}},{"skill":"walk","params":{"to":"g0"}}]
    task=Task(name="巡检",steps=requests);runner=Runner(c,task);runner.start()
    assert runner.run() and [o["outcome"] for o in task.outcomes]==["done"]*3 and c.anchor_ids[c.support]=="g0"
    assert [leg["kind"] for leg in runner.completed_legs]==["dock","observe","dock"]
    assert [e["params"] for e in c.events if e["kind"]=="observed"]==[{"target":"g2"}]


def test_an_end_still_seated_is_pulled_out_before_a_way_round_is_sought():
    # Standing on the wall with the other end still in the floor anchor it left, looking at the anchor above.
    c=scene("07_floor_wall_return");task=Task(steps=[{"skill":"walk","params":{"to":"t3"}},{"skill":"observe","params":{"target":"t4"}}])
    runner=Runner(c,task);runner.start();runner.run(until=lambda:task.index==1)
    assert c.anchor_ids=={"A":"t2","B":"t3"} and c.docking_status("t2")["position_error_m"]<.004
    assert runner.run() and runner.stage=="complete",runner.failure
    moves=[event["method"] for event in c.events if event["kind"]=="execution_started"]
    assert moves[-1].startswith("沿旧锚点法线退出 → ")
