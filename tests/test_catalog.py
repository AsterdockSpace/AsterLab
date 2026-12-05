"""The robots and scenes there are to choose from, and another robot put to stand in a scene made for the first."""
import json

import numpy as np

from wormlab import catalog
from wormlab.config import ROOT,RobotConfig
from wormlab.controller import Controller
from wormlab.scenarios import load_scene


def longer(folder,scale=1.15):
    """A robot like the one the program starts with, its two long links longer, as another prototype might be."""
    raw=json.loads((ROOT/"config"/"robot.json").read_text(encoding="utf-8"));points=np.asarray(raw["zero_points_mm"],dtype=float)
    steps=np.diff(points,axis=0);steps[[2,4]]*=scale;raw["zero_points_mm"]=np.vstack((points[0],points[0]+np.cumsum(steps,axis=0))).tolist()
    raw["name"]="加长样机";raw["note"]="测试用：两段长杆加长"
    folder.mkdir(parents=True,exist_ok=True);path=folder/"longer.json";path.write_text(json.dumps(raw,ensure_ascii=False),encoding="utf-8")
    return path


def test_scenes_are_listed_by_where_they_lie():
    groups={group["group"]:group for group in catalog.scenes()}
    assert list(groups)==[key for key,_,_ in catalog.GROUPS]
    assert len(groups["built_in"]["entries"])==6 and {entry["path"].name for entry in groups["examples"]["entries"]}>={"grasp_module.json","plug_socket.json","solar_wing.json","tool_holders.json"}
    satellites=groups["satellites"]["entries"];assert len(satellites)==4 and all("占位" in entry["detail"] and "锚点" in entry["detail"] for entry in satellites)
    for group in groups.values():
        for entry in group["entries"]:assert entry["name"] and entry["path"].exists() and entry["detail"]


def test_robots_are_the_files_in_their_place(tmp_path,monkeypatch):
    monkeypatch.setattr(catalog,"ROBOTS",tmp_path/"robots")
    first=catalog.robots();assert len(first)==1 and first[0]["id"]=="default" and abs(first[0]["reach_m"]-1.2)<1e-9 and "七段长" in catalog.describe_robot(first[0])
    path=longer(tmp_path/"robots");both=catalog.robots()
    assert [entry["id"] for entry in both]==["default","longer"] and both[1]["name"]=="加长样机" and both[1]["reach_m"]>first[0]["reach_m"] and both[1]["path"]==path
    assert catalog.default_robot(RobotConfig()) and not catalog.default_robot(RobotConfig(path))


def test_another_robot_is_stood_in_a_scene_made_for_the_first(tmp_path):
    config=RobotConfig(longer(tmp_path));scene=load_scene(ROOT/"scenes"/"01_ground.json");stood=catalog.stand(scene,config)
    assert stood.initial_q_deg!=scene.initial_q_deg and scene.initial_q_deg==load_scene(ROOT/"scenes"/"01_ground.json").initial_q_deg
    c=Controller(config,stood);assert not c.physics.penetration() and c.anchor_ids[c.support]==scene.start_anchor
    # Its free end is over the first anchor of the route, a stand's height up.
    over=c.scene.anchor(scene.route[0]).mate("B")[:3,3];tip=c.physics.tcp("B")[:3,3];assert np.linalg.norm(tip[:2]-over[:2])<.002 and tip[2]>over[2]+.05


def test_robot_v2_models_and_aligned_anchor_base():
    ids={entry["id"]:entry for entry in catalog.robots()}
    assert {"default","worm_2_0","worm_2_0_077","worm_2_0_062","worm_2_0_047","anchor_05m"}<=set(ids)
    assert abs(ids["worm_2_0"]["reach_m"]-1.1749559)<1e-4 and abs(ids["worm_2_0_047"]["reach_m"]-.5522293)<1e-4
    # 0.77x standard tier stands on all nine built-in scenes at their native unscaled coordinates.
    cfg_077=RobotConfig(ids["worm_2_0_077"]["path"])
    for path in sorted((ROOT/"scenes").glob("*.json")):
        orig=load_scene(path);stood=catalog.stand(orig,cfg_077)
        np.testing.assert_allclose(stood.anchors[0].pose,orig.anchors[0].pose,atol=1e-12)
    # 0.62x slim tier stands on all 500 mm built-in scenes without scaling scene coordinates.
    cfg_062=RobotConfig(ids["worm_2_0_062"]["path"])
    for name in ("01_ground.json","02_wall.json","03_transition.json","benches/ground_rectangle.json","09_cylinder.json"):
        orig=load_scene(ROOT/"scenes"/name);stood=catalog.stand(orig,cfg_062)
        np.testing.assert_allclose(stood.anchors[0].pose,orig.anchors[0].pose,atol=1e-12)
    cfg_scaled=RobotConfig(ids["worm_2_0_047"]["path"])
    assert cfg_scaled.cad_model["anchor_base"]["roll_align_deg"]==15.0
    c_scaled=Controller(cfg_scaled,catalog.stand(load_scene(ROOT/"scenes"/"examples"/"panel_step_walk.json"),cfg_scaled))
    assert not c_scaled.physics.penetration()
    # Connector 3-gear train (Z=33:33 and 18:140, ratio 70:9): A starts clamped (~0 deg), B starts released (-350/+350/+45 deg).
    qa=np.rad2deg(c_scaled.physics.data.qpos[c_scaled.physics._lock_gears["A"]["qadr"]])
    qb=np.rad2deg(c_scaled.physics.data.qpos[c_scaled.physics._lock_gears["B"]["qadr"]])
    np.testing.assert_allclose(qa,[0.,0.,0.],atol=1e-6)
    np.testing.assert_allclose(qb,[-350.,350.,45.],atol=1e-6)


def test_stand_chooses_branch_that_can_descend_on_cylinder_for_077():
    from wormlab.kinematics import Kinematics
    from wormlab.planning import LINE_TOLERANCE_M,_linear_cartesian
    from wormlab.scene import CollisionChecker
    cfg=RobotConfig(ROOT/"config"/"robots"/"worm_2_0_077.json")
    stood=catalog.stand(load_scene(ROOT/"scenes"/"09_cylinder.json"),cfg)
    start=stood.anchor(stood.start_anchor);first=stood.anchor(stood.route[0])
    kin=Kinematics(cfg);sp=start.mate("A");chk=CollisionChecker(cfg,"A",sp,stood)
    q0=np.deg2rad(stood.initial_q_deg)
    assert chk.spare(q0)[0]>.01
    path,_,_,_=_linear_cartesian(kin,chk,q0,kin.free_pose(q0,"A",sp),first.mate("B"),"A",sp,tolerance=LINE_TOLERANCE_M)
    assert path is not None
