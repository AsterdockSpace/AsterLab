import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wormlab.config import ROOT
from wormlab.controller import Controller,Refused
from wormlab.kinematics import pose_error,transform
from wormlab.recording import Recorder,validate_episode,export_npz
from wormlab.rendering import View
from wormlab.routes import RouteRunner
from wormlab.scenarios import MAX_ANCHORS,SceneSpec,load_scene


def ground():
    return Controller(scene=load_scene(ROOT/"scenes"/"01_ground.json"))


def test_motion_target_never_creates_or_moves_a_scene_anchor():
    c=ground();before=[a.pose.copy() for a in c.scene.anchors]
    c.set_target(c.physics.tcp(c.free_end))
    with pytest.raises(Refused,match="未对准锚点"):c.request_transfer()
    assert len(c.scene.anchors)==5
    for a,t in zip(c.scene.anchors,before):np.testing.assert_array_equal(a.pose,t)
    assert c.attached=={"A":True,"B":False}


def test_registered_anchor_mating_normals_are_opposite_for_two_ends():
    c=ground();a=c.scene.anchor("g1")
    np.testing.assert_allclose(a.mate("A")[:3,2],-a.mate("B")[:3,2],atol=1e-12)
    np.testing.assert_allclose(a.mate("A")[:3,3],a.mate("B")[:3,3])


def test_gripper_holding_prop_cannot_also_dock_to_anchor():
    c=ground();c.prop_held=c.free_end
    assert not c.docking_status("g1")["ready"]
    with pytest.raises(Refused,match="握持展示牌"):c.request_transfer("g1")


def test_anchor_position_rotation_persistence_and_topology(tmp_path):
    c=ground();pose=c.scene.anchor("g2").pose.copy();pose[:3,3]+=[.02,.03,.01]
    pose[:3,:3]=Rotation.from_euler("xyz",[10,20,30],degrees=True).as_matrix()
    c.edit_anchor("g2",pose);created=c.add_anchor(transform(position=[2.5,0,.12]),"额外锚点")
    c.scene.route.append(created.id)
    path=tmp_path/"scene.json";c.scene.save(path);loaded=load_scene(path)
    np.testing.assert_allclose(loaded.anchor("g2").pose,pose)
    assert loaded.route[-1]==created.id and len(loaded.anchors)==6
    c.remove_anchor(created.id);assert created.id not in c.scene.route
    with pytest.raises(Refused):c.remove_anchor("g0")
    with pytest.raises(ValueError):c.remove_anchor("missing")


def test_editing_support_is_an_explicit_scene_reset():
    c=ground();old=c.physics.tcp("A");pose=c.scene.anchor("g0").pose.copy();pose[0,3]+=.15
    c.edit_anchor("g0",pose)
    assert abs(c.physics.tcp("A")[0,3]-old[0,3]-.15)<1e-9
    assert c.events[-1]["kind"]=="anchor_edited" and c.events[-1]["reset_pose"]


def test_bad_scene_references_and_nonfinite_pose_rejected():
    data=ground().scene.to_dict();data["route"].append("nonexistent")
    with pytest.raises(ValueError):SceneSpec.from_dict(data)
    data=ground().scene.to_dict();data["anchors"][1]["pose"][0][3]=float("nan")
    with pytest.raises(ValueError):SceneSpec.from_dict(data)


def test_live_jog_has_limited_commands_and_cannot_switch_support():
    c=ground();target=c.physics.tcp(c.free_end);target[1,3]+=.006
    assert c.jog_to(target)
    assert c.phase=="JOGGING"
    with pytest.raises(Refused):c.request_transfer("g1")
    previous=c.physics.desired_velocity.copy()
    for _ in range(650):
        c.step()
        velocity=c.physics.desired_velocity.copy()
        assert np.max(np.abs(velocity))<=c.config.vmax+1e-7
        assert np.max(np.abs(velocity-previous))<=c.config.amax*c.config["timestep_s"]+1e-7
        previous=velocity
    error,_=pose_error(c.physics.tcp(c.free_end),target)
    assert error<.0025 and c.support=="A"


def test_routing_failure_is_reported_without_detaching_support():
    c=ground();runner=RouteRunner(c,loop=False);runner.start();job=runner.request()
    assert job["anchor_id"]=="g1"
    runner.fail("模拟规划失败")
    assert not runner.active and runner.failure=="模拟规划失败"
    assert c.attached["A"] and not c.attached["B"]


def test_repeated_hold_does_not_flood_events_or_change_command():
    c=ground();c.stop("持续条件");desired=c.physics.desired.copy();count=len(c.events)
    for _ in range(100):c.stop("持续条件")
    assert len(c.events)==count
    np.testing.assert_array_equal(c.physics.desired,desired)


def test_first_person_projection_and_synchronized_recording(tmp_path):
    c=ground();view=View(c.physics,320,240)
    try:
        assert view.project([0,0,.2]) is None
        recorder=Recorder(c.config,output=tmp_path/"episode")
        for _ in range(3):
            c.step(50);overview=view.render();eye=view.render_first_person(c.free_end)
            camera=view.first_person_calibration(c.free_end)
            assert eye.shape==(320,480,3) and np.std(eye)>5
            assert camera["active_end"]==c.free_end
            assert np.isfinite(view.project(c.physics.tcp(c.free_end)[:3,3])).all()
            recorder.capture(c.snapshot(),overview,view.calibration(),eye,camera)
        path=recorder.close();result=validate_episode(path)
        assert result["success"] and result["images"]==result["first_person_images"]==3
        data=np.load(export_npz(path));assert len(data["first_person_image_path"])==3
    finally:view.close()


def test_camera_identity_mismatch_is_rejected(tmp_path):
    c=ground();r=Recorder(c.config,output=tmp_path/"bad")
    for _ in range(2):
        c.step(50);r.capture(c.snapshot(),np.zeros((8,8,3),dtype=np.uint8),{},np.zeros((8,8,3),dtype=np.uint8),{"active_end":"A"})
    result=validate_episode(r.close());assert not result["success"]
    assert any("活动末端" in e for e in result["errors"])


@pytest.mark.parametrize("filename",["01_ground.json","02_wall.json","03_transition.json","04_obstacles.json"])
def test_builtin_scene_start_is_valid_and_has_an_explicit_route(filename):
    from wormlab.scene import CollisionChecker
    c=Controller(scene=load_scene(ROOT/"scenes"/filename))
    assert c.scene.route
    assert CollisionChecker(c.config,c.support,c.anchor,c.scene).valid(c.physics.q)
    assert c.scene.anchor(c.scene.route[0]) is not None


def test_stepping_runs_one_step_without_pausing_simulation():
    c=ground();c.set_speed_limit(30);runner=RouteRunner(c,loop=False);runner.start()
    def drive():
        for _ in range(4000):
            if not runner.active or runner.waiting or runner.paused:return
            if runner.needs_plan:
                job=runner.request()
                if job:runner.accept(c.plan_target())
            c.step(25);runner.update()
        raise AssertionError("步进没有停下")
    runner.step();drive()
    assert runner.active and runner.waiting and not runner.paused and not runner.single
    assert runner.index==1 and runner.stage=="request" and c.support=="B" and c.phase=="IDLE"
    assert [leg["anchor_id"] for leg in runner.completed_legs]==[runner.route[0]]
    # Simulation keeps advancing normally without starting the next step.
    before=c.time;c.step(25);runner.update()
    assert c.time>before and runner.waiting and not runner.paused and not runner.needs_plan and runner.index==1
    runner.step();drive()
    assert runner.waiting and not runner.paused and runner.index==2 and len(runner.completed_legs)==2
    # resume() continues continuous execution from the current step without pausing.
    runner.resume()
    for _ in range(4000):
        if runner.needs_plan:
            job=runner.request()
            if job:runner.accept(c.plan_target())
        c.step(25);runner.update()
        if runner.index==4:break
    assert runner.active and not runner.waiting and not runner.paused and runner.index==4
