import hashlib
import mujoco
import numpy as np
import pytest
from PIL import Image

from wormlab.config import ROOT,RobotConfig
from wormlab.controller import Controller,Refused
from wormlab.kinematics import Kinematics,inverse,pose_error,transform
from wormlab.rendering import View
from wormlab.routes import RouteRunner,navigation_route
from wormlab.scenarios import FLIP_B,load_scene
from wormlab.scene import CollisionChecker


def test_seven_single_axis_motors_and_rigid_right_angles_in_every_pose():
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"));model=c.physics.model
    assert model.nv==19  # robot base 6, seven scalar joint velocities, host body 6
    assert c.physics.host_vadr==13  # the robot's coordinates come first
    assert all(model.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE for j in c.physics.joint_ids)
    assert sum(model.jnt_type==mujoco.mjtJoint.mjJNT_HINGE)==7
    for q in np.random.default_rng(123).uniform(-2.8,2.8,(100,7)):
        points,frames,_=c.physics.kin.local(q)
        vectors=np.diff(points,axis=0)
        np.testing.assert_allclose(np.einsum("ij,ij->i",vectors[:-1],vectors[1:]),0,atol=1e-14)
    assert all(model.body(f"motor_housing_{i}").jntnum[0]==0 for i in range(1,8))


@pytest.mark.parametrize("end",["A","B"])
def test_camera_stays_coaxial_outside_end_housing(end):
    from wormlab.camera_safety import LENS_AXIAL_OFFSET_M
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"))
    c.physics.place(c.physics.q,"A",transform(position=[0,0,3]))
    view=View(c.physics,320,240)
    try:
        camera=view.first_person_calibration(end);world=np.asarray(camera["camera_optical_to_world"]);tcp=c.physics.tcp(end)
        expected=tcp[:3,2]*(-1 if end=="A" else 1)
        np.testing.assert_allclose(world[:3,3],tcp[:3,3]+expected*LENS_AXIAL_OFFSET_M,atol=1e-12)
        np.testing.assert_allclose(world[:3,2],expected,atol=1e-12)
        target=tcp[:3,3]+.4*expected
        local=world[:3,:3].T @ (target-world[:3,3]);pixel=np.asarray(camera["intrinsics"]) @ local
        np.testing.assert_allclose(pixel[:2]/pixel[2],[240,160],atol=1e-10)
        assert np.std(view.render_first_person(end))>2
    finally:view.close()


def test_blue_sign_original_aspect_and_back_center_port():
    scene=load_scene(ROOT/"scenes/03_transition.json");prop=scene.prop
    with Image.open(ROOT/"assets"/prop["texture"]) as image:
        assert image.size==(1130,574)
        assert prop["size_m"][0]/prop["size_m"][2]==pytest.approx(image.width/image.height)
    local=inverse(np.asarray(prop["board_pose"])) @ np.asarray(prop["port_pose"])
    np.testing.assert_allclose(local[:3,3],[0,.05,0],atol=1e-12)
    np.testing.assert_allclose(scene.prop_grasp_pose("B"),scene.prop_grasp_pose("A") @ FLIP_B)
    assert prop["return_route"][-1]==scene.start_anchor and scene.loop


def test_sign_release_requires_original_placement_and_preserves_support():
    c=Controller(scene=load_scene(ROOT/"scenes/03_transition.json"))
    with pytest.raises(Refused):c.grasp_prop()
    with pytest.raises(Refused):c.put_down_prop()
    c.prop_held="B";c._prop_offset=np.eye(4)
    pose=np.asarray(c.scene.prop["board_pose"]);high=pose.copy();high[2,3]+=.2;c.physics.set_prop_pose(high)
    with pytest.raises(Refused):c.put_down_prop()
    assert c.prop_held=="B" and c.attached=={"A":True,"B":False}
    c.physics.set_prop_pose(pose);c.put_down_prop()
    assert c.prop_held is None and c.events[-1]["kind"]=="prop_placed"
    np.testing.assert_allclose(c.physics.prop_pose(),pose,atol=1e-12)


def test_carried_sign_is_included_in_planning_collision_checks():
    c=Controller(scene=load_scene(ROOT/"scenes/03_transition.json"))
    assert CollisionChecker(c.config,c.support,c.anchor,c.scene).valid(c.physics.q)
    through_floor=transform(position=[-1,-.5,0])
    offset=inverse(c.physics.tcp(c.free_end)) @ through_floor
    check=CollisionChecker(c.config,c.support,c.anchor,c.scene,payload=offset).check(c.physics.q)
    assert not check.valid and "board_back" in check.reason


def test_navigation_uses_intermediate_anchors_and_rejects_isolated_target():
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"))
    assert navigation_route(c.scene,"g0","g4")==["g1","g2","g3","g4"]
    assert navigation_route(c.scene,"g0","g0")==[]
    isolated=c.add_anchor(transform(position=[10,0,.12]))
    with pytest.raises(Refused):navigation_route(c.scene,"g0",isolated.id)


def test_selected_anchor_navigation_actually_docks_at_destination():
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"))
    route=navigation_route(c.scene,"g0","g4");runner=RouteRunner(c,loop=False,route=route);runner.start()
    for _ in range(10000):
        if runner.needs_plan:
            job=runner.request()
            if job:runner.accept(c.plan_target())
        c.step(25);runner.update()
        if not runner.active:break
    assert runner.failure is None and runner.cycles==1
    assert c.anchor_ids[c.support]=="g4" and sum(c.attached.values())==1
    assert len(runner.completed_legs)==4


@pytest.mark.parametrize("filename",["benches/ground_rectangle.json","benches/wall_rectangle.json","07_floor_wall_return.json","09_cylinder.json"])
def test_new_scenes_have_valid_initial_pose_and_closed_routes(filename):
    c=Controller(scene=load_scene(ROOT/"scenes"/filename))
    assert CollisionChecker(c.config,c.support,c.anchor,c.scene).valid(c.physics.q)
    assert c.scene.route[-1]==c.scene.start_anchor and c.scene.loop
    assert set(c.scene.route)=={a.id for a in c.scene.anchors}
    if c.scene.id=="cylinder":
        assert len(c.scene.anchors)==9
        for a in c.scene.anchors:
            radial=a.pose[:3,3]-np.array([a.pose[0,3],0,.75])
            assert np.linalg.norm(radial)==pytest.approx(.57)
            np.testing.assert_allclose(a.pose[:3,2],radial/.57,atol=1e-12)


def test_ik_command_leaves_room_before_hard_joint_stops():
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"))
    result=c.plan_target(c.scene.anchor("g1").mate(c.free_end));assert result.success
    assert np.all(result.ik.q>=c.config.limits[:,0]+np.deg2rad(.999))
    assert np.all(result.ik.q<=c.config.limits[:,1]-np.deg2rad(.999))
