import mujoco
import numpy as np
import pytest

from wormlab.camera_safety import blocked_geometry,signed_distance,NEAR_CLIP_M,FAR_CLIP_M
from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.kinematics import inverse,transform
from wormlab.recording import Recorder,validate_episode,export_npz
from wormlab.rendering import View
from wormlab.scenarios import load_scene


def free_space_controller(prop=False):
    c=Controller(scene=load_scene(ROOT/"scenes"/("03_transition.json" if prop else "01_ground.json")))
    c.physics.place(c.physics.q,"A",transform(position=[0,0,3]))
    return c


@pytest.mark.parametrize("end",["A","B"])
def test_optical_origins_and_near_planes_are_outside_all_robot_solids(end):
    c=free_space_controller();view=View(c.physics,320,240)
    try:
        status=view.first_person_status(end)
        assert status["frame_valid"],status
        assert not status["blocked_by"]
        rgb=view.render_first_person(end)
        assert rgb.mean()>5 and rgb.std()>2
        assert view.eye_status[end]["visibility"]=="clear"
    finally:view.close()


def test_hidden_anchor_reservations_do_not_inflate_clip_distances():
    c=free_space_controller();m=c.physics.model
    assert m.stat.extent>10  # reserved anchor slots are still at z=-10 m
    assert m.vis.map.znear*m.stat.extent==pytest.approx(NEAR_CLIP_M,rel=1e-6)
    assert m.vis.map.zfar*m.stat.extent==pytest.approx(FAR_CLIP_M,rel=1e-6)


def test_near_plane_intersection_is_detected_before_it_can_cut_into_ground():
    c=free_space_controller();rotation=np.diag([1,-1,-1])
    assert "platform_visual" in blocked_geometry(c.physics,np.array([2,0,.0005]),rotation)
    # The infinite collision plane is hidden; outside the finite platform the
    # raw sensor sees the orbital sky, not a rendered floor intersection.
    assert not blocked_geometry(c.physics,np.array([5,0,.0005]),rotation)
    assert not blocked_geometry(c.physics,np.array([5,0,.01]),rotation)


def test_center_hole_camera_retains_docked_anchor_in_raw_image():
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"));view=View(c.physics,320,240)
    try:
        rgb=view.render_first_person("A");status=view.eye_status["A"]
        assert status["frame_valid"] and status["render_policy"]=="raw_unmasked"
        assert not status["image_replaced"] and not status["geometry_overlap"]
        assert rgb.std()>10
    finally:view.close()


def test_back_center_handle_is_rendered_from_behind_mating_plane():
    c=free_space_controller(prop=True);p=c.physics
    offset=inverse(c.scene.prop_grasp_pose("B")) @ np.asarray(c.scene.prop["board_pose"])
    p.set_prop_pose(p.tcp("B") @ offset)
    view=View(p,320,240)
    try:
        status=view.first_person_status("B")
        assert status["frame_valid"] and not status["image_replaced"]
        assert status["mount_axial_offset_m"]<0
        colors=p.model.geom_rgba.copy()
        view.render_first_person("B")
        np.testing.assert_array_equal(p.model.geom_rgba,colors)
    finally:view.close()


def test_target_helpers_do_not_occlude_a_real_sensor():
    c=free_space_controller();p=c.physics;view=View(p,320,240)
    try:
        cid=p.model.camera("eye_B").id
        target=transform(position=p.data.cam_xpos[cid].copy());p.set_target(target);mujoco.mj_forward(p.model,p.data)
        assert view.first_person_status("B")["frame_valid"]
    finally:view.close()


def test_legacy_recording_occlusion_labels_remain_readable(tmp_path):
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"));view=View(c.physics,320,240)
    recorder=Recorder(c.config,output=tmp_path/"masked")
    try:
        for index in range(2):
            c.step(25);rgb=view.render_first_person(c.free_end);cal=view.first_person_calibration(c.free_end)
            if index==1:
                cal.pop("render_policy");cal.pop("image_replaced")
                cal.update(frame_valid=False,visibility="occluded",reason="历史版本接口遮挡")
            recorder.capture(c.snapshot(),view.render(),view.calibration(),rgb,cal)
        episode=recorder.close();result=validate_episode(episode)
        assert result["success"] and result["valid_first_person_images"]==1 and result["occluded_first_person_images"]==1
        data=np.load(export_npz(episode))
        np.testing.assert_array_equal(data["first_person_valid"],[True,False])
        assert data["first_person_invalid_reason"][1]=="历史版本接口遮挡"
    finally:view.close()


@pytest.mark.parametrize("kind,size,inside,outside",[
    (mujoco.mjtGeom.mjGEOM_BOX,[.1,.2,.3],[0,0,0],[.2,0,0]),
    (mujoco.mjtGeom.mjGEOM_CYLINDER,[.1,.2,0],[0,0,0],[.2,0,0]),
    (mujoco.mjtGeom.mjGEOM_CAPSULE,[.1,.2,0],[0,0,.25],[0,0,.4]),
])
def test_occlusion_distance_uses_actual_primitive_shape(kind,size,inside,outside):
    assert signed_distance(np.array(inside),np.array(size),kind)<0
    assert signed_distance(np.array(outside),np.array(size),kind)>0
