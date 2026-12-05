import json
import numpy as np
import pytest
from wormlab.config import ROOT,RobotConfig
from wormlab.controller import Controller
from wormlab.kinematics import Kinematics
from wormlab.planning import Trajectory
from wormlab.rendering import View
from wormlab.scenarios import load_scene

def ground():return Controller(scene=load_scene(ROOT/'scenes/01_ground.json'))

def test_follow_zoom_is_bounded_and_does_not_breathe_when_joints_or_view_rotate():
    c=ground();v=View(c.physics,1000,700)
    try:
        v.camera.distance=1.1;v.follow_enabled=True;dt=1/60
        for _ in range(1000):
            before=v.camera.distance;look=v.camera.lookat.copy();v.update_camera(dt)
            assert abs(np.log(v.camera.distance/before))<=.20*dt+1e-10
            assert np.linalg.norm(v.camera.lookat-look)<=1.2*dt+1e-10
        distance=v.camera.distance;angles=np.array([v.camera.azimuth,v.camera.elevation]);seed=c.physics.q.copy()
        for i in range(250):
            q=seed+.22*np.sin(i*.012)*np.array([1,-1,1,-1,1,-1,1])
            c.physics.place(q,c.support,c.anchor)
            v.camera.azimuth+=.6;v.update_camera(dt)
            assert abs(v.camera.distance-distance)<1e-5
        assert v.camera.elevation==angles[1]
        v.render();pixels=np.array([v.project(p) for p in v.robot_bounds_points()])
        assert np.all((pixels[:,0]>0)&(pixels[:,0]<v.width)&(pixels[:,1]>0)&(pixels[:,1]<v.height))
    finally:v.close()

def test_zoom_distance_changes_immediately_while_reset_position_and_rotation_ease():
    c=ground();v=View(c.physics,1100,650)
    try:
        v.follow_enabled=True
        for _ in range(600):v.update_camera(.04)
        start=v.camera.distance;v.resize(440,1000)
        assert v.camera.distance==start
        for _ in range(600):
            before=v.camera.distance;v.update_camera(.04)
            assert abs(np.log(v.camera.distance/before))<=.008+1e-10
        narrow=v.camera.distance;v.resize(1500,600)
        for _ in range(200):v.update_camera(.04)
        assert v.camera.distance>=narrow-1e-5
        before=v.camera.distance;v.request_zoom(2000)
        assert v.camera.distance<before and v.follow_enabled
        for _ in range(160):
            previous=v.camera.distance;v.update_camera(.04)
            assert abs(np.log(v.camera.distance/previous))<=.016+1e-10
        old=(v.camera.lookat.copy(),v.camera.distance,v.camera.azimuth)
        v.request_reset({'lookat':[.8,-.4,.7],'distance':3.2,'azimuth':30,'elevation':-35})
        np.testing.assert_array_equal(v.camera.lookat,old[0]);assert v.camera.distance==3.2 and v.camera.azimuth==old[2]
        for _ in range(400):
            previous=v.camera.distance;az=v.camera.azimuth;v.update_camera(.04)
            assert abs(np.log(v.camera.distance/previous))<=.016+1e-10
            assert abs(v.camera.azimuth-az)<=50*.04+1e-8
        np.testing.assert_allclose(v.camera.lookat,[.8,-.4,.7],atol=1e-4)
        assert v.camera.distance==pytest.approx(3.2,abs=1e-4)
    finally:v.close()

def test_absolute_joint_limits_are_190_in_config_physics_and_monitor():
    c=ground();config=c.config
    np.testing.assert_allclose(np.rad2deg(config.limits),np.tile([-190,190],(7,1)))
    np.testing.assert_allclose(c.physics.model.jnt_range[c.physics.joint_ids],config.limits)
    assert np.all(c.physics.model.jnt_limited[c.physics.joint_ids])
    for degrees in (-190,190):
        q=config.home.copy();q[-1]=np.deg2rad(degrees);assert config.in_limits(q)
    q=config.home.copy();q[-1]=np.deg2rad(190.01);assert not config.in_limits(q)
    c.physics.place(q,c.support,c.anchor);c._monitor()
    assert c.phase=='HELD' and '范围' in c.message

def test_overwide_configuration_is_rejected_and_angles_are_not_wrapped(tmp_path):
    config=RobotConfig();raw=config.raw.copy();raw['joint_limits_deg']=[[-360,360]]*7
    path=tmp_path/'invalid.json';path.write_text(json.dumps(raw),encoding='utf-8')
    with pytest.raises(ValueError,match='190'):RobotConfig(path)
    kin=Kinematics(config);q=config.home.copy();q[-1]=np.deg2rad(184)
    goal=q.copy();goal[-1]=np.deg2rad(185)
    result=kin.solve(kin.free_pose(goal,'A',np.eye(4)),q,'A',np.eye(4),local=True)
    assert result.success and np.rad2deg(result.q[-1])>180 and config.in_limits(result.q)
    other=q.copy();q[-1]=np.deg2rad(185);other[-1]=np.deg2rad(-185)
    trajectory=Trajectory.build([q,other],config.vmax,config.amax)
    assert trajectory.duration>=np.deg2rad(370)/config.vmax
    assert trajectory.sample(trajectory.duration/2)[0][-1]==pytest.approx(0,abs=1e-10)
