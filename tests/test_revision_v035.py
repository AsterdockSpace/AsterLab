import threading
import numpy as np
import pytest
import wormlab.kinematics as km
from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.kinematics import transform
from wormlab.planning import plan
from wormlab.planning_stats import CURRENT
from wormlab.routes import RouteRunner
from wormlab.scene import CollisionChecker
from wormlab.scenarios import load_scene
from wormlab.rendering import View

def ground():return Controller(scene=load_scene(ROOT/'scenes/01_ground.json'))

def test_plan_statistics_match_independent_actual_call_counters(monkeypatch):
    c=ground();seen={'ik_calls':0,'optimizer_attempts':0,'residual_evaluations':0,'fk_calls':0,'collision_checks':0}
    for cls,name,key in ((km.Kinematics,'solve','ik_calls'),(km.Kinematics,'local','fk_calls'),(km.Kinematics,'_ik_residual','residual_evaluations'),(CollisionChecker,'spare','collision_checks')):
        original=getattr(cls,name)
        def counted(*a,_fn=original,_key=key,**kw):seen[_key]+=1;return _fn(*a,**kw)
        monkeypatch.setattr(cls,name,counted)
    original_solver=km.least_squares
    def solver(fn,*a,**kw):
        seen['optimizer_attempts']+=1
        return original_solver(fn,*a,**kw)
    monkeypatch.setattr(km,'least_squares',solver)
    progress=[];target=c.scene.anchor('g1').mate('B')
    result=plan(c.config,c.physics.q,target,c.support,c.anchor,scene=c.scene,progress=progress.append)
    assert result.success,result.message
    stats=result.diagnostics['computations']
    # The posture search adds its own starts and evaluations to the two
    # optimisation counters; every other counter is exact.
    assert all(stats[k]==seen[k] for k in ('ik_calls','fk_calls','collision_checks'))
    assert stats['optimizer_attempts']>seen['optimizer_attempts'] and stats['residual_evaluations']>seen['residual_evaluations']>0
    assert result.collision_checks==stats['collision_checks']
    assert len(progress)>1 and progress[-1]['ik_calls']==stats['ik_calls']
    assert CURRENT.get() is None

def test_cancelled_plan_does_not_leak_computation_scope():
    c=ground();cancel=threading.Event();cancel.set()
    with pytest.raises(InterruptedError):plan(c.config,c.physics.q,c.scene.anchor('g1').mate('B'),c.support,c.anchor,scene=c.scene,cancel=cancel)
    assert CURRENT.get() is None

def test_failed_progress_callback_does_not_leak_computation_scope():
    c=ground()
    def broken(_):raise RuntimeError('progress consumer failed')
    with pytest.raises(RuntimeError,match='progress consumer failed'):
        plan(c.config,c.physics.q,c.scene.anchor('g1').mate('B'),c.support,c.anchor,scene=c.scene,progress=broken)
    assert CURRENT.get() is None

def test_return_to_seated_old_end_exchanges_support_without_a_new_plan():
    c=ground();c.select_anchor('g1');result=c.plan_target();assert result.success
    c.execute(result)
    for _ in range(int((result.trajectory.duration+5)/.002)):
        c.step()
        if c.phase!='MOVING':break
    assert c.phase=='IDLE';c.request_transfer('g1')
    while c.phase=='TRANSFER':c.step()
    runner=RouteRunner(c,loop=False,route=['g0']);runner.start()
    q=c.physics.q.copy();started=len([e for e in c.events if e['kind']=='execution_started'])
    assert runner.request() is None
    assert runner.stage=='transfer' and c.phase=='TRANSFER' and c.transfer_stage=='clamping'
    for _ in range(40000):
        c.step();runner.update()
        if not runner.active:break
    assert runner.cycles==1 and c.support=='A' and c.anchor_ids['A']=='g0'
    assert np.max(np.abs(c.physics.q-q))<np.deg2rad(.2)
    assert len([e for e in c.events if e['kind']=='execution_started'])==started
    assert runner.completed_legs[0]['motion_skipped']
    assert sum(c.attached.values())==1

@pytest.mark.parametrize('bad',['offset','moving'])
def test_already_seated_shortcut_refuses_bad_pose_or_motion(bad):
    c=ground();c.anchor_ids['B']='g1'
    if bad=='moving':c.physics.data.qvel[c.physics.vadr]=np.deg2rad(3)
    runner=RouteRunner(c,loop=False,route=['g1']);runner.start()
    assert runner.request()['kind']=='dock'
    assert c.phase=='IDLE' and not c.attached['B']

@pytest.mark.parametrize('filename',['01_ground.json','03_transition.json'])
def test_responsive_rendering_and_follow_keep_robot_in_frame_and_eye_unchanged(filename):
    c=Controller(scene=load_scene(ROOT/'scenes'/filename));v=View(c.physics,640,480)
    try:
        eye=v.render_first_person('A');qpos=c.physics.data.qpos.copy()
        for w,h in ((1400,360),(450,880),(3200,700)):
            # Each aspect starts a fresh automatic fit. While already following,
            # resizing now preserves the chosen distance (covered by v039).
            v.follow_enabled=False
            v.resize(w,h);rgb=v.render()
            assert abs(v.width/v.height-w/h)<.01
            assert rgb.shape==(v.height,v.width,3)
            v.follow_enabled=True;v.camera.lookat[:]=[-2,-2,.2];distance=v.camera.distance
            before=v.camera.lookat.copy();v.update_follow(.04,include_payload=bool(c.scene.prop));v.render()
            assert 0<np.linalg.norm(v.camera.lookat-before)<1
            assert v.camera.distance==distance
            # The observer position settles gradually at a fixed scale.
            for _ in range(600):v.update_camera(.04,include_payload=bool(c.scene.prop))
            v.render()
            # A board resting elsewhere in the scene is not part of the robot
            # being followed. Include it only while actually attached.
            pixels=np.array([v.project(p) for p in v.robot_bounds_points(include_payload=bool(c.prop_held))])
            assert np.all(pixels[:,0]>0) and np.all(pixels[:,0]<v.width)
            assert np.all(pixels[:,1]>0) and np.all(pixels[:,1]<v.height)
            np.testing.assert_array_equal(c.physics.data.qpos,qpos)
        np.testing.assert_array_equal(v.render_first_person('A'),eye)
    finally:v.close()
