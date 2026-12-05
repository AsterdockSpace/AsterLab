import numpy as np
import pytest

from wormlab.controller import Controller,Refused
from wormlab.kinematics import pose_error,transform


def wait_motion(c):
    for _ in range(8000):
        c.step()
        if c.phase!="MOVING":break
    assert c.phase=="IDLE",c.message


def wait_transfer(c):
    for _ in range(40000):
        c.step()
        if c.phase!="TRANSFER":break
    assert c.phase=="IDLE",c.message


def test_full_dynamic_two_leg_cycle_and_gravity_projection():
    c=Controller()
    for leg,end in enumerate(("B","A")):
        c.set_target(c.demo_target(leg))
        result=c.plan_target()
        assert result.success,result.message
        c.execute(result);wait_motion(c)
        assert c.last_execution["position_error_m"]<.0025
        old_support=c.support
        c.request_transfer()
        # The lock takes its time: the new end is held only once its ring bears on the anchor.
        assert c.transfer_stage=="clamping" and c.attached=={old_support:True,c.free_end:False}
        with pytest.raises(Refused):c.plan_target()
        c.step(50)
        assert c.support==old_support and c.phase=="TRANSFER"
        wait_transfer(c)
        assert c.support==end and c.attached[end] and sum(c.attached.values())==1
        # B-fixed gravity compensation must not silently retain A-fixed bias.
        q=c.physics.q.copy();c.step(400)
        assert np.max(np.abs(c.physics.q-q))<np.deg2rad(.15)
        assert np.max(np.abs(c.physics.data.actuator_force))<=c.config["torque_limit_nm"]+1e-8
    assert c.support=="A"
    assert len([e for e in c.events if e["kind"]=="support_transferred"])==2


def test_refuse_sole_support_release_and_distant_attachment():
    c=Controller()
    with pytest.raises(Refused,match="唯一支撑"):c.release("A")
    c.set_target(transform(position=[4,4,4]))
    with pytest.raises(Refused,match="未对准"):c.request_transfer()
    assert c.attached=={"A":True,"B":False}


def test_hold_cancels_motion_preserves_anchor_and_invalidates_plan():
    c=Controller();c.set_target(c.demo_target(0));result=c.plan_target();c.execute(result);c.step(100)
    c.stop("测试停止")
    held=c.physics.desired.copy();attached=c.attached.copy()
    c.step(300)
    assert c.phase=="HELD" and c.execution is None
    assert c.attached==attached
    np.testing.assert_allclose(c.physics.desired,held)
    with pytest.raises(Refused):c.execute(result)
    c.resume();assert c.phase=="IDLE"


def test_changed_start_and_support_invalidate_execution():
    c=Controller();c.set_target(c.demo_target(0));result=c.plan_target()
    result.support="B"
    with pytest.raises(Refused,match="支撑端"):c.execute(result)
    result.support="A";result.trajectory.points[0]+=np.deg2rad(5)
    with pytest.raises(Refused,match="起点"):c.execute(result)


def test_target_update_during_motion_is_rejected():
    c=Controller();c.set_target(c.demo_target(0));c.execute(c.plan_target())
    with pytest.raises(Refused):c.set_target(np.eye(4))


def test_a_captured_instant_is_put_back_exactly_and_the_present_resumes_unchanged():
    from wormlab.config import ROOT
    from wormlab.routes import RouteRunner
    from wormlab.scenarios import load_scene
    c=Controller(scene=load_scene(ROOT/"scenes"/"01_ground.json"));c.set_speed_limit(30)
    runner=RouteRunner(c,loop=False);runner.start();past=None
    def drive(until):
        nonlocal past
        while not until():
            if runner.needs_plan:
                job=runner.request()
                if job:runner.accept(c.plan_target())
            c.step(5);runner.update()
            if past is None and c.phase=="MOVING" and c.motion.sweep>.05:past=c.capture()
    drive(lambda:runner.index==1 and c.phase=="MOVING" and c.motion.sweep>.2)
    present=c.capture();q,support,sweep=c.physics.q.copy(),c.support,c.motion.sweep
    # Look at the past: another support end, another posture, the figures of that moment.
    c.restore(past)
    assert c.support!=support and c.physics.data.time==past["time"]<present["time"] and c.motion.sweep==pytest.approx(.05,abs=.02)
    assert np.max(np.abs(c.physics.q-q))>np.deg2rad(5)
    # Back to the present, the motion carries on as if it had never been looked at.
    c.restore(present)
    np.testing.assert_array_equal(c.physics.q,q);assert c.support==support and c.motion.sweep==sweep
    again=c.capture();np.testing.assert_array_equal(again["state"],present["state"])
    drive(lambda:runner.index==2)
    assert runner.failure is None and c.phase in ("IDLE","TRANSFER","MOVING")
