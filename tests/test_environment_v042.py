from pathlib import Path

import mujoco
import numpy as np
import pytest

from wormlab.controller import Controller
from wormlab.kinematics import pose_error
from wormlab.scenarios import load_scene

ROOT=Path(__file__).resolve().parents[1]


def ground(**environment):
    return Controller(scene=load_scene(ROOT/"scenes/01_ground.json"),environment=environment)


def move(c,anchor):
    c.select_anchor(anchor);result=c.plan_target();assert result.success,result.message
    c.execute(result)
    while c.phase=="MOVING":c.step(25)
    assert c.phase=="IDLE",c.message
    return result


def host_turn_deg(c):
    return 2*np.rad2deg(np.arccos(min(1.,abs(c.physics.host_state()["quaternion_wxyz"][0]))))


def test_a_held_host_does_not_move_and_gravity_can_be_switched_off():
    c=ground();assert c.physics.model.opt.gravity[2]==pytest.approx(-9.81)
    move(c,"g1")
    assert np.linalg.norm(c.physics.host_state()["position_m"])<1e-5 and host_turn_deg(c)<1e-3
    c.set_environment(microgravity=True)
    assert not c.physics.model.opt.gravity.any()
    assert c.events[-1]["kind"]=="environment_changed" and c.events[-1]["microgravity"]
    c.set_environment(microgravity=False,gravity_m_s2=1.62)
    assert c.physics.model.opt.gravity[2]==pytest.approx(-1.62)
    with pytest.raises(ValueError):c.set_environment(host_mass_kg=0)
    assert c.environment["host_mass_kg"]==500


def test_a_floating_host_takes_up_the_arm_momentum_and_docking_still_works():
    c=ground(microgravity=True,floating_base=True);model,data=c.physics.model,c.physics.data
    c.set_speed_limit(30)  # fast enough for the momentum to stand clear of numerical noise
    c.select_anchor("g1");c.execute(c.plan_target());worst=0.;fastest=0.
    arm=model.body("gripper_A").id;host=c.physics.host_body
    while c.phase=="MOVING":
        c.step(5);mujoco.mj_subtreeVel(model,data)
        momentum=model.body_subtreemass[arm]*data.subtree_linvel[arm];reaction=model.body_subtreemass[host]*data.subtree_linvel[host]
        # Nothing outside pushes on the pair, so what the arm gains the host loses.
        worst=max(worst,float(np.linalg.norm(momentum+reaction)));fastest=max(fastest,float(np.linalg.norm(momentum)))
    assert c.phase=="IDLE",c.message
    assert fastest>.05 and worst<.05*fastest
    assert c.last_execution["prealigned"] and c.last_execution["max_lateral_error_m"]<.0015
    # The end reached its anchor as seen from the host, which has itself moved.
    position,rotation=pose_error(c.physics.tcp("B"),c.scene.anchor("g1").mate("B"))
    assert position<.0025 and rotation<np.deg2rad(2)
    snapshot=c.snapshot()
    assert snapshot["frame"]=="scene" and snapshot["environment"]["floating_base"]
    assert np.linalg.norm(snapshot["host"]["position_m"])>1e-5


def test_a_lighter_host_is_disturbed_more_and_holding_it_again_does_not_move_it():
    turns=[]
    for mass in (500.,50.):
        c=ground(microgravity=True,floating_base=True,host_mass_kg=mass);c.select_anchor("g1");c.execute(c.plan_target());peak=0.
        while c.phase=="MOVING":
            c.step(5);peak=max(peak,float(np.linalg.norm(c.physics.host_state()["angular_velocity_rad_s"])))
        turns.append(peak)
    assert turns[1]>5*turns[0]>0
    before=c.physics.host_pose().copy()
    c.set_environment(floating_base=False);c.step(250)
    np.testing.assert_allclose(c.physics.host_pose(),before,atol=1e-5)
    assert not np.any(c.physics.host_state()["linear_velocity_m_s"]) or np.linalg.norm(c.physics.host_state()["linear_velocity_m_s"])<1e-6


def test_the_speed_limit_bounds_every_joint_and_survives_a_reset():
    c=ground();c.set_speed_limit(30);fast=move(c,"g1");c.reset()
    c.set_speed_limit(5)
    assert c.events[-1]=={**c.events[-1],"kind":"speed_limit_changed","velocity_limit_deg_s":5.}
    c.select_anchor("g1");slow=c.plan_target();trajectory=slow.trajectory
    speeds=[np.max(np.abs(trajectory.sample(t)[1])) for t in np.linspace(0,trajectory.duration,2000)]
    assert max(speeds)<=np.deg2rad(5)*1.0001
    assert trajectory.duration>2*fast.trajectory.duration
    c.reset();assert c.config.vmax==pytest.approx(np.deg2rad(5))
    assert c.snapshot()["velocity_limit_rad_s"]==pytest.approx(np.deg2rad(5))
    with pytest.raises(ValueError):c.set_speed_limit(0)
