from pathlib import Path

import numpy as np

from wormlab.controller import Controller
from wormlab.scenarios import load_scene

ROOT=Path(__file__).resolve().parents[1]


def test_planned_rotation_and_sweep_match_what_the_simulation_measures():
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"))
    c.select_anchor("g1");result=c.plan_target();assert result.success,result.message
    planned=result.diagnostics["motion"]
    assert len(planned["rotation_rad"])==7 and planned["sweep_m"]>0
    c.execute(result)
    while c.phase=="MOVING":c.step(25)
    done=c.last_execution;event=next(e for e in reversed(c.events) if e["kind"]=="execution_completed")
    assert done["planned_rotation_rad"]==planned["rotation_rad"] and done["planned_sweep_m"]==planned["sweep_m"]
    assert event["rotation_rad"]==done["rotation_rad"] and event["sweep_m"]==done["sweep_m"]
    # The servo follows the plan closely; settling adds a little of each.
    np.testing.assert_allclose(done["rotation_rad"],planned["rotation_rad"],atol=np.deg2rad(1.5))
    assert abs(done["sweep_m"]-planned["sweep_m"])<.01


def test_snapshot_carries_motion_for_recordings_and_placing_the_robot_is_not_motion():
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"))
    c.select_anchor("g1");c.execute(c.plan_target())
    while c.phase=="MOVING":c.step(25)
    motion=c.snapshot()["motion"]
    assert {"move_rotation_rad","move_sweep_m","total_rotation_rad","total_sweep_m","angular_momentum_nms","linear_momentum_kgms"}<=set(motion)
    assert motion["total_sweep_m"]>=motion["move_sweep_m"]>0
    c.reset();c.step(5)
    assert c.snapshot()["motion"]["total_sweep_m"]<1e-3


def test_arm_momentum_about_the_support_matches_an_independent_sum_over_bodies():
    import mujoco
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"))
    c.set_speed_limit(30)  # fast enough for the momentum to stand clear of numerical noise
    c.select_anchor("g1");c.execute(c.plan_target())
    while c.phase=="MOVING" and np.linalg.norm(c.motion.angular)<.02:c.step(5)
    assert c.phase=="MOVING"
    model,data=c.physics.model,c.physics.data;origin=c.anchor[:3,3]
    angular=np.zeros(3);linear=np.zeros(3);velocity=np.zeros(6)
    for body in range(1,model.nbody):
        if model.body_rootid[body]!=model.body_rootid[model.body("gripper_A").id]:continue
        # Spatial velocity at the body's centre of mass, in the world frame.
        mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_XBODY,body,velocity,0)
        mass=model.body_mass[body];centre=data.xipos[body]
        spin=velocity[:3];speed=velocity[3:]+np.cross(spin,centre-data.xpos[body])
        inertia=data.ximat[body].reshape(3,3) @ np.diag(model.body_inertia[body]) @ data.ximat[body].reshape(3,3).T
        linear+=mass*speed;angular+=inertia @ spin+np.cross(centre-origin,mass*speed)
    np.testing.assert_allclose(c.motion.linear,linear,atol=1e-6)
    np.testing.assert_allclose(c.motion.angular,angular,atol=1e-6)
    assert np.linalg.norm(angular)>1e-3
    done=None
    while c.phase=="MOVING":c.step(25)
    done=c.last_execution
    assert done["peak_angular_momentum_nms"]>=np.linalg.norm(angular)
    # Momentum is built up and taken back at least once over a move.
    assert done["angular_momentum_exchange_nms"]>=1.5*done["peak_angular_momentum_nms"]
