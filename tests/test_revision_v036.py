import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from wormlab.config import RobotConfig
from wormlab.kinematics import Kinematics,transform,rotation_log_jacobian
import mujoco
from wormlab.scene import CollisionChecker,Physics
from wormlab.scenarios import load_scene
from wormlab.config import ROOT

@pytest.mark.parametrize('support',['A','B'])
def test_analytic_jacobians_match_independent_central_differences(support):
    config=RobotConfig();config.signs=np.array([1,-1,1,-1,1,-1,1]);config.zeros=np.linspace(-.1,.2,7)
    kin=Kinematics(config);rng=np.random.default_rng(564)
    for _ in range(12):
        q=rng.uniform(-2,2,7);anchor=transform(Rotation.random(random_state=rng).as_matrix(),rng.normal(size=3))
        pose,jac=kin.pose_and_jacobian(q,support,anchor)
        target=transform(Rotation.random(random_state=rng).as_matrix(),rng.normal(size=3))
        error=Rotation.from_matrix(target[:3,:3]@pose[:3,:3].T).as_rotvec()
        analytic=np.vstack((jac[:3],rotation_log_jacobian(error,jac[3:])))
        numeric=np.empty((6,7));geometric=np.empty((6,7));eps=1e-6
        for j in range(7):
            d=np.eye(7)[j]*eps;p=kin.free_pose(q+d,support,anchor);m=kin.free_pose(q-d,support,anchor)
            pos=(p[:3,3]-m[:3,3])/(2*eps)
            numeric[:,j]=np.r_[pos,(Rotation.from_matrix(target[:3,:3]@p[:3,:3].T).as_rotvec()-Rotation.from_matrix(target[:3,:3]@m[:3,:3].T).as_rotvec())/(2*eps)]
            geometric[:,j]=np.r_[pos,Rotation.from_matrix(p[:3,:3]@m[:3,:3].T).as_rotvec()/(2*eps)]
        np.testing.assert_allclose(jac,geometric,atol=2e-8)
        np.testing.assert_allclose(analytic,numeric,atol=2e-8)

@pytest.mark.parametrize('filename',['01_ground.json','04_obstacles.json','03_transition.json'])
def test_collision_only_pipeline_matches_full_dynamics_contacts(filename):
    config=RobotConfig();scene=load_scene(ROOT/'scenes'/filename);rng=np.random.default_rng(861)
    for support in 'AB':
        checker=CollisionChecker(config,support,scene.anchor(scene.start_anchor).mate(support),scene,payload=np.eye(4) if scene.prop else None)
        physics=Physics(config,scene);data=mujoco.MjData(physics.model)
        if checker.payload is not None:
            gid=physics.model.geom('board_back').id;physics.model.geom_contype[gid]=1;physics.model.geom_conaffinity[gid]=1
        for _ in range(20):
            q=rng.uniform(-2.7,2.7,7);actual=checker.check(q)
            physics.place(q,support,checker.anchor,data)
            if checker.payload is not None:
                physics._attach(physics.prop_body,physics.kin.free_pose(q,support,checker.anchor)@checker.payload)
                mujoco.mj_forward(physics.model,data)
            mujoco.mj_collision(physics.model,data)
            reference=sorted((physics.model.geom(int(c.geom1)).name,physics.model.geom(int(c.geom2)).name,float(c.dist)) for c in data.contact if c.dist<-.0002)
            # Every pair that penetrates in the dynamic model is reported by the
            # checker as penetrating. How deep is not compared: the contact
            # search and the distance query measure depth differently. The
            # checker also rejects bodies inside the clearance, counts the
            # anchors as solid where the dynamics hold the ends by welds, and
            # measures the carried board against the robot.
            depth={frozenset((a,b)):d for a,b,d in actual.pairs if d<0}
            assert not (reference and actual.valid)
            assert all(frozenset((a,b)) in depth for a,b,d in reference)
            extra=set(depth)-{frozenset((a,b)) for a,b,d in reference}
            assert all(any(name.startswith('socket_') or name=='board_back' for name in pair) for pair in extra)

def test_collision_caches_are_exact_and_support_states_are_independent():
    checker=CollisionChecker(RobotConfig());q=checker.config.home
    assert checker.valid(q);calls=checker.calls
    assert checker.valid(q.copy()) and checker.calls==calls
    checker.valid(q+1e-12);assert checker.calls==calls+1
    other=checker.with_support('B',transform(position=[0,0,.9]))
    assert other.physics.model is checker.physics.model and other.data is not checker.data
    assert not other._pose_cache
    other.valid(q);assert other.calls==1 and checker.calls==calls+1

def test_local_continuation_is_precise_and_fails_closed_for_blocked_goal():
    c=RobotConfig();kin=Kinematics(c);q=c.home
    for support in 'AB':
        target=kin.free_pose(q+np.array([.001,.002,-.001,.002,.001,-.002,.001]),support,np.eye(4))
        result=kin.solve(target,q,support,np.eye(4),local=True,max_attempts=1)
        assert result.success and result.position_error_m<1e-7 and result.orientation_error_rad<1e-6
        blocked=kin.solve(target,q,support,np.eye(4),local=True,max_attempts=1,valid=lambda _:False)
        assert not blocked.success

def test_diverse_seed_fallback_recovers_the_return_posture():
    import json
    from wormlab.scenarios import SceneSpec
    from wormlab.planning import plan
    path=ROOT/'tests/fixtures/obstacle_return_v036.json'
    item=json.loads(path.read_text(encoding='utf-8'))
    result=plan(RobotConfig(),np.asarray(item['q0']),np.asarray(item['target']),item['support'],np.asarray(item['anchor']),scene=SceneSpec.from_dict(item['scene']))
    assert result.success,result.message
    assert result.diagnostics['next_withdrawal_verified']
