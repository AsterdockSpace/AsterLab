import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wormlab.config import RobotConfig
from wormlab.kinematics import Kinematics,inverse,pose_error,pose_from_values,pose_values,transform,validate_pose
from wormlab.scene import Physics


@pytest.fixture
def config():
    return RobotConfig()


def test_legacy_reference_matches(config):
    reference=json.loads((Path(__file__).parent/"fixtures"/"legacy_fk_reference.json").read_text(encoding="utf-8"))
    kin=Kinematics(config)
    for row in reference["cases"]:
        points,frames,_=kin.local(np.deg2rad(row["angles_deg"]))
        np.testing.assert_allclose(points,np.asarray(row["points_mm"])/1000,atol=1e-10)
        np.testing.assert_allclose(frames,row["frames"],atol=1e-10)


def test_mujoco_and_independent_kinematics_agree(config):
    physics=Physics(config)
    rng=np.random.default_rng(131)
    for _ in range(25):
        q=rng.uniform(-1.7,1.7,7)
        anchor=transform(Rotation.random(random_state=rng).as_matrix(),rng.uniform(-.3,.3,3))
        for support in ("A","B"):
            physics.place(q,support,anchor)
            expected=physics.kin.world(q,support,anchor)
            np.testing.assert_allclose(physics.tcp("A"),expected.a,atol=1e-10)
            np.testing.assert_allclose(physics.tcp("B"),expected.b,atol=1e-10)


@pytest.mark.parametrize("support",["A","B"])
def test_pose_ik_on_unseen_targets(config,support):
    kin=Kinematics(config);rng=np.random.default_rng(89)
    anchor=transform(position=[0,0,.14])
    for _ in range(12):
        q=config.home+rng.uniform(-.25,.25,7)
        target=kin.free_pose(q,support,anchor)
        solved=kin.solve(target,config.home,support,anchor)
        assert solved.success,solved.message
        p,r=pose_error(kin.free_pose(solved.q,support,anchor),target)
        assert p<.001 and r<np.deg2rad(1)
        assert config.in_limits(solved.q)


def test_position_only_ik_escapes_display_zero_singularity(config):
    kin=Kinematics(config)
    target=kin.free_pose(config.home,"A",np.eye(4))
    solved=kin.solve(target,np.zeros(7),"A",np.eye(4),orientation=False)
    assert solved.success
    assert solved.position_error_m<.001
    assert np.linalg.matrix_rank(kin.jacobian(np.zeros(7))[:3],tol=1e-6)==1
    assert np.linalg.matrix_rank(kin.jacobian(config.home),tol=1e-6)==6


def test_unreachable_target_is_rejected(config):
    kin=Kinematics(config)
    result=kin.solve(transform(position=[9,0,0]),config.home,"A",np.eye(4))
    assert not result.success and result.attempts==0


@pytest.mark.parametrize("model_file",["worm_2_0.json","worm_2_0_047.json"])
def test_robot_v2_general_offsets_and_cad_meshes_agree(model_file):
    from wormlab.config import ROOT
    from wormlab import tooling
    cfg=RobotConfig(ROOT/"config"/"robots"/model_file)
    physics=Physics(cfg)
    solid=[physics.model.geom(i).name for i in range(physics.model.ngeom) if physics.model.geom(i).name.startswith("step_collision_part_")]
    # Eight parts; the two rods collide as three hulls each.
    assert len({name.split("_")[3] for name in solid})==8 and len(solid)==12
    assert physics.model.geom("socket_0").type==2 or physics.model.geom("socket_0").id>=0
    rng=np.random.default_rng(2026)
    for _ in range(12):
        q=rng.uniform(-1.7,1.7,7)
        anchor=transform(Rotation.random(random_state=rng).as_matrix(),rng.uniform(-.25,.25,3))
        for support in ("A","B"):
            physics.place(q,support,anchor)
            expected=physics.kin.world(q,support,anchor)
            np.testing.assert_allclose(physics.tcp("A"),expected.a,atol=1e-10)
            np.testing.assert_allclose(physics.tcp("B"),expected.b,atol=1e-10)
            for end in ("A","B"):
                mount=tooling.mount_pose(physics.kin,q,support,anchor,end)
                rebuilt=tooling.tcp_for_mount(physics.kin,end,mount,q)
                np.testing.assert_allclose(rebuilt,physics.tcp(end),atol=1e-10)


def test_target_pose_and_units(config):
    values=[120,-250,800,25,-30,40]
    np.testing.assert_allclose(pose_values(pose_from_values(values)),values,atol=1e-10)
    t=pose_from_values(values)
    np.testing.assert_allclose(t @ inverse(t),np.eye(4),atol=1e-10)
    for bad in (np.full((4,4),np.nan),np.zeros((4,4)),np.eye(3)):
        with pytest.raises(ValueError):validate_pose(bad)
    with pytest.raises(ValueError):pose_from_values([0,0,float("inf"),0,0,0])
    with pytest.raises(ValueError):Kinematics(config).solve(np.eye(4),np.full(7,10.),"A",np.eye(4))
