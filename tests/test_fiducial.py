"""The tag reading of an end camera: what a detector would give, and when it gives nothing."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from wormlab import fiducial
from wormlab.controller import Controller
from wormlab.kinematics import transform
from wormlab.observation import local_pose_delta
from wormlab.scenarios import load_scene

ROOT = Path(__file__).resolve().parent.parent
FOCAL, PICTURE, RECESS = 92.376, (480, 320), .035


def tag_at(gap_m, across=(0., 0.), tilt_deg=(0., 0., 0.)):
    """A tag in the camera's frame, its plane ``gap_m`` in front of the docking mouth."""
    return transform(Rotation.from_euler("xyz", tilt_deg, degrees=True).as_matrix(), [across[0], across[1], gap_m + RECESS])


def read(tag, **how):
    return fiducial.reading(fiducial.detect(tag, FOCAL, PICTURE, RECESS, **how), RECESS)


def test_reading_without_noise_is_where_the_end_has_to_go():
    tag = tag_at(.08, across=(.004, -.003), tilt_deg=(3., -2., 10.))
    got = read(tag)
    np.testing.assert_allclose(got[:3], [.004, -.003, .08], atol=1e-7)
    np.testing.assert_allclose(got[3:6], Rotation.from_matrix(tag[:3, :3]).as_rotvec(), atol=1e-6)
    assert got.dtype == np.float32 and got.shape == (8,) and got[6] == 1. and got[7] == 1.


def test_noise_leaves_the_offset_across_sharp_and_blurs_depth_and_tilt():
    rng = np.random.default_rng(3)
    tag = tag_at(.10, tilt_deg=(4., 3., 0.))
    near = np.array([read(tag_at(.04, tilt_deg=(4., 3., 0.)), noise_px=.6, rng=rng) for _ in range(400)])
    far = np.array([read(tag, noise_px=.6, rng=rng) for _ in range(400)])
    spread = far.std(axis=0)
    assert (far[:, 6] == 1.).all() and (0. < far[:, 7]).all() and (far[:, 7] < 1.).all()
    assert (np.abs(far[:, :3].mean(axis=0) - [0., 0., .10]) < 4. * spread[:3] / np.sqrt(len(far))).all()     # no bias
    assert spread[:2].max() < 1e-3 and spread[2] > 2. * spread[:2].max() and spread[3:5].min() > 5. * spread[5]
    assert near.std(axis=0)[2] < .5 * spread[2]
    # The confidence says how well the corners were explained, as a detector reports it.
    assert .55 < far[:, 7].mean() < .95


def test_which_tag_is_read_and_when_none_is():
    assert read(tag_at(.12))[6] == 1.                               # the outer tag, from the mouth of the funnel
    assert read(tag_at(.015))[6] == 1.                              # the inner tag, once the outer is too near
    assert not read(tag_at(.005)).any()                             # in the shadow of the centre hole
    assert not read(tag_at(.60)).any()                              # too small to decode
    assert not read(tag_at(.10, tilt_deg=(75., 0., 0.))).any()      # seen too much from the side
    assert not read(tag_at(.10, across=(.40, 0.))).any()            # out of the picture
    assert read(tag_at(.03, across=(0., .10)))[6] == 1.             # the outer cut by the edge, the inner still whole
    # The inner tag is ten millimetres across: its depth is known far worse than the outer's would be at the same place.
    rng = np.random.default_rng(5)
    inner = np.std([read(tag_at(.024), noise_px=.6, rng=rng)[2] for _ in range(300)])
    outer = np.std([read(tag_at(.026), noise_px=.6, rng=rng)[2] for _ in range(300)])
    assert inner > 2.5 * outer


def test_sun_reflected_into_the_lens_blinds_the_reading():
    tag = tag_at(.10, tilt_deg=(20., 0., 0.))
    back = -tag[:3, 3] / np.linalg.norm(tag[:3, 3])
    facing = -tag[:3, 2]
    mirrored = 2. * (facing @ back) * facing - back
    assert not read(tag, sun=mirrored).any()
    assert read(tag, sun=Rotation.from_euler("y", 40., degrees=True).apply(mirrored))[6] == 1.
    assert read(tag, sun=-facing)[6] == 1.                         # a sun behind the tag lights nothing


def test_readings_are_lost_in_bursts():
    times = np.arange(0., 400., .1)
    gone = np.array([fiducial.lost(t, .15, seed=9) for t in times])
    assert .10 < gone.mean() < .20 and not any(fiducial.lost(t, 0.) for t in times[:50])
    whole = gone.reshape(-1, 5)
    assert (whole.all(axis=1) | ~whole.any(axis=1)).all()
    assert [fiducial.lost(t, .15, seed=9) for t in times[:200]] == gone[:200].tolist()


def test_the_controller_reads_the_tag_it_looks_for():
    c = Controller(scene=load_scene(ROOT / "scenes" / "01_ground.json"))
    assert c.snapshot()["fiducial_local"] is None
    end = c.free_end
    station = next(item for item in c.scene.anchors if item.id not in c.anchor_ids.values())
    hover = station.mate(end)
    hover[:3, 3] += .06 * station.pose[:3, 2]
    hover = hover @ transform(Rotation.from_euler("xyz", [4., -3., 12.], degrees=True).as_matrix())
    solved = c.physics.kin.solve(hover, c.backend.q, c.support, c.anchor)
    assert solved.success
    c.backend.physics.place(solved.q, c.support, c.anchor)
    c.seek("anchor", station.id)
    got = np.array(c.snapshot()["fiducial_local"])
    truth = local_pose_delta(c.backend.tcp(end), station.mate(end), end)
    assert got[6] == 1. and 0. < got[7] < 1.
    np.testing.assert_allclose(got[:3], truth[:3], atol=.004)
    np.testing.assert_allclose(got[5], truth[5], atol=.05)
    assert got.tolist() == c.snapshot()["fiducial_local"]          # the same instant reads the same
    c.seek()
    assert c.snapshot()["fiducial_local"] is None
    for wrong in (("anchor", "nowhere"), ("socket", "nowhere"), ("panel", station.id)):
        try:
            c.seek(*wrong)
        except Exception as refusal:
            assert type(refusal).__name__ == "Refused"
        else:
            raise AssertionError("should have been refused")
