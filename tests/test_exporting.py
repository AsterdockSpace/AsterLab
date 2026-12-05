"""Episodes laid out for a Physical AI training framework (``wormlab.lerobot_export/3``), written and read back by LeRobot."""
import json
import subprocess
import sys

import numpy as np
import pytest

from wormlab import exporting, library
from wormlab.config import ROOT
from wormlab.demonstrations import TASK, record

TRAINING = ROOT / ".venv-train" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Two corrective funnel demonstrations and a dataset manifest of them."""
    root = tmp_path_factory.mktemp("episodes")
    for seed in (40, 41):
        assert record(seed, root / f"demo_{seed}")["valid"]
    entries = library.index(root)
    parts = {"train": ["demo_40"], "val": [], "test": ["demo_41"]}
    return root, library.build(root, "dock", "t2", entries, parts)


def rows_of(path):
    return [json.loads(line) for line in (path / "observations.jsonl").read_text(encoding="utf-8").splitlines()]


def test_a_sample_is_the_state_the_local_action_and_the_camera_roi(made):
    root, _ = made
    path = root / "demo_40"
    rows = rows_of(path)
    kept = exporting.samples(path, trim="none")
    assert len(kept) == len(rows) - 1 and [item["sample"] for item in kept] == list(range(len(rows) - 1))
    for index in (0, len(kept) // 3, len(kept) - 1):
        row = rows[index]
        item = kept[index]
        end = row["free_end"]
        assert item["state"].dtype == np.float32 and item["state"].shape == (len(exporting.STATE_NAMES),) == (44,)
        np.testing.assert_allclose(item["state"][:6], exporting.ee_lag_local(row), atol=1e-6)
        np.testing.assert_allclose(item["state"][6:12], row["ee_wrench_local"][end], atol=1e-6)
        assert abs(float(item["state"][12]) - float(row["clamp"][end]["torque_nm"])) < 1e-6
        assert abs(float(item["state"][13]) - float(np.max(np.abs(row["q_rad"])) / np.pi)) < 1e-6
        # On the floor gravity pulls along the docking axis; nothing floats; the tag reading is the camera's, or nothing.
        np.testing.assert_allclose(item["state"][32:35], exporting.docking_frame(row[f"tcp_{end}_world"], end)[:3, :3].T @ [0., 0., -9.81], atol=1e-5)
        assert abs(float(np.linalg.norm(item["state"][32:35])) - 9.81) < 1e-4 and item["state"][35] == 0.
        np.testing.assert_allclose(item["state"][36:], [0.] * 8 if row["fiducial_local"] is None else row["fiducial_local"], atol=1e-7)
        assert item["action"].shape == (len(exporting.ACTION_NAMES),) == (8,) and item["action"][7] == 0.
        assert item["image"].is_file() and item["image"].name == f"{index:06d}.png" and "depth" not in item
        delta = row["action"]["ee_delta_local"]
        np.testing.assert_allclose(item["action"][:6], [0] * 6 if delta is None else delta, atol=1e-7)
        assert item["action"][6] == float(row["action"]["clamp_wanted"][end])
    assert sum(item["state"][42] for item in kept) > 20
    shapes = exporting.features()
    assert shapes["observation.state"]["names"] == exporting.STATE_NAMES and shapes["action"]["names"] == exporting.ACTION_NAMES
    assert shapes[exporting.IMAGE]["shape"] == (160, 160, 3) and exporting.DEPTH_IMAGE not in shapes


def test_the_format_before_is_this_one_cut_short():
    now, before = exporting.CONTRACTS
    assert now.format == exporting.FORMAT == "wormlab.lerobot_export/3" and (now.state, now.action, now.depth) == (44, 8, False)
    assert before.format == "wormlab.lerobot_export/2" and (before.state, before.action, before.depth) == (32, 7, True)
    assert exporting.STATE_NAMES[:before.state][-1] == "hist3_lag_rz" and exporting.ACTION_NAMES[:before.action][-1] == "clamp_free_end"
    assert exporting.contract(44, 8, False) is now and exporting.contract(32, 7, True) is before
    for wrong in ((32, 7, False), (44, 8, True), (16, 7, True)):
        with pytest.raises(ValueError):
            exporting.contract(*wrong)


def test_gravity_is_felt_in_the_docking_frame_and_a_floating_host_is_told(made):
    root, _ = made
    row = rows_of(root / "demo_40")[10]
    end = row["free_end"]
    upright = exporting.gravity_local(row)
    wall = {**row, f"tcp_{end}_world": (np.array([[1., 0., 0., 0.], [0., 0., -1., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]]) @ np.asarray(row[f"tcp_{end}_world"])).tolist()}
    assert abs(upright[2]) > 9. and abs(exporting.gravity_local(wall)[2]) < 2. and abs(np.linalg.norm(exporting.gravity_local(wall)) - 9.81) < 1e-9
    moon = {**row, "environment": {**row["environment"], "gravity_m_s2": 1.62}}
    np.testing.assert_allclose(exporting.gravity_local(moon), upright * 1.62 / 9.81, atol=1e-9)
    orbit = {**row, "environment": {"microgravity": True, "gravity_m_s2": 9.81, "floating_base": True, "host_mass_kg": 200.}}
    assert not exporting.gravity_local(orbit).any() and exporting.host_mass_tier(orbit) == pytest.approx(.2) and exporting.host_mass_tier(row) == 0.
    assert exporting.state(orbit)[32:36].tolist() == pytest.approx([0., 0., 0., .2])


def test_an_episode_recorded_before_tags_were_read_is_given_readings(made):
    root, _ = made
    path = root / "demo_40"
    rows = [row for row in rows_of(path) if row["action"] is not None]
    read = [row.pop("fiducial_local") for row in rows]
    exporting.read_tags(path, rows)
    both = [(np.array(was), np.array(row["fiducial_local"])) for was, row in zip(read, rows) if was is not None and was[6] and row["fiducial_local"][6]]
    assert len(both) > 20 and sum(row["fiducial_local"][6] for row in rows) >= sum(bool(was and was[6]) for was in read)
    assert max(float(np.linalg.norm((was - now)[:2])) for was, now in both) < .003
    again = [dict(row) for row in rows]
    exporting.read_tags(path, again)
    assert [row["fiducial_local"] for row in again] == [row["fiducial_local"] for row in rows]


def test_an_episode_ends_a_little_after_the_lock_is_asked_for(made):
    root, _ = made
    path = root / "demo_40"
    rows = rows_of(path)
    cut = exporting.samples(path)
    whole = exporting.samples(path, trim="none")
    asked = next(index for index, row in enumerate(rows) if row["action"] and row["action"]["clamp_wanted"][row["free_end"]])
    assert len(cut) == asked + 1 + exporting.HOLD < len(whole) and cut[asked]["action"][6] == 1. and all(item["action"][6] == 0. for item in cut[:asked])
    assert all(np.array_equal(a["state"], b["state"]) for a, b in zip(cut, whole))
    assert {row["phase"] for row in rows[:asked]} <= {"IDLE", "JOGGING", "MOVING"} and rows[asked + exporting.HOLD + 5]["phase"] == "TRANSFER"
    with pytest.raises(ValueError):
        exporting.samples(path, trim="half")


def test_the_parts_of_a_set_are_laid_out_one_after_another(made):
    root, manifest = made
    listed, order, parts = exporting.layout(manifest)
    assert [item["episode"] for item in order] == ["demo_40", "demo_41"] and parts == {"train": [0, 1], "val": [1, 1], "test": [1, 2]} and order[0]["path"] == root / "demo_40"
    assert listed["version"] == "t2" and order[0]["task"] == TASK["instruction"]
    (root / "not.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        exporting.layout(root / "not.json")


@pytest.mark.skipif(not TRAINING.is_file(), reason="训练环境 .venv-train 不存在")
def test_the_modules_both_environments_read_load_in_the_training_environment():
    done = subprocess.run(
        [str(TRAINING), "-c", "import sys;sys.path.insert(0,sys.argv[1]);from wormlab import exporting,policy;print(exporting.FPS,policy.SCHEMA,len(exporting.STATE_NAMES),callable(policy.serve))", str(ROOT)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0 and done.stdout.split() == ["10", "wormlab.policy/3", "44", "True"], done.stderr[-1500:]


@pytest.mark.skipif(not TRAINING.is_file(), reason="训练环境 .venv-train 不存在")
def test_lerobot_writes_the_set_and_reads_it_back(made, tmp_path):
    root, manifest = made
    done = subprocess.run(
        [str(TRAINING), str(ROOT / "tools" / "export_lerobot.py"), str(manifest), "--out", str(tmp_path / "lerobot")],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    top = tmp_path / "lerobot" / "dock-t2"
    report = json.loads((top / "export.json").read_text(encoding="utf-8"))
    assert report["schema"] == exporting.FORMAT and set(report["parts"]) == {"train", "test"}
    assert report["dataset"]["fingerprint_sha256"] == json.loads(manifest.read_text(encoding="utf-8"))["fingerprint_sha256"]
    for part, episode in (("train", "demo_40"), ("test", "demo_41")):
        back = report["parts"][part]["read_back"]
        trace = json.loads((top / part / "meta" / "wormlab.json").read_text(encoding="utf-8"))
        info = json.loads((top / part / "meta" / "info.json").read_text(encoding="utf-8"))
        kept = exporting.samples(root / episode)
        assert back["episodes"] == 1 and back["frames"] == len(kept) == info["total_frames"] and back["fps"] == exporting.FPS == info["fps"] and info["robot_type"] == exporting.ROBOT
        assert back["largest_difference"]["state"] < 1e-6 and back["largest_difference"]["action"] < 1e-6
        assert back["largest_difference"]["image_mean_abs_of_255"] < 6 and "depth_mean_abs_of_255" not in back["largest_difference"]
        assert sorted(item.name for item in (top / part / "videos").iterdir()) == [exporting.IMAGE]
        assert trace["part"] == part and [item["episode"] for item in trace["episodes"]] == [episode]
        assert (top / part / "data").is_dir() and (top / part / "videos").is_dir() and (top / part / "meta" / "stats.json").is_file()
    again = subprocess.run([str(TRAINING), str(ROOT / "tools" / "export_lerobot.py"), str(manifest), "--out", str(tmp_path / "lerobot")], capture_output=True, text=True, timeout=600)
    (tmp_path / "other" / "dock-t2").mkdir(parents=True)
    refused = subprocess.run([str(TRAINING), str(ROOT / "tools" / "export_lerobot.py"), str(manifest), "--out", str(tmp_path / "other")], capture_output=True, text=True, timeout=600)
    assert again.returncode == 0 and refused.returncode != 0 and "不覆盖" in refused.stderr
