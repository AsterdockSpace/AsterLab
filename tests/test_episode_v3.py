import json

import numpy as np
import pytest

from wormlab.backend import ReplayBackend
from wormlab.config import ROOT
from wormlab.controller import Controller, Refused
from wormlab.intent import Stop, Trajectory, Transfer
from wormlab.observation import ACTION_HZ, EPISODE_SCHEMA, FIELDS, SCHEMA, local_pose_delta, pose_delta
from wormlab.recording import Recorder, export_npz, validate_episode
from wormlab.scenarios import load_scene, scene_paths


def record_one_handover(path):
    """Walk one step in the first scene: dock the free end, hand the support over, sampling at the action rate."""
    scene = load_scene(scene_paths()[0])
    c = Controller(scene=scene)
    r = Recorder(c.config, task="对接并换支撑", output=path, operator="测试")
    c.scene.save(r.path / "scene.json")
    period = round(1 / ACTION_HZ / c.config["timestep_s"])

    def sample():
        c.step(period)
        r.capture(c.snapshot())

    sample()
    station = c.scene.anchor(c.scene.route[0])
    c.select_anchor(station.id)
    result = c.plan_target(station.mate(c.free_end))
    assert result.success
    c.submit(Trajectory("route", result)).require()
    while c.phase == "MOVING":
        sample()
    c.submit(Transfer("route", station.id)).require()
    while c.phase == "TRANSFER":
        sample()
    for _ in range(3):
        sample()
    assert c.phase == "IDLE" and c.support == "B"
    return r.close(c.events, outcome="success")


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    return record_one_handover(tmp_path_factory.mktemp("episode") / "handover")


def rows_of(path):
    return [json.loads(line) for line in (path / "observations.jsonl").read_text(encoding="utf-8").splitlines()]


def test_every_observed_field_is_in_the_written_specification():
    snapshot = Controller().snapshot()
    assert snapshot["schema"] == SCHEMA and set(snapshot) == set(FIELDS)
    assert set(snapshot["ee_wrench_local"]) == {"A", "B"} and len(snapshot["ee_wrench_local"]["B"]) == 6
    document = (ROOT / "docs" / "2.0接口规范.md").read_text(encoding="utf-8")
    assert SCHEMA in document and EPISODE_SCHEMA in document
    assert not [name for name in FIELDS if f"| `{name}` |" not in document]


def test_episode_carries_labels_stream_times_and_local_and_support_actions(episode):
    metadata = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
    rows = rows_of(episode)
    assert validate_episode(episode)["success"]
    assert metadata["schema"] == EPISODE_SCHEMA and metadata["observation_schema"] == SCHEMA and metadata["source"] == "simulation"
    assert metadata["task"] == "对接并换支撑" and metadata["outcome"] == "success" and metadata["operator"] == "测试" and metadata["calibration_version"]
    assert metadata["action"]["rate_hz"] == ACTION_HZ and metadata["action"]["main"] == "ee_delta_local" and metadata["action"]["support_frame"] == "ee_delta_support"
    assert rows[-1]["action"] is None and all(row["action"] for row in rows[:-1])
    assert all(row["streams"]["state"]["t_s"] == row["sim_time_s"] and row["streams"]["state"]["stale"] is False and row["takeover"] is False for row in rows)
    assert {row["intent_source"] for row in rows[3:]} == {"route"}
    changes = 0
    for row, following in zip(rows, rows[1:]):
        taken = row["action"]
        assert abs(taken["dt_s"] - 1 / ACTION_HZ) < 1e-9
        np.testing.assert_array_equal(taken["q_target_rad"], following["command_q_rad"])
        assert taken["attached"] == following["attached"] and taken["support"] == following["support"]
        if taken["ee_delta_local"] is None:
            assert taken["ee_delta_support"] is None
            changes += 1
            continue
        np.testing.assert_allclose(pose_delta(row["command_ee_support"], following["command_ee_support"]), taken["ee_delta_support"], atol=1e-12)
        np.testing.assert_allclose(local_pose_delta(row["command_ee_support"], following["command_ee_support"], row["free_end"]), taken["ee_delta_local"], atol=1e-12)
    assert changes == 1
    moving = [np.linalg.norm(row["action"]["ee_delta_local"][:3]) for row in rows[:-1] if row["phase"] == "MOVING" and row["action"]["ee_delta_local"]]
    assert max(moving) > 1e-4
    data = np.load(export_npz(episode))
    assert data["action_ee_delta_local"].shape == (len(rows), 6) and data["action_ee_delta_support"].shape == (len(rows), 6) and data["action_q_target_rad"].shape == (len(rows), 7)
    assert data["ee_wrench_local"].shape == (len(rows), 2, 6)
    assert not data["action_valid"][-1] and data["action_ee_valid"].sum() == len(rows) - 2 and str(data["source"]) == "simulation"


def test_replay_backend_gives_the_recorded_state_back_to_the_controller(episode):
    rows = rows_of(episode)
    backend = ReplayBackend.open(episode)
    c = Controller(backend.physics.config, backend.scene, backend=backend)
    period = round(1 / ACTION_HZ / c.config["timestep_s"])
    exact = (
        "q_rad", "qd_rad_s", "command_q_rad", "command_qd_rad_s", "actuator_torque_nm",
        "clamp", "tcp_A_world", "tcp_B_world", "target_world", "support", "free_end",
        "phase", "transfer_stage", "attached", "anchor_ids", "prop_held", "intent_source",
        "host", "environment", "message", "ee_wrench_local",
    )
    for i, row in enumerate(rows):
        if i:
            c.step(period)
        again = c.snapshot()
        assert again["source"] == "replay" and abs(again["sim_time_s"] - row["sim_time_s"]) < 1e-9 and not again["stale"]
        for name in exact:
            assert again[name] == row[name], name
        np.testing.assert_allclose(again["ee_pose_support"], row["ee_pose_support"], atol=1e-12)
        np.testing.assert_allclose(c.physics.tcp(c.free_end), row[f"tcp_{row['free_end']}_world"], atol=2e-6)
    assert backend.finished and c.support == "B"


def test_replay_says_when_a_reading_is_old_and_takes_no_commands(episode):
    backend = ReplayBackend.open(episode)
    c = Controller(backend.physics.config, backend.scene, backend=backend)
    c.step(25)
    assert c.snapshot()["stale"]
    c.step(25)
    assert not c.snapshot()["stale"]
    verdict = c.submit(Stop("panel"))
    assert not verdict and verdict.refused and "回放" in verdict.reason
    with pytest.raises(Refused, match="回放"):
        c.jog_to(c.target)
    with pytest.raises(Refused, match="回放"):
        c.plan_target()
    with pytest.raises(Refused, match="回放"):
        c.set_environment(microgravity=True)
    c.stop()
    assert c.phase == backend.frame["phase"] and backend.ignored == 0
