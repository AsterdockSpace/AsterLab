"""The 160-byte frame the robot's state comes down a narrow link in."""
from pathlib import Path

import numpy as np
import pytest

from wormlab import telemetry
from wormlab.controller import Controller
from wormlab.scenarios import load_scene
from wormlab.so3 import quaternion_rotation, rotvec

ROOT = Path(__file__).resolve().parent.parent
STEP = {name: step for name, _, _, step, _ in telemetry.LAYOUT}


def flying(scene="01_ground.json"):
    c = Controller(scene=load_scene(ROOT / "scenes" / scene))
    return c, telemetry.names(c.scene)


def test_a_frame_is_160_bytes_and_fits_a_narrow_link():
    c, names = flying()
    frame = telemetry.pack(c.snapshot(), names)
    assert len(frame) == telemetry.SIZE == 160 and frame[:2] == b"WT"
    assert telemetry.SIZE * 8 * 1 == 1280 and telemetry.SIZE * 8 * 5 == 6400       # bit/s at 1 Hz and at 5 Hz
    assert len({name for name, *_ in telemetry.LAYOUT}) == len(telemetry.LAYOUT)


def test_what_comes_down_is_the_observation_to_the_step_of_each_number():
    c, names = flying()
    c.seek("anchor", c.scene.anchors[1].id)
    row = c.snapshot()
    got = telemetry.unpack(telemetry.pack(row, names, sequence=300, clearance_m=.0123, refused=3, policy={"spread_m": .0004, "chunk": 8, "latency_s": .18},
                                          health={"bus_v": 28.1, "bus_a": 1.25, "temperature_c": [21.5] * 10}), names)
    assert got["schema"] == telemetry.SCHEMA and got["sequence"] == 300 % 256 and abs(got["sim_time_s"] - row["sim_time_s"]) < 1e-6
    for key in ("support", "free_end", "phase", "transfer_stage", "anchor_ids", "attached", "takeover", "stale", "tools"):
        assert got[key] == row[key], key
    np.testing.assert_allclose(got["q_rad"], row["q_rad"], atol=STEP["q"] / 2 + 1e-12)
    np.testing.assert_allclose(got["qd_rad_s"], row["qd_rad_s"], atol=STEP["qd"] / 2 + 1e-12)
    np.testing.assert_allclose(got["actuator_torque_nm"], row["actuator_torque_nm"], atol=STEP["torque"] / 2 + 1e-9)
    for end in "AB":
        lock = row["clamp"][end]
        assert got["clamp"][end]["state"] == lock["state"] and got["clamp"][end]["wanted"] == lock["wanted"] and got["clamp"][end]["engaged"] == lock["engaged"]
        assert abs(got["clamp"][end]["travel_rad"] - lock["travel_rad"]) <= STEP["lock_travel"] / 2 + 1e-9
        assert abs(got["clamp"][end]["torque_nm"] - lock["torque_nm"]) <= STEP["lock_torque"] / 2 + 1e-9
    wrench = row["ee_wrench_local"][row["free_end"]]
    np.testing.assert_allclose(got["ee_wrench_local"][:3], wrench[:3], atol=STEP["force"] / 2 + 1e-9)
    np.testing.assert_allclose(got["ee_wrench_local"][3:], wrench[3:], atol=STEP["moment"] / 2 + 1e-9)
    np.testing.assert_allclose(got["host"]["rotation_vector_rad"], rotvec(quaternion_rotation(row["host"]["quaternion_wxyz"])), atol=STEP["host_turn"])
    tag = row["fiducial_local"]
    assert got["fiducial_local"][6] == tag[6]
    np.testing.assert_allclose(got["fiducial_local"][:3], tag[:3], atol=STEP["tag_position"] / 2 + 1e-9)
    assert abs(got["clearance_m"] - .0123) < 1e-4 and got["refused"] == 3 and got["policy"]["chunk"] == 8 and abs(got["policy"]["latency_s"] - .18) < .006
    assert abs(got["health"]["bus_v"] - 28.1) < .006 and got["health"]["temperature_c"] == pytest.approx([21.5] * 10)


def test_what_is_not_known_comes_back_as_none_and_limits_survive():
    c, names = flying()
    row = c.snapshot()
    row["ee_wrench_local"] = {"A": None, "B": None}
    row["q_rad"] = list(np.deg2rad([190., -190., 0., 45., -90., 120., 5.]))
    got = telemetry.unpack(telemetry.pack(row, names), names)
    assert got["ee_wrench_local"] is None and got["fiducial_local"] is None and got["clearance_m"] is None
    assert got["policy"] == {"spread_m": None, "chunk": None, "latency_s": None}
    assert got["health"]["bus_v"] is None and got["health"]["temperature_c"] == [None] * 10
    np.testing.assert_allclose(got["q_rad"], row["q_rad"], atol=STEP["q"] / 2 + 1e-12)      # the joint limit of 190° is inside the range


def test_names_go_down_as_places_in_the_scene():
    c, names = flying("examples/solar_wing.json")
    row = c.snapshot()
    row["anchors_failed"] = [names["anchors"][1]]
    got = telemetry.unpack(telemetry.pack(row, names), names)
    assert got["anchors_failed"] == [names["anchors"][1]] and set(got["wings_angle_rad"]) == set(names["wings"])
    assert got["wings_angle_rad"][names["wings"][0]] == pytest.approx(row["wings"][names["wings"][0]]["angle_rad"], abs=STEP["wing"])


def test_a_damaged_or_foreign_frame_is_refused():
    c, names = flying()
    frame = telemetry.pack(c.snapshot(), names)
    for bad in (frame[:-1], frame + b"\0", bytes([frame[0] ^ 1]) + frame[1:], frame[:80] + bytes([frame[80] ^ 0x10]) + frame[81:]):
        with pytest.raises(ValueError):
            telemetry.unpack(bad, names)


def test_the_specification_lists_every_number_of_a_frame():
    document = (ROOT / "docs" / "2.0接口规范.md").read_text(encoding="utf-8")
    assert not [name for name, *_ in telemetry.LAYOUT if f"| `{name}` |" not in document]


def test_a_frame_can_be_read_from_its_description_alone():
    import json
    import struct
    import zlib

    c, names = flying()
    c.seek("anchor", c.scene.anchors[1].id)
    row = c.snapshot()
    frame = telemetry.pack(row, names, sequence=7, clearance_m=.02)
    told = json.loads(json.dumps(telemetry.describe(names)))
    assert told["schema"] == telemetry.SCHEMA and told["size"] == len(frame) and told["names"] == names
    assert told["crc32"]["offset"] + told["crc32"]["bytes"] == told["size"] == sum(field["bytes"] for field in told["fields"]) + 4
    assert zlib.crc32(frame[:told["crc32"]["offset"]]) == struct.unpack_from("<I", frame, told["crc32"]["offset"])[0]
    read = {}
    for field in told["fields"]:
        raw = struct.unpack_from("<" + (field["type"] if field["type"] == "2s" else f"{field['count']}{field['type']}"), frame, field["offset"])
        read[field["name"]] = [None if value == told["unknown"].get(field["type"]) else value * field["step"] for value in raw] if field["step"] else list(raw)
    whole = telemetry.unpack(frame, names)
    assert read["magic"] == [told["magic"].encode()] and read["sequence"] == [7] and read["q"] == whole["q_rad"] and read["clearance"] == [whole["clearance_m"]]
    assert told["phases"][read["phase"][0]] == row["phase"] and told["names"]["anchors"][read["anchor"][0]] == row["anchor_ids"]["A"]
    from wormlab.cli import ops

    assert ops.main(["telemetry"]) == 0
