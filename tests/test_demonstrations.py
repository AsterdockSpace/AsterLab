"""Corrective funnel demonstrations in varied settings (including thermal joint dynamics and RGB-D streams), and dataset library management."""
import json

import numpy as np
import pytest

from wormlab import exporting, library, viewing
from wormlab.backend import ReplayBackend
from wormlab.config import ROOT, RobotConfig
from wormlab.controller import Controller
from wormlab.demonstrations import OPERATOR, RANGES, S1_SCHEDULE, TASK, record, schedule_item, stage, vary
from wormlab.intent import Refused
from wormlab.observation import EPISODE_SCHEMA
from wormlab.rendering import View
from wormlab.scenarios import SceneSpec, load_scene


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """One corrective funnel demonstration, recorded once for the tests that read it."""
    root = tmp_path_factory.mktemp("episodes")
    return root, record(3, root / "demo_a")


def entry(name, scene="01_ground", place=(.5, 0, .12), **changes):
    """An episode as the list has it, made up."""
    return {
        "episode": name,
        "schema": EPISODE_SCHEMA,
        "status": "complete",
        "task": "t",
        "task_id": TASK["id"],
        "outcome": "success",
        "operator": OPERATOR,
        "source": "simulation",
        "created_utc": "",
        "samples": 100,
        "duration_s": 10.,
        "scene_id": scene,
        "scene_base": scene,
        "calibration_version": "v",
        "robot_config_sha256": "c",
        "observation_sha256": "o-" + name,
        "camera_streams": [],
        "target_anchor": "g1",
        "target_position_m": list(place),
        "seed": 0,
        "assisted_samples": 0,
        "takeover_samples": 0,
        "sources": [],
        "discarded": False,
        "tags": [],
        **changes,
    }


def test_a_seed_gives_the_same_setting_every_time_within_the_ranges():
    one, again, other = vary(7), vary(7), vary(8)
    assert one == again and one != other and one["seed"] == 7
    assert np.max(np.abs(one["anchor"]["shift_m"])) <= RANGES["anchor_shift_m"] and abs(one["anchor"]["yaw_deg"]) <= RANGES["anchor_yaw_deg"]
    assert RANGES["headlight"][0] <= one["lighting"]["headlight"] <= RANGES["headlight"][1] and np.max(np.abs(one["camera_mount"]["tilt_deg"])) <= RANGES["camera_tilt_deg"]
    assert RANGES["damping_scale"][0] <= one["joint_dynamics"]["damping_scale"] <= RANGES["damping_scale"][1]
    assert RANGES["frictionloss_nm"][0] <= one["joint_dynamics"]["frictionloss_nm"] <= RANGES["frictionloss_nm"][1]
    assert RANGES["status"].startswith("placeholder")


def test_the_setting_reaches_the_scene_the_light_the_camera_and_joint_dynamics(tmp_path):
    variation = vary(5)
    config, scene, target = stage(variation, tmp_path)
    base = load_scene(ROOT / "scenes" / "01_ground.json")
    assert [a.id for a in scene.anchors] == [base.start_anchor, target] and scene.route == [target] and scene.lighting == variation["lighting"]
    moved = scene.anchor(target).pose[:3, 3] - base.anchor(target).pose[:3, 3]
    assert np.allclose(moved[:2], variation["anchor"]["shift_m"]) and abs(moved[2]) < 1e-12
    assert config.raw["camera_mount"]["offset_m"] == variation["camera_mount"]["offset_m"] and config.raw["joint_dynamics"] == variation["joint_dynamics"]
    assert config.sha256 != RobotConfig().sha256
    c = Controller(config=config, scene=scene)
    assert np.allclose(c.physics.model.dof_damping[6:13], .5 * variation["joint_dynamics"]["damping_scale"])
    assert np.allclose(c.physics.model.dof_frictionloss[6:13], variation["joint_dynamics"]["frictionloss_nm"])
    view = View(c.physics, 160, 120)
    seen = np.asarray(view.first_person_calibration("B")["camera_optical_to_world"])
    assert np.allclose(seen, viewing.camera_pose(config, "B", c.backend.tcp("B")), atol=1e-9)
    plain = viewing.camera_pose(RobotConfig(), "B", c.backend.tcp("B"))
    assert 1e-4 < np.linalg.norm(seen[:3, 3] - plain[:3, 3]) <= np.hypot(*[RANGES["camera_offset_m"]] * 2) + 1e-9
    rgb, depth = view.render_first_person_rgbd("B")
    assert rgb.shape == (320, 480, 3) and depth.shape == (320, 480) and .005 < float(depth.min()) < .05 < float(depth.max()) < 50.
    view.close()
    bright = SceneSpec.from_dict({**scene.to_dict(), "lighting": {"headlight": .95, "ambient": .5}})
    dark = SceneSpec.from_dict({**scene.to_dict(), "lighting": {"headlight": .2, "ambient": .05}})
    picture = lambda which: View(Controller(config=config, scene=which).physics, 160, 120).render_first_person("B").mean()
    assert picture(dark) < picture(bright) * .7


@pytest.mark.parametrize("base, robot", [("03_transition", None), ("02_wall", None), ("01_ground", "worm_2_0_062")])
def test_where_the_robot_stands_ready_does_not_follow_where_the_target_was_moved(tmp_path, base, robot):
    # Stood over the target once it had moved, a robot other than the default, or on a scene it is stood in, started as far off as with no shift at all.
    shifted = vary(11)
    still = {**shifted, "anchor": {"shift_m": [0., 0.], "yaw_deg": 0.}}
    _, moved_scene, target = stage(shifted, tmp_path / "moved", base, robot=robot)
    _, still_scene, _ = stage(still, tmp_path / "still", base, robot=robot)
    assert np.allclose(moved_scene.initial_q_deg, still_scene.initial_q_deg)
    apart = moved_scene.anchor(target).pose[:3, 3] - still_scene.anchor(target).pose[:3, 3]
    assert np.linalg.norm(apart) > .01


def test_lighting_and_camera_mounting_are_checked():
    data = load_scene(ROOT / "scenes" / "01_ground.json").to_dict()
    assert data["lighting"] == {} and SceneSpec.from_dict({**data, "lighting": {"headlight": .5}}).to_dict()["lighting"] == {"headlight": .5}
    for bad in ({"headlight": 2}, {"colour": "red"}, {"direction": [0, 0, 0]}):
        with pytest.raises(ValueError):
            SceneSpec.from_dict({**data, "lighting": bad})
    config = RobotConfig()
    config.raw["camera_mount"] = {**config.raw["camera_mount"], "tilt_deg": [30, 0]}
    with pytest.raises(ValueError):
        viewing.mount(config, "B")


def test_a_demonstration_is_a_valid_rgbd_episode_that_says_how_it_was_made(recorded):
    root, result = recorded
    path = root / "demo_a"
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert result["docked"] and result["valid"] and not result["errors"] and result["samples"] > 100
    assert metadata["outcome"] == "success" and metadata["operator"] == OPERATOR and metadata["task"] == TASK["instruction"]
    assert metadata["camera_streams"] == ["active_end", "active_end_depth"]
    made = metadata["demonstration"]
    assert made["task_id"] == TASK["id"] and made["variation"] == vary(3) and made["target_anchor"] == "g1" and made["ranges_status"] == RANGES["status"]
    assert made["source_robot_config_sha256"] == RobotConfig().sha256
    assert json.loads((path / "scene.json").read_text(encoding="utf-8"))["lighting"] == made["variation"]["lighting"]
    assert json.loads((path / "robot_config.json").read_text(encoding="utf-8"))["camera_mount"]["tilt_deg"] == made["variation"]["camera_mount"]["tilt_deg"]
    assert (path / "dataset.npz").is_file() and not (root / ".stage").exists()
    rows = [json.loads(line) for line in (path / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["anchor_ids"][rows[-1]["support"]] == "g1" and rows[0]["support"] == "A"
    assert all(row["image_path"] is None and row["first_person_image_path"] and row["first_person_depth_path"] for row in rows)
    depth0 = exporting.load_depth_png(path / rows[0]["first_person_depth_path"])
    assert depth0.shape == (320, 480) and np.isfinite(depth0).all() and float(depth0.max()) > .05
    gaps = np.diff([row["sim_time_s"] for row in rows])
    assert abs(np.median(gaps) - .1) < 1e-6 and gaps.max() <= .1 + 1e-6


def test_the_library_lists_an_episode_with_what_it_is(recorded):
    root, _ = recorded
    entries = library.index(root, check=True)
    listed = json.loads((root / "index.json").read_text(encoding="utf-8"))
    assert listed["schema"] == library.SCHEMA and listed["kind"] == "index" and listed["checked"] and len(entries) == 1
    one = entries[0]
    assert one["episode"] == "demo_a" and one["valid"] and one["task_id"] == TASK["id"] and one["outcome"] == "success" and one["operator"] == OPERATOR and one["scene_base"] == "01_ground"
    assert one["seed"] == 3 and one["target_anchor"] == "g1" and np.allclose(one["target_position_m"][:2], np.array([.5, 0]) + vary(3)["anchor"]["shift_m"], atol=1e-4)
    assert one["assisted_samples"] == 0 and "policy:teacher" in one["sources"] and one["calibration_version"] and one["duration_s"] > 10
    summary = library.summarise(entries)
    assert summary["episodes"] == 1 and summary["by_outcome"] == {"success": 1} and summary["samples"] == one["samples"]


def test_an_episode_is_cut_into_stages_and_labelled_without_being_altered(recorded):
    root, _ = recorded
    path = root / "demo_a"
    before = (path / "observations.jsonl").read_bytes()
    cut = library.stages(path)
    labels = [part["label"] for part in cut]
    assert "JOGGING" in labels and "TRANSFER:clamping" in labels and "TRANSFER:confirming" in labels and cut[0]["from"] == 0
    assert all(a["to"] + 1 == b["from"] for a, b in zip(cut, cut[1:])) and cut[-1]["to"] == json.loads((path / "metadata.json").read_text(encoding="utf-8"))["samples"] - 1
    said = library.label(path, discard=True, reason="试一下", tags=["b", "a", "a"], takeover=[[5, 9]], segments=cut[:2])
    assert said["discarded"] and said["tags"] == ["a", "b"] and said["takeover"] == [[5, 9]] and len(said["segments"]) == 2
    entries = library.index(root)
    assert entries[0]["discarded"] and entries[0]["takeover_samples"] == 5 and library.select(entries) == [] and len(library.select(entries, discarded=True)) == 1
    with pytest.raises(ValueError):
        library.label(path, takeover=[[9, 5]])
    with pytest.raises(ValueError):
        library.build(root, "x", "0", entries, library.split(entries, shares=(1, 0, 0)))
    assert not library.label(path, discard=False)["discarded"] and (path / "observations.jsonl").read_bytes() == before


def test_a_recorded_episode_can_be_stood_at_any_sample(recorded):
    root, _ = recorded
    path = root / "demo_a"
    rows = [json.loads(line) for line in (path / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    backend = ReplayBackend.open(path)
    c = Controller(backend.physics.config, backend.scene, backend=backend)
    last = len(rows) - 1
    for index in (last, 7, last // 2):
        c.show_sample(index)
        assert backend.index == index and backend.time == rows[index]["sim_time_s"] and c.phase == rows[index]["phase"] and c.anchor_ids == rows[index]["anchor_ids"]
        assert np.allclose(c.physics.q, rows[index]["q_rad"]) and np.allclose(c.target, rows[index]["target_world"])
    c.show_sample(30)
    kept = c.capture()
    c.show_sample(last)
    c.restore(kept)
    assert backend.index == 30 and c.phase == rows[30]["phase"] and c.support == rows[30]["support"] and np.allclose(c.physics.q, rows[30]["q_rad"])
    c.show_sample(10 ** 6)
    assert backend.index == last
    with pytest.raises(Refused):
        Controller(scene=load_scene(ROOT / "scenes" / "01_ground.json")).show_sample(0)


def test_episodes_are_chosen_by_their_fields():
    entries = [entry("a"), entry("b", outcome="failure"), entry("c", operator="person"), entry("d", status="recording")]
    assert [e["episode"] for e in library.select(entries)] == ["a", "b", "c"]
    assert [e["episode"] for e in library.select(entries, outcome="success", operator=[OPERATOR, "person"])] == ["a", "c"]
    with pytest.raises(ValueError):
        library.select(entries, colour="red")


def test_a_set_is_divided_by_whole_episodes_places_or_scenes():
    entries = [entry(f"e{i:02d}", place=(.5 + .01 * (i % 10), 0, .12), scene="01_ground" if i < 20 else "02_wall") for i in range(40)]
    parts = library.split(entries, shares=(.8, .1, .1), seed=1)
    names = [name for members in parts.values() for name in members]
    assert sorted(names) == sorted(e["episode"] for e in entries) and [len(parts[part]) for part in library.PARTS] == [32, 4, 4]
    assert parts == library.split(entries, shares=(.8, .1, .1), seed=1) and parts != library.split(entries, shares=(.8, .1, .1), seed=2)
    cell = lambda e: int(np.floor(e["target_position_m"][0] / .03))
    by_place = library.split(entries, by="target", shares=(.6, .2, .2), seed=0)
    where = {name: part for part, members in by_place.items() for name in members}
    cells = {}
    for e in entries:
        cells.setdefault((e["scene_base"], cell(e)), set()).add(where[e["episode"]])
    assert all(len(found) == 1 for found in cells.values()) and all(by_place[part] for part in library.PARTS)
    by_scene = library.split(entries, by="scene", shares=(.5, 0, .5), seed=0)
    assert {e["scene_base"] for e in entries if e["episode"] in by_scene["train"]}.isdisjoint({e["scene_base"] for e in entries if e["episode"] in by_scene["test"]}) and by_scene["test"]
    with pytest.raises(ValueError):
        library.split(entries, shares=(.5, .1, .1))
    with pytest.raises(ValueError):
        library.split([entry("x", target_position_m=None)], by="target")


def test_a_set_is_written_down_with_a_version_and_can_be_traced_to_its_episodes(tmp_path):
    entries = [entry(f"e{i}", calibration_version="cal-1" if i < 3 else "cal-2", operator="person" if i % 2 else OPERATOR) for i in range(6)]
    parts = library.split(entries, shares=(.5, 0, .5))
    file = library.build(tmp_path, "dock", "0.1", entries, parts, note="试验")
    manifest = json.loads(file.read_text(encoding="utf-8"))
    assert file.name == "dock-0.1.json" and manifest["schema"] == library.SCHEMA and manifest["kind"] == "dataset" and manifest["version"] == "0.1" and manifest["parts"] == {"train": 3, "val": 0, "test": 3}
    listed = {item["episode"]: item for item in manifest["episodes"]}
    assert all(listed[e["episode"]][key] == e[key] for e in entries for key in ("scene_id", "calibration_version", "operator", "observation_sha256")) and {item["part"] for item in listed.values()} == {"train", "test"}
    assert library.build(tmp_path, "dock", "0.1", entries, parts).read_text(encoding="utf-8") != "" and json.loads(file.read_text(encoding="utf-8"))["fingerprint_sha256"] == manifest["fingerprint_sha256"]
    with pytest.raises(ValueError):
        library.build(tmp_path, "dock", "0.1", entries[:4], library.split(entries[:4], shares=(.5, 0, .5)))
    assert library.build(tmp_path, "dock", "0.2", entries[:4], library.split(entries[:4], shares=(.5, 0, .5))).name == "dock-0.2.json"


def test_compact_mode_and_s1_multiscene_staging_match_full_training_samples(recorded, tmp_path):
    from PIL import Image

    full_root, _ = recorded
    full_path = full_root / "demo_a"
    compact_path = tmp_path / "compact_3"
    res = record(3, compact_path, compact=True)
    assert res["docked"] and res["valid"] and res["compact"] and res["samples"] < 200
    full_cut = exporting.samples(full_path, trim="lock")
    compact_cut = exporting.samples(compact_path, trim="lock")
    compact_all = exporting.samples(compact_path, trim="none")
    assert len(compact_cut) == len(compact_all) == len(full_cut)
    for a, b in zip(compact_cut, full_cut):
        np.testing.assert_allclose(a["state"], b["state"], atol=1e-6)
        np.testing.assert_allclose(a["action"], b["action"], atol=1e-6)
    rgb = np.asarray(Image.open(compact_cut[0]["image"]))
    depth_path = compact_path / json.loads((compact_path / "observations.jsonl").read_text(encoding="utf-8").splitlines()[0])["first_person_depth_path"]
    depth = np.asarray(Image.open(depth_path))
    assert rgb.shape == (160, 160, 3) and depth.shape == (160, 160, 3) and depth.dtype == np.uint8 and int(depth.max()) > 120
    np.testing.assert_array_equal(exporting.depth_roi(depth_path), depth)
    total_bytes = sum(f.stat().st_size for f in compact_path.rglob("*") if f.is_file())
    full_bytes = sum(f.stat().st_size for f in full_path.rglob("*") if f.is_file())
    assert total_bytes < 5_000_000 and total_bytes < full_bytes * .25

    counts = {}
    for seed in range(len(S1_SCHEDULE)):
        base, sup, _ = schedule_item(seed, mix="s1")
        counts[base] = counts.get(base, 0) + 1
        assert sup in ("A", "B")
    assert counts == {"01_ground": 8, "02_wall": 6, "03_transition": 3, "09_cylinder": 3}
    for base, sup in (("02_wall", "A"), ("03_transition", "A"), ("09_cylinder", "A")):
        _, extra = schedule_item(0, bases=(base,), support=sup)[1:]
        cfg, spec, tgt = stage(vary(11, extra), tmp_path / f"stage_{base}", base=base, support=sup)
        c = Controller(config=cfg, scene=spec)
        assert c.scene.anchor(tgt) is not None and c.phase == "IDLE"


def test_a_teacher_that_cannot_read_the_tag_says_so_frame_by_frame_and_is_stood_off_once_it_has_gone_on(tmp_path):
    from wormlab.policy import STAND_OFF_AFTER_S

    # No tag is lost unless a run asks for it: the settings every other episode is made in are as they were.
    assert RANGES["tag_lost"] == 0. and "fiducial" not in vary(40)["camera_mount"]
    lost = vary(40, {"tag_lost": .6})
    assert lost["camera_mount"]["fiducial"] == {"lost": .6, "seed": 40} and {**lost, "camera_mount": vary(40)["camera_mount"]} == vary(40)
    # With every reading there, the wary teacher docks as the teacher does: close in no detector reads the tag, and that is no reason to stop.
    plain = record(40, tmp_path / "plain", compact=True, teacher="wary")
    assert plain["docked"] and not plain["stood_off"]
    seen = [json.loads(line) for line in (tmp_path / "plain" / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not any(row["stand_off"] for row in seen) and sum(1 for row in seen if row["fiducial_local"] and not row["fiducial_local"][6]) > 5
    made = record(40, tmp_path / "blind", {"tag_lost": .6}, compact=True, teacher="wary")
    assert made["stood_off"] and not made["docked"] and made["valid"] and "无法继续" in made["failure"]
    path = tmp_path / "blind"
    told = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert told["outcome"] == "stood_off" and told["demonstration"]["variation"]["camera_mount"]["fiducial"]["lost"] == .6 and "retract_or_hold" in told["action"]["discrete"]
    rows = [json.loads(line) for line in (path / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    led = [row for row in rows if row["phase"] != "HELD" and row["fiducial_local"] is not None]
    # While it is led, a sample asks to hold exactly when the tag went unread in that very sample: what it asks is what it makes of the one observation.
    assert len(led) > 10 and all((row["stand_off"] == .5) == (not row["fiducial_local"][6]) for row in led)
    assert all(row["action"]["retract_or_hold"] == row["stand_off"] for row in rows if row["action"]) and any(row["stand_off"] == 0. for row in led)
    # It is stopped only once it has gone on asking: the samples before the hold ask for it without a break for that long, and a shorter loss before that was carried on through.
    held = next(index for index, row in enumerate(rows) if row["phase"] == "HELD")
    asking = 0
    for row in reversed(rows[:held]):
        if not row["stand_off"]:
            break
        asking += 1
    assert asking >= round(STAND_OFF_AFTER_S * 10) - 1 and all(row["stand_off"] == .5 and row["phase"] == "HELD" for row in rows[held:]) and len(rows) - held >= exporting.HOLD
    events = json.loads((path / "events.json").read_text(encoding="utf-8"))
    asked = [event for event in events if event["kind"] == "stand_off_asked"]
    assert asked and {event["source"] for event in asked} == {"policy:wary"} and asked[-1]["level"] == .5 and [event["reason"] for event in events if event["kind"] == "hold"] == ["策略请求驻留"]
    # What goes into a set ends where the robot is held: asking was all there was to do. Every sample of it pairs what was seen with what was asked.
    samples = exporting.samples(path)
    assert samples[-1]["sample"] == rows[held - 1]["sample_index"] and samples[-1]["action"][7] == .5
    assert all((sample["action"][7] == .5) == (sample["state"][42] == 0.) for sample in samples[1:])
    entry, = [item for item in library.index(tmp_path) if item["episode"] == "blind"]
    assert entry["outcome"] == "stood_off" and entry["generator"] == OPERATOR


def test_what_is_made_of_going_on_is_said_to_the_controller_and_forgotten_when_the_hold_is_left():
    from wormlab.intent import Resume, Stop

    c = Controller(scene=load_scene(ROOT / "scenes" / "01_ground.json"))
    assert c.snapshot()["stand_off"] == 0.
    for wrong in (.3, 2., True, None):
        with pytest.raises(Refused):
            c.stand_off(wrong, "policy:wary")
    before = len(c.events)
    c.stand_off(1., "policy:wary")
    c.stand_off(1., "policy:wary")
    assert c.snapshot()["stand_off"] == 1. and c.events[before:] == [{"sim_time_s": c.events[-1]["sim_time_s"], "kind": "stand_off_asked", "level": 1., "source": "policy:wary"}]
    c.stand_off(0., "policy:wary")
    assert c.snapshot()["stand_off"] == 0. and c.events[-1]["level"] == 0.
    c.stand_off(.5, "policy:wary")
    c.submit(Stop("policy:wary", "策略请求驻留")).require()
    assert c.snapshot()["stand_off"] == .5 and c.phase == "HELD"
    c.submit(Resume("panel")).require()
    assert c.snapshot()["stand_off"] == 0.


def test_cylinder_a_on_077_docks_and_records_static_source_config_hash(tmp_path):
    base, support, extra = schedule_item(20039, mix="s1")
    assert (base, support) == ("09_cylinder", "A")
    res = record(20039, tmp_path / "cyl_077", ranges=extra, base=base, support=support, robot="worm_2_0_077", compact=True)
    assert res["docked"] and res["valid"], res["failure"]
    meta = json.loads((tmp_path / "cyl_077" / "metadata.json").read_text(encoding="utf-8"))
    static_sha = RobotConfig(ROOT / "config" / "robots" / "worm_2_0_077.json").sha256
    assert meta["demonstration"]["source_robot_config_sha256"] == static_sha
    assert meta["robot_config_sha256"] != static_sha
