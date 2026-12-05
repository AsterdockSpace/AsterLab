"""The displayed model and a recorded episode's motion, as written out for a viewer that has no simulation."""
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import trimesh
from PIL import Image

from wormlab import catalog, twin
from wormlab.config import RobotConfig
from wormlab.demonstrations import record
from wormlab.kinematics import transform
from wormlab.scenarios import load_scene
from wormlab.scene import Physics

ROOT = Path(__file__).resolve().parent.parent


def matrix(pose):
    """A pose of seven numbers as a 4x4 matrix."""
    turn = np.zeros(9)
    mujoco.mju_quat2Mat(turn, np.asarray(pose[3:], dtype=float))
    return transform(turn.reshape(3, 3), pose[:3])


def raw_texture_points(file, name):
    """The texture points of a mesh as a glTF binary file holds them, read without a library."""
    import struct

    blob = Path(file).read_bytes()
    length = struct.unpack_from("<I", blob, 12)[0]
    told = json.loads(blob[20:20 + length])
    mesh = next(mesh for mesh in told["meshes"] if mesh["name"] == name)
    accessor = told["accessors"][mesh["primitives"][0]["attributes"]["TEXCOORD_0"]]
    view = told["bufferViews"][accessor["bufferView"]]
    start = 20 + length + 8 + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    return np.frombuffer(blob, dtype="<f4", count=2 * accessor["count"], offset=start).reshape(-1, 2)


def standing(scene, robot):
    config = RobotConfig(ROOT / "config" / "robots" / f"{robot}.json")
    return Physics(config, catalog.stand_if_needed(load_scene(ROOT / "scenes" / scene, config=config), config))


def test_a_viewer_that_places_shapes_on_bodies_draws_what_the_model_draws():
    physics = standing("examples/solar_wing.json", "worm_2_0_077")
    described, meshes, textures = twin.describe(physics, "worm_2_0_077")
    assert described["schema"] == twin.MODEL and described["robot"] == "worm_2_0_077" and described["robot_config_sha256"] == physics.config.sha256
    assert json.loads(json.dumps(described)) == described and len(described["bodies"]) == physics.model.nbody == len(described["pose"])
    kinds = {geom["type"] for geom in described["geoms"]}
    assert {"mesh", "box", "capsule", "cylinder"} <= kinds and all(described["bodies"][geom["body"]]["name"] for geom in described["geoms"])
    for geom in described["geoms"]:
        # Body pose, then the shape's pose on it: where the simulation itself has the shape.
        at = matrix(described["pose"][geom["body"]]) @ matrix(geom["position"] + geom["quaternion"])
        truly = physics.model.geom(geom["name"]).id
        np.testing.assert_allclose(at[:3, 3], physics.data.geom_xpos[truly], atol=1e-7)
        np.testing.assert_allclose(at[:3, :3], physics.data.geom_xmat[truly].reshape(3, 3), atol=1e-7)
        assert (geom["mesh"] in meshes) == (geom["type"] == "mesh") and (geom["material"] is None or geom["material"] in described["materials"])
    # Shapes kept only for clearance checks are not a viewer's business; work parts not fitted are there, marked as coming and going.
    assert not [geom for geom in described["geoms"] if geom["name"].startswith("step_collision")]
    optional = [geom for geom in described["geoms"] if geom["optional"]]
    assert optional and all(described["bodies"][geom["body"]]["name"].startswith(("tool_", "stored_")) for geom in optional)
    assert [anchor["id"] for anchor in described["anchors"]] == [anchor.id for anchor in physics.scene.anchors]
    assert {"tcp_A", "tcp_B"} <= set(described["sites"]) and described["materials"]["step_logo_mat"]["texture"] in textures


def test_the_model_is_written_as_meshes_textures_and_a_description(tmp_path):
    physics = standing("01_ground.json", "worm_2_0_077")
    described = twin.write_model(physics, tmp_path, "worm_2_0_077")
    assert json.loads((tmp_path / "model.json").read_text(encoding="utf-8")) == described
    _, meshes, textures = twin.describe(physics)
    library = trimesh.load(tmp_path / "meshes.glb", process=False)
    assert set(library.geometry) == set(meshes) == set(described["meshes"])
    for key in ("step_rod_shell", "step_rod_logo_a", "step_connector_gear_ring"):
        read = library.geometry[key]
        np.testing.assert_allclose(read.vertices, meshes[key]["vertices"], atol=1e-6)
        np.testing.assert_allclose(read.vertex_normals, meshes[key]["normals"], atol=1e-4)
        assert np.array_equal(read.faces, meshes[key]["faces"]) and (getattr(read.visual, "uv", None) is not None) == described["meshes"][key]["uv"]
    # A viewer reads the file's texture points as they are, from the top left of the picture, as the model has them: not as a library may turn them on reading.
    assert np.allclose(raw_texture_points(tmp_path / "meshes.glb", "step_rod_logo_a"), meshes["step_rod_logo_a"]["uv"], atol=1e-6)
    logo = described["materials"]["step_logo_mat"]["texture"]
    written = np.asarray(Image.open(tmp_path / described["textures"][logo]["file"]).convert("RGB"))
    assert np.array_equal(written, np.asarray(Image.open(ROOT / "assets" / "robot_step" / "arm_logo_decal.png").convert("RGB")))
    # The arm drawn as capsules goes out in the same form.
    plain = Physics(RobotConfig(), load_scene(ROOT / "scenes" / "01_ground.json"))
    simple, simple_meshes, _ = twin.describe(plain, "default")
    assert simple["schema"] == twin.MODEL and "capsule" in {geom["type"] for geom in simple["geoms"]} and not [key for key in simple_meshes if key.startswith("step_")]


def test_the_model_says_what_place_it_is_in_and_how_to_draw_what_lies_round_it(tmp_path):
    from wormlab import environment

    physics = standing("01_ground.json", "worm_2_0_077")
    described = twin.write_model(physics, tmp_path, "worm_2_0_077")
    around = described["environment"]
    assert (around["id"], around["name"], around["gravity_m_s2"], around["floating_base"]) == ("ground", "地面实验室", 9.81, False)
    assert around["sky"]["file"] == "assets/environments/ground/sky.png" and (ROOT / around["sky"]["file"]).is_file() and around["sky"]["face_px"] == environment.SKY_FACE_PX
    assert [face["looks"] for face in around["sky"]["faces"]] == [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, -1, 0], [0, 1, 0]]
    # The ground that goes on beyond the scene lies just under it and is drawn with the place's picture, which goes with the model.
    assert around["ground"]["plane"] and -.01 < around["ground"]["height_m"] < 0 and around["ground"]["texture"] in described["textures"]
    written = lambda folder: np.asarray(Image.open(folder / described["textures"][twin.GROUND]["file"]).convert("RGB"))
    assert np.array_equal(written(tmp_path), environment.chequered()) and around["light"] == {"headlight": .72, "ambient": .35, "lamp": .74, "direction": [-.35, .25, -1.], "parallel": False}
    # Put in another place while it runs, the model tells of that one.
    moon = environment.load("moon")
    physics.surround("moon", environment.light(moon, 200., 12.))
    (tmp_path / "moon").mkdir()
    there = twin.write_model(physics, tmp_path / "moon", "worm_2_0_077")["environment"]
    assert there["id"] == "moon" and there["sky"]["file"] == "assets/environments/moon/sky.png" and there["ground"]["plane"] and there["gravity_m_s2"] == 1.62
    assert there["ground"]["haze"] == pytest.approx(moon["ground"]["haze"]) and there["light"]["parallel"] and there["light"]["direction"] == pytest.approx(environment.direction(200., 12.).tolist(), abs=1e-5)
    assert np.array_equal(written(tmp_path / "moon"), environment.ground_pixels(moon))
    # A spacecraft is in orbit: no ground, and the sky is the orbital backdrop, wherever its file is kept.
    craft = Physics(RobotConfig(), load_scene(ROOT / "assets" / "satellites" / "geo_box" / "manifest.json"))
    orbit, _, pictures = twin.describe(craft)
    assert orbit["environment"]["id"] == "orbit" and orbit["environment"]["floating_base"] and not orbit["environment"]["ground"]["plane"] and twin.GROUND in pictures
    assert orbit["environment"]["sky"]["file"] == "assets/orbit_skybox.png" and (ROOT / orbit["environment"]["sky"]["file"]).is_file()
    # A model made only to check clearances is not drawn, and is in no place.
    assert twin.surroundings(Physics(RobotConfig(), load_scene(ROOT / "scenes" / "01_ground.json"), collision_only=True)) is None


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    path = tmp_path_factory.mktemp("twin") / "demo"
    made = record(7, path, compact=True)
    assert made["docked"] and made["valid"]
    return path


def test_a_recorded_episode_is_where_every_body_stood_at_each_sample(episode, tmp_path):
    motion = twin.write_motion(episode, tmp_path)
    rows = [json.loads(line) for line in (episode / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    model = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))
    assert json.loads((tmp_path / "motion.json").read_text(encoding="utf-8")) == motion and motion["schema"] == twin.MOTION
    assert motion["samples"] == len(rows) and motion["time_s"] == [row["sim_time_s"] for row in rows] and motion["model"]["robot"] == model["robot"] == "default"
    given = motion["bodies"]
    held = np.frombuffer((tmp_path / "motion.f32").read_bytes(), dtype="<f4").reshape(2, len(rows), len(given), 7)
    assert motion["layout"] == {"dtype": "<f4", "streams": ["measured", "commanded"], "shape": [len(rows), len(given), 7], "pose": "x y z qw qx qy qz"}
    names = [body["name"] for body in model["bodies"]]
    moved = {names[body] for body in given}
    # The arm moved and so did the gears of the lock that closed; the anchors, on a host that stood still, did not.
    assert {"gripper_A", "link_4", "link_7", "gripper_B"} <= moved and not [name for name in moved if name.startswith("anchor_slot")]
    assert all(model["bodies"][body]["moves"] for body in given) and np.allclose(np.linalg.norm(held[..., 3:], axis=-1), 1., atol=1e-5)

    def stood(stream, sample):
        every = np.array(model["pose"])
        every[given] = held[stream, sample]
        return every

    for sample in (0, len(rows) // 2, len(rows) - 1):
        row = rows[sample]
        for stream, key in ((0, "tcp_{}_world"), (1, None)):
            every = stood(stream, sample)
            for end in "AB":
                site = model["sites"][f"tcp_{end}"]
                at = matrix(every[site["body"]]) @ matrix(site["position"] + site["quaternion"])
                if key:
                    np.testing.assert_allclose(at, row[key.format(end)], atol=2e-5)
                elif end == row["free_end"]:
                    support = np.asarray(row[f"tcp_{row['support']}_world"])
                    np.testing.assert_allclose(at[:3, 3], (support @ np.asarray(row["command_ee_support"]))[:3, 3], atol=2e-3)
    # Measured and commanded part company while the arm is moving, by the lag a policy is shown.
    apart = np.abs(held[0] - held[1])[..., :3].max(axis=(1, 2))
    assert 1e-5 < apart.max() < .02
    # No work part was fitted in this episode: the shapes that come and go are told of, and none of them is in place at any sample.
    assert all(model["geoms"][index]["optional"] for index in motion["optional_geoms"]) and np.shape(motion["shown"]) == (len(rows), len(motion["optional_geoms"])) and not np.any(motion["shown"])
