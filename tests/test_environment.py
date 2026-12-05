"""The places a scene can be in: the laboratory floor, orbit, the Moon; their gravity, their sky and ground, and light from any side."""
import json
from pathlib import Path

import numpy as np
import pytest

from wormlab import environment
from wormlab.config import RobotConfig
from wormlab.controller import Controller
from wormlab.intent import Refused
from wormlab.scenarios import SceneSpec, load_scene
from wormlab.scene import Physics, lights

ROOT = Path(__file__).resolve().parent.parent


def ground_scene(**changes):
    return SceneSpec.from_dict({**load_scene(ROOT / "scenes" / "01_ground.json").to_dict(), **changes})


def test_each_place_says_what_it_is_and_where_its_figures_come_from():
    assert environment.listed() == ["ground", "orbit", "moon"]
    ground, orbit, moon = (environment.load(name) for name in environment.listed())
    assert (ground["gravity_m_s2"], orbit["gravity_m_s2"], moon["gravity_m_s2"]) == (9.81, 0., 1.62)
    assert (ground["floating_base"], orbit["floating_base"], moon["floating_base"]) == (False, True, False)
    assert ground["ground"]["terrain"] and moon["ground"]["terrain"] and not orbit["ground"]["terrain"] and moon["files"]["ground"].is_file() and ground["files"]["ground"] is None
    for place in (ground, orbit, moon):
        assert place["status"] in ("placeholder", "measured") and place["source"] and place["files"]["sky"].is_file() and place["name"]
    # In orbit the robot is weightless and what it stands on floats; the pull to go back to is kept at the Earth's.
    assert environment.physics(orbit, 260.) == {"gravity_m_s2": 9.81, "microgravity": True, "floating_base": True, "host_mass_kg": 260.}
    assert environment.physics(moon, 140.) == {"gravity_m_s2": 1.62, "microgravity": False, "floating_base": False, "host_mass_kg": 140.}
    with pytest.raises(ValueError, match="没有这个环境"):
        environment.load("mars")


def test_light_comes_from_any_side_by_two_angles():
    for azimuth, elevation in ((0., 0.), (90., 30.), (215., 62.), (359., 90.), (120., -40.)):
        travels = environment.direction(azimuth, elevation)
        assert np.linalg.norm(travels) == pytest.approx(1.) and travels[2] == pytest.approx(-np.sin(np.deg2rad(elevation)))
        back = environment.angles(travels)
        assert back[1] == pytest.approx(elevation, abs=1e-6) and (abs(elevation) > 89.9 or (back[0] - azimuth + 180) % 360 - 180 == pytest.approx(0., abs=1e-6))
    # From the +X side and level, light travels along -X; from straight overhead, straight down.
    assert np.allclose(environment.direction(0., 0.), [-1., 0., 0.]) and np.allclose(environment.direction(77., 90.), [0., 0., -1.], atol=1e-12)
    moon, ground = environment.load("moon"), environment.load("ground")
    own = environment.light(moon)
    assert own["parallel"] and environment.angles(own["direction"]) == pytest.approx((moon["light"]["azimuth_deg"], moon["light"]["elevation_deg"]), abs=1e-4)
    assert environment.light(moon, 300., 5.)["direction"] == pytest.approx(environment.direction(300., 5.).tolist(), abs=1e-6)
    # The laboratory's own light is the lamp the scenes have always had; below the ground no light comes on the Moon or in the laboratory.
    assert np.allclose(environment.light(ground)["direction"], np.array([-.3, .2, -1.]) / np.linalg.norm([-.3, .2, -1.]), atol=1e-5) and not environment.light(ground)["parallel"]
    for place, below in ((moon, -1.), (ground, 2.)):
        with pytest.raises(ValueError, match="高度角"):
            environment.light(place, 0., below)
    assert environment.light(environment.load("orbit"), 10., -80.)["direction"][2] > .9


def test_a_scene_is_in_the_place_it_names_or_the_one_of_its_kind():
    plain = ground_scene()
    assert plain.environment == "" and "environment" not in plain.to_dict() and environment.of(plain)["id"] == "ground"
    craft = ground_scene(host={"mass_kg": 300., "inertia_kg_m2": [50., 50., 50.]})
    assert environment.of(craft)["id"] == "orbit"
    lunar = ground_scene(environment="moon")
    assert SceneSpec.from_dict(lunar.to_dict()).environment == "moon" and lunar.clone().to_dict()["environment"] == "moon"
    with pytest.raises(ValueError, match="环境"):
        ground_scene(environment="the moon!")
    # The controller steps the world of the place: a sixth of the pull on the Moon, on a host that does not float.
    c = Controller(scene=lunar)
    assert c.environment == {"microgravity": False, "gravity_m_s2": 1.62, "floating_base": False, "host_mass_kg": c.environment["host_mass_kg"]}
    assert np.allclose(c.backend.physics.model.opt.gravity, [0., 0., -1.62])
    assert Controller(scene=plain).environment["gravity_m_s2"] == pytest.approx(9.81) and Controller(scene=craft).environment["floating_base"]
    # What is asked for outright still holds, as before.
    assert Controller(scene=lunar, environment={"gravity_m_s2": 3.7}).environment["gravity_m_s2"] == 3.7


def test_the_model_has_the_sky_the_ground_and_the_lamps_of_the_scenes_place():
    config = RobotConfig()
    ground, lunar = Physics(config, ground_scene()), Physics(config, ground_scene(environment="moon"))
    assert ground.surroundings == "ground" and lunar.surroundings == "moon" and Physics(config, ground_scene(), collision_only=True).surroundings is None

    def held(physics, name):
        index = physics.model.texture(name).id
        size = int(physics.model.tex_width[index]) * int(physics.model.tex_height[index]) * 3
        return physics.model.tex_data[int(physics.model.tex_adr[index]):int(physics.model.tex_adr[index]) + size]

    for name in ("sky", "grid"):
        assert held(ground, name).size == held(lunar, name).size and not np.array_equal(held(ground, name), held(lunar, name))
    terrain = ground.model.geom("terrain").id
    # The ground goes on beyond the scene's own floor, just under it, and is only looked at.
    assert ground.model.geom_rgba[terrain, 3] == 1. and ground.model.geom_pos[terrain, 2] == pytest.approx(-.002) and ground.model.geom_contype[terrain] == 0 == ground.model.geom_conaffinity[terrain]
    orbit = Physics(config, ground_scene(environment="orbit"))
    assert orbit.model.geom_rgba[orbit.model.geom("terrain").id, 3] == 0.
    # A scene that brings no lighting of its own is lit as it always was.
    assert lights({}) == {"headlight": .75, "ambient": .35, "lamp": .7, "direction": [-.3, .2, -1.], "parallel": False}
    assert np.allclose(ground.model.light_dir[0], np.array([-.3, .2, -1.]) / np.linalg.norm([-.3, .2, -1.])) and np.allclose(ground.model.vis.headlight.diffuse, .75)
    # Put in another place as it stands, the model holds what one made afresh there would.
    moved = Physics(config, ground_scene())
    moved.surround("moon", environment.light(environment.load("moon")))
    fresh = Physics(config, moved.scene.clone())
    assert moved.scene.environment == "moon" and moved.surroundings == "moon" and moved.look == 1
    for name in ("sky", "grid"):
        assert np.array_equal(held(moved, name), held(fresh, name))
    for field in ("light_dir", "light_diffuse", "light_type", "mat_texrepeat", "mat_reflectance", "geom_rgba"):
        assert np.allclose(getattr(moved.model, field), getattr(fresh.model, field)), field
    assert np.allclose(moved.model.vis.headlight.ambient, fresh.model.vis.headlight.ambient) and np.allclose(moved.model.vis.rgba.haze, fresh.model.vis.rgba.haze)


def test_the_place_and_the_light_are_changed_while_the_scene_runs():
    c = Controller(scene=ground_scene())
    first = c.surroundings()
    assert first["environment"] == "ground" and first["name"] == "地面实验室" and first["elevation_deg"] == pytest.approx(70.17, abs=.01)
    c.step(100)
    there = c.set_surroundings("moon")
    assert there["environment"] == "moon" and c.scene.environment == "moon" and c.environment["gravity_m_s2"] == 1.62 and not c.environment["floating_base"]
    assert np.allclose(c.backend.physics.model.opt.gravity, [0., 0., -1.62]) and c.scene.lighting["parallel"] and there["elevation_deg"] == pytest.approx(30., abs=1e-3)
    # The light alone is turned, to any side; the place stays, and so does the pull.
    turned = c.set_surroundings(azimuth_deg=275., elevation_deg=8.)
    assert turned["environment"] == "moon" and turned["azimuth_deg"] == pytest.approx(275., abs=1e-3) and turned["elevation_deg"] == pytest.approx(8., abs=1e-3)
    assert np.allclose(c.scene.lighting["direction"], environment.direction(275., 8.), atol=1e-5) and c.set_surroundings(elevation_deg=60.)["azimuth_deg"] == pytest.approx(275., abs=1e-3)
    assert np.allclose(c.backend.physics.model.light_dir[0], environment.direction(275., 60.), atol=1e-5)
    # In orbit the robot is weightless on a host that floats.
    c.set_surroundings("orbit")
    assert c.environment["microgravity"] and c.environment["floating_base"] and np.allclose(c.backend.physics.model.opt.gravity, 0.)
    c.step(100)
    assert c.phase == "IDLE" and c.attached[c.support]
    said = [event for event in c.events if event["kind"] == "surroundings_changed"]
    assert [event["environment"] for event in said] == ["moon", "moon", "moon", "orbit"] and said[1]["azimuth_deg"] == 275. and said[1]["elevation_deg"] == 8.
    for wrong in ({"environment": "mars"}, {"elevation_deg": 200.}, {"environment": "moon", "elevation_deg": -5.}, {"azimuth_deg": "east"}):
        with pytest.raises(Refused):
            c.set_surroundings(**wrong)
    assert c.surroundings()["environment"] == "orbit"
    # A scene saved as it now stands opens in the place it was left in, under the light it was left under.
    again = Controller(scene=SceneSpec.from_dict(json.loads(json.dumps(c.scene.to_dict()))))
    assert again.surroundings() == c.surroundings() and again.environment["floating_base"]


def test_what_is_drawn_follows_the_place_and_matches_a_scene_opened_there():
    from wormlab.rendering import View

    c = Controller(scene=ground_scene())
    view = View(c.physics, 480, 300)
    before = np.asarray(view.render()).astype(int)
    c.set_surroundings("moon", azimuth_deg=200., elevation_deg=50.)
    after = np.asarray(view.render()).astype(int)
    assert np.abs(after - before).mean() > 8.
    fresh = Controller(scene=c.scene.clone())
    beside = View(fresh.physics, 480, 300)
    assert np.abs(np.asarray(beside.render()).astype(int) - after).mean() < .5
    # With the sun low the ground is dimmer than with it high.
    c.set_surroundings(elevation_deg=6.)
    low = np.asarray(view.render()).astype(int)
    assert low.mean() < after.mean() - 5.
    view.close()
    beside.close()


def test_the_pictures_drawn_for_a_place_are_the_same_every_time_and_the_ground_lies_side_by_side_without_a_seam():
    from wormlab.cli import _asset_environments as made

    where, bright = made.stars()
    again = made.stars()
    assert np.array_equal(where, again[0]) and np.allclose(np.linalg.norm(where, axis=1), 1., atol=1e-5) and bright.max() <= 1.4
    ground = made.regolith()
    assert ground.shape == (environment.GROUND_PX, environment.GROUND_PX, 3) and np.array_equal(ground, made.regolith()) and 40 < ground.mean() < 120
    # Across the edge the picture changes no more than it does from one line to the next inside it.
    inside = np.abs(np.diff(ground.astype(int), axis=0)).mean()
    assert np.abs(ground[0].astype(int) - ground[-1].astype(int)).mean() < 3 * inside and np.abs(ground[:, 0].astype(int) - ground[:, -1].astype(int)).mean() < 3 * inside
    assert np.array_equal(environment.ground_pixels(environment.load("moon")), ground) and environment.ground_pixels(environment.load("ground")).shape == ground.shape
    for ident, told in made.PLACES.items():
        kept = json.loads((environment.FOLDER / ident / "environment.json").read_text(encoding="utf-8"))
        assert {key: kept[key] for key in told} == json.loads(json.dumps(told)) and kept["generator"] == "tools/build_environments.py"


def test_a_scene_kept_on_this_machine_is_given_a_place_to_open_in_and_what_comes_with_the_program_is_not():
    from wormlab import catalog

    folder = ROOT / "scenes" / "user"
    folder.mkdir(exist_ok=True)
    kept = folder / "_test_bound_scene.json"
    try:
        data = ground_scene().to_dict()
        data["id"] = "user_test_bound"
        kept.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        assert load_scene(kept).environment == "" and catalog.bind(kept, "moon") == "moon"
        again = load_scene(kept)
        assert again.environment == "moon" and Controller(scene=again).environment["gravity_m_s2"] == 1.62
        with pytest.raises(ValueError, match="没有这个环境"):
            catalog.bind(kept, "mars")
    finally:
        kept.unlink(missing_ok=True)
    for shipped in (ROOT / "scenes" / "01_ground.json", ROOT / "assets" / "satellites" / "leo_flat" / "manifest.json", ROOT / "scenes" / "user" / "no_such.json"):
        with pytest.raises(Refused, match="仅本机保存的场景"):
            catalog.bind(shipped, "moon")
    assert "environment" not in json.loads((ROOT / "scenes" / "01_ground.json").read_text(encoding="utf-8"))


def test_a_scene_that_says_where_it_is_opens_under_the_light_of_that_place():
    moon, orbit = environment.load("moon"), environment.load("orbit")
    # One that says neither where it is nor how it is lit keeps the lamps a model has of its own, and is told of as lit by those.
    plain = Controller(scene=ground_scene())
    assert plain.scene.lighting == {} and plain.surroundings()["elevation_deg"] == pytest.approx(environment.angles([-.3, .2, -1.])[1], abs=1e-6)
    assert plain.backend.physics.model.light_type[0] == 0 and plain.backend.physics.model.light_diffuse[0, 0] == pytest.approx(.7)
    # One bound to a place is lit as that place is from the moment it is opened, and says so.
    bound = Controller(scene=ground_scene(environment="moon"))
    lamp = bound.backend.physics.model
    assert bound.scene.lighting == environment.light(moon) and lamp.light_type[0] == 1 and np.allclose(lamp.light_dir[0], environment.light(moon)["direction"], atol=1e-6)
    assert lamp.vis.headlight.diffuse[0] == pytest.approx(moon["light"]["headlight"]) and bound.surroundings()["azimuth_deg"] == pytest.approx(moon["light"]["azimuth_deg"], abs=1e-3)
    # Its own lighting, where it has any, is kept.
    own = ground_scene(environment="moon", lighting={"headlight": .5})
    assert own.lighting == {"headlight": .5}
    with pytest.raises(ValueError, match="没有这个环境"):
        ground_scene(environment="mars")
    # A spacecraft kept as an asset is in orbit unless its manifest says otherwise.
    craft = load_scene(ROOT / "assets" / "satellites" / "geo_box" / "manifest.json")
    assert craft.environment == "orbit" and craft.lighting == environment.light(orbit) and craft.lighting["parallel"]
    assert load_scene(ROOT / "scenes" / "examples" / "anchor_payload_service.json").environment == "orbit"


def test_a_sky_is_shown_where_its_faces_are_said_to_look():
    """A viewer without the simulation draws a sky by ``SKY_FACES``: a sky whose colour tells the face and the place on it is looked at along many directions."""
    import io

    import mujoco
    from PIL import Image

    side = 64
    atlas, ramp = np.zeros((6 * side, side, 3), dtype=np.uint8), np.uint8(np.round(np.linspace(0, 252, side)))
    for face in range(6):
        atlas[face * side:(face + 1) * side] = np.stack(np.broadcast_arrays(np.uint8(20 + 40 * face), ramp[None, :], ramp[:, None]), axis=-1)
    held = io.BytesIO()
    Image.fromarray(atlas).save(held, "PNG")
    model = mujoco.MjModel.from_xml_string('<mujoco><visual><global offwidth="64" offheight="64"/></visual><asset><texture name="sky" type="skybox" file="s.png" gridsize="6 1" gridlayout="RLUDFB"/></asset>'
                                           '<worldbody><light pos="0 0 3"/></worldbody></mujoco>', assets={"s.png": held.getvalue()})
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer, rng, looked = mujoco.Renderer(model, 64, 64), np.random.default_rng(3), set()
    try:
        for _ in range(80):
            way = rng.normal(size=3)
            way /= np.linalg.norm(way)
            face = max(range(6), key=lambda index: float(np.dot(environment.SKY_FACES[index]["looks"], way)))
            depth = float(np.dot(environment.SKY_FACES[face]["looks"], way))
            u, v = (float(np.dot(environment.SKY_FACES[face][key], way)) / depth for key in ("right", "down"))
            if max(abs(u), abs(v)) > .85:
                # Too near an edge for the middle of the picture to be all of one face.
                continue
            camera = mujoco.MjvCamera()
            camera.type, camera.distance = mujoco.mjtCamera.mjCAMERA_FREE, 5.
            camera.lookat[:], camera.azimuth, camera.elevation = way * 5., np.rad2deg(np.arctan2(way[1], way[0])), np.rad2deg(np.arcsin(way[2]))
            renderer.update_scene(data, camera)
            seen = renderer.render()[31:33, 31:33].reshape(-1, 3).mean(axis=0)
            assert seen == pytest.approx([20 + 40 * face, (u + 1) / 2 * 252, (v + 1) / 2 * 252], abs=4.), (way, face)
            looked.add(face)
    finally:
        renderer.close()
    assert looked == set(range(6))

