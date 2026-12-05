"""A six-axis mouse as a source of intents, and the desk an operator drives the robot from through one."""
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from wormlab import exporting, handheld, library, spacemouse, teleop
from wormlab.cli import _data_teleop
from wormlab.controller import Controller
from wormlab.intent import EndTwist, Refused, Transfer
from wormlab.scenarios import load_scene
from wormlab.spacemouse import SpaceMouse

ROOT = Path(__file__).resolve().parent.parent
REST = [0.] * 6


def ground():
    return Controller(scene=load_scene(ROOT / "scenes" / "01_ground.json"))


def pushed(mouse, linear=(0., 0., 0.), angular=(0., 0., 0.)):
    """What the device reads when the hand asks for a motion along and about the axes of the frame driven in: the table read backwards."""
    wanted = dict(zip(handheld.MOTIONS, [*linear, *angular]))
    return [wanted[motion.lstrip("-")] * (-1 if motion.startswith("-") else 1) for motion in mouse.table["axes"].values()]


def test_the_table_is_data_and_is_refused_when_it_is_not_one():
    raw = json.loads((ROOT / "config" / "spacemouse.json").read_text(encoding="utf-8"))
    table = spacemouse.load_table()
    assert table["status"] == "placeholder_pending_operator_trials" and list(table["axes"]) == list(spacemouse.AXES) and table["buttons"] == {0: "takeover", 1: "dock"}
    for change in ({"format": "wormlab.gamepad/1"}, {"axes": {**raw["axes"], "tx": "move_w"}}, {"axes": {**raw["axes"], "ty": "move_x"}}, {"axes": {key: raw["axes"][key] for key in ("tx", "ty")}},
                   {"buttons": {"left": "dock"}}, {"buttons": {"0": "turn"}}, {"deadzone": 1.}, {"curve": .5}, {"speed_m_s": 0}):
        with pytest.raises(Refused):
            spacemouse.check_table({**raw, **change})
    told = spacemouse.describe(table)
    assert [item["axis"] for item in told["axes"]] == list(spacemouse.AXES) and told["buttons"][1] == {"button": 1, "function": "dock", "text": handheld.FUNCTIONS["dock"]}
    assert "turn" not in told["functions"] and told["stop"] and json.loads(json.dumps(told, allow_nan=False)) == told
    for wrong in ([0.] * 5, [0., 0., 0., 0., 0., float("nan")], "abcdef", None):
        with pytest.raises(Refused):
            spacemouse.reading(wrong)
    with pytest.raises(Refused):
        spacemouse.reading(REST, "11")
    assert spacemouse.reading([2., -3., 0., 0., 0., .5], [0, 1, True])[0].tolist() == [1., -1., 0., 0., 0., .5] and spacemouse.reading(REST, [0, 1, True])[1] == {1, 2}


def test_a_push_of_the_cap_is_a_velocity_of_the_free_end_through_the_dead_zone_and_the_curve():
    c, mouse = ground(), SpaceMouse()
    table, start = mouse.table, c.target.copy()
    # Within the dead zone the cap asks for nothing.
    assert mouse.feed(c, [table["deadzone"] * .9] * 6, (), .05) == [] and np.array_equal(c.target, start)
    (intent, verdict), = mouse.feed(c, pushed(mouse, (1., 0., 0.)), (), .05)
    assert isinstance(intent, EndTwist) and intent.source == "spacemouse" and verdict and intent.duration_s == .05
    assert intent.linear == pytest.approx([table["speed_m_s"], 0., 0.]) and not np.any(intent.angular)
    # Half way out it asks for less than half the speed: the curve is gentle near rest.
    half = ((.5 - table["deadzone"]) / (1 - table["deadzone"])) ** table["curve"]
    (intent, _), = mouse.feed(c, pushed(mouse, (0., .5, 0.), (0., 0., -.5)), (), .05)
    assert half < .5 and intent.linear == pytest.approx([0., half * table["speed_m_s"], 0.]) and intent.angular == pytest.approx([0., 0., -half * np.deg2rad(table["turn_deg_s"])])
    # As the device reports it: the cap pulled towards the operator and pressed down is the end brought back and lowered.
    (intent, _), = mouse.feed(c, [0., 1., 1., 0., 0., 0.], (), .05)
    assert intent.linear[1] < 0 and intent.linear[2] < 0
    # The paces are those of every hand-held device.
    mouse.pace = 0
    assert mouse.feed(c, pushed(mouse, (1., 0., 0.)), (), .05)[0][0].linear[0] == pytest.approx(table["speed_m_s"] * handheld.PACES[0])


def test_the_hand_drives_in_the_scene_the_end_or_the_way_the_operator_looks():
    c, mouse = ground(), SpaceMouse()
    speed = mouse.table["speed_m_s"]
    assert mouse.frames() == ["scene", "end"] and mouse.frames({"right": [1, 0, 0], "up": [0, 0, 1]}) == ["scene", "end", "view"]
    mouse.frame = "end"
    assert mouse.feed(c, pushed(mouse, (0., 0., 1.)), (), .05)[0][0].linear == pytest.approx(speed * c.target[:3, 2])
    # Looked at from the scene's +x side and a little from above: the picture's right is the scene's +y, into the picture is its -x and down.
    mouse.frame, view = "view", {"right": [0., 2., 0.], "up": [-.3, 0., 1.]}
    host, up = c.physics.host_pose()[:3, :3], np.array([-.3, 0., 1.]) / np.hypot(.3, 1.)
    into = np.cross(up, [0., 1., 0.])
    assert into[0] < -.9 and into[2] < 0
    assert mouse.feed(c, pushed(mouse, (1., 0., 0.)), (), .05, view)[0][0].linear == pytest.approx(speed * host.T @ [0., 1., 0.])
    assert mouse.feed(c, pushed(mouse, (0., 1., 0.)), (), .05, view)[0][0].linear == pytest.approx(speed * host.T @ into)
    assert mouse.feed(c, pushed(mouse, (0., 0., 1.)), (), .05, view)[0][0].linear == pytest.approx(speed * host.T @ up)
    # Nobody says which way they look: the scene's frame is driven in.
    assert mouse.feed(c, pushed(mouse, (1., 0., 0.)), (), .05)[0][0].linear == pytest.approx([speed, 0., 0.])
    for wrong in ({"right": [1, 0, 0]}, {"right": [1, 0, 0], "up": [2, 0, 0]}, {"right": [0, 0, 0], "up": [0, 0, 1]}, {"right": [1, 0], "up": [0, 0, 1]}, "above"):
        with pytest.raises(Refused):
            handheld.looking(wrong)


def test_the_buttons_take_over_from_a_policy_and_dock_and_a_mouse_gone_quiet_gives_the_robot_back():
    c, mouse = ground(), SpaceMouse()
    # No policy drives: the hold means nothing.
    mouse.feed(c, REST, {0}, .05)
    assert not c.takeover
    c.intent_source = "policy:local:teacher"
    mouse.feed(c, REST, {0}, .05)
    assert c.takeover and c.takeover_source == "spacemouse"
    mouse.feed(c, None, (), .05)
    assert not c.takeover
    mouse.feed(c, REST, {0}, .05)
    mouse.feed(c, REST, (), .05)
    assert not c.takeover
    # The dock button asks once for each press, and for the anchor the end is at.
    station = c.scene.anchor(c.scene.route[0])
    c.set_target(station.mate(c.free_end))
    first = mouse.feed(c, REST, {1}, .05)
    assert [type(intent) for intent, _ in first] == [Transfer] and first[0][0].anchor_id == station.id and mouse.feed(c, REST, {1}, .05) == []


@pytest.fixture
def desk(tmp_path):
    now = [0.]
    made = teleop.Teleop(seed=5, library=tmp_path / "library", pod="pod_03", operator="测试员", clock=lambda: now[0])
    made.reset(seed=5)

    def run(seconds, axes=None, buttons=(), view=None, until=None, kind="spacemouse", lead=None):
        """Let time go by with the device held as told, a reading with every period as a browser sends them; None is a device not heard from. ``lead`` drags the end towards a pose instead."""
        for _ in range(round(seconds / teleop.PERIOD_S)):
            now[0] += teleop.PERIOD_S
            if lead is not None:
                made.lead(lead)
            elif axes is not None:
                made.hear(kind, axes(made) if callable(axes) else axes, list(buttons(made)) if callable(buttons) else list(buttons), view)
            made.advance(teleop.PERIOD_S)
            if until is not None and until(made):
                break

    made.run = run
    yield made
    made.close()
    assert not (tmp_path / "library" / ".teleop").exists()


def test_the_newest_reading_leads_the_end_and_a_device_not_heard_from_stops_leading(desk):
    c = desk.c
    first = desk.state()
    assert first["schema"] == teleop.SCHEMA and first["setting"] == {"revision": 1, "base": "01_ground", "support": "A", "robot": "default", "seed": 5, "scene_id": c.scene.id,
                                                                    "target_anchor": desk.target, "instruction": desk.instruction}
    assert not first["device"]["connected"] and first["device"]["age_s"] is None and first["recording"] is None and not first["docked"]
    assert len(first["poses"]) == c.physics.model.nbody and json.loads(json.dumps(first, allow_nan=False)) == first
    # The model a viewer draws is that of the setting, body for body.
    model = json.loads(desk.model("model.json").read_text(encoding="utf-8"))
    assert len(model["bodies"]) == len(first["poses"]) and model["robot"] == "default" and desk.model("meshes.glb").stat().st_size > 0
    with pytest.raises(KeyError):
        desk.model("../../metadata.json")
    start = c.backend.tcp(c.free_end)[:3, 3].copy()
    desk.run(1., pushed(desk.mouse, (1., 0., 0.)))
    led = desk.state()
    assert led["device"]["connected"] and led["device"]["heard"] == 50 and led["phase"] == "JOGGING" and c.backend.tcp(c.free_end)[0, 3] - start[0] > .008
    assert c.intent_source == "spacemouse" and led["refused"] is None
    # A browser closed or a tab left: readings stop, and so does the leading. The end comes up with the target and rests.
    desk.run(.3)
    stood = c.target.copy()
    desk.run(4.)
    assert np.array_equal(c.target, stood) and c.phase == "IDLE" and not desk.state()["device"]["connected"]
    assert np.linalg.norm(c.backend.tcp(c.free_end)[:3, 3] - stood[:3, 3]) < 1e-3
    # A tap shorter than a period is not lost: here the dock button, far from any anchor, which is refused and said so.
    desk.hear("spacemouse", REST, [0, 1])
    desk.hear("spacemouse", REST, [0, 0])
    desk.advance(teleop.PERIOD_S)
    assert "附近没有空闲锚点" in desk.state()["message"]
    with pytest.raises(Refused):
        desk.hear("gamepad", REST)
    with pytest.raises(Refused):
        desk.hear("spacemouse", REST, [], {"right": [1, 0, 0]})


def test_the_screen_sets_the_frame_the_pace_and_the_assist(desk):
    told = desk.settle(frame="end", pace=0, assist=True)
    assert told["device"]["frame"] == "end" and told["device"]["pace"] == 0 and told["assist"]["on"] and desk.c.assist_on
    assert told["device"]["speed_m_s"] == pytest.approx(desk.mouse.table["speed_m_s"] * handheld.PACES[0]) and list(told["device"]["frames"]) == ["scene", "end"]
    # The operator's view is a frame to drive in once the screen says which way it looks, and not before.
    with pytest.raises(Refused):
        desk.settle(frame="view")
    desk.hear("spacemouse", REST, [], {"right": [0, 1, 0], "up": [0, 0, 1]})
    assert desk.settle(frame="view")["device"]["frame"] == "view" and list(desk.state()["device"]["frames"]) == ["scene", "end", "view"]
    for wrong in ({"frame": "moon"}, {"pace": 9}, {"pace": 1.5}, {"pace": True}):
        with pytest.raises(Refused):
            desk.settle(**wrong)
    desk.stop("试停")
    assert desk.state()["phase"] == "HELD" and desk.resume()["phase"] == "IDLE"


def test_with_no_mouse_plugged_in_the_screen_drives_by_a_pad_or_by_dragging_the_end(desk, tmp_path):
    c, speed = desk.c, desk.mouse.table["speed_m_s"]
    told = desk.mapping()["screen"]
    assert [item["axis"] for item in told["axes"]] == list(handheld.MOTIONS) and "dock" in told["held"] and "turn" not in told["held"]
    desk.settle(pace=3)
    desk.record("start")
    # A pad on the screen hands over the motion wanted as it is: no dead zone, no curve, and the pace set carries over from the mouse.
    start = c.backend.tcp(c.free_end)[:3, 3].copy()
    desk.run(1., [.04, 0., 0., 0., 0., 0.], kind="screen")
    assert c.intent_source == "screen" and desk.state()["device"]["kind"] == "screen" and desk.state()["device"]["pace"] == 3
    assert desk.mouse is desk.devices["screen"] and c.target[0, 3] - start[0] == pytest.approx(.04 * speed * handheld.PACES[3], rel=.05)
    # What is held is said by what it means; a short press is not lost here either.
    desk.hear("screen", REST, ["assist"])
    desk.hear("screen", REST, [])
    desk.advance(teleop.PERIOD_S)
    assert c.assist_on
    for wrong in (([0.] * 5, []), (REST, ["turn"]), (REST, [1]), (REST, "dock")):
        with pytest.raises(Refused):
            desk.hear("screen", *wrong)
    # Dragging the end in the picture: it is led there no faster than it can follow, comes all the way while the drag goes on, and stays when the drag ends.
    wanted = c.physics.host_pose() @ c.target
    wanted[:3, 3] += [0., .05, .03]
    desk.run(.5, lead=wanted)
    assert c.phase == "JOGGING" and np.linalg.norm(c.target[:3, 3] - c.backend.tcp(c.free_end)[:3, 3]) <= c.FOLLOW_LEAD_M + 1e-6
    desk.run(12., lead=wanted, until=lambda made: np.linalg.norm(c.backend.tcp(c.free_end)[:3, 3] - (np.linalg.inv(c.physics.host_pose()) @ wanted)[:3, 3]) < 1e-3)
    assert np.linalg.norm(c.backend.tcp(c.free_end)[:3, 3] - (np.linalg.inv(c.physics.host_pose()) @ wanted)[:3, 3]) < 1e-3
    stood = c.target.copy()
    desk.run(1.)
    assert np.array_equal(c.target, stood)
    for wrong in ([[1, 0, 0, 0]], np.eye(4) * 2, "here"):
        with pytest.raises(Refused):
            desk.lead(wrong if isinstance(wrong, str) else np.asarray(wrong).tolist())
    # The mouse heard from again drives again, at the pace the screen left; the episode says it was driven through both.
    desk.run(.2, pushed(desk.mouse, (0., 0., 1.)))
    assert desk.mouse is desk.devices["spacemouse"] and desk.mouse.pace == 3 and c.intent_source == "spacemouse"
    kept = desk.record("finish", outcome="failure")["last_episode"]
    said = json.loads((Path(kept["path"]) / "metadata.json").read_text(encoding="utf-8"))
    assert said["demonstration"]["generator"] == "teleop:screen+spacemouse" and said["teleop"]["devices"] == ["screen", "spacemouse"]
    entry, = library.index(tmp_path / "library")
    assert {"screen", "spacemouse"} <= set(entry["sources"]) and entry["hesitant_samples"] is not None


def by_hand(desk):
    """A hand on the cap docking the free end with the assist on: over the anchor first, then pressed down, and the dock button once it is seated."""
    c = desk.c
    station = c.scene.anchor(desk.target)
    axis, mate = station.pose[:3, 2], station.mate(c.free_end)[:3, 3]

    def axes(_):
        off = mate - c.target[:3, 3]
        across = off - (off @ axis) * axis
        return pushed(desk.mouse, across / np.linalg.norm(across) if np.linalg.norm(across) > .01 else -axis)

    return axes, lambda _: [0, int(np.linalg.norm(mate - c.target[:3, 3]) < .003 and c.phase == "IDLE")]


def test_an_episode_driven_by_hand_is_a_demonstration_like_any_other(desk, tmp_path):
    c = desk.c
    desk.settle(assist=True)
    began = desk.record("start")
    assert began["recording"]["samples"] == 1 and began["recording"]["episode"].endswith("_01_ground_A_s5")
    with pytest.raises(Refused):
        desk.record("start")
    with pytest.raises(Refused):
        desk.reset()
    # The hand lifts the end a little, then hesitates for three seconds with the cap at rest before it goes on.
    desk.run(.6, pushed(desk.mouse, (0., 0., 1.)))
    desk.run(3., REST)
    axes, buttons = by_hand(desk)
    desk.run(120., axes, buttons, until=lambda made: made.docked)
    assert desk.docked and c.time < 100.
    # Docked, the device leads no more: the hand still pressing does not drag off the end that held the robot until now.
    stood = c.target.copy()
    desk.run(1., axes, [0, 0])
    assert np.array_equal(c.target, stood) and c.phase == "IDLE"
    done = desk.record("finish", note="带辅助对接", tags=["scripted"])
    kept = done["last_episode"]
    assert done["recording"] is None and kept["outcome"] == "success" and kept["valid"] and kept["samples"] > 100 and kept["episode"] == began["recording"]["episode"]
    path = Path(kept["path"])
    told = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert told["operator"] == "测试员" and told["pod_id"] == "pod_03" and told["status"] == "complete"
    assert told["demonstration"]["generator"] == "teleop:spacemouse" and told["demonstration"]["target_anchor"] == desk.target and told["demonstration"]["variation"]["seed"] == 5
    assert told["teleop"]["devices"] == ["spacemouse"] and told["teleop"]["docked"] and told["teleop"]["note"] == "带辅助对接" and told["teleop"]["mapping"]["axes"] == desk.mouse.table["axes"]
    # It is listed with the others, says who drove, and gives samples as an episode by the planner does.
    entry, = library.index(tmp_path / "library", check=True)
    assert entry["valid"] and entry["outcome"] == "success" and entry["operator"] == "测试员" and entry["pod_id"] == "pod_03" and entry["pictures_ok"]
    assert "spacemouse" in entry["sources"] and entry["tags"] == ["scripted"] and entry["assisted_samples"] > 50 and entry["seed"] == 5 and entry["target_anchor"] == desk.target
    samples = exporting.samples(path)
    moved = np.asarray([sample["action"][:6] for sample in samples])
    assert len(samples) > 50 and np.abs(moved).max() > 1e-4 and samples[-1]["action"][6] == 1.
    # The samples in which the hand hesitated are counted, and left out of what a model is trained on. The episode itself is as it was recorded.
    rows = [json.loads(line) for line in (path / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    waited = [row["sample_index"] for row, flag in zip(rows, exporting.hesitating(rows)) if flag]
    assert 20 <= len(waited) <= 36 and entry["hesitant_samples"] == len(waited) and waited == list(range(waited[0], waited[-1] + 1)) and 6 <= waited[0] <= 30
    assert not set(waited) & {sample["sample"] for sample in samples} and {waited[0] - 1, waited[-1] + 1} <= {sample["sample"] for sample in samples}
    assert all(np.linalg.norm(rows[index]["action"]["ee_delta_local"][:3]) < exporting.HESITATION["step_m"] for index in waited)
    # The next setting is the next seed; an episode thrown away leaves nothing, and one the operator calls a failure is kept as one.
    after = desk.reset()
    assert after["setting"]["seed"] == 6 and after["setting"]["revision"] == 2 and not after["docked"] and after["last_episode"] == kept
    thrown = desk.record("start")["recording"]["episode"]
    desk.run(.5, REST)
    assert desk.record("discard")["recording"] is None and not (tmp_path / "library" / thrown).exists()
    with pytest.raises(Refused):
        desk.record("finish")
    desk.record("start", operator="另一位")
    desk.run(.5, pushed(desk.mouse, (0., 0., 1.)))
    with pytest.raises(Refused):
        desk.record("finish", outcome="fine")
    failed = desk.record("finish")["last_episode"]
    assert failed["outcome"] == "failure" and failed["valid"]
    assert json.loads((Path(failed["path"]) / "metadata.json").read_text(encoding="utf-8"))["operator"] == "另一位"
    assert sorted(entry["outcome"] for entry in library.index(tmp_path / "library")) == ["failure", "success"]


def test_a_desk_is_served_to_a_browser(tmp_path):
    made = teleop.Teleop(seed=2, library=tmp_path / "library")
    server = _data_teleop.serve(made)

    def ask(path, sent=None, raw=False):
        request = urllib.request.Request(server.address + path, data=None if sent is None else json.dumps(sent).encode("utf-8"), method="GET" if sent is None else "POST")
        with urllib.request.urlopen(request, timeout=30) as reply:
            body = reply.read()
            return (reply.headers["Content-Type"], body) if raw else json.loads(body.decode("utf-8"), parse_constant=lambda name: pytest.fail("not JSON: " + name))

    try:
        first = ask("/state")
        assert first["schema"] == teleop.SCHEMA and first["setting"]["seed"] == 2 and first["setting"]["revision"] == 1 and not first["device"]["connected"]
        assert ask("/mapping")["kind"] == "spacemouse"
        kind, picture = ask("/camera.jpg", raw=True)
        assert kind == "image/jpeg" and picture[:2] == b"\xff\xd8" and len(picture) > 2000
        kind, model = ask("/model/model.json", raw=True)
        assert kind == "application/json" and len(json.loads(model)["bodies"]) == len(first["poses"])
        assert ask("/model/meshes.glb", raw=True)[1][:4] == b"glTF"
        # Readings as a browser sends them, some forty a second for a second: the simulation keeps the wall's time and the end is led.
        ask("/record", {"action": "start", "operator": "浏览器"})
        push = pushed(made.mouse, (0., 0., 1.))
        began = time.perf_counter()
        while time.perf_counter() - began < 1.:
            assert set(ask("/device", {"kind": "spacemouse", "axes": push, "buttons": [False, False], "view": {"right": [1, 0, 0], "up": [0, 0, 1]}})) == {"heard"}
            time.sleep(.025)
        led = ask("/state")
        assert led["device"]["connected"] and led["device"]["heard"] >= 15 and led["phase"] == "JOGGING" and "view" in led["device"]["frames"]
        assert led["tcp_world"][2][3] > first["tcp_world"][2][3] + .003 and .5 < led["time_s"] - first["time_s"] < 3. and led["recording"]["samples"] >= 5
        # Nothing more is sent: within the time a silent device is given, the leading stops.
        time.sleep(teleop.SILENT_S + .6)
        still = ask("/state")
        time.sleep(.5)
        assert not still["device"]["connected"] and np.allclose(ask("/state")["target_world"], still["target_world"], atol=1e-7)
        assert ask("/settings", {"assist": True, "pace": 3})["assist"]["on"]
        assert ask("/stop", {"reason": "界面急停"})["phase"] == "HELD" and ask("/resume", {})["phase"] != "HELD"
        kept = ask("/record", {"action": "finish", "outcome": "failure", "note": "只是试了一下"})["last_episode"]
        assert kept["outcome"] == "failure" and kept["valid"] and (tmp_path / "library" / kept["episode"] / "metadata.json").is_file()
        assert ask("/reset", {"seed": 9})["setting"] == {**first["setting"], "seed": 9, "revision": 2, "scene_id": "dock_to_anchor_9", "target_anchor": first["setting"]["target_anchor"]}
        # With no mouse, the same desk is driven from the screen.
        assert set(ask("/device", {"kind": "screen", "axes": [0., 0., -1., 0., 0., 0.], "buttons": []})) == {"heard"}
        assert set(ask("/lead", {"pose": ask("/state")["target_world"]})) == {"heard"} and ask("/state")["device"]["kind"] == "screen"
        for path, sent in (("/device", {"kind": "spacemouse", "axes": [0.] * 5}), ("/lead", {"pose": [1, 2, 3]}), ("/lead", {}), ("/device", {"kind": "screen", "axes": [0.] * 6, "buttons": ["fly"]}), ("/device", {"kind": "spacemouse"}), ("/settings", {"frame": "moon"}), ("/record", {"action": "finish"}),
                           ("/record", {}), ("/dock", {"anchor": "nowhere"}), ("/reset", {"base": "no_such_scene"})):
            with pytest.raises(urllib.error.HTTPError) as refused:
                ask(path, sent)
            assert refused.value.code == 400 and json.loads(refused.value.read().decode("utf-8"))["kind"] == "refused"
        for path, sent in (("/nothing", None), ("/model/../../config/robot.json", None), ("/nothing", {})):
            with pytest.raises(urllib.error.HTTPError) as unknown:
                ask(path, sent)
            assert unknown.value.code == 404
        assert ask("/state")["setting"]["seed"] == 9
    finally:
        server.shutdown()
    assert not (tmp_path / "library" / ".teleop").exists()


def test_a_step_that_fails_is_said_once_and_the_clock_goes_on(capsys):
    from wormlab.cli._service import Handler, Service

    steps = []

    def tick(passed):
        steps.append(passed)
        if len(steps) in (2, 3):
            raise RuntimeError("这一步坏了")

    server = Service("wormlab-test").stand(Handler, tick, lambda: None)
    time.sleep(.4)
    server.shutdown()
    assert len(steps) > 6 and capsys.readouterr().err.count("RuntimeError: 这一步坏了") == 1
