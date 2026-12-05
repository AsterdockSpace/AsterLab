"""A bench calibrated from the desk an operator drives from: the round a person makes, asked for through the desk's door."""
import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from wormlab import calibration, surveying, teleop
from wormlab.cli import _data_teleop
from wormlab.intent import Refused, Survey, Transfer
from wormlab.operators import dock_by_hand


def by_hand(desk, anchor, seed=0):
    """Have the scripted operator seat the free end on an anchor and press what a person would: register it if it is known only from the drawing, dock to it if not."""
    c, world = desk.c, desk.bench["world"]
    survey = not c.scene.anchor(anchor).surveyed
    calibration.look(c, world, desk.bench["rng"], only=[anchor], again=True)
    leg = dock_by_hand(c, anchor, seed, sight=lambda name: c.backend.locate(world.anchor(name).pose), press=(lambda name: Survey("operator", name)) if survey else (lambda name: Transfer("operator", name)))
    desk.advance(.1)
    return leg


@pytest.fixture(scope="module")
def desk():
    made = surveying.BenchDesk(seed=0, clock=lambda: 0.)
    made.reset()
    yield made
    made.close()


def test_a_bench_opens_on_the_desk_with_only_its_first_anchor_known(desk):
    seen = desk.state()
    bench = seen["bench"]
    assert json.loads(json.dumps(seen, allow_nan=False)) == seen and seen["schema"] == teleop.SCHEMA and bench["schema"] == surveying.SCHEMA
    assert [anchor["id"] for anchor in bench["anchors"] if anchor["surveyed"]] == ["r0"] == [anchor["id"] for anchor in bench["anchors"] if anchor["datum"]]
    assert bench["measurements"] == 0 and not bench["closed"] and bench["settled"] is None and bench["adopted"] is None and bench["route"][-1] == "r0"
    assert seen["assist"]["on"] and seen["setting"]["target_anchor"] is None and not seen["docked"] and "r1" in desk.model("model.json").read_text(encoding="utf-8")
    # Nothing is placed before anything is measured, nothing stood on before it is placed, and nothing is recorded as a demonstration.
    for ask, why in ((desk.settle, "测量"), (desk.adopt, "解算"), (desk.walk, "载入"), (lambda: desk.record("start"), "不录制")):
        with pytest.raises(Refused, match=why):
            ask()
    # An end that is not in an anchor's seat registers nothing.
    with pytest.raises(Refused, match="太远"):
        desk.survey()


def test_the_round_is_made_by_hand_and_the_scene_that_comes_of_it_is_stood_on(desk):
    off = desk.bench["off"]["r1"]
    assert by_hand(desk, "r1")["docked"]
    found = next(anchor for anchor in desk.state()["bench"]["anchors"] if anchor["id"] == "r1")
    # The anchor is registered where the lock held the end: as far off the drawing as the bench moved it.
    assert found["surveyed"] and found["off_drawing_mm"] == pytest.approx(1000 * np.linalg.norm(off["shift_m"]), abs=.6) and "已登记 r1" in desk.said
    assert by_hand(desk, "r0", 1)["docked"]
    seen = desk.state()["bench"]
    assert seen["measurements"] == 2 and seen["closed"]
    settled = desk.settle()["bench"]["settled"]
    assert settled["measurements"] == 2 and settled["placed"] == 1 and settled["left"] == 4 and settled["closing_mm"] < .5 and settled["worst_mm"] < 1. == settled["clearance_factor"] / 2
    assert settled["unseen_boxes"] > 0 and (surveying.ROOT / settled["scene"]).is_file()
    before = desk.revision
    # A round this short has looked at little of the bench: the scene is stood on with a person's word that nothing stands in the rest.
    stood = desk.adopt(vouch=True)
    assert stood["bench"]["adopted"] == {"vouched": True} and "人工确认" in stood["bench"]["said"] and stood["setting"]["revision"] == before + 1 and stood["anchor_ids"] == {"A": "r0", "B": None}
    assert [anchor["id"] for anchor in stood["bench"]["anchors"] if anchor["surveyed"]] == ["r0", "r1"]
    # The planner will not set out along a route that passes anchors nobody reached; and what is stood on is not placed again.
    with pytest.raises(Refused, match="尚未标定"):
        desk.walk()
    with pytest.raises(Refused, match="重新打开"):
        desk.settle()
    # Where it can walk it does, in the world as it stands, and the desk says how it went.
    desk.walk(["r1", "r0"])
    assert desk.state()["bench"]["walking"]
    with pytest.raises(Refused, match="规划器正在走路线"):
        desk.survey()
    while desk.runner.active and desk.c.time < 600.:
        desk.advance(.5)
    walked = desk.state()["bench"]
    assert not walked["walking"] and walked["walked"] == {"ok": True, "failure": None, "handovers": 2, "of": 2, "deepest_contact_mm": 0.}


def test_the_round_is_asked_for_through_the_desks_own_door():
    made = surveying.BenchDesk(seed=1, beam=False, clock=lambda: 0.)
    server = _data_teleop.serve(made)

    def ask(path, sent=None):
        request = urllib.request.Request(server.address + path, data=None if sent is None else json.dumps(sent).encode("utf-8"), method="GET" if sent is None else "POST")
        with urllib.request.urlopen(request, timeout=30) as reply:
            return json.loads(reply.read().decode("utf-8"))

    try:
        first = ask("/state")
        assert first["bench"]["seed"] == 1 and not first["bench"]["beam"] and len(json.loads(json.dumps(ask("/model/model.json")))["bodies"]) == len(first["poses"])
        for path, sent in (("/survey", {}), ("/settle", {}), ("/adopt", {"vouch": True}), ("/walk", {}), ("/record", {"action": "start"})):
            with pytest.raises(urllib.error.HTTPError) as refused:
                ask(path, sent)
            assert refused.value.code == 400 and json.loads(refused.value.read().decode("utf-8"))["kind"] == "refused"
        # Another bench is opened in the place of this one, as a setting is made anew at any desk.
        again = ask("/reset", {"seed": 2})
        assert again["bench"]["seed"] == 2 and again["setting"]["revision"] == first["setting"]["revision"] + 1
    finally:
        server.shutdown()
    # A desk without a bench on it knows nothing of these.
    assert not hasattr(teleop.Teleop, "survey")
