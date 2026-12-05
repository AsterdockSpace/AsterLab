"""The link between a robot in orbit and the ground: delay, a narrow channel and long silences."""
import numpy as np
import pytest

from wormlab import link
from wormlab.intent import Refused
from wormlab.link import ALARM, HISTORY, SNAPSHOT, STATE, Link, LinkEmulator

FRAME = bytes(160)


def test_the_presets_are_the_links_the_plan_names():
    assert list(link.PRESETS) == ["LOCAL_BENCH", "LEO_DIRECT", "LEO_RELAY", "GEO_SYNC", "LUNAR_SOUTH_POLE"]
    moon, pass_over = link.PRESETS["LUNAR_SOUTH_POLE"], link.PRESETS["LEO_DIRECT"]
    assert (moon.up_s, moon.down_s, moon.down_bps, moon.contact_s, moon.gap_s) == (2.5, 2.3, 8000., 3 * 3600., 7 * 3600.)
    assert (pass_over.contact_s, pass_over.gap_s, pass_over.down_bps) == (600., 4800., 32000.)
    import json

    from wormlab.cli import ops

    listed = link.presets()
    assert [item["name"] for item in listed] == list(link.PRESETS) and json.loads(json.dumps(listed, allow_nan=False)) == listed
    assert listed[1] == {"name": "LEO_DIRECT", "about": "低轨单站过顶", "up_s": .12, "up_jitter_s": .03, "down_s": .10, "down_jitter_s": .02, "contact_s": 600., "gap_s": 4800., "down_bps": 32000., "loss": 0.}
    assert ops.main(["links"]) == 0
    timed = LinkEmulator("LEO_DIRECT", epoch_s=30.).status(40.)
    assert (timed["contact_s"], timed["gap_s"], timed["epoch_s"], timed["until_change_s"]) == (600., 4800., 30., 590.)
    bench = LinkEmulator()
    assert bench.uplink(5., b"go") == 5. and bench.arrived(5., "up") == [(5., "plan", b"go")]
    bench.downlink(5., FRAME, "state", STATE, fresh=True)
    assert bench.arrived(5., "down") == [(5., "state", FRAME)] and bench.until_change(5.) == np.inf and bench.status(5.)["contact"]


def test_a_message_takes_the_links_time_and_none_overtakes_another():
    relay = LinkEmulator("GEO_SYNC", seed=4)
    sent = np.arange(0., 60., .2)
    arrive = [relay.uplink(t, b"x") for t in sent]
    took = np.array(arrive) - sent
    assert abs(took.mean() - .65) < .02 and .03 < took.std() < .07 and (np.diff(arrive) >= 0).all()
    early = [when for when in arrive if when <= 1.]
    assert [when for when, _, _ in relay.arrived(1., "up")] == early and 1 <= len(early) <= 3 and len(relay.arrived(100., "up")) == len(sent) - len(early)
    again = LinkEmulator("GEO_SYNC", seed=4)
    assert [again.uplink(t, b"x") for t in sent] == arrive
    lossy = LinkEmulator(Link("lossy", "丢包", loss=.05), seed=1)
    gone = sum(lossy.uplink(float(t), b"x") is None for t in range(2000))
    assert 60 < gone < 140 and lossy.lost["up"] == gone and len(lossy.arrived(1e9, "up")) == 2000 - gone


def test_out_of_contact_nothing_goes_up_and_what_waits_on_board_comes_down_at_the_next_pass():
    leo = LinkEmulator(Link("leo", "过顶", down_s=.1, contact_s=600., gap_s=4800., down_bps=32e3))
    assert leo.in_contact(599.) and not leo.in_contact(601.) and leo.until_change(590.) == pytest.approx(10.) and leo.until_change(700.) == pytest.approx(4700.)
    with pytest.raises(Refused, match="测控盲区"):
        leo.uplink(700., b"plan")
    assert leo.uplink(5400. + 1., b"plan") is not None
    # Through the gap the robot reports its state once a second, raises one alarm and takes one snapshot.
    for second in range(700, 5300):
        leo.downlink(float(second), FRAME, "state", STATE, fresh=True)
    leo.downlink(3000., b"A" * 400, "alarm", ALARM)
    leo.downlink(3001., b"S" * 45_000, "snapshot", SNAPSHOT)
    assert leo.arrived(5399., "down") == [] and leo.status(5399.)["waiting"] == 4602 and not leo.status(5399.)["contact"]
    first = leo.arrived(5400. + 14., "down")
    # At the pass the alarm comes first, then the newest state, then the snapshot; the past follows, oldest first.
    assert [kind for _, kind, _ in first[:3]] == ["alarm", "state", "snapshot"]
    assert first[0][0] == pytest.approx(5400. + 400 * 8 / 32e3 + .1) and first[2][0] == pytest.approx(5400. + (400 + 160 + 45_000) * 8 / 32e3 + .1)
    assert {kind for _, kind, _ in first[3:]} == {"state"} and len(first) > 20
    rest = leo.arrived(5400. + 600., "down")
    assert len(first) + len(rest) == 4602 and leo.status(6000.)["waiting"] == 0 and leo.let_go == 0


def test_a_large_message_is_a_while_in_sending_and_goes_on_across_a_gap():
    moon = LinkEmulator(Link("narrow", "窄带", down_s=2.3, contact_s=100., gap_s=50., down_bps=8e3))
    moon.downlink(10., b"S" * 45_000, "snapshot", SNAPSHOT)
    assert moon.arrived(10. + 44., "down") == []
    going = moon.status(10. + 22.5)["sending"]
    assert going["kind"] == "snapshot" and going["bytes"] == 45_000 and going["sent"] == pytest.approx(.5) and going["done_in_s"] == pytest.approx(22.5)
    (when, kind, payload), = moon.arrived(60., "down")
    assert when == pytest.approx(10. + 45. + 2.3) and kind == "snapshot" and len(payload) == 45_000 and moon.status(60.)["sending"] is None
    # Handed over ten seconds before contact is lost, the rest of it goes down when contact is back.
    moon.downlink(90., b"S" * 45_000, "snapshot", SNAPSHOT)
    assert moon.arrived(149., "down") == []
    (when, _, _), = moon.arrived(200., "down")
    assert when == pytest.approx(150. + 35. + 2.3)


def test_when_more_waits_than_can_be_kept_the_oldest_of_the_past_is_let_go():
    small = LinkEmulator(Link("gap", "盲区", contact_s=10., gap_s=1000.), buffer_bytes=160 * 20)
    small.downlink(11., b"A" * 100, "alarm", ALARM)
    for second in range(12, 112):
        small.downlink(float(second), FRAME + bytes([second]), "state", STATE, fresh=True)
    status = small.status(200.)
    assert status["waiting"] <= 20 and status["waiting_bytes"] <= 160 * 20 and small.let_go == 101 - status["waiting"]
    down = small.arrived(1010. + 5., "down")
    assert [kind for _, kind, _ in down[:2]] == ["alarm", "state"] and down[1][2][-1] == 111 and [item[2][-1] for item in down[2:]] == sorted(item[2][-1] for item in down[2:])
