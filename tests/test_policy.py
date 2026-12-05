"""The ``wormlab.policy/3`` interface, two-stage funnel + 6D compliant execution, online pose refinement, and evaluation bench."""
import json
from pathlib import Path

import numpy as np
import pytest

from wormcontrol.input.fake import FakeBackend
from wormcontrol.input.xinput import PadState
from wormlab import evaluation, library, policy
from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.demonstrations import prepare, record, vary
from wormlab.gamepad import Gamepad
from wormlab.intent import EndPose, Refused
from wormlab.kinematics import inverse
from wormlab.observation import SCHEMA as OBS_SCHEMA, local_pose_delta
from wormlab.policies import Replay, Servo
from wormlab.rendering import View
from wormlab.scenarios import load_scene
from wormlab.skills import Runner, make
from wormlab.tasks import Task

TASK = {"id": "dock_to_anchor", "instruction": "对接", "target_anchor": "g1"}


def ground():
    return Controller(scene=load_scene(ROOT / "scenes" / "01_ground.json"))


class ForwardIntoObstacle(policy.Policy):
    """Pushes off-axis and straight forward (+Z in outward docking frame) into the anchor rim."""
    name = "down"

    def act(self, shown):
        return [{"ee_delta_local": [.018, 0., .025, 0., 0., 0.], "clamp_wanted": {}}] * 5


class Wrong(policy.Policy):
    name = "wrong"

    def answer(self, shown):
        return {"schema": policy.SCHEMA, "actions": [{"ee_delta_local": [1, 2, 3]}]}


class Slow(Servo):
    """Answers as the servo does, a while later and on a thread of its own, as a policy over the wire would."""
    name = "slow"
    DELAY_S = .12

    def ask_async(self, shown):
        from concurrent.futures import ThreadPoolExecutor
        import time

        def answer():
            time.sleep(self.DELAY_S)
            return self.answer(shown)

        self._pool = getattr(self, "_pool", None) or ThreadPoolExecutor(max_workers=1)
        return self._pool.submit(answer)


class StandsOff(policy.Policy):
    """Comes in a little, then asks to stand off: to hold where it is, or to back out first."""
    name = "stands_off"
    ASK = .5

    def reset(self, task):
        self.asked = 0

    def act(self, shown):
        self.asked += 1
        type(self).tag = shown["observation"]["fiducial_local"]
        if self.asked <= 2:
            return [{"ee_delta_local": [0., 0., .004, 0., 0., 0.], "clamp_wanted": {}}] * 3
        return [{"ee_delta_local": None, "clamp_wanted": {}, "retract_or_hold": self.ASK}]


class Flinches(policy.Policy):
    """Asks to stand off for a moment, for less long than it takes to be taken at its word, and then carries on."""
    name = "flinches"

    def reset(self, task):
        self.asked = 0

    def act(self, shown):
        self.asked += 1
        return [{"ee_delta_local": [0., 0., .002, 0., 0., 0.], "clamp_wanted": {}, "retract_or_hold": .5 if 3 <= self.asked <= 6 else 0.}]


class BacksOut(StandsOff):
    name = "backs_out"
    ASK = .9


policy.LOCAL.update(down=ForwardIntoObstacle, wrong=Wrong, slow=Slow, stands_off=StandsOff, backs_out=BacksOut, flinches=Flinches)


def follow(c, **params):
    skill = make("follow_policy", {"policy": "local:servo", "anchor": "g1", "privileged": True, **params})
    runner = Runner(c, skill)
    runner.start()
    return skill, runner


def test_a_packet_carries_task_observation_the_camera_picture_and_rma_history():
    from wormlab import exporting, observation
    assert exporting.FPS == observation.ACTION_HZ == policy.ACTION_HZ
    c = ground()
    bare = policy.packet(c, TASK, history=[[0.001] * 6])
    assert bare["schema"] == policy.SCHEMA == "wormlab.policy/3" and bare["task"] == TASK and bare["rate_hz"] == 10
    assert bare["images"] == {} and "privileged" not in bare and len(bare["history"]) == 1
    assert bare["observation"]["schema"] == OBS_SCHEMA and json.loads(json.dumps(bare)) == bare

    view = View(c.physics, 320, 240)
    c.camera = lambda end: (*view.render_first_person_rgbd(end)[:1], view.first_person_calibration(end), view.render_first_person_rgbd(end)[1])
    plain = policy.packet(c, TASK)
    assert set(plain["images"]) == {"active_end"}
    shown = policy.packet(c, TASK, privileged=True, depth=True)
    sent = shown["images"]["active_end"]
    sent_d = shown["images"]["active_end_depth"]
    assert (sent["width"], sent["height"]) == (exporting.ROI_SIZE, exporting.ROI_SIZE) and sent["camera"]["width"] > exporting.ROI_SIZE
    # Only the square a model is fed is sent, and no depth: a packet is a fraction of the two whole pictures it used to carry.
    whole = len(json.dumps(policy.picture(view.render_first_person_rgbd(c.free_end)[0]))) + len(json.dumps(policy.depth_picture(view.render_first_person_rgbd(c.free_end)[1])))
    assert len(json.dumps(plain["images"])) < .45 * whole
    assert policy.unpack(sent).shape == (sent["height"], sent["width"], 3) and sent["camera"]["active_end"] == c.free_end
    depth_m = policy.unpack_depth(sent_d)
    raw_depth = exporting.crop_roi(np.clip(view.render_first_person_rgbd(c.free_end)[1], 0., 65535. / exporting.DEPTH_SCALE))
    assert depth_m.shape == (sent_d["height"], sent_d["width"]) and np.allclose(depth_m, raw_depth, atol=1e-4)
    told = shown["privileged"]
    station = c.scene.anchor("g1")
    mate = station.mate(c.free_end)
    assert np.allclose(told["target_ee_support"], inverse(c.anchor) @ mate)
    assert np.allclose(told["target_in_actual_local"], local_pose_delta(c.backend.tcp(c.free_end), mate, c.free_end))
    c.reset()
    assert c.camera is not None
    view.close()


def test_a_policy_that_asks_to_stand_off_is_held_or_backed_out_and_handed_back():
    for name, stopped, least_back in (("stands_off", "hold", 0.), ("backs_out", "retract", .012)):
        c = ground()
        skill, runner = follow(c, policy="local:" + name, privileged=False)
        gaps = []
        end = c.free_end
        mate = c.scene.anchor("g1").mate(end)
        assert not runner.run(each=lambda: gaps.append(-local_pose_delta(mate, c.backend.tcp(end), end)[2]), sim_s=60)
        assert skill.report["stopped"] == stopped and "等待人工处置" in runner.failure and ("退回" in runner.failure) == (stopped == "retract")
        assert c.phase == "HELD" and c.intents["policy:" + name, "Stop", True] == 1 and c.sought is None
        assert gaps[-1] - min(gaps) >= least_back - .002 and gaps[-1] - min(gaps) <= least_back + .006
        # The policy was shown what the camera read off the tag of the anchor it was sent to.
        assert len(policy.LOCAL[name].tag) == 8 and policy.LOCAL[name].tag[6] == 1.
    # It is taken at its word only once it has gone on asking: the hold comes that long after it first asked, and every sample in between says it was asking.
    c = ground()
    skill, runner = follow(c, policy="local:stands_off", privileged=False)
    said = []
    assert not runner.run(each=lambda: said.append((c.time, c.snapshot()["stand_off"], c.phase)), sim_s=60)
    first = next(when for when, level, _ in said if level)
    held = next(when for when, _, phase in said if phase == "HELD")
    assert policy.STAND_OFF_AFTER_S - .05 <= held - first <= policy.STAND_OFF_AFTER_S + .25 and all(level == .5 for when, level, _ in said if when >= first)
    assert [event["level"] for event in c.events if event["kind"] == "stand_off_asked"] == [.5]
    # One that asks for a moment and then carries on is not stopped, and what it asked is on record and taken back.
    c = ground()
    skill, runner = follow(c, policy="local:flinches", privileged=False, budget_s=3.)
    runner.run(sim_s=20)
    assert skill.report["stopped"] == "budget" and c.phase != "HELD" and not [event for event in c.events if event["kind"] == "hold"]
    assert [event["level"] for event in c.events if event["kind"] == "stand_off_asked"] == [.5, 0.] and c.snapshot()["stand_off"] == 0.
    for wrong in (1.2, -.1, float("nan"), "yes", True):
        with pytest.raises(Refused):
            policy.check_actions({"schema": policy.SCHEMA, "actions": [{"ee_delta_local": None, "retract_or_hold": wrong}]})
    assert policy.check_actions({"schema": policy.SCHEMA, "actions": [{"ee_delta_local": None}]})[0]["retract_or_hold"] == 0.
    assert policy.HOLD_ABOVE < StandsOff.ASK < policy.RETRACT_ABOVE < BacksOut.ASK


def test_a_served_policy_says_whether_it_needs_the_depth_picture():
    class Earlier(Servo):
        name = "earlier"
        depth = True

    for served, wants in ((Servo(), False), (Earlier(), True)):
        server = policy.serve(served)
        try:
            remote = policy.connect(server.address)
            assert remote.depth is False
            remote.reset(TASK)
            assert remote.depth is wants
            remote.close()
        finally:
            server.shutdown()


def test_an_answer_that_is_not_actions_is_turned_down():
    good = {"schema": policy.SCHEMA, "actions": [{"ee_delta_local": [0] * 6, "clamp_wanted": {"B": True}, "comply_scale": 1.5}, {"ee_delta_local": None}]}
    checked = policy.check_actions(good)
    assert len(checked) == 2 and checked[0]["clamp_wanted"] == {"B": True} and checked[0]["comply_scale"] == 1.5 and checked[1]["ee_delta_local"] is None
    for bad in (
        {"actions": good["actions"]},
        {**good, "actions": []},
        {**good, "actions": [{"ee_delta_local": [0] * 5}]},
        {**good, "actions": [{"ee_delta_local": [np.nan] * 6}]},
        {**good, "actions": [{"ee_delta_local": [.2, 0, 0, 0, 0, 0]}]},
        {**good, "actions": [{"ee_delta_local": [0] * 6, "clamp_wanted": {"C": True}}]},
        {**good, "actions": [{"ee_delta_local": [0] * 6, "comply_scale": 10.}]},
        {**good, "actions": [{}] * 101},
        "actions",
    ):
        with pytest.raises(Refused):
            policy.check_actions(bad)
    for bad in ("servo", "local:nobody", "ftp://x", None):
        with pytest.raises(Refused):
            policy.connect(bad)


def test_online_pose_refinement_and_jog_compliance_guard():
    c = ground()
    station = c.scene.anchor("g1")
    shifted = station.pose.copy()
    shifted[:3, 3] += [.003, -.002, 0.]
    updated = c.refine_target("anchor", "g1", shifted)
    assert np.allclose(updated, shifted) and np.allclose(c.scene.anchor("g1").pose, shifted)
    assert any(e["kind"] == "target_refined" and e["target_id"] == "g1" for e in c.events)
    too_far = station.pose.copy()
    too_far[:3, 3] += [.02, 0., 0.]
    with pytest.raises(Refused, match="超出允许包络"):
        c.refine_target("anchor", "g1", too_far)
    with pytest.raises(Refused, match="支撑锚点"):
        c.refine_target("anchor", c.scene.start_anchor, c.scene.anchor(c.scene.start_anchor).pose)
    # Jog with 6D compliance guard active accepts valid poses and rejects unknown keys.
    assert c.submit(EndPose("panel", c.target, guard={"comply_n_s_per_m": 450.}))
    with pytest.raises(Refused):
        c.jog_to(c.target, guard={"unknown_param": 1.})


def test_a_policy_docks_through_the_same_entry_as_everything_else():
    c = ground()
    skill, runner = follow(c)
    assert runner.run() and c.anchor_ids[c.support] == "g1" and c.intent_source == "policy:servo"
    report = skill.report
    assert not report["funnel_transited"] and report["refused"] == 0 and report["queries"] > 5 and report["actions"] > report["queries"] and report["stopped"] is None
    assert c.intents["policy:servo", "EndPose", True] > 20 and c.intents["policy:servo", "Transfer", True] == 1 and not [e for e in c.events if e["kind"] == "hold"]
    for params in ({}, {"policy": "local:servo"}, {"policy": "local:servo", "anchor": "nowhere"}, {"policy": "local:servo", "anchor": "g1", "refusals": 0}, {"policy": "local:servo", "anchor": "g1", "budget_s": -1}):
        with pytest.raises(Refused):
            Runner(ground(), make("follow_policy", params)).start()


class LooksTwice(Servo):
    """The servo stand-in, asking as a model trained on two frames in a row does to be shown the instant one action before too."""
    name = "looks_twice"
    earlier = True
    seen = []

    def act(self, shown):
        before = shown.get("earlier")
        LooksTwice.seen.append((shown["observation"]["sim_time_s"], before and before["observation"]["sim_time_s"], before and sorted(before)))
        return super().act(shown)


def test_a_policy_that_looks_at_two_instants_is_shown_the_one_an_action_before(monkeypatch):
    from wormlab.observation import ACTION_HZ

    monkeypatch.setitem(policy.LOCAL, "looks_twice", LooksTwice)
    LooksTwice.seen = []
    c = ground()
    skill, runner = follow(c, policy="local:looks_twice")
    assert runner.run() and c.anchor_ids[c.support] == "g1"
    asked = LooksTwice.seen
    assert len(asked) > 5 and asked[0][1] is None
    paired = [(now, then, keys) for now, then, keys in asked if then is not None]
    # Every question put while a chunk was under way carries the instant one action before it; none carries an older one.
    assert len(paired) >= len(asked) - 2
    for now, then, keys in paired:
        assert abs(now - then - 1 / ACTION_HZ) < .5 / ACTION_HZ and keys == ["history", "images", "observation"]
    # One that does not ask is shown one instant, as before.
    plain = []
    monkeypatch.setattr(Servo, "act", lambda self, shown, act=Servo.act: plain.append("earlier" in shown) or act(self, shown))
    assert follow(ground())[1].run() and plain and not any(plain)


def test_actions_the_checks_refuse_are_not_carried_out_and_a_row_of_them_stops_the_robot():
    c = ground()
    skill, runner = follow(c, policy="local:down", refusals=4)
    low = []
    assert not runner.run(each=lambda: low.append(c.backend.tcp("B")[2, 3]), sim_s=60)
    assert "连续 4 次" in runner.failure and skill.report["stopped"] == "refused" and skill.report["refused"] >= 4 and skill.report["refusals"]
    assert min(low) > c.scene.anchor("g1").pose[2, 3] - .02 and not c.physics.penetration()
    assert any(e["kind"] == "hold" and "策略动作连续" in e["reason"] for e in c.events) and c.intents["policy:down", "Stop", True] == 1
    # Every refusal is in the events: the first of a run as a note of its own, the ones that only came again counted on it with when the last came.
    turned_down = [e for e in c.events if e["kind"] == "intent" and e["source"] == "policy:down" and not e["accepted"]]
    assert sum(1 + e.get("repeats", 0) for e in turned_down) == c.intents["policy:down", "EndPose", False] >= 4
    assert any(e.get("repeats", 0) >= 1 and e["until_s"] > e["sim_time_s"] for e in turned_down)
    c = ground()
    task = Task(
        name="策略失败后由规划接手",
        steps=[{"skill": "follow_policy", "params": {"policy": "local:down", "anchor": "g1", "refusals": 4}, "on_failure": {"steps": [{"skill": "dock", "params": {"anchor": "g1"}}], "then": "skip"}}],
    )
    runner = Runner(c, task)
    runner.start()
    assert runner.run() and c.anchor_ids[c.support] == "g1" and c.intent_source == "skill:dock"


def test_a_malformed_answer_or_a_silent_server_ends_the_attempt_without_moving():
    c = ground()
    start = c.backend.q.copy()
    skill, runner = follow(c, policy="local:wrong")
    assert not runner.run() and "六个有限数" in runner.failure and skill.report["stopped"] == "policy" and np.allclose(c.backend.q, start, atol=1e-4)
    c = ground()
    runner = Runner(c, make("follow_policy", {"policy": "http://127.0.0.1:9", "anchor": "g1"}))
    with pytest.raises(Refused, match="没有应答"):
        runner.start()
    assert not runner.active and np.allclose(c.backend.q, start, atol=1e-4)
    server = policy.serve(Servo())
    c = ground()
    skill, runner = follow(c, policy=server.address)
    runner.run(until=lambda: skill.report["queries"] >= 3)
    server.shutdown()
    server.server_close()
    assert not runner.run(sim_s=60) and "策略未给出可用动作" in runner.failure and skill.report["stopped"] == "policy" and c.anchor_ids[c.support] != "g1"


def test_a_remote_policy_is_queried_asynchronously_over_the_wire():
    server = policy.serve(Servo())
    try:
        far = policy.connect(server.address)
        c = ground()
        assert isinstance(far, policy.RemotePolicy) and far.remote and far.name == "servo"
        answer = far.ask_async(policy.packet(c, TASK, privileged=True)).result(timeout=5)
        assert answer["policy"] == "servo" and len(policy.check_actions(answer)) == Servo.CHUNK
        with pytest.raises(Refused):
            far.answer(policy.packet(c, TASK))
        skill, runner = follow(c, policy=server.address)
        assert runner.run() and c.anchor_ids[c.support] == "g1" and c.intent_source == "policy:servo"
    finally:
        server.shutdown()


def test_waiting_for_a_slow_reply_costs_the_time_it_takes_and_no_more():
    c = ground()
    skill, runner = follow(c, policy="local:slow")
    assert runner.run() and c.anchor_ids[c.support] == "g1"
    report = skill.report
    waited = sum(report["latency_s"])
    # Without a window the simulation runs far faster than the clock; the wait must not be multiplied by that.
    assert report["queries"] > 3 and waited >= report["queries"] * Slow.DELAY_S
    assert report["thinking_s"] <= waited + report["queries"] * .05, (report["thinking_s"], waited)


def test_the_teacher_docks_at_an_even_pace_without_standing_between_chunks(tmp_path):
    """Asked for its next chunk while it does the last of one, and turning no faster than the arm can follow, the end never stops on the way down."""
    from wormlab.policies import FunnelTeacher

    done = record(3, tmp_path / "even", compact=True)
    assert done["docked"] and done["valid"]
    rows = [json.loads(line) for line in (tmp_path / "even" / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    led = [row for row in rows if str(row.get("intent_source") or "").startswith("policy:") and row["phase"] in ("IDLE", "JOGGING")]
    ends = np.array([np.asarray(row[f"tcp_{row['free_end']}_world"], dtype=float)[:3, 3] for row in led])
    steps = np.linalg.norm(np.diff(ends, axis=0), axis=1)[:-1]
    assert len(steps) > 50 and not [row for row in led[:-1] if row["phase"] == "IDLE"]
    assert steps.min() > .0003, np.round(steps * 1000, 2).tolist()
    # The slow last stretch goes at the speed asked for: no chunk ends early and waits for the next.
    slow = steps[-25:]
    assert np.allclose(slow, FunnelTeacher.SLOW_M_S / policy.ACTION_HZ, atol=.00015), np.round(slow * 1000, 2).tolist()


def test_a_reply_asked_for_early_goes_on_from_where_the_command_has_got_to():
    """While the reply was awaited the last action of the chunk before was done; the reply is lined up with where that left the command."""
    from wormlab.observation import apply_local_delta
    from wormlab.skills.policy import FollowPolicy

    c = ground()
    end, asked = c.free_end, np.asarray(c.snapshot()["command_ee_support"], dtype=float)
    # What the robot did meanwhile: a step of 1 mm along the docking axis, not what the reply has for that tick.
    c.submit(EndPose("test", c.anchor @ apply_local_delta(asked, [0., 0., .001, 0., 0., 0.], end), within_s=.1))
    c.step(60)
    now = np.asarray(c.snapshot()["command_ee_support"], dtype=float)
    reply = [{"ee_delta_local": [0., 0., .004, 0., 0., 0.], "clamp_wanted": {}}, {"ee_delta_local": [0., 0., .002, 0., 0., 0.], "clamp_wanted": {}},
             {"ee_delta_local": [0., 0., .001, 0., 0., 0.], "clamp_wanted": {}}]
    rest = FollowPolicy._caught_up(c, reply, {"taken": 1, "command": asked, "end": end})
    # The reply would have had the command 6 mm on by the end of its second tick: the first action left goes there from where the command is now.
    assert len(rest) == 2 and rest[1] == reply[2]
    there = apply_local_delta(now, rest[0]["ee_delta_local"], end)
    np.testing.assert_allclose(there, apply_local_delta(asked, [0., 0., .006, 0., 0., 0.], end), atol=1e-9)
    # A reply that asks to lock within the ticks gone by keeps that; one that plays something back is taken as it is.
    locking = [{"ee_delta_local": None, "clamp_wanted": {end: True}}]
    assert FollowPolicy._caught_up(c, locking, {"taken": 1, "command": asked, "end": end}) == locking
    assert FollowPolicy._caught_up(c, reply, None) == reply
    # A reply no longer than the ticks gone by ends where it would have had the command: that is gone to.
    short = FollowPolicy._caught_up(c, reply[:1], {"taken": 1, "command": asked, "end": end})
    np.testing.assert_allclose(apply_local_delta(now, short[0]["ee_delta_local"], end), apply_local_delta(asked, reply[0]["ee_delta_local"], end), atol=1e-9)
    assert Replay.from_asking is False and Servo.from_asking is True


class Counting(policy.Policy):
    """Remembers how many packets it has been shown this attempt, and notices being asked two things at once."""
    name = "counting"

    def __init__(self):
        self.shown, self.busy, self.overlapped, self.threads = 0, False, False, set()

    def reset(self, task):
        self.shown = 0

    def suspend(self):
        shown, self.shown = self.shown, 0
        return shown

    def resume(self, state):
        self.shown = state or 0

    def act(self, shown):
        import threading
        import time

        self.overlapped |= self.busy
        self.busy = True
        self.threads.add(threading.get_ident())
        time.sleep(.01)
        self.shown += 1
        self.busy = False
        return [{"ee_delta_local": [float(self.shown), 0., 0., 0., 0., 0.], "clamp_wanted": {}}]


def test_a_server_answers_one_at_a_time_and_keeps_each_client_its_own_attempt():
    from concurrent.futures import ThreadPoolExecutor

    counting = Counting()
    server = policy.serve(counting)
    try:
        packet = policy.packet(ground(), TASK, privileged=True)
        clients = [policy.connect(server.address) for _ in range(4)]
        assert len({client.session for client in clients}) == 4

        def attempt(client):
            client.reset(TASK)
            return [client.answer(packet)["actions"][0]["ee_delta_local"][0] for _ in range(6)]

        with ThreadPoolExecutor(max_workers=4) as pool:
            counts = list(pool.map(attempt, clients))
        # Each client saw its own count go from one to six, whatever the others were asking meanwhile.
        assert counts == [[1., 2., 3., 4., 5., 6.]] * 4
        assert not counting.overlapped and len(counting.threads) == 1
        # A client begun again starts from nothing; one that has gone quiet is forgotten past the limit kept.
        clients[0].reset(TASK)
        assert clients[0].answer(packet)["actions"][0]["ee_delta_local"][0] == 1.
    finally:
        server.shutdown()


def test_remote_policy_reuses_persistent_socket_reconnects_after_drop_and_logs_slow_queries(capsys, monkeypatch):
    monkeypatch.setattr(policy, "SLOW_REQUEST_S", .005)
    counting = Counting()
    server = policy.serve(counting)
    try:
        assert server.request_queue_size == policy.LISTEN_BACKLOG == 64
        client = policy.connect(server.address)
        first_sock_fileno = client._conn.sock.fileno()
        packet = policy.packet(ground(), TASK, privileged=True)
        client.reset(TASK)
        for _ in range(3):
            client.answer(packet)
        # Same persistent HTTP/1.1 connection reused across /info, /reset, and /act.
        assert client._conn is not None and client._conn.sock.fileno() == first_sock_fileno
        # Simulate an idle connection closed underneath the client; next query transparently reconnects once.
        client._conn.sock.close()
        assert client.answer(packet)["actions"][0]["ee_delta_local"][0] == 4.
        assert client.last_reconnected and client.last_wire_s > 0.
        err_out = capsys.readouterr().err
        assert "SLOW /act" in err_out and "read=" in err_out and "queue=" in err_out and "exec=" in err_out and "write=" in err_out
        assert "SLOW_CLIENT /act" in err_out
        client.close()
    finally:
        server.shutdown()


def test_follow_policy_opens_single_connection_closes_on_exit_and_separates_main_thread_stall(capsys, monkeypatch):
    import os
    import time

    assert os.environ.get("OPENBLAS_NUM_THREADS") == "1"
    assert os.environ.get("OMP_NUM_THREADS") == "1"
    assert os.environ.get("MKL_NUM_THREADS") == "1"

    server = policy.serve(Servo())
    try:
        connect_calls = 0
        real_connect = policy.connect

        def counted_connect(where):
            nonlocal connect_calls
            connect_calls += 1
            return real_connect(where)

        monkeypatch.setattr("wormlab.skills.policy.connect", counted_connect)

        # Early stop right after runner.start() still closes the persistent socket cleanly.
        c0 = ground()
        skill0, runner0 = follow(c0, policy=server.address)
        assert connect_calls == 1 and skill0._policy is not None
        runner0.stop()
        assert skill0._policy is None

        # Full run reuses the single connection opened in ready() (no duplicate connect) and closes it at episode end.
        connect_calls = 0
        monkeypatch.setattr(policy, "SLOW_REQUEST_S", .02)
        c = ground()
        orig_step = c.step
        stalled_once = [False]

        def slow_once_step(steps):
            if not stalled_once[0] and runner.stage == "policy_thinking":
                stalled_once[0] = True
                time.sleep(.035)
            return orig_step(steps)

        monkeypatch.setattr(c, "step", slow_once_step)
        skill, runner = follow(c, policy=server.address)
        assert runner.run() and c.anchor_ids[c.support] == "g1"
        assert connect_calls == 1 and skill._policy is None
        assert len(skill.report.get("wire_latency_s", [])) == skill.report["queries"]
        deadline = time.perf_counter() + 1.0
        while server.open_connection_count() > 0 and time.perf_counter() < deadline:
            time.sleep(.01)
        assert server.open_connection_count() == 0
        err_out = capsys.readouterr().err
        assert "SLOW_POLL /act" in err_out and "main_stall=" in err_out
    finally:
        server.shutdown()


def test_the_second_benchmark_adds_an_unseen_scene_and_lost_tags_and_leaves_the_first_three_as_they_were():
    first = {"new_position": ("01_ground", "A"), "unseen_scene": ("02_wall", "A"), "support_b": ("01_ground", "B")}
    assert evaluation.BENCHMARK == 2 and list(evaluation.CATEGORIES)[:3] == list(first)
    assert all((evaluation.CATEGORIES[name]["base"], evaluation.CATEGORIES[name]["support"]) == kept and "ranges" not in evaluation.CATEGORIES[name] for name, kept in first.items())
    # The unseen scene is none the demonstrations are recorded on.
    from wormlab.demonstrations import S1_SCHEDULE

    assert evaluation.CATEGORIES["unseen_base"]["base"] not in {base for base, _, _ in S1_SCHEDULE}
    # Each new kind is made and docked by the planner; the lost tags come with the setting, drawn from its seed.
    unseen = evaluation.attempt(3000, category="unseen_base")
    lost = evaluation.attempt(3001, category="tag_lost")
    assert unseen["success"] and lost["success"] and unseen["category"] == "unseen_base"
    from wormlab.demonstrations import vary

    assert vary(3001, evaluation.CATEGORIES["tag_lost"]["ranges"])["camera_mount"]["fiducial"] == {"lost": .25, "seed": 3001}


def test_an_evaluation_names_the_robot_it_was_run_on(tmp_path):
    report = evaluation.evaluate([100], "local:servo", privileged=True, baseline=False, robot="worm_2_0_062", record=tmp_path)
    assert report["robot"] == "worm_2_0_062" and report["workers"] == 1 and report["summary"]["succeeded"] == 1
    # The episode kept of the attempt says the same of itself as the robot configuration beside it.
    kept = Path(report["attempts"][0]["episode"])
    told = json.loads((kept / "metadata.json").read_text(encoding="utf-8"))
    assert told["demonstration"]["robot"] == "worm_2_0_062" and json.loads((kept / "robot_config.json").read_text(encoding="utf-8"))["geometry_scale"] == .62
    assert evaluation.evaluate([100], None)["robot"] == "default"


def test_while_a_person_has_taken_over_the_policy_waits_and_the_samples_say_so():
    c = ground()
    skill, runner = follow(c)
    seen = {}

    def each():
        if "took" not in seen and c.time > 3:
            c.set_takeover(True, "test")
            seen.update(took=c.time, actions=skill.report["actions"])
        elif "took" in seen and "back" not in seen and c.time > seen["took"] + 3:
            seen.update(back=c.time, waited=skill.report["actions"] == seen["actions"], flag=c.snapshot()["takeover"], stage=runner.stage)
            assert c.submit(EndPose("gamepad", c.target))
            c.set_takeover(False, "test")

    assert runner.run(each=each) and c.anchor_ids[c.support] == "g1"
    assert seen["waited"] and seen["flag"] and seen["stage"] == "takeover" and not c.snapshot()["takeover"] and 2.5 < skill.report["takeover_s"] < 3.5
    assert [e["kind"] for e in c.events if "takeover" in e["kind"]] == ["takeover_started", "takeover_ended"]
    c.reset()
    assert not c.takeover


def test_the_gamepad_takes_over_only_from_a_policy_and_only_while_held():
    c = ground()
    pad = Gamepad(backend=FakeBackend())
    held = PadState(right_trigger=255, left_y=1.)
    pad.feed(c, PadState(right_trigger=255), 0., .1)
    assert not c.takeover
    skill, runner = follow(c)
    runner.run(until=lambda: c.intent_source == "policy:servo")
    assert pad.taking_over(held) and not pad.taking_over(PadState(left_y=1.))
    done = pad.feed(c, held, 1., .1)
    assert c.takeover and done["submitted"] and done["submitted"][0][0].source == "gamepad" and c.events[-1] == {**c.events[-1], "kind": "takeover_started", "source": "gamepad"}
    pad.feed(c, held, 1.1, .1)
    assert c.takeover and sum(e["kind"] == "takeover_started" for e in c.events) == 1
    pad.feed(c, PadState(), 1.2, .1)
    assert not c.takeover


def test_recorded_funnel_demonstrations_replay_and_dock_on_both_supports(tmp_path):
    made = record(3, tmp_path / "demo_a")
    policy.LOCAL["replay"] = lambda: Replay(made["path"])
    c, view, target, _, _ = prepare(3, tmp_path / "stage_a")
    view.close()
    skill = make("follow_policy", {"policy": "local:replay", "anchor": target, "budget_s": 120})
    runner = Runner(c, skill)
    runner.start()
    assert made["docked"] and runner.run() and c.anchor_ids[c.support] == target and skill.report["refused"] == 0 and c.intent_source == "policy:replay"

    # Support B: Stage 1 funnel transit withdraws end A to the funnel entrance, and end A docks cleanly in the invariant outward frame.
    made_b = record(6, tmp_path / "demo_b", support="B")
    rows_b = [json.loads(line) for line in (Path(made_b["path"]) / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    told_b = json.loads((Path(made_b["path"]) / "metadata.json").read_text(encoding="utf-8"))
    assert made_b["docked"] and made_b["valid"] and rows_b[0]["support"] == "B" and rows_b[0]["free_end"] == "A" and "B 端保持支撑" in told_b["task"]


def test_an_attempt_kept_as_an_episode_is_one_the_data_tools_take(tmp_path):
    from wormlab import exporting
    from wormlab.recording import validate_episode
    row = evaluation.attempt(31, "local:servo", privileged=True, work=tmp_path / "stage", record=tmp_path / "kept" / "one")
    told = json.loads((Path(row["episode"]) / "metadata.json").read_text(encoding="utf-8"))
    assert row["success"] and validate_episode(row["episode"])["success"] and told["operator"] == "policy:servo" and told["outcome"] == "success"
    assert told["evaluation"]["category"] == "new_position" and told["evaluation"]["measures"]["sim_seconds"] == row["sim_seconds"]
    listed = library.describe(row["episode"], tmp_path / "kept")
    assert listed["seed"] == 31 and listed["operator"] == "policy:servo" and "policy:servo" in listed["sources"] and listed["takeover_samples"] == 0
    kept = exporting.samples(row["episode"])
    assert len(kept) > 40 and kept[-1]["action"][6] == 1. and kept[0]["state"].shape == (len(exporting.STATE_NAMES),)


def test_two_stage_funnel_policy_succeeds_across_all_three_categories(tmp_path):
    assert set(evaluation.CATEGORIES) == {"new_position", "unseen_scene", "support_b", "unseen_base", "tag_lost"}
    on_wall = evaluation.attempt(31, "local:servo", privileged=True, work=tmp_path / "a", category="unseen_scene")
    other_end = evaluation.attempt(31, "local:servo", privileged=True, work=tmp_path / "b", category="support_b")
    assert on_wall["success"] and on_wall["category"] == "unseen_scene" and on_wall["target_position_m"][2] > .5
    assert other_end["success"] and other_end["category"] == "support_b" and other_end["sim_seconds"] < 160
    with pytest.raises(ValueError):
        evaluation.attempt(31, work=tmp_path / "c", category="elsewhere")


def test_an_attempt_is_measured_the_same_whoever_drives(tmp_path):
    by_planner = evaluation.attempt(31, work=tmp_path / "a")
    by_policy = evaluation.attempt(31, "local:servo", privileged=True, work=tmp_path / "b")
    for row in (by_planner, by_policy):
        assert row["success"] and row["handover"] and row["lock_asked"] and row["seed"] == 31 and row["refused"] == 0 and row["takeovers"] == 0 and not row["holds"] and row["failure"] is None
        assert row["position_error_mm"] < 4 and row["orientation_error_deg"] < 3 and 15 < row["sim_seconds"] < 180
    assert by_planner["driver"] == "planner" and by_planner["latency_ms"] is None and by_policy["driver"] == "policy:servo" and by_policy["latency_ms"]["mean"] >= 0 and by_policy["queries"] > 5
    assert by_planner["target_position_m"] == by_policy["target_position_m"] and np.allclose(np.array(by_policy["target_position_m"][:2]) - [.5, 0], vary(31)["anchor"]["shift_m"], atol=1e-4)
    failed = evaluation.attempt(31, "local:down", work=tmp_path / "c", budget_s=30)
    assert not failed["success"] and not failed["handover"] and failed["refused"] >= 10 and failed["holds"] and "连续" in failed["failure"]
    assert not failed["lock_asked"] and failed["position_error_mm"] is None
    summary = evaluation.summarise([by_policy, failed])
    assert summary["attempts"] == 2 and summary["succeeded"] == 1 and summary["success_rate"] == .5 and summary["held"] == 1 and summary["mean_sim_seconds_when_succeeded"] == by_policy["sim_seconds"]
    from wormlab.config import RobotConfig
    report = evaluation.evaluate([], "local:servo", baseline=False)
    assert report["robot"] == "default" and report["robot_config_sha256"] == RobotConfig().sha256
    report_077 = evaluation.evaluate([], "local:servo", baseline=False, robot="worm_2_0_077")
    assert report_077["robot"] == "worm_2_0_077" and report_077["robot_config_sha256"] == RobotConfig(ROOT / "config" / "robots" / "worm_2_0_077.json").sha256


def test_the_settings_to_try_come_from_the_test_part_of_a_set(tmp_path):
    made = lambda i: {
        "episode": f"e{i}", "status": "complete", "discarded": False, "observation_sha256": f"o{i}", "seed": 100 + i,
        "task": "t", "task_id": "dock_to_anchor", "outcome": "success", "operator": "planner", "source": "simulation",
        "scene_id": "s", "scene_base": "01_ground", "calibration_version": "c", "robot_config_sha256": "r",
        "samples": 10, "duration_s": 1., "target_anchor": "g1", "target_position_m": [.5 + .04 * i, 0, .12],
        "tags": [], "assisted_samples": 0, "takeover_samples": 0,
    }
    entries = [made(i) for i in range(6)]
    parts = library.split(entries, by="target", shares=(.5, 0, .5), seed=0)
    file = library.build(tmp_path, "dock", "0.1", entries, parts)
    seeds = evaluation.seeds_of(file)
    assert seeds == sorted(100 + int(name[1:]) for name in parts["test"]) and set(seeds).isdisjoint(evaluation.seeds_of(file, "train"))
    with pytest.raises(ValueError):
        evaluation.seeds_of(file, "val")


def test_trained_checkpoints_of_either_contract_are_found_and_other_shapes_are_filtered(tmp_path):
    from wormlab import exporting, serving
    assert serving.checkpoints(tmp_path) == []
    for run, step, kind in (("act_a", "000400", "act"), ("act_a", "last", "act"), ("diff_b", "002000", "diffusion")):
        folder = tmp_path / run / "checkpoints" / step / "pretrained_model"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({"type": kind}), encoding="utf-8")
    # A 16-number state fits no contract and is passed over rather than served.
    v1 = tmp_path / "legacy_v1" / "checkpoints" / "030000" / "pretrained_model"
    v1.mkdir(parents=True)
    (v1 / "config.json").write_text(json.dumps({"type": "act", "input_features": {"observation.state": {"shape": [16]}}}), encoding="utf-8")
    v2 = tmp_path / "new_v2" / "checkpoints" / "001000" / "pretrained_model"
    v2.mkdir(parents=True)
    roi = {"shape": [3, exporting.ROI_SIZE, exporting.ROI_SIZE]}
    (v2 / "config.json").write_text(json.dumps({
        "type": "diffusion",
        "input_features": {"observation.state": {"shape": [32]}, exporting.IMAGE: roi, exporting.DEPTH_IMAGE: roi},
        "output_features": {"action": {"shape": [7]}},
    }), encoding="utf-8")
    v3 = tmp_path / "new_v3" / "checkpoints" / "002000" / "pretrained_model"
    v3.mkdir(parents=True)
    (v3 / "config.json").write_text(json.dumps({
        "type": "act",
        "input_features": {"observation.state": {"shape": [len(exporting.STATE_NAMES)]}, exporting.IMAGE: roi},
        "output_features": {"action": {"shape": [len(exporting.ACTION_NAMES)]}},
    }), encoding="utf-8")
    # Fine-tuned from a pretrained model: its names and sizes, our picture renamed to one of them, our state cut to its width.
    xvla = tmp_path / "xvla_c" / "checkpoints" / "003000" / "pretrained_model"
    xvla.mkdir(parents=True)
    (xvla / "config.json").write_text(json.dumps({
        "type": "xvla", "max_state_dim": 20, "resize_imgs_with_padding": [224, 224],
        "input_features": {"observation.images.image": {"shape": [3, 256, 256]}, "observation.state": {"shape": [8]}},
        "output_features": {"action": {"shape": [len(exporting.ACTION_NAMES)]}},
    }), encoding="utf-8")
    (xvla / "policy_preprocessor.json").write_text(json.dumps({"steps": [{"registry_name": "rename_observations_processor", "config": {"rename_map": {exporting.IMAGE: "observation.images.image"}}}]}), encoding="utf-8")
    (tmp_path / "broken" / "checkpoints" / "000100" / "pretrained_model").mkdir(parents=True)
    (tmp_path / "broken" / "checkpoints" / "000100" / "pretrained_model" / "config.json").write_text("{", encoding="utf-8")
    found = serving.checkpoints(tmp_path)
    assert {item["name"] for item in found} == {"act_a · act · 400 步", "act_a · act · last", "diff_b · diffusion · 2000 步", "new_v2 · diffusion · 1000 步", "new_v3 · act · 2000 步", "xvla_c · xvla · 3000 步"}
    host = serving.Host()
    with pytest.raises(Refused):
        host.start(tmp_path / "nowhere")
    assert not host.running and host.ready() is False
    host.stop()
