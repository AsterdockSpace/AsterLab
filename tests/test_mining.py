"""Attempts a policy got wrong, gone back into by the teacher."""
import json
from pathlib import Path

import numpy as np
import pytest

from wormlab import evaluation, library, mining
from wormlab.intent import Refused


def row(time_s, phase="JOGGING", attached=(True, False), takeover=False):
    return {"sim_time_s": time_s, "phase": phase, "attached": dict(zip("AB", attached)), "takeover": takeover, "intent_source": "policy:act"}


def test_which_attempts_went_wrong_when_they_were_blocked_and_where_they_are_taken_up_from():
    told = lambda **measures: {"status": "complete", "evaluation": {"measures": {"success": True, "refused": 0, "transfer_refused": 0, "failure": None, **measures}}}
    assert mining.wrong(told()) is None and mining.wrong(told(refused=2)) is None and mining.wrong({"status": "complete"}) is None
    assert mining.wrong(told(success=False, failure="策略在 8 秒内未完成目标")) == "策略在 8 秒内未完成目标" and mining.wrong(told(success=False)) == "未完成对接"
    assert mining.wrong(told(refused=2, transfer_refused=1)) == "被拒 3 次" and mining.wrong(told(refused=2), refused=2) == "被拒 2 次"
    assert mining.wrong({**told(success=False), "status": "recording"}) is None
    rows = [row(index / 10) for index in range(60)]
    intent = lambda time_s, accepted, source="policy:act": {"sim_time_s": time_s, "kind": "intent", "accepted": accepted, "source": source, "reason": ""}
    # Blocked at the first refusal of the policy or the first hold; what a person at a pad was refused is not the policy going wrong.
    assert mining.blocked(rows, [intent(1., True), intent(2., False, "gamepad"), intent(4., False), {"sim_time_s": 5., "kind": "hold", "reason": ""}]) == 4.
    assert mining.blocked(rows, [{"sim_time_s": 3., "kind": "hold", "reason": ""}, intent(4., False)]) == 3. and mining.blocked(rows, [intent(1., True)]) == 5.9
    assert mining.taken_up(rows, 4.) == 25 and mining.taken_up(rows, 4., back_s=0.) == 40
    # Not from a sample in which a lock was at work, a plan was being carried out, or a person had taken over.
    rows[25], rows[24], rows[23] = row(2.5, "TRANSFER"), row(2.4, attached=(True, True)), row(2.3, takeover=True)
    assert mining.taken_up(rows, 4.) == 22
    # Blocked sooner than the time gone back: from the first sample after the policy began to lead the end. None at all when it never did:
    # where the robot stood before that is where any demonstration begins.
    assert mining.taken_up(rows, .5) == 1 and mining.taken_up([row(0., "MOVING"), row(.1, "MOVING"), row(.2, "IDLE")], .2) is None
    assert mining.taken_up([{**row(index / 10), "intent_source": "skill:dock"} for index in range(60)], 4.) is None
    waiting = [row(index / 10, "IDLE") for index in range(30)] + rows[30:]
    assert mining.taken_up(waiting, 2.) == 31 and mining.taken_up(waiting, 4.) == 31 and mining.taken_up(waiting, 5.) == 35
    # A policy has often left the funnel by the time it is blocked: it is taken up from the last sample the teacher can still begin at.
    assert mining.taken_up(rows, 4., fits=lambda sample: sample["sim_time_s"] < 1.25) == 12 and mining.taken_up(rows, 4., fits=lambda sample: False) is None


def test_a_failed_attempt_is_gone_back_into_and_the_teacher_docks_from_where_the_policy_was(tmp_path):
    recorded = tmp_path / "recorded"
    # A stand-in for a policy that fails: the scripted servo, cut off before it is done. One is cut off on its way to the funnel, one inside it.
    early = evaluation.attempt(101, "local:servo", privileged=True, budget_s=1.5, record=recorded / "dock_101", work=tmp_path / "stage_a")
    inside = evaluation.attempt(102, "local:servo", privileged=True, budget_s=8., record=recorded / "dock_102", work=tmp_path / "stage_b")
    done = evaluation.attempt(103, "local:servo", privileged=True, record=recorded / "dock_103", work=tmp_path / "stage_c")
    assert not early["success"] and not inside["success"] and done["success"] and done["refused"] < mining.REFUSED
    assert [(path.name, why) for path, why in mining.candidates(recorded)] == [("dock_101", early["failure"]), ("dock_102", inside["failure"])]
    heard = []
    report = mining.mine(recorded, tmp_path / "mined", said=heard.append)
    assert report["schema"] == mining.SCHEMA and (report["looked"], report["wrong"], report["mined"], report["docked"], report["passed_over"]) == (3, 2, 1, 1, 1)
    # Cut off before the policy had led the end at all: there is nothing of its own doing to go back into.
    assert report["passed"][0]["from"] == "dock_101" and "漏斗" in report["passed"][0]["passed_over"] and [item["from"] for item in heard] == ["dock_101", "dock_102"]
    assert json.loads(json.dumps(report, allow_nan=False)) == report and not (tmp_path / "mined" / ".stage").exists()
    made, = report["episodes"]
    path = Path(made["path"])
    assert made["from"] == "dock_102" and made["docked"] and made["valid"] and made["seed"] == 102 and path.name == "mined_dock_102"
    # It begins in the posture the policy had a moment before it was cut off, in the same setting, and at rest.
    was = [json.loads(line) for line in (recorded / "dock_102" / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    now = [json.loads(line) for line in (path / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    source, first = was[made["sample_index"]], now[0]
    assert source["sim_time_s"] <= was[-1]["sim_time_s"] - mining.BACK_S
    assert np.abs(np.subtract(first["q_rad"], source["q_rad"])).max() < np.deg2rad(.05) and np.abs(first["qd_rad_s"]).max() < np.deg2rad(2.)
    assert np.linalg.norm(np.subtract(first["tcp_B_world"], source["tcp_B_world"])[:3, 3]) < 2e-4
    assert json.loads((path / "scene.json").read_text(encoding="utf-8"))["anchors"] == json.loads((recorded / "dock_102" / "scene.json").read_text(encoding="utf-8"))["anchors"]
    told = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert told["demonstration"]["generator"] == mining.GENERATOR and told["demonstration"]["variation"] == json.loads((recorded / "dock_102" / "metadata.json").read_text(encoding="utf-8"))["demonstration"]["variation"]
    assert told["mined"] == {"schema": mining.SCHEMA, "episode": "dock_102", "observation_sha256": json.loads((recorded / "dock_102" / "metadata.json").read_text(encoding="utf-8"))["observation_sha256"],
                             "category": "new_position", "policy": "local:servo", "why": inside["failure"], "blocked_s": was[-1]["sim_time_s"], "sample_index": made["sample_index"],
                             "time_s": source["sim_time_s"], "back_s": mining.BACK_S}
    # It is listed as a demonstration, and by who made it.
    entry, = library.index(tmp_path / "mined", check=True)
    assert entry["valid"] and entry["outcome"] == "success" and entry["generator"] == mining.GENERATOR and entry["seed"] == 102
    assert library.summarise([entry])["by_generator"] == {mining.GENERATOR: 1} and library.select([entry], generator=mining.GENERATOR) == [entry]
    # A setting that no longer comes out as it was recorded is not gone back into, nor is what the evaluation did not record.
    file = recorded / "dock_102" / "metadata.json"
    changed = json.loads(file.read_text(encoding="utf-8"))
    changed["demonstration"]["variation"]["anchor"]["yaw_deg"] += 1.
    file.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(Refused, match="不一致"):
        mining.recover(recorded / "dock_102", tmp_path / "again" / "one")
    with pytest.raises(Refused, match="评测"):
        mining.recover(path, tmp_path / "again" / "two")
    assert not (tmp_path / "again" / "one").exists() and not (tmp_path / "again" / "two").exists()


def test_an_attempt_in_an_exam_seed_is_not_gone_back_into(tmp_path):
    # Gone back into, a setting is trained on from then on: an attempt of the exam stays out, and nothing is recorded for it.
    attempt = tmp_path / "dock_3001"
    attempt.mkdir()
    (attempt / "metadata.json").write_text(json.dumps({"evaluation": {"category": "new_position"}, "demonstration": {"variation": {"seed": 3001}}}), encoding="utf-8")
    (attempt / "observations.jsonl").write_text("", encoding="utf-8")
    (attempt / "events.json").write_text("[]", encoding="utf-8")
    with pytest.raises(Refused, match="考题种子"):
        mining.recover(attempt, tmp_path / "mined" / "one")
    assert not (tmp_path / "mined").exists() and evaluation.PRACTICE_SEEDS.start >= 3200
