"""Whole pods kept out of training, and recordings that are whole or not there."""
import json
from pathlib import Path

import numpy as np
import pytest

from wormlab import exporting, library
from wormlab.config import RobotConfig
from wormlab.demonstrations import record
from wormlab.recording import Recorder, whole


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    root = tmp_path_factory.mktemp("pods")
    made = record(11, root / "demo", compact=True)
    assert made["docked"] and made["valid"]
    return root


def entries_of(root, pods):
    """The one recorded episode, listed once for each pod as if each had recorded it."""
    entry = library.describe(root / "demo", root)
    return [{**entry, "episode": f"{pod}/e{index}", "pod_id": pod, "observation_sha256": f"{entry['observation_sha256'][:-4]}{index:04d}"} for index, pod in enumerate(pods)]


def test_a_set_divided_by_pod_keeps_the_held_out_pods_out_of_training(recorded):
    listed = entries_of(recorded, ["pod_01", "pod_02", "pod_07", "pod_18", "pod_19", "pod_19", "pod_20"])
    parts = library.split(listed, by="pod")
    assert parts == {"train": ["pod_01/e0", "pod_02/e1", "pod_07/e2", "pod_18/e3"], "val": ["pod_19/e4", "pod_19/e5"], "test": ["pod_20/e6"]}
    file = library.build(recorded, "pods", "0.1", listed, parts)
    written = json.loads(file.read_text(encoding="utf-8"))
    assert written["parts"] == {"train": 4, "val": 2, "test": 1} and written["summary"]["by_pod"]["pod_19"] == 2 and {item["pod_id"] for item in written["episodes"]} == {entry["pod_id"] for entry in listed}
    assert exporting.layout(file)[2] == {"train": [0, 4], "val": [4, 6], "test": [6, 7]}
    # However else a set is divided, a held-out pod's episode in the wrong part is refused: drawn by lot,
    by_lot = library.split(listed, by="episode", shares=(.6, .2, .2), seed=3)
    assert library.leaks((entry, part) for part, members in by_lot.items() for entry in listed if entry["episode"] in members)
    with pytest.raises(ValueError, match="留出舱"):
        library.build(recorded, "lot", "0.1", listed, by_lot)
    # put there by hand in the parts,
    moved = {"train": parts["train"] + parts["test"], "val": parts["val"], "test": []}
    with pytest.raises(ValueError, match="pod_20"):
        library.build(recorded, "moved", "0.1", listed, moved)
    # or by hand in a manifest already written: the export does not take it.
    for item in written["episodes"]:
        if item["pod_id"] == "pod_19":
            item["part"] = "train"
    edited = file.with_name("edited-0.1.json")
    edited.write_text(json.dumps(written), encoding="utf-8")
    with pytest.raises(ValueError, match="留出舱"):
        exporting.layout(edited)
    # An episode that does not say which pod it is from cannot be divided by pod; divided otherwise, it is as before.
    with pytest.raises(ValueError, match="采集舱"):
        library.split(listed + [{**listed[0], "episode": "sim/e9", "pod_id": None}], by="pod")
    plain = [{**entry, "pod_id": None} for entry in listed]
    assert not library.leaks((entry, "train") for entry in plain) and library.HELD_OUT == exporting.HELD_OUT == {"pod_19": "val", "pod_20": "test"}


def test_episodes_made_in_the_seeds_of_the_exam_are_refused_wherever_they_could_get_into_a_set(recorded, tmp_path, capsys):
    from wormlab.cli import data as data_cli

    assert exporting.EXAM_SEEDS == range(3000, 3200) and exporting.exam_seeds_in([2999, 3000, None, 3199, 3200, 3000]) == [3000, 3199]
    listed = entries_of(recorded, ["pod_01", "pod_02"])
    clean = library.build(recorded, "clean", "0.1", listed, {"train": [listed[0]["episode"]], "val": [], "test": [listed[1]["episode"]]})
    assert exporting.layout(clean)[2]["test"] == [1, 2]
    # An episode made in an exam seed is not written into a set, whichever part it would go to,
    examined = [listed[0], {**listed[1], "seed": 3100}]
    with pytest.raises(ValueError, match="考题种子"):
        library.build(recorded, "exam", "0.1", examined, {"train": [listed[0]["episode"]], "val": [], "test": [listed[1]["episode"]]})
    # nor exported from a manifest edited by hand,
    written = json.loads(clean.read_text(encoding="utf-8"))
    written["episodes"][1]["seed"] = 3100
    edited = clean.with_name("edited-0.1.json")
    edited.write_text(json.dumps(written), encoding="utf-8")
    with pytest.raises(ValueError, match="考题种子"):
        exporting.layout(edited)
    # nor recorded in the first place.
    assert data_cli.main(["record", "--first-seed", "2990", "--count", "20", "--out", str(tmp_path / "never")]) != 0
    assert "考题种子" in capsys.readouterr().err and not (tmp_path / "never").exists()


def test_an_episode_whose_first_or_last_picture_is_missing_is_not_built_into_a_set(recorded):
    whole_entry = library.describe(recorded / "demo", recorded)
    assert whole_entry["pictures_ok"] is True and whole_entry["pod_id"] is None
    library.build(recorded, "whole", "0.1", [whole_entry], {"train": ["demo"], "val": [], "test": []})
    rows = [json.loads(line) for line in (recorded / "demo" / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    last = recorded / "demo" / rows[-1]["first_person_image_path"]
    kept = last.read_bytes()
    try:
        for torn in (b"", None):
            last.unlink() if torn is None else last.write_bytes(torn)
            entry = library.describe(recorded / "demo", recorded)
            assert entry["pictures_ok"] is False
            with pytest.raises(ValueError, match="画面缺失"):
                library.build(recorded, "torn", "0.1", [entry], {"train": ["demo"], "val": [], "test": []})
    finally:
        last.write_bytes(kept)


def test_a_file_is_written_whole_or_not_at_all_and_a_replaced_episode_stays_until_its_successor_is_closed(tmp_path):
    target = tmp_path / "picture.png"
    whole(target, lambda part: part.write_bytes(b"first"))

    def dies(part):
        part.write_bytes(b"half of the sec")
        raise OSError("power lost")

    with pytest.raises(OSError):
        whole(target, dies)
    assert target.read_bytes() == b"first"
    config = RobotConfig()
    first = Recorder(config, output=tmp_path / "episode", pod="pod_03")
    first.close(outcome="success")
    told = json.loads((tmp_path / "episode" / "metadata.json").read_text(encoding="utf-8"))
    assert told["pod_id"] == "pod_03" and told["status"] == "complete" and not list((tmp_path / "episode").rglob("*.part"))
    # Recorded again in its place: until the new one is closed the old one is what is there.
    second = Recorder(config, output=tmp_path / "episode", replace=True, pod="pod_04")
    assert json.loads((tmp_path / "episode" / "metadata.json").read_text(encoding="utf-8"))["pod_id"] == "pod_03" and second.path != tmp_path / "episode"
    assert second.close(outcome="success") == tmp_path / "episode" and json.loads((tmp_path / "episode" / "metadata.json").read_text(encoding="utf-8"))["pod_id"] == "pod_04"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["episode", "picture.png"]
