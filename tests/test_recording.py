import json

import numpy as np
import pytest

from wormlab.controller import Controller
from wormlab.recording import Recorder,export_npz,validate_episode


def test_synchronized_episode_roundtrip(tmp_path):
    c=Controller();r=Recorder(c.config,output=tmp_path/"episode")
    image=np.zeros((32,48,3),dtype=np.uint8)
    for _ in range(5):
        c.step(50);r.capture(c.snapshot(),image,{"width":48,"height":32})
    path=r.close(c.events,outcome="synthetic_test")
    validation=validate_episode(path)
    assert validation["success"] and validation["images"]==5
    data=np.load(export_npz(path))
    assert data["q_rad"].shape==(5,7)
    assert np.all(np.diff(data["time_s"])>0)
    assert str(data["source"])=="simulation"
    assert json.loads((path/"metadata.json").read_text(encoding="utf-8"))["calibration_status"]=="geometry_reference_only"


def test_duplicate_time_and_tampering_are_rejected(tmp_path):
    c=Controller();r=Recorder(c.config,output=tmp_path/"episode")
    c.step(50);r.capture(c.snapshot())
    with pytest.raises(ValueError,match="递增"):r.capture(c.snapshot())
    c.step(50);r.capture(c.snapshot());path=r.close()
    with (path/"observations.jsonl").open("a",encoding="utf-8") as f:
        f.write((path/"observations.jsonl").read_text(encoding="utf-8").splitlines()[0]+"\n")
    validation=validate_episode(path)
    assert not validation["success"]
    with pytest.raises(ValueError):export_npz(path)


def test_replace_keeps_one_episode_at_a_fixed_path(tmp_path):
    c=Controller();image=np.zeros((32,48,3),dtype=np.uint8)
    first=Recorder(c.config,output=tmp_path/"episode",replace=True)
    for _ in range(3):
        c.step(50);first.capture(c.snapshot(),image,{"width":48,"height":32})
    first.close()
    with pytest.raises(FileExistsError):Recorder(c.config,output=tmp_path/"episode")
    second=Recorder(c.config,output=tmp_path/"episode",replace=True)
    for _ in range(2):
        c.step(50);second.capture(c.snapshot(),image,{"width":48,"height":32})
    path=second.close()
    assert sorted(p.name for p in (path/"frames").iterdir())==["000000.png","000001.png"]
    assert validate_episode(path)["success"]
