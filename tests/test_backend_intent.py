import ast
from pathlib import Path

import numpy as np
import pytest

from wormlab.backend import Backend,SimBackend
from wormlab.controller import Controller,Refused
from wormlab.intent import EndPose,EndTwist,JointDelta,JointTarget,Resume,Stop,Trajectory,Transfer

ROOT=Path(__file__).resolve().parent.parent


def test_controller_reaches_the_robot_only_through_the_backend():
    tree=ast.parse((ROOT/"wormlab"/"controller.py").read_text(encoding="utf-8"))
    imported={alias.name for node in ast.walk(tree) if isinstance(node,ast.Import) for alias in node.names}
    assert "mujoco" not in imported
    # What is left of ``physics`` in the controller is the model the state is shown on: its markers, its furniture, its kinematics, and the place it is drawn in.
    shown={node.attr for node in ast.walk(tree) if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Attribute) and node.value.attr=="physics"}
    assert shown<={"set_target","sync_anchors","sync_tools","place_object","set_prop_pose","prop_pose","kin","surround"}


def test_simulation_is_one_backend_among_others():
    c=Controller()
    assert isinstance(c.backend,SimBackend) and isinstance(c.backend,Backend) and c.backend.source=="simulation"
    assert c.physics is c.backend.physics and not c.backend.passive and not c.backend.stale
    assert c.attached=={"A":True,"B":False} and c.snapshot()["source"]=="simulation"


def test_backend_without_a_capability_is_refused_not_crashed():
    class Bare(SimBackend):
        def capture(self):return Backend.capture(self)
        def relocate(self,q,end,pose):return Backend.relocate(self,q,end,pose)
    c=Controller();c.backend=Bare(c.config,c.scene);c.physics=c.backend.physics;c.reset()
    with pytest.raises(Refused,match="保存和恢复"):c.capture()
    with pytest.raises(Refused,match="摆放"):c.edit_anchor(c.anchor_ids["A"],c.scene.anchor(c.anchor_ids["A"]).pose)


def test_every_request_gets_a_verdict_and_names_its_source():
    c=Controller();c.step(20)
    pose=c.target.copy();pose[:3,3]+=[.004,0,.004]
    assert c.submit(EndPose("keyboard",pose)) and c.phase=="JOGGING" and c.intent_source=="keyboard"
    c.step(400)
    # A hand-driven target asks many times a second: it is counted, not logged each time.
    assert c.intents["keyboard","EndPose",True]==1 and not [e for e in c.events if e["kind"]=="intent"]
    verdict=c.submit(Transfer("panel"))
    assert not verdict and verdict.refused and verdict.reason
    with pytest.raises(Refused):verdict.require()
    logged=[e for e in c.events if e["kind"]=="intent"]
    assert logged[-1]["source"]=="panel" and logged[-1]["intent"]=="Transfer" and logged[-1]["accepted"] is False
    assert c.intent_source=="keyboard"          # a refused request does not take over
    assert c.submit(Stop("gamepad","手柄急停")) and c.phase=="HELD"
    assert c.submit(Resume("panel")) and c.phase=="IDLE"
    assert c.snapshot()["intent_source"]=="keyboard"


def test_twist_and_joint_delta_are_two_more_ways_to_ask_for_the_same_motion():
    c=Controller();c.step(20);start=c.backend.tcp(c.free_end)[:3,3].copy();q0=c.backend.q.copy()
    for _ in range(40):
        assert c.submit(EndTwist("gamepad",linear=(.02,0,0),duration_s=.1))
        c.step(50)
    while c.phase!="IDLE":c.step(50)
    # 20 mm/s asked for over four seconds: 80 mm along x and nowhere else.
    moved=c.backend.tcp(c.free_end)[:3,3]-start
    assert abs(moved[0]-.08)<.003 and abs(moved[1])<.003 and abs(moved[2])<.003
    assert not c.submit(EndTwist("gamepad",linear=(0,0,np.nan))).accepted
    while c.phase!="IDLE":c.step(50)
    q1=c.backend.q.copy();dq=np.zeros(7);dq[6]=np.deg2rad(2)
    assert c.submit(JointDelta("policy:test",dq))
    while c.phase!="IDLE":c.step(50)
    assert abs((c.backend.q-q1)[6]-np.deg2rad(2))<np.deg2rad(.3) and c.intent_source=="policy:test"
    assert not c.submit(JointTarget("panel",np.full(7,9.)))
    assert not np.allclose(q0,c.backend.q)


def test_planned_motion_goes_in_the_same_way():
    c=Controller();c.step(20)
    target=c.demo_target(0);result=c.plan_target(target)
    assert result.success
    assert c.submit(Trajectory("route",result)) and c.phase=="MOVING" and c.intent_source=="route"
    assert not c.submit(Trajectory("panel",result))          # already moving
