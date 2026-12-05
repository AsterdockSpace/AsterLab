import numpy as np
import pytest
from wormlab.config import ROOT
from wormlab.controller import Controller,Refused
from wormlab.kinematics import Kinematics,pose_error
from wormlab.planning import DOCK_LINE_TOLERANCE_M
from wormlab.scenarios import load_scene

def controller(filename='01_ground.json'):
    return Controller(scene=load_scene(ROOT/'scenes'/filename))

@pytest.mark.parametrize('filename',['01_ground.json','02_wall.json','09_cylinder.json'])
def test_docking_reaches_80mm_prealign_and_follows_cartesian_line(filename):
    c=controller(filename);station=c.scene.anchor(c.scene.route[0]);c.select_anchor(station.id)
    result=c.plan_target();assert result.success,result.message
    d=result.diagnostics;assert d['standoff_m']==pytest.approx(.08)
    assert d['next_withdrawal_verified']
    hover=np.asarray(d['hover_world']);target=station.mate(c.free_end)
    np.testing.assert_allclose(hover[:3,3]-target[:3,3],station.pose[:3,2]*.08,atol=1e-12)
    kin=Kinematics(c.config);stage=d['stages'][-1]
    times=np.linspace(stage['start_s'],stage['end_s'],301)
    positions=[]
    for t in times:
        q,_=result.trajectory.sample(t);actual=kin.free_pose(q,c.support,c.anchor)
        pos=actual[:3,3]-target[:3,3];axial=float(np.dot(pos,station.pose[:3,2]))
        assert np.linalg.norm(pos-axial*station.pose[:3,2])<=DOCK_LINE_TOLERANCE_M
        assert pose_error(actual,target)[1]<np.deg2rad(.5)
        positions.append(axial)
    assert positions[0]==pytest.approx(.08,abs=.0003) and positions[-1]==pytest.approx(0,abs=.0003)
    assert np.max(np.diff(positions))<.0001
    assert not any(e['kind']=='support_transferred' for e in c.events)

def test_actual_docking_gate_and_release_keep_one_verified_support():
    c=controller()
    for anchor_id in ('g1','g2'):
        c.select_anchor(anchor_id);result=c.plan_target();assert result.success,result.message
        if anchor_id=='g2':assert result.diagnostics['stages'][0]['kind']=='withdrawal'
        c.execute(result)
        for _ in range(int((result.trajectory.duration+5)/.002)):
            c.step()
            if c.phase!='MOVING':break
        assert c.phase=='IDLE',c.message
        assert c.last_execution['prealigned']
        assert c.last_execution['max_lateral_error_m']<.0015
        assert sum(c.attached.values())==1
        c.request_transfer(anchor_id)
        while c.phase=='TRANSFER':c.step()
        assert sum(c.attached.values())==1
    assert len([e for e in c.events if e['kind']=='docking_prealigned'])==2

def test_docking_with_wrong_orientation_never_uses_unconstrained_motion():
    c=controller();c.select_anchor('g1');result=c.plan_target(orientation=False)
    assert not result.success and result.trajectory is None
    assert c.attached=={'A':True,'B':False}

def test_departure_and_contact_channels_fail_closed_if_prealignment_drifts():
    c=controller();c.select_anchor('g1');result=c.plan_target();assert result.success
    c.execute(result)
    # The independent feedback gate must refuse insertion even if a caller
    # tampers with the expected hover pose after producing a valid path.
    result.diagnostics['hover_world'][0][3]+=.02
    for _ in range(int((result.diagnostics['approach_start_s']+1)/.002)):
        c.step()
        if c.phase=='HELD':break
    assert c.phase=='HELD' and '预对准' in c.message
    assert c.attached=={'A':True,'B':False}
    assert not any(e['kind']=='docking_prealigned' for e in c.events)

def test_moving_an_anchor_invalidates_its_previously_planned_approach():
    c=controller();c.select_anchor('g1');result=c.plan_target();assert result.success
    pose=c.scene.anchor('g1').pose.copy();pose[0,3]+=.015;c.edit_anchor('g1',pose)
    with pytest.raises(Refused,match='锚点位置或朝向已经变化'):c.execute(result)
    assert c.phase=='IDLE' and c.attached=={'A':True,'B':False}
