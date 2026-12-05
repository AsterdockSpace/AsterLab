"""A free-floating host: what the arm does to it, planning that spares it, and turning it back."""
import numpy as np
import pytest

from wormlab.config import ROOT
from wormlab.controller import Controller,Refused
from wormlab.kinematics import rotation_vector
from wormlab.reaction import Reaction
from wormlab.routes import RouteRunner
from wormlab.scenarios import load_scene
from wormlab.scene import Physics


def orbiting(scene="01_ground.json"):
    c=Controller(scene=load_scene(ROOT/"scenes"/scene));c.set_speed_limit(30)
    c.set_environment(microgravity=True,gravity_m_s2=9.81,floating_base=True,host_mass_kg=500)
    return c


def drive(c,runner,until):
    for _ in range(40000):
        if until():return
        if runner.needs_plan:
            job=runner.request()
            if job:runner.accept(c.plan_restore() if job["kind"]=="restore" else c.plan_target())
        c.step(25);runner.update()
    raise AssertionError("任务没有在预算内结束")


def host_turn(c):
    return float(np.linalg.norm(rotation_vector(c.physics.host_pose()[:3,:3])))


def test_the_host_turns_as_the_plan_says_it_will():
    c=orbiting();runner=RouteRunner(c,loop=False);runner.start()
    drive(c,runner,lambda:runner.index==2)
    moves=[e for e in c.events if e["kind"]=="execution_completed"]
    assert len(moves)==2
    for move in moves:
        planned=np.asarray(move["planned_host_turn_rad"]);actual=np.asarray(move["host_turn_rad"])
        assert np.linalg.norm(actual)>np.deg2rad(.05)
        np.testing.assert_allclose(actual,planned,atol=np.deg2rad(.01))


def test_a_floating_host_is_spared_by_the_choice_of_posture():
    floating=orbiting();fixed=Controller(scene=floating.scene);fixed.set_speed_limit(30)
    turns=[]
    for c in (fixed,floating):
        # The second step of the walk swings the whole arm over to the next anchor.
        runner=RouteRunner(c,loop=False);runner.start();drive(c,runner,lambda:runner.index==1 and runner.stage=="request")
        station=c.scene.anchor(c.scene.route[1]);c.select_anchor(station.id);c.set_target(station.mate(c.free_end))
        result=c.plan_target();assert result.success
        reaction=Reaction(Physics(c.config,c.scene,collision_only=True),c.support,c.anchor,500)
        turns.append(float(np.linalg.norm(reaction.drift(result.trajectory.points))))
        assert ("host_turn_rad" in result.diagnostics["motion"])==(c is floating)
    assert turns[1]<.8*turns[0],np.rad2deg(turns)


def test_restoring_turns_the_host_back_and_leaves_the_arm_where_it_was():
    c=orbiting();runner=RouteRunner(c,loop=False);runner.start()
    drive(c,runner,lambda:runner.index==2 and runner.stage=="request")
    runner.stop();before=host_turn(c);q=c.physics.q.copy();support=c.support
    assert before>np.deg2rad(.5)
    runner=RouteRunner(c,loop=False,restore=True);runner.start()
    drive(c,runner,lambda:not runner.active)
    assert runner.failure is None and runner.stage=="complete" and 0<runner.loops<RouteRunner.RESTORE_LOOPS
    assert host_turn(c)<RouteRunner.RESTORED_RAD
    assert c.support==support and c.phase=="IDLE"
    # The free end still sat in the anchor it had left: it was pulled straight out first, and the loops closed from there.
    seat=c.physics.kin.free_pose(q,support,c.anchor);rest=c.physics.tcp(c.free_end)
    np.testing.assert_allclose(rest[:3,3]-seat[:3,3],.08*seat[:3,2]*(1 if c.free_end=="A" else -1),atol=.001)
    restored=[event for event in c.events if event["kind"]=="host_restored"]
    assert len(restored)==1 and restored[0]["restored"] and c.events[-1]["kind"]=="task_completed"


def test_restoring_needs_a_floating_host():
    c=Controller(scene=load_scene(ROOT/"scenes"/"01_ground.json"))
    with pytest.raises(Refused):RouteRunner(c,loop=False,restore=True).start()
    with pytest.raises(Refused):c.plan_restore()


def test_posture_weights_choose_between_the_smooth_and_the_sparing_solution():
    from wormlab.posture import MODES,Weights
    c=orbiting();runner=RouteRunner(c,loop=False);runner.start();drive(c,runner,lambda:runner.index==1 and runner.stage=="request")
    station=c.scene.anchor(c.scene.route[1]);c.select_anchor(station.id);c.set_target(station.mate(c.free_end))
    def planned(weights):
        c.set_posture_weights(weights);result=c.plan_target();assert result.success
        return float(np.linalg.norm(result.diagnostics["motion"]["host_turn_rad"])),float(np.max(np.abs(result.ik.q[[2,4]])))
    sparing=planned(MODES["少扰动"]);smooth=planned(MODES["平稳"])
    assert sparing[0]<.8*smooth[0] and smooth[1]<np.deg2rad(20)<sparing[1]
    # Each axis of the host is weighed on its own: this step turns it about Y, so sparing X and Z alone changes nothing.
    others=planned(Weights(disturb=(1e5,0,1e5)));pitch=planned(Weights(disturb=(0,1e5,0)))
    assert others[0]==pytest.approx(smooth[0],rel=.02) and others[1]<np.deg2rad(20)
    assert pitch[0]==pytest.approx(sparing[0],rel=.05) and pitch[1]>np.deg2rad(20)
    assert c.events[-1]["kind"]=="posture_weights_changed" and c.events[-1]["disturb"]==(0,1e5,0)
    with pytest.raises(ValueError):Weights(twist=-1)
    with pytest.raises(ValueError):Weights(disturb=(1,2))


def test_posture_configurations_are_saved_by_name_and_local_settings_stay_local(tmp_path):
    from wormlab.posture import MODES,Weights
    from wormlab.settings import LocalState,posture_modes,save_posture
    folder=tmp_path/"postures";weights=Weights(twist=8,disturb=(0,2e5,0))
    path=save_posture(" 俯仰优先 ",weights,folder)
    assert path.name=="俯仰优先.json" and list(posture_modes(folder))==[*MODES,"俯仰优先"] and posture_modes(folder)["俯仰优先"]==weights
    save_posture("俯仰优先",Weights(twist=9),folder);assert posture_modes(folder)["俯仰优先"].twist==9
    for name in ("","平稳","自定义","a/b","..","x"*41):
        with pytest.raises(ValueError):save_posture(name,weights,folder)
    local=LocalState(tmp_path/"local"/"settings.json");assert local.default_posture is None and local.archive is None
    local.default_posture="俯仰优先";local.archive={"values":{"playback_rate":5.0}};local.save()
    again=LocalState(local.path);assert again.default_posture=="俯仰优先" and again.archive=={"values":{"playback_rate":5.0}}


def test_a_host_already_turned_is_turned_back_by_the_choice_of_posture():
    from wormlab.planning import plan
    c=orbiting();runner=RouteRunner(c,loop=False);runner.start();drive(c,runner,lambda:runner.index==1 and runner.stage=="request")
    target=c.scene.anchor(c.scene.route[1]).mate(c.free_end)
    def turn(offset):
        result=plan(c.config,c.physics.q,target,c.support,c.anchor,scene=c.scene,host_mass_kg=500,host_offset=offset)
        assert result.success
        return np.asarray(result.diagnostics["motion"]["host_turn_rad"])
    # This step turns the host about -Y. Standing turned +2° about Y it is welcome in full; standing -2° it is kept small.
    ahead,behind=np.deg2rad([0,2,0]),np.deg2rad([0,-2,0])
    welcome,spared=turn(ahead),turn(behind)
    assert welcome[1]<spared[1]<0
    assert np.linalg.norm(ahead+welcome)<np.linalg.norm(ahead+spared) and np.linalg.norm(behind+spared)<np.linalg.norm(behind+welcome)
