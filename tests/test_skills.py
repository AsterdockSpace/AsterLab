import json
from pathlib import Path

import pytest

from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.intent import Refused,Stop
from wormlab.scenarios import load_scene
from wormlab.skills import Call,Dock,Failed,Move,Ready,Runner,SKILLS,Skill,Walk,catalogue,make
from wormlab.tasks import SCHEMA,Task,decompose,load_task


def ground():
    return Controller(scene=load_scene(ROOT/"scenes"/"01_ground.json"))


def kinds(c,kind):
    return [event for event in c.events if event["kind"]==kind]


def test_a_skill_is_asked_for_by_name_and_parameters():
    assert {"dock","walk","restore_host","take_board","show_board","demonstrate","task"}<=set(SKILLS)
    assert make("walk",{"to":"g2"}).request()=={"skill":"walk","params":{"to":"g2"}}
    with pytest.raises(Refused,match="未知的技能"):make("fly")
    with pytest.raises(Refused,match="没有参数"):make("dock",{"anchor":"g1","speed":2})
    listed={entry["skill"]:entry for entry in catalogue()}
    assert listed["dock"]["params"]=={"anchor":"要对接的锚点编号"} and listed["dock"]["contacts"]==["anchor"] and listed["dock"]["summary"]


def test_skills_reach_the_robot_only_through_the_controller():
    for path in [*(ROOT/"wormlab"/"skills").glob("*.py"),ROOT/"wormlab"/"tasks.py"]:
        text=path.read_text(encoding="utf-8")
        assert ".backend" not in text and ".physics" not in text and "mujoco" not in text,path.name


def test_a_skill_made_of_skills_runs_like_any_other():
    c=ground();runner=Runner(c,Walk(to="g2"))
    with pytest.raises(Refused):Runner(c,Walk(to="nowhere")).start()
    runner.start();assert runner.stage=="request" and runner.source=="skill:walk"
    assert runner.run() and runner.stage=="complete" and c.anchor_ids[c.support]=="g2" and c.phase=="IDLE"
    assert [leg["anchor_id"] for leg in runner.completed_legs]==["g1","g2"]
    started=kinds(c,"skill_started")
    assert [(event["skill"],event["depth"]) for event in started]==[("walk",1),("dock",2),("dock",2)]
    assert len(kinds(c,"skill_completed"))==3 and c.intent_source=="skill:dock"
    # Already standing there: nothing to do, and that counts as done.
    again=Runner(c,Walk(to="g2"));again.start();assert again.run() and not again.completed_legs


def test_an_outcome_that_is_not_what_the_skill_is_for_is_a_failure():
    class Elsewhere(Dock):
        name="elsewhere"
        def achieved(self,c):raise Failed("不在预期位置")
    c=ground();runner=Runner(c,Elsewhere(anchor="g1"));runner.start()
    assert not runner.run() and runner.stage=="failed" and runner.failure=="不在预期位置"
    assert c.anchor_ids[c.support]=="g1" and kinds(c,"task_failed")


def test_a_three_skill_task_recovers_from_an_injected_failure():
    c=Controller(scene=load_scene(ROOT/"scenes"/"03_transition.json"))
    task=Task(name="取回展示牌",steps=[{"skill":"walk","params":{"to":"t3"},"retries":1},{"skill":"show_board"},{"skill":"walk","params":{"to":"t0"}}])
    runner=Runner(c,task);runner.start()
    # Stop the robot in the middle of the second leg of the walk.
    runner.run(until=lambda:c.anchor_ids[c.support]=="t1" and c.phase=="MOVING" and c.motion.sweep>.1)
    assert runner.active and c.phase=="MOVING"
    c.submit(Stop("test","注入故障"));assert c.phase=="HELD"
    assert runner.run() and runner.stage=="complete",runner.failure
    assert task.outcomes==[{"step":0,"skill":"walk","outcome":"done"},{"step":1,"skill":"show_board","outcome":"done"},{"step":2,"skill":"walk","outcome":"done"}]
    retries=kinds(c,"skill_retry")
    assert len(retries)==1 and retries[0]["skill"]=="walk" and "注入故障" in retries[0]["reason"]
    # The walk went on from the anchor it had reached instead of starting over.
    walked=[leg["anchor_id"] for leg in runner.completed_legs if leg["kind"] in ("dock","handoff_existing")]
    assert walked[:3]==["t1","t2","t3"] and c.anchor_ids[c.support]=="t0"
    assert len(kinds(c,"prop_raised"))==1 and len(kinds(c,"prop_placed"))==1 and c.prop_held is None and c.phase=="IDLE"


def reject_first(runner,times=1):
    """Drive a runner, turning down the first plans it asks for."""
    c=runner.controller;left=times
    while runner.active:
        if runner.needs_plan and runner.request():
            if left:left-=1;runner.reject("注入规划失败")
            else:runner.accept(runner.solve())
        if not runner.active:break
        c.step(25);runner.update()


def test_what_follows_a_failure_is_what_the_task_laid_down():
    # A recovery, then one more attempt.
    c=ground();task=Task(steps=[{"skill":"walk","params":{"to":"g1"}},
                                {"skill":"walk","params":{"to":"g3"},"on_failure":{"steps":[{"skill":"walk","params":{"to":"g0"}}],"then":"retry"}}])
    runner=Runner(c,task);runner.start();runner.run(until=lambda:task.index==1)
    reject_first(runner)
    assert runner.stage=="complete" and c.anchor_ids[c.support]=="g3"
    recovery=[event for event in kinds(c,"skill_started") if event["recovery"]]
    assert len(recovery)==1 and recovery[0]["skill"]=="task" and [leg["anchor_id"] for leg in runner.completed_legs][:2]==["g1","g0"]
    # Passed over: the task goes on with the next step.
    c=ground();task=Task(steps=[{"skill":"walk","params":{"to":"g2"},"on_failure":{"then":"skip"}},{"skill":"walk","params":{"to":"g1"}}])
    runner=Runner(c,task);runner.start();reject_first(runner)
    assert runner.stage=="complete" and [o["outcome"] for o in task.outcomes]==["skipped","done"] and c.anchor_ids[c.support]=="g1" and kinds(c,"skill_skipped")
    # Nothing laid down: the task stops, with the reason.
    c=ground();runner=Runner(c,Task(steps=[{"skill":"walk","params":{"to":"g2"},"retries":1}]));runner.start();reject_first(runner,times=2)
    assert runner.stage=="failed" and runner.failure=="注入规划失败" and len(kinds(c,"skill_retry"))==1 and c.message=="场景任务停止：注入规划失败"


def test_a_handover_stopped_half_way_is_taken_up_again_once_the_lock_has_opened():
    c=ground();runner=Runner(c,Task(steps=[{"skill":"dock","params":{"anchor":"g1"},"retries":1}]));runner.start()
    runner.run(until=lambda:c.transfer_stage=="clamping" and c.snapshot()["clamp"]["B"]["travel_rad"]>.2)
    c.submit(Stop("test","注入故障"))
    c.step(25);runner.update()
    assert runner.active and runner.stage=="recovering" and c.phase=="HELD"
    assert runner.run() and c.anchor_ids[c.support]=="g1" and c.phase=="IDLE"
    assert c.snapshot()["clamp"]["A"]["state"]=="released"


def test_a_skill_is_exchanged_for_another_at_an_interruptible_point():
    c=ground();runner=Runner(c,Walk(to="g3"));runner.start()
    runner.run(until=lambda:c.phase=="MOVING")
    runner.switch(Walk(to="g0"));assert runner.skill.args=={"to":"g3"}
    assert runner.run() and c.anchor_ids[c.support]=="g0" and runner.skill.args=={"to":"g0"}
    switched=kinds(c,"skill_switched")
    assert len(switched)==1 and switched[0]["given_up"]=="walk"
    # The leg under way was finished first; the rest of the walk was not started.
    assert [leg["anchor_id"] for leg in runner.completed_legs]==["g1","g0"]


def test_a_body_can_deal_with_a_failure_itself():
    class Careful(Skill):
        name="careful"
        def run(self,c):
            try:yield Call(Walk(to="g2"))
            except Failed as failure:
                self.caught=str(failure);yield Ready()
                yield Call(Walk(to="g1"))
    c=ground();skill=Careful();runner=Runner(c,skill);runner.start();reject_first(runner)
    assert runner.stage=="complete" and skill.caught=="注入规划失败" and c.anchor_ids[c.support]=="g1"


def test_a_sentence_becomes_requests_for_skills():
    scene=load_scene(ROOT/"scenes"/"03_transition.json")
    assert decompose("走到 t3，然后展示展示牌，回到t0",scene)==[{"skill":"walk","params":{"to":"t3"}},{"skill":"show_board","params":{}},{"skill":"walk","params":{"to":"t0"}}]
    ground_scene=ground().scene
    assert decompose("前往地面3；对接 地面 2\n回正",ground_scene)==[{"skill":"walk","params":{"to":"g2"}},{"skill":"dock","params":{"anchor":"g1"}},{"skill":"restore_host","params":{}}]
    with pytest.raises(Refused,match="无法识别"):decompose("跳个舞",ground_scene)
    with pytest.raises(Refused):decompose("  ",ground_scene)


def test_a_task_is_checked_when_written_and_keeps_in_a_file(tmp_path):
    with pytest.raises(Refused,match="未知的技能"):Task(steps=[{"skill":"fly"}])
    with pytest.raises(Refused,match="retry、skip 或 stop"):Task(steps=[{"skill":"walk","params":{"to":"g1"},"on_failure":{"then":"again"}}])
    with pytest.raises(Refused,match="重试次数"):Task(steps=[{"skill":"walk","params":{"to":"g1"},"retries":-1}])
    with pytest.raises(Refused,match="无法识别的字段"):Task(steps=[{"skill":"walk","params":{"to":"g1"},"retry":1}])
    with pytest.raises(Refused,match="没有步骤"):Runner(ground(),Task()).start()
    task=Task(name="往返",steps=[{"skill":"walk","params":{"to":"g2"},"retries":2,"on_failure":{"steps":[{"skill":"walk","params":{"to":"g0"}}],"then":"skip"}},
                               {"skill":"task","params":{"name":"回程","steps":[{"skill":"walk","params":{"to":"g0"}}]}}])
    path=tmp_path/"task.json";task.save(path)
    data=json.loads(path.read_text(encoding="utf-8"));assert data["schema"]==SCHEMA
    assert load_task(path).to_dict()==task.to_dict()
    for example in sorted((ROOT/"tasks").glob("*.json")):assert load_task(example).steps,example.name
    c=ground();runner=Runner(c,load_task(path));runner.start()
    assert runner.run() and c.anchor_ids[c.support]=="g0" and len(runner.completed_legs)==4


def test_every_skill_says_in_a_line_what_it_needs_and_what_counts_as_done():
    from wormlab.skills import catalogue
    for entry in catalogue():
        assert entry["needs"] and entry["proves"] and entry["title"],entry["skill"]


def test_a_task_goes_through_its_steps_for_rounds_each_ending_where_it_began(tmp_path):
    import numpy as np
    for wrong in (0,21,"3",True):
        with pytest.raises(Refused,match="循环轮数"):Task(steps=[{"skill":"walk","params":{"to":"g1"}}],repeat=wrong)
    assert "repeat" in {entry["skill"]:entry for entry in catalogue()}["task"]["params"] and "reach" in SKILLS
    assert "repeat" not in Task(steps=[{"skill":"walk","params":{"to":"g1"}}],repeat=1).to_dict()
    c=ground();free=c.free_end
    here=np.asarray(c.snapshot()[f"tcp_{free}_world"]);there=here.copy();there[:3,3]+=[0.,.06,-.05]
    # A step may itself be a task gone through for rounds: out and back twice, then out once more and back.
    task=Task(name="往复",repeat=2,steps=[{"skill":"task","params":{"steps":[{"skill":"reach","params":{"pose":there.tolist()}},{"skill":"reach","params":{"pose":here.tolist()}}],"repeat":2}}])
    path=tmp_path/"loop.json";task.save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["repeat"]==2 and load_task(path).to_dict()==task.to_dict()
    runner=Runner(c,task);runner.start()
    assert runner.run() and [leg["kind"] for leg in runner.completed_legs]==["reach"]*8 and (task.cycle,task.repeat)==(1,2)
    assert [(entry["cycle"],entry["step"]) for entry in task.outcomes]==[(0,0),(1,0)] and len(kinds(c,"task_cycle_completed"))==1+2
    assert task.describe().endswith("第 2/2 轮")
    # Already where it is sent, the end does not move.
    again=Runner(c,make("reach",{"pose":here.tolist()}));again.start()
    assert again.run() and not again.completed_legs and kinds(c,"reached")[-1]["position_error_m"]<.005
    # A round that does not end where it began is not followed by another.
    walk=Runner(c,Task(steps=[{"skill":"walk","params":{"to":"g1"}}],repeat=2));walk.start()
    assert not walk.run() and "第 1 轮结束时的状态与开始时不同" in walk.failure and "支撑锚点 应为 g0，实为 g1" in walk.failure
