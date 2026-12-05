"""Carrying a skill out.

The runner holds the skill being carried out and the skills it has called,
innermost last. It gives each body what it asked for and takes it on to its
next step. Motions are not planned here: the runner says what is wanted
(``request``), whoever drives it has the plan made, in the planner process of
the window or on the spot, and hands it back (``accept``, or ``reject`` if
none could be made). ``update`` is called as the simulation goes on.

A skill that fails is dealt with as its caller laid down: tried again, a
recovery carried out, passed over, or the failure handed up. One that nobody
deals with stops the whole.
"""
from __future__ import annotations

from ..intent import Refused,Resume,Trajectory
from .base import Call,Dwell,Failed,Gate,Move,Ready,Record,SKIPPED,Settle,Wait


class Frame:
    """One skill being carried out: how it was called, where its body stands, and which attempt this is."""
    __slots__=("call","body","attempt","last","origin")

    def __init__(self,call,body,attempt=0,last=False,origin=None):
        self.call=call;self.body=body;self.attempt=attempt
        # No further attempt or recovery follows this one.
        self.last=last
        # For a recovery: the call it is made for, the attempts that call has had, and why it failed.
        self.origin=origin


def _body(skill,c):
    try:
        skill.ready(c)
        return (yield from skill.run(c))
    finally:
        if hasattr(skill,"close"):skill.close()


class Runner:
    # How long a held robot is given to become commandable again before a retry, and how often that is asked.
    REGAIN_S=30.
    REGAIN_EVERY_S=.5
    #: Set by a runner that follows a route other than the scene's own.
    route_override=None

    def __init__(self,controller,skill=None):
        self.controller=controller;self.skill=skill
        self.active=False;self.paused=False;self.stage="stopped"
        self.job=None;self.completed_legs=[];self.failure=None
        # Stepping: run until the next interruptible point, then wait there without pausing the simulation.
        self.single=False;self.waiting=False
        self._stack=[];self._pending=None;self._wait=None;self._switch=None
        # The gate the work is stopped at, waiting to be approved: {"name", "summary"}.
        self.gate=None

    @property
    def source(self):
        """Who the motion in hand is asked for by: the innermost skill."""
        return self._stack[-1].call.skill.source if self._stack else "skill"

    @property
    def skills(self):
        """The skills being carried out, outermost first."""
        return [frame.call.skill for frame in self._stack]

    def status(self):
        """Where the work stands, for a status line: the skills in hand, outermost first, and the stage."""
        if not self._stack:return {"complete":"任务完成","failed":"任务未完成","stopped":"任务待启动"}.get(self.stage,self.stage)
        stage="待下一步" if self.waiting else self.stage
        return " › ".join(skill.describe() for skill in self.skills)+" · "+stage

    def start(self,skill=None):
        if skill is not None:self.skill=skill
        if self.skill is None:raise Refused("没有要执行的技能")
        c=self.controller
        c.require_idle();self.skill.ready(c)
        self._close()
        self.active=True;self.paused=False;self.single=False;self.waiting=False;self.failure=None;self.job=None;self.completed_legs=[]
        self.stage="request"
        c.event("task_started",scene_id=c.scene.id,**self.skill.request())
        self._enter(Call(self.skill))

    def stop(self):
        self._close();self.active=False;self.paused=False;self.single=False;self.waiting=False;self.stage="stopped";self.job=None

    def step(self):
        """Run to the next interruptible point and wait there without pausing the simulation."""
        if not self.active or self.gate:return
        self.single=True
        if self.waiting or self.paused:
            self.waiting=False;self.paused=False
            self.controller.event("task_resumed",stage=self.stage,single=True)

    def resume(self):
        """Carry on continuously from a single-step wait or a pause."""
        if not self.active or self.gate:return
        self.single=False
        if self.waiting or self.paused:
            self.waiting=False;self.paused=False
            self.controller.event("task_resumed",stage=self.stage)

    def approve(self,name):
        """Let the work on past the gate it is stopped at. Refused unless it is stopped at the gate of this name."""
        if not self.active or self.gate is None or self.gate["name"]!=name:
            raise Refused(f"没有在栅格 {name} 处等待批准"+(f"，当前停在栅格 {self.gate['name']}" if self.active and self.gate else ""))
        self.controller.event("gate_approved",name=name)
        self.gate=None;self.waiting=False;self._resume()

    def toggle_pause(self):
        if not self.active:return
        self.paused=not self.paused;self.single=False
        self.controller.event("task_paused" if self.paused else "task_resumed",stage=self.stage)

    def switch(self,skill):
        """Give the skill in hand up at its next interruptible point and carry this one out instead."""
        if not self.active:raise Refused("没有正在执行的技能")
        self._switch=skill
        if self.stage=="request":self._exchange()

    @property
    def needs_plan(self):
        """At an interruptible point, with the next step waiting to be asked for."""
        return self.active and not self.paused and not self.waiting and self.stage=="request"

    def request(self):
        """Go on from the interruptible point. Returns the motion to be planned, or None if the next step needs none."""
        if not self.needs_plan:return None
        if self._pending is None:self._resume(through=True)
        move=self._pending
        if move is None or not self.active:return None
        c=self.controller;self._pending=None
        self.job={"kind":move.kind,"target":move.target,"support":c.support,**move.details}
        c.set_target(move.target);self.stage="planning"
        return self.job

    def solve(self,cancel=None):
        """Plan the motion asked for, on the spot. A window has it planned in its planner process instead."""
        c=self.controller
        return c.plan_restore(cancel=cancel) if self.job["kind"]=="restore" else c.plan_target(cancel=cancel,lock=self.job.get("lock"),line=self.job.get("line",False),onward=self.job.get("onward"),pace=self.job.get("pace",1.))

    def accept(self,result,execute=None):
        if not self.active or self.stage!="planning":raise Refused("路线请求已失效")
        if not result.success:self.reject(result.message);return
        if execute is None:self.controller.submit(Trajectory(self.source,result,guard=self.job.get("guard"))).require()
        else:execute(result)
        self.stage="moving";self._wait=("moving",)

    def reject(self,message):
        """The motion asked for could not be planned or started. The skill in hand fails, and what was laid down for that follows."""
        if not self.active:return
        self._wait=None;self._pending=None
        self._resume(error=Failed(str(message)))

    def fail(self,message):
        """Give the whole up."""
        self._close();self.failure=str(message);self.active=False;self.paused=False;self.single=False;self.waiting=False;self.stage="failed"
        self.controller.message="场景任务停止："+self.failure
        self.controller.event("task_failed",message=self.failure)

    def update(self):
        if not self.active or self.paused or self.waiting:return
        ready=self.needs_plan;self._advance()
        if self.single and self.needs_plan and not ready:
            self.single=False;self.waiting=True
            self.controller.event("task_stepped",stage=self.stage)

    def run(self,steps=25,until=None,sim_s=3600.,each=None):
        """Carry the skill out with plans made on the spot, to its end or until a condition holds. For tests, tools and batch runs.

        ``each`` is called after every stretch of simulation, for whoever is watching or recording.
        """
        c=self.controller;deadline=c.time+sim_s
        while self.active and not self.paused and not self.waiting and not (until and until()):
            if c.time>deadline:self.fail(f"超过 {sim_s:.0f} 秒仿真时间预算");break
            if self.needs_plan and self.request():
                try:self.accept(self.solve())
                except Refused as refusal:self.reject(refusal)
            if not self.active:break
            c.step(steps);self.update()
            if each is not None:each()
        return self.failure is None

    def _close(self):
        for frame in reversed(self._stack):
            frame.body.close()
            if hasattr(frame.call.skill,"close"):frame.call.skill.close()
        self._stack=[];self._pending=None;self._wait=None;self._switch=None;self.gate=None

    def _enter(self,call,attempt=0,last=False,origin=None):
        c=self.controller
        self._stack.append(Frame(call,_body(call.skill,c),attempt,last,origin))
        c.event("skill_started",**call.skill.request(),depth=len(self._stack),attempt=attempt,recovery=origin is not None)

    def _exchange(self):
        skill=self._switch;c=self.controller
        c.event("skill_switched",given_up=self.skill.name,**skill.request())
        self._close();self.skill=skill;self.stage="request";self._enter(Call(skill))

    def _advance(self):
        c=self.controller;wait=self._wait
        if wait and wait[0]=="regain":
            _,deadline,asked,failure,after=wait
            if c.phase=="HELD" and c.time>=asked:
                verdict=c.submit(Resume(self.source))
                if not verdict and c.time>=deadline:
                    self._wait=None;self._resume(error=Failed(f"{failure}；未能恢复：{verdict.reason}"));return
                self._wait=("regain",deadline,c.time+self.REGAIN_EVERY_S,failure,after)
            if c.phase!="HELD":
                self._wait=None;self._resume(*after())
            return
        if c.phase=="HELD":
            self._wait=None;self._pending=None;self._resume(error=Failed(c.message));return
        if not wait:return
        if wait[0]=="moving" and c.phase=="IDLE" and c.last_execution:
            leg={"kind":self.job["kind"],"anchor_id":self.job.get("anchor_id"),"support":self.job["support"],**c.last_execution}
            self.completed_legs.append(leg);self._wait=None;self._resume(leg)
        elif wait[0]=="settle" and c.phase=="IDLE":self._wait=None;self._resume()
        elif wait[0]=="dwell" and c.time>=wait[1]:self._wait=None;self._resume()
        elif wait[0]=="until":
            if wait[1](c):self._wait=None;self._resume(True)
            elif c.time>=wait[2]:self._wait=None;self._resume(False)

    def _resume(self,value=None,error=None,through=False):
        """Take the innermost body on to its next step, and on from there, until something has to be waited for."""
        c=self.controller
        while self.active:
            if not self._stack:
                if error is not None:self.fail(error)
                else:
                    self.active=False;self.paused=False;self.single=False;self.waiting=False;self.stage="complete"
                    c.event("task_completed",skill=self.skill.name,legs=len(self.completed_legs))
                return
            frame=self._stack[-1];step=result=failure=None;ended=False
            try:
                step=frame.body.throw(error) if error is not None else frame.body.send(value)
            except StopIteration as done:
                ended=True
                try:frame.call.skill.achieved(c);result=done.value
                except (Failed,ValueError) as unmet:failure=unmet
            except (Failed,ValueError) as raised:
                ended=True;failure=raised
            value=error=None
            if ended:
                self._stack.pop()
                outcome=self._completed(frame,result) if failure is None else self._failed(frame,str(failure))
                if outcome is None:return
                value,error=outcome
            elif isinstance(step,(Ready,Move)):
                if self._switch is not None:self._exchange();continue
                if isinstance(step,Move):self._pending=step
                elif through:continue
                self.stage="request";return
            elif isinstance(step,Settle):
                self._wait=("settle",);self.stage=step.label;return
            elif isinstance(step,Dwell):
                self._wait=("dwell",c.time+step.seconds);self.stage=step.label;return
            elif isinstance(step,Wait):
                self._wait=("until",step.check,c.time+step.timeout_s);self.stage=step.label;return
            elif isinstance(step,Gate):
                self.gate={"name":step.name,"summary":step.summary};self.waiting=True;self.stage="gate"
                c.event("gate_reached",**self.gate);return
            elif isinstance(step,Record):
                self.job={key:step.leg[key] for key in ("kind","anchor_id","support") if key in step.leg};self.completed_legs.append(step.leg)
            elif isinstance(step,Call):
                self._enter(step)
            else:
                error=Failed(f"技能 {frame.call.skill.name} 给出了无法识别的步骤：{step!r}")

    def _completed(self,frame,result):
        c=self.controller;origin=frame.origin
        c.event("skill_completed",skill=frame.call.skill.name,depth=len(self._stack)+1,attempt=frame.attempt,recovery=origin is not None)
        if origin is None:return result,None
        # A recovery came off: what was laid down to follow it.
        call,attempt,failure=origin
        if call.then=="retry":
            self._enter(call,attempt+1,last=True);return None,None
        if call.then=="skip":return self._skip(call,failure)
        return None,Failed(failure)

    def _failed(self,frame,failure):
        c=self.controller;call=frame.call
        frame.body.close()
        c.event("skill_failed",skill=call.skill.name,reason=failure,depth=len(self._stack)+1,attempt=frame.attempt,recovery=frame.origin is not None)
        if frame.origin is not None:return None,Failed(f"{frame.origin[2]}；处置流程未完成：{failure}")
        if not frame.last:
            if frame.attempt<call.retries:
                def again():
                    c.event("skill_retry",skill=call.skill.name,attempt=frame.attempt+1,reason=failure)
                    self._enter(call,frame.attempt+1);return None,None
                return self._regain(failure,again)
            if call.recovery is not None:
                def recover():
                    self._enter(Call(call.recovery),origin=(call,frame.attempt,failure));return None,None
                return self._regain(failure,recover)
            if call.then=="skip":return self._regain(failure,lambda:self._skip(call,failure))
        return None,Failed(failure)

    def _skip(self,call,failure):
        self.controller.event("skill_skipped",skill=call.skill.name,reason=failure)
        return SKIPPED,None

    def _regain(self,failure,after):
        """Go on once the robot can be commanded again. A held robot is asked to resume until it does or the time allowed runs out."""
        c=self.controller
        if c.phase!="HELD":return after()
        self._wait=("regain",c.time+self.REGAIN_S,c.time,failure,after);self.stage="recovering"
        return None
