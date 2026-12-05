"""What a skill is, and what its body may ask for.

A skill is one thing the robot can be asked to do: dock to an anchor, walk a
route, pick the board up. It declares its parameters and what it may touch,
says when it can start, does its work, and says whether the work came off.

Its work is written as a generator. Each ``yield`` asks the runner for one
thing and waits for it: a planned move, the controller coming to rest, a
pause, another skill. In between the body reads the controller's state and
submits intents. It has no other way to the robot, so a skill that runs in
simulation runs the same on any backend.

A skill built out of others is a skill like any other.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from typing import Any

from ..intent import Refused


class Failed(Exception):
    """A step did not come off: no plan was found, the motion was held, the outcome was not what the skill is for."""


#: What a parent receives from a called skill that failed and was passed over.
SKIPPED=object()


@dataclass
class Ready:
    """An interruptible point with no motion asked for: the skill can be paused, stepped or exchanged for another here."""


@dataclass
class Move:
    """Plan a motion of the free end to ``target`` and carry it out. Also an interruptible point, before it starts.

    The body receives the record of the motion as it was measured.
    """
    kind: str
    target: Any
    details: dict = field(default_factory=dict)


@dataclass
class Settle:
    """Wait for the controller to finish what it was asked and come back to rest."""
    label: str = "transfer"


@dataclass
class Dwell:
    """Stay as it is for a while, in simulated seconds."""
    seconds: float
    label: str = "display"


@dataclass
class Wait:
    """Wait for something outside the robot: until ``check``, called with the controller, holds, or the time allowed runs out.

    The body receives whether it came to hold.
    """
    check: Any
    timeout_s: float
    label: str = "waiting"


@dataclass
class Gate:
    """Stop here, at rest, until whoever answers for the robot approves going on by this gate's name. Nothing but that approval passes it."""
    name: str
    summary: str = ""


@dataclass
class Record:
    """Note a step that was completed without a motion, beside the motions carried out."""
    leg: dict


@dataclass
class Call:
    """Carry out another skill and receive what it returns.

    If it fails it is tried again up to ``retries`` times, from where it
    stopped. After that ``recovery``, another skill, is carried out if one is
    given, and ``then`` says what follows: "retry" once more, "skip" and go
    on, or "stop" and fail in turn. With no recovery, "skip" passes straight
    over it. A failure that is not dealt with is raised in the calling body
    as ``Failed``.
    """
    skill: "Skill"
    retries: int = 0
    recovery: "Skill | None" = None
    then: str = "stop"

    def __post_init__(self):
        if self.then not in ("retry","skip","stop"):raise Refused("失败后的去向须为 retry、skip 或 stop")
        if not isinstance(self.retries,int) or isinstance(self.retries,bool) or not 0<=self.retries<=10:raise Refused("重试次数须为 0 到 10 的整数")


class Skill:
    #: The name it is asked for by, and what it is called on screen.
    name=""
    title=""
    #: In a line each, for whoever is choosing: what has to be so for it to start, and what counts as its having been done.
    #: ``ready`` and ``achieved`` are what decides; these say the same in words.
    needs=""
    proves=""
    #: Its parameters: name → what it means. Asking with any other is refused.
    params={}
    #: What it may come into contact with while it works. Declared here; not yet used to relax collision checking.
    contacts=()

    def __init__(self,**params):
        unknown=set(params)-set(self.params)
        if unknown:raise Refused(f"技能 {self.name} 没有参数："+"、".join(sorted(unknown)))
        self.args={key:value for key,value in params.items() if value is not None}

    @property
    def source(self):
        """Who the intents it submits come from."""
        return "skill:"+self.name

    def request(self):
        """The skill as it is asked for: its name and parameters, as plain data."""
        return {"skill":self.name,"params":dict(self.args)}

    def ready(self,c):
        """Refuse, with the reason, if it cannot start from the state the controller is in."""

    def run(self,c):
        """Do the work. A generator of the steps above; what it returns goes to whoever called it."""
        return
        yield

    def achieved(self,c):
        """Raise ``Failed``, with the reason, if the work is done and the outcome is not what the skill is for."""

    def describe(self):
        return self.title


SKILLS={}


def skill(cls):
    """Enter a skill in the catalogue under its name."""
    if not cls.name or cls.name in SKILLS:raise ValueError("技能名称缺失或重复："+repr(cls.name))
    SKILLS[cls.name]=cls
    return cls


def make(name,params=None):
    """A skill from a request for it: a name and parameters. This is all a task, a rule or a model can say."""
    if name not in SKILLS:raise Refused("未知的技能："+str(name))
    if params is not None and not isinstance(params,dict):raise Refused(f"技能 {name} 的参数须为键值表")
    return SKILLS[name](**(params or {}))


def catalogue():
    """Every skill that can be asked for, with its parameters and what it may touch."""
    return [{"skill":name,"title":cls.title,"params":dict(cls.params),"needs":cls.needs,"proves":cls.proves,"contacts":list(cls.contacts),"summary":(cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""} for name,cls in SKILLS.items()]
