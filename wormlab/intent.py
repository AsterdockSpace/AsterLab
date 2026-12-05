"""Requests made of the controller, the same whoever makes them.

A key press, a dragged handle, a gamepad stick, a planned route, a skill and a
learned policy all ask for the same few things. Each asks by submitting an
intent, and each gets back a verdict: taken up, or refused and why. None of
them has another way in, so none of them goes round the checks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class Refused(ValueError):
    pass


@dataclass(frozen=True, eq=False)
class Intent:
    #: Who asks: "keyboard", "mouse", "panel", "gamepad", "spacemouse", "screen", "teleop", "planner", "skill:<name>", "policy:<name>".
    source: str
    #: Whether what is asked for goes on from one request to the next, as a hand-driven target does.
    continuous = False


@dataclass(frozen=True, eq=False)
class EndPose(Intent):
    """Lead the free end towards a pose in the scene frame, following as it is moved.

    ``led`` says a hand is leading: the pose asked for may be far ahead of
    the end, and the controller takes it up only as far ahead as the end can
    keep up with. Whoever asks reads the target the controller has taken up
    and shows that; it keeps none of its own.
    """
    pose: Any = None
    orientation: bool = True
    led: bool = False
    #: When the end is to be there, s from now, for one of a run of poses each asked for as the last is reached:
    #: the end goes at the even pace that gets it there by then and does not slow to a stop in between.
    #: Left out, it comes to rest at the pose.
    within_s: float | None = None
    #: Optional 6D contact compliance and force limit while jogging in the contact funnel.
    guard: Any = None
    #: Optional joint index (0..6) kept fixed during backface workpart insertion/extraction.
    lock: int | None = None
    continuous = True


@dataclass(frozen=True, eq=False)
class EndTwist(Intent):
    """Lead the free end at a velocity for a short while: m/s and rad/s in the scene frame."""
    linear: Any = (0., 0., 0.)
    angular: Any = (0., 0., 0.)
    duration_s: float = .1
    orientation: bool = True
    continuous = True


@dataclass(frozen=True, eq=False)
class JointTarget(Intent):
    """Turn the seven joints towards these angles, rad."""
    q: Any = None
    continuous = True


@dataclass(frozen=True, eq=False)
class JointDelta(Intent):
    """Turn the seven joints by these angles from where they are heading, rad."""
    dq: Any = None
    continuous = True


@dataclass(frozen=True, eq=False)
class Trajectory(Intent):
    """Carry out a planned motion. ``checked`` says its path was already checked again against the scene.

    ``guard`` makes a straight move one that feels its way: it yields
    sideways to the force of contact on the work part, stops where the force
    against it reaches ``stop_force_n``, and is given up if the force passes
    ``abort_force_n``. ``comply_n_s_per_m`` is how hard it is to push
    sideways, ``comply_limit_m`` how far it may be pushed.
    """
    plan: Any = None
    checked: bool = False
    guard: Any = None


@dataclass(frozen=True, eq=False)
class Transfer(Intent):
    """Clamp the free end to an anchor and hand the support over to it."""
    anchor_id: str | None = None


@dataclass(frozen=True, eq=False)
class Survey(Intent):
    """Clamp the free end where a person has seated it, on an anchor known only from a drawing, hand the support over to it, and take where the lock holds the end as where the anchor is."""
    anchor_id: str | None = None


@dataclass(frozen=True, eq=False)
class Grasp(Intent):
    """Take hold of the display board."""


@dataclass(frozen=True, eq=False)
class PutDown(Intent):
    """Let go of the display board where it belongs."""


@dataclass(frozen=True, eq=False)
class ReleaseWing(Intent):
    """Let a stowed solar wing go, to unfold under its own spring."""
    wing: str | None = None


@dataclass(frozen=True, eq=False)
class Grip(Intent):
    """Close the free end's gripper on the handle of an object it stands at, and carry the object once it is held."""
    object: str | None = None


@dataclass(frozen=True, eq=False)
class Ungrip(Intent):
    """Open the free end's gripper and let go of what it carries. ``slot`` seats it in a slot it has been brought to."""
    slot: str | None = None


@dataclass(frozen=True, eq=False)
class TakeTool(Intent):
    """Couple the work part kept in a holder to the free end, which stands at it."""
    holder: str | None = None


@dataclass(frozen=True, eq=False)
class StowTool(Intent):
    """Leave the free end's work part in a holder, which the end stands at."""
    holder: str | None = None


@dataclass(frozen=True, eq=False)
class Stop(Intent):
    """Brake and hold."""
    reason: str = "用户停止"


@dataclass(frozen=True, eq=False)
class Resume(Intent):
    """Leave the hold."""


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    reason: str = ""
    #: A rule turned the request down, as against it being asked properly and found out of reach.
    refused: bool = False

    def __bool__(self):
        return self.accepted

    def require(self):
        """For a caller that cannot go on without it."""
        if not self.accepted:
            raise Refused(self.reason)
        return self
