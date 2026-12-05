"""Help with docking by hand.

Bringing the free end onto an anchor by hand is hard: it must stand within a
few millimetres and degrees of the anchor's axis all the way in, or the
safety checks stop it. With the assist on, a target driven by hand
is reshaped once it comes into the space above an anchor. The space is a
funnel: wide at the top, narrowing to a neck a fraction of a millimetre
wide that leads down into the anchor.

- The wall of the funnel is a floor the target cannot be pressed through.
  What the hand presses down against it carries the target in towards the
  axis instead, so pressing down brings the end onto the axis first and
  down second.
- In the neck the wall is hard: the target stays on the axis all the way
  down, and all the way up again when the end is lifted out.
- Inside the funnel, what the hand presses down also turns the target
  towards the mating attitude, round the way the end's roll joint has room
  for. It is not let below the alignment height until it has that
  attitude, and from there down it keeps it.
- Low down, what the hand presses down is scaled down, so the last of the
  way in is slow, and at the very end the target is the mating pose itself.
  The way out is not slowed: the end follows the target in a straight line.
- The target is not let down into the anchor until the end itself, which
  follows it, has come onto the axis, and in the neck it stays close ahead
  of the end: the end follows joint by joint, and the further behind it is
  the further it strays from the line between them.

Everything is done by what the hand presses down. A hand that moves level
or upwards above the neck is not touched, so the end can be swung out over
an anchor it has just left, or carried over one on the way to another.

The assist only reshapes what is asked for. What it gives is submitted like
any other target and passes the same checks.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation,Slerp

DEFAULTS={"capture_radius_m":.08,"capture_height_m":.25,"neck_height_m":.10,"neck_radius_m":.0008,"align_height_m":.12,"slow_height_m":.08,"slow_least":.15,"seat_height_m":.004,
          "gate_height_m":.06,"gate_across_m":.0012,"gate_angle_deg":1.2,"align_deg_per_m":400.,"aligned_deg":.2,"lead_m":.005}


def settings(config):
    """The shape of the funnel. Placeholders until operators have tried it."""
    return {**DEFAULTS,**{key:value for key,value in config.raw.get("assist",{}).items() if key in DEFAULTS}}


def funnel_radius(limits,height):
    """How far off the axis the target may be at a height above the mating pose."""
    if height<=limits["neck_height_m"]:return limits["neck_radius_m"]
    grow=(limits["capture_radius_m"]-limits["neck_radius_m"])/(limits["capture_height_m"]-limits["neck_height_m"])
    return limits["neck_radius_m"]+grow*(height-limits["neck_height_m"])


def captured(limits,pose,mate,axis):
    """Whether a pose of the free end is in the space above an anchor that the assist takes hold in; with its height and how far off the axis it is."""
    offset=pose[:3,3]-mate[:3,3];height=float(offset @ axis);across=float(np.linalg.norm(offset-height*axis))
    return (-limits["seat_height_m"]<=height<=limits["capture_height_m"] and across<=limits["capture_radius_m"]+1e-9),height,across


def wall_height(limits,across):
    """How high the wall of the funnel stands at a distance from the axis: the target is not let lower than this there."""
    if across<=limits["neck_radius_m"]+1e-9:return 0.
    grow=(limits["capture_radius_m"]-limits["neck_radius_m"])/(limits["capture_height_m"]-limits["neck_height_m"])
    return limits["neck_height_m"]+(across-limits["neck_radius_m"])/grow


def _way_round(error,room,margin=np.deg2rad(3)):
    """The way to turn about the roll joint's axis when the short way to the mating attitude runs the joint out of travel; none if the short way will do."""
    if room is None:return None
    about,least,most=room;spin=float(error @ about)
    if least+margin<=spin<=most-margin:return None
    other=spin-np.sign(spin)*2*np.pi
    return about*np.sign(other) if least+margin<=other<=most-margin else None


def shape(limits,target,current,mate,axis,end=None,room=None):
    """A hand-driven target reshaped for docking to one anchor.

    ``target`` is what the hand asks for, ``current`` where the target it is
    leading stood, ``mate`` the pose of the free end when docked and ``axis``
    the direction out of the anchor. ``end`` is where the free end itself is:
    the target is not let below the gate height until the end, which follows
    it, has come onto the axis. ``room`` is what is left of the end's roll
    joint: the axis it turns the end about and how far it can still turn
    against and along it. Returns the reshaped target.
    """
    shaped=target.copy();offset=target[:3,3]-mate[:3,3];height=float(offset @ axis);lateral=offset-height*axis;across=float(np.linalg.norm(lateral))
    asked=height
    was=current[:3,3]-mate[:3,3];before=float(was @ axis);beside=float(np.linalg.norm(was-before*axis));neck=limits["neck_radius_m"]

    def draw(limit):
        nonlocal lateral,across
        if across>limit:lateral=lateral*(limit/across);across=limit

    # The last of the way in is slow: what is pressed down is scaled down low in the funnel, so that the end is set down, not dropped.
    if before<limits["slow_height_m"] and height<before:
        height=before+(height-before)*max(before/limits["slow_height_m"],limits["slow_least"])
    if end is not None and height<limits["gate_height_m"]:
        # The end has to be on the axis before it goes down into the anchor. Until it is, the target waits at the gate.
        apart=end[:3,3]-mate[:3,3];off=float(np.linalg.norm(apart-(apart @ axis)*axis))
        angle=float(np.linalg.norm(Rotation.from_matrix(mate[:3,:3] @ end[:3,:3].T).as_rotvec()))
        if off>limits["gate_across_m"] or angle>np.deg2rad(limits["gate_angle_deg"]):height=max(height,min(before,limits["gate_height_m"]))
    if end is not None and height<limits["neck_height_m"]:
        # In the neck the target stays close ahead of the end, going down and coming up. One that comes to the neck before the end does waits at its mouth, and one that is already further down is not taken back up.
        reached=float((end[:3,3]-mate[:3,3]) @ axis);height=min(max(height,min(reached-limits["lead_m"],limits["neck_height_m"],before)),reached+limits["lead_m"])
    height=max(height,0.)
    # In the neck the wall is hard: a target that is in it stays on the axis, down and up.
    if before<limits["neck_height_m"] and beside<=neck+1e-9 and height<limits["neck_height_m"]:draw(neck)
    # The wall of the funnel is a floor. What is pressed down against it carries the target in towards the axis instead.
    floor=min(before,wall_height(limits,across))
    if height<floor:
        draw(max(across-(floor-height),0.));height=floor
    if across<=funnel_radius(limits,height)+1e-9:
        # Inside the funnel, what is pressed down turns the target towards the mating attitude; one that had it keeps it below the alignment height.
        level=limits["align_height_m"];done=np.deg2rad(limits["aligned_deg"])
        apart=Rotation.from_matrix(mate[:3,:3] @ target[:3,:3].T).as_rotvec();error=float(np.linalg.norm(apart))
        held=float(np.linalg.norm(Rotation.from_matrix(mate[:3,:3] @ current[:3,:3].T).as_rotvec()))<=done and before<=level+1e-9 and height<=level+1e-9
        turned=error if held else min(error,np.deg2rad(limits["align_deg_per_m"])*max(before-asked,0.))
        if turned>0:
            # The short way, unless that runs the roll joint out of travel: then round the other way.
            way=None if held else _way_round(apart,room)
            shaped[:3,:3]=Slerp([0,1],Rotation.from_matrix([target[:3,:3],mate[:3,:3]]))(turned/error).as_matrix() if way is None else Rotation.from_rotvec(way*turned).as_matrix() @ target[:3,:3]
        # It is not let below the alignment height until it has the mating attitude.
        if float(np.linalg.norm(Rotation.from_matrix(mate[:3,:3] @ shaped[:3,:3].T).as_rotvec()))>done:height=max(height,min(before,level))
    shaped[:3,3]=mate[:3,3]+height*axis+lateral
    # At the very end the target is the mating pose itself. Not on the way out: a hand that asks to rise is let rise.
    if height<=limits["seat_height_m"] and height<=before and across<=neck+1e-9:shaped=mate.copy()
    return shaped
