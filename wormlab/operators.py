"""A scripted operator, for trying hand control out without a hand.

It stands in for a person docking the free end with a gamepad while looking
at the end camera. Like a person it does not know exactly where the anchor
is: every half second it looks again, and what it sees is off by an amount
that is larger the further away the end is. It steers the target towards
what it last saw with a steady hand tremor and presses the dock button when
it thinks it is there. It moves the way a person walks the robot: lift the
end straight out of the anchor it stands in, carry it round the supporting
end until the arm points at the next anchor, turning it to face that anchor
on the way, bring it over the anchor, and lower it. Where turning the short
way would run a roll joint out of travel, which it reads off the joint
display, it turns the long way.

Where the anchor is, is by default where the scene has it. On a bench that
does not stand as it is drawn the operator is given its eyes instead
(``sight``): it steers for the anchor it sees, not the one in the drawing,
and it may press another button than the dock button (``press``).

This is a model for comparing ways of helping the operator and for
regression. It is not a measurement of what a person does.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .intent import EndTwist,Transfer
from .scenarios import FLIP_B

DEFAULTS={"sight_m":.003,"sight_per_m":.05,"sight_deg":2.,"tremor_m_s":.003,"tremor_deg_s":.5,"speed_m_s":.05,"turn_deg_s":15.,"hover_m":.15,"look_s":.5,"press_s":1.,"near_m":.003,"timeout_s":240.,
          "swing_from_deg":15.,"swing_to_deg":4.,"lift_m_s":.015,"lift_slow_m":.04}


def _bearing(centre,axis,start,goal):
    """The signed angle about an axis from one point to another, and how far the first is from the axis."""
    u=start-centre;u-=(u @ axis)*axis;v=goal-centre;v-=(v @ axis)*axis
    return float(np.arctan2(axis @ np.cross(u,v),u @ v)),float(np.linalg.norm(u)),float(np.linalg.norm(v))


def _fitting(angle,least,most,margin=np.deg2rad(3)):
    """An angle to turn through that the joint has room for: the short way if it fits, else the long way if that does."""
    other=angle-np.sign(angle)*2*np.pi
    return other if not least+margin<=angle<=most-margin and least+margin<=other<=most-margin else angle


def _swing(c,base,end,angle,facing,margin=np.deg2rad(3)):
    """Which way round the supporting end to carry the free end: the short way if both roll joints have room for it, else the long way.

    The supporting end's roll joint carries the arm round. The free end's
    turns it back to face the anchor: by ``facing``, what it is off by now,
    less what the swing turns it.
    """
    axis=base.pose[:3,2];about,least,most=c.roll_room(c.support);side=float(about @ axis)
    back,low,high=c.roll_room(end);level=float(back @ axis);spin=float(facing @ back)
    carried=lambda way:least+margin<=side*way<=most-margin
    faced=lambda way:abs(level)<.5 or low+margin<=spin-level*way<=high-margin
    ways=(angle,angle-np.sign(angle)*2*np.pi)
    return next((way for way in ways if carried(way) and faced(way)),next((way for way in ways if carried(way)),angle))


def dock_by_hand(c,anchor_id,seed=0,sight=None,press=None,**changes):
    """Have the scripted operator dock the free end to an anchor. Returns whether it docked, how long it took, and how often it pressed the dock button in vain.

    ``sight`` gives the pose of an anchor as the operator sees it standing, where that is not where the scene has it. ``press`` gives the request made once the end looks seated; the dock button by default.
    """
    skill={**DEFAULTS,**changes};rng=np.random.default_rng(seed);end=c.free_end
    stands=c.scene.anchor(anchor_id).pose if sight is None else np.asarray(sight(anchor_id),dtype=float)
    mate=stands.copy() if end=="A" else stands @ FLIP_B;axis=stands[:3,2];started=c.time;seen=None;looked=-1e9;pressed=-1e9;refused=0;blocked=0
    # The anchor the end stands in, if it stands in one, and the one the robot is held by.
    left=min(c.scene.anchors,key=lambda item:np.linalg.norm(item.mate(end)[:3,3]-c.target[:3,3]))
    if left.id==anchor_id or np.linalg.norm(left.mate(end)[:3,3]-c.target[:3,3])>.02:left=None
    base=c.scene.anchor(c.anchor_ids[c.support]);swinging=False;level=None
    while c.time-started<skill["timeout_s"]:
        height=float((c.target[:3,3]-mate[:3,3]) @ axis)
        if c.time-looked>=skill["look_s"]:
            # Look again: what is seen of the anchor is off, by more the further away the end is.
            spread=skill["sight_m"]+skill["sight_per_m"]*max(height,0.);side=rng.normal(0,spread,3);side-=(side @ axis)*axis
            seen=mate.copy();seen[:3,3]+=side;seen[:3,:3]=Rotation.from_rotvec(rng.normal(0,np.deg2rad(skill["sight_deg"]),3)).as_matrix() @ mate[:3,:3];looked=c.time
        offset=seen[:3,3]-c.target[:3,3];along=float(offset @ axis);across=offset-along*axis
        angle,arm,reach=_bearing(base.pose[:3,3],base.pose[:3,2],c.target[:3,3],seen[:3,3])
        swinging=arm>.05 and reach>.05 and abs(angle)>np.deg2rad(skill["swing_to_deg" if swinging else "swing_from_deg"])
        risen=0. if left is None else float((c.target[:3,3]-left.mate(end)[:3,3]) @ left.pose[:3,2])
        if risen>=skill["hover_m"]:left=None
        # Turned to face the anchor all the while, the way the end's roll joint has room for.
        facing=Rotation.from_matrix(seen[:3,:3] @ c.target[:3,:3].T).as_rotvec()
        about,least,most=c.roll_room(end);spin=float(facing @ about)
        turn=(facing+(_fitting(spin,least,most)-spin)*about)*2.;rate=float(np.linalg.norm(turn));limit=np.deg2rad(skill["turn_deg_s"])
        if rate>limit:turn*=limit/rate
        if left is not None:
            # Straight up out of the anchor it stands in, gently while still inside it.
            linear=left.pose[:3,2]*skill["lift_m_s" if risen<skill["lift_slow_m"] else "speed_m_s"];turn=np.zeros(3)
        elif swinging:
            # Round the supporting end until the arm points at the anchor, keeping the height it set out at.
            angle=_swing(c,base,end,angle,facing);height=float((c.target[:3,3]-base.pose[:3,3]) @ base.pose[:3,2])
            if level is None:level=height
            linear=np.cross(base.pose[:3,2]*np.sign(angle)*min(skill["speed_m_s"]/arm,abs(angle)*2.),c.target[:3,3]-base.pose[:3,3])+base.pose[:3,2]*np.clip((level-height)*2.,-skill["speed_m_s"],skill["speed_m_s"])
        else:
            # Over the anchor first, then down: no descending while still well off to the side.
            aim=across+(along if np.linalg.norm(across)<.01 else along+skill["hover_m"])*axis
            linear=aim*2.;speed=float(np.linalg.norm(linear))
            if speed>skill["speed_m_s"]:linear*=skill["speed_m_s"]/speed
        linear+=rng.normal(0,skill["tremor_m_s"],3);turn+=rng.normal(0,np.deg2rad(skill["tremor_deg_s"]),3)
        if c.phase in ("IDLE","JOGGING"):
            blocked+=not c.submit(EndTwist("operator",linear,turn,.1))
            if np.linalg.norm(seen[:3,3]-c.target[:3,3])<skill["near_m"] and c.time-pressed>=skill["press_s"]:
                # It looks docked from here: let the motion settle and press the button.
                c.step(150);pressed=c.time
                if c.phase=="IDLE" and c.submit(Transfer("operator",anchor_id) if press is None else press(anchor_id)):
                    while c.phase=="TRANSFER":c.step(50)
                    return {"docked":c.phase=="IDLE" and c.anchor_ids[c.support]==anchor_id,"seconds":float(c.time-started),"refused_presses":refused,"blocked":blocked}
                refused+=1
        elif c.phase=="HELD":break
        c.step(50)
    return {"docked":False,"seconds":float(c.time-started),"refused_presses":refused,"blocked":blocked}
