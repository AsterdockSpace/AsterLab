"""Looking at something with the camera in an end.

Each end carries a camera on its docking axis, set back behind the mating
face and looking out along it. To observe a point the free end is brought to
where that camera sees the point straight ahead from a set distance. The roll
about the line of sight is free, and so, within a limit, is the side the
point is seen from: that is what lets a seven-joint arm find a way there.

Poses here are in the scene frame. The camera frame is the optical one: x to
the right of the image, y down, z out along the line of sight.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import inverse,transform

#: The image an end camera delivers, px.
IMAGE=(480,320)
DEFAULTS={"distance_m":.25,"distance_tolerance_m":.02,"centre_tolerance":.15,"tilt_max_deg":50.,"clear_before_target_m":.03,"hold_s":1.,"still_deg_s":2.}
#: Sides to look from, as tilts away from the preferred direction, and how many ways round at each.
TILTS_DEG=(0,20,35,50)
AROUND=6
#: Rolls about the line of sight, from the one nearest to how the camera is held now.
ROLLS_DEG=(0,60,-60,120,-120,180)


def settings(config):
    """What counts as a good view. Placeholders until the process requirements are known."""
    return {**DEFAULTS,**{key:value for key,value in config.raw.get("observe",{}).items() if key in DEFAULTS}}


def mount(config,end):
    """The camera's optical frame in the frame of the end it sits in.

    Behind the centre hole, looking out along the docking axis. How far it
    sits off the axis and how far it is tilted, ``offset_m`` and ``tilt_deg``
    across and about its own X and Y, are zero unless the configuration says
    otherwise: what a mounting error looks like, or one tried on purpose.
    """
    setup=config.raw.get("camera_mount",{});recess=float(setup.get("recess_behind_tcp_m",.035))
    rotation=np.diag([1.,-1.,-1.]) if end=="A" else np.eye(3)
    offset=np.asarray(setup.get("offset_m",[0,0]),dtype=float);tilt=np.asarray(setup.get("tilt_deg",[0,0]),dtype=float)
    if offset.shape!=(2,) or tilt.shape!=(2,) or not np.isfinite(offset).all() or not np.isfinite(tilt).all() or np.max(np.abs(offset))>.01 or np.max(np.abs(tilt))>10:
        raise ValueError("相机安装偏差须为两个横向偏移（不超过 10 mm）和两个倾角（不超过 10°）")
    return transform(rotation,-recess*rotation[:,2]) @ transform(Rotation.from_euler("xy",tilt,degrees=True).as_matrix(),[offset[0],offset[1],0.])


def camera_pose(config,end,tcp):
    return np.asarray(tcp,dtype=float) @ mount(config,end)


def _unit(vector):
    vector=np.asarray(vector,dtype=float);length=float(np.linalg.norm(vector))
    return vector/length if length>1e-9 else None


def _square_to(axis):
    """Two unit vectors square to an axis and to each other."""
    first=np.cross(axis,[0.,0.,1.] if abs(axis[2])<.9 else [1.,0.,0.]);first/=np.linalg.norm(first)
    return first,np.cross(axis,first)


def look(point,direction,distance,right):
    """A camera pose looking along ``direction`` at ``point`` from ``distance``, its image x axis as near to ``right`` as that allows."""
    z=_unit(direction);x=np.asarray(right,dtype=float)-(np.asarray(right,dtype=float) @ z)*z
    x=_unit(x)
    if x is None:x=_square_to(z)[0]
    return transform(np.column_stack((x,np.cross(z,x),z)),np.asarray(point,dtype=float)-distance*z)


def directions(towards,limit_deg):
    """Lines of sight to try, the preferred one first, then tilted further and further from it."""
    towards=_unit(towards);first,second=_square_to(towards);yield 0.,towards
    for tilt in TILTS_DEG[1:]:
        if tilt>limit_deg+1e-9:return
        for step in range(AROUND):
            angle=2*np.pi*(step+.5*(TILTS_DEG.index(tilt)%2))/AROUND;lean=np.deg2rad(tilt)
            yield float(tilt),np.cos(lean)*towards+np.sin(lean)*(np.cos(angle)*first+np.sin(angle)*second)


def candidates(config,end,point,towards,camera,distance=None,frame=None,tilt_max_deg=None):
    """Poses of the end from which its camera sees the point, the most wanted first.

    ``towards`` is the line of sight wanted; ``camera`` is where the camera
    is now, which settles the roll tried first. Yields the tilt from the
    wanted line of sight, in degrees, and the pose of the end.

    ``frame`` puts something else than the camera in its place: a frame
    fixed in the end, whose +Z is to point at the point from the distance.
    """
    limits=settings(config);distance=limits["distance_m"] if distance is None else float(distance)
    back=inverse(mount(config,end) if frame is None else frame)
    for tilt,line in directions(towards,limits["tilt_max_deg"] if tilt_max_deg is None else tilt_max_deg):
        level=look(point,line,distance,camera[:3,0])
        for roll in ROLLS_DEG:
            a=np.deg2rad(roll);turned=level.copy()
            turned[:3,:3]=level[:3,:3] @ np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
            yield tilt,turned @ back


def find(config,kin,checker,q,support,anchor,end,point,towards,camera,distance=None,skip=0,frame=None,tilt_max_deg=None):
    """The first pose, from the ``skip``-th on, that the arm can take up clear of everything and with nothing between camera and point.

    Returns its place in the order, the pose and the joint angles found for
    it, or None. Whether a path leads there is for the planner to say. With
    a ``frame`` other than the camera's, nothing is asked of the line of sight.
    """
    limits=settings(config)
    for index,(tilt,pose) in enumerate(candidates(config,end,point,towards,camera,distance,frame,tilt_max_deg)):
        if index<skip:continue
        if np.linalg.norm(pose[:3,3]-anchor[:3,3])>kin.max_reach:continue
        solved=kin.solve(pose,q,support,anchor,orientation=True,valid=checker.valid,max_attempts=3,max_evaluations=60)
        if not solved.success:continue
        if frame is not None:return index,pose,solved.q
        eye=camera_pose(config,end,kin.free_pose(solved.q,support,anchor))
        blocker,along=checker.sightline(solved.q,eye[:3,3],point,end)
        if blocker is not None and along<np.linalg.norm(np.asarray(point)-eye[:3,3])-limits["clear_before_target_m"]:continue
        return index,pose,solved.q
    return None


def measure(config,camera,point):
    """Where a point falls in the camera's image and how far off it is."""
    fovy=float(config.raw.get("camera_mount",{}).get("fovy_deg",120));width,height=IMAGE
    focal=.5*height/np.tan(np.deg2rad(fovy)/2)
    local=inverse(camera) @ np.r_[np.asarray(point,dtype=float),1.];depth=float(local[2]);distance=float(np.linalg.norm(local[:3]))
    if depth<=1e-6:return {"in_view":False,"pixel":None,"offset":None,"distance_m":distance,"off_axis_rad":float(np.pi) if distance<1e-9 else float(np.arccos(np.clip(depth/distance,-1,1)))}
    u=width/2+focal*local[0]/depth;v=height/2+focal*local[1]/depth
    # How far from the middle of the image, in half image heights.
    offset=float(np.hypot(u-width/2,v-height/2)/(height/2))
    return {"in_view":bool(0<=u<=width and 0<=v<=height),"pixel":[float(u),float(v)],"offset":offset,"distance_m":distance,"off_axis_rad":float(np.arccos(np.clip(depth/distance,-1,1)))}
