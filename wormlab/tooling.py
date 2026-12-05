"""The work parts an end can carry.

Each end is a T: the docking interface at the foot, the arm joined at the
side, and a flange on top, facing the other way along the docking axis. A
work part, a gripper or a plug tool, is mounted on that flange. Facing away
from the anchor, it is out of the way while the end docks and walks; to use
it the end is turned over so that it faces the target instead.

The parts are data: ``config/tools.json`` gives each its shapes, mass and
working length, in its own frame, whose origin is the middle of the mounting
face and whose +Z points away from the arm. Everything there is a placeholder
until real parts are measured.
"""
from __future__ import annotations

from functools import lru_cache
import json

import numpy as np

from .config import ROOT
from .kinematics import transform

SCHEMA="wormlab.tools/1"
ENDS=("A","B")
SHAPES={"box":3,"cylinder":2,"capsule":2}
FLIP=np.diag([1.,-1.,-1.])
AIM_DEFAULTS={"standoff_m":.05,"standoff_tolerance_m":.003,"axis_tolerance_deg":2.,"tilt_max_deg":50.,"still_deg_s":2.}


def aim_settings(config):
    """What counts as a work part being brought to bear on a target. Placeholders until the process requirements are known."""
    return {**AIM_DEFAULTS,**{key:value for key,value in config.raw.get("tool_aim",{}).items() if key in AIM_DEFAULTS}}


@lru_cache(maxsize=None)
def catalogue(path=None):
    """The work parts there are, by name, and how they are mounted."""
    data=json.loads((ROOT/"config"/"tools.json" if path is None else path).read_text(encoding="utf-8"))
    if data.get("schema")!=SCHEMA:raise ValueError("不支持的作业部格式")
    offset=float(data["mount"]["offset_m"])
    if not 0<=offset<=.2:raise ValueError("作业部安装面的偏置须在 0 到 0.2 m 之间")
    for name,tool in data["tools"].items():
        if not name.isidentifier():raise ValueError("作业部名称只能用字母、数字和下划线："+name)
        if not (np.isfinite(tool["mass_kg"]) and tool["mass_kg"]>0 and np.isfinite(tool["tip_m"]) and 0<tool["tip_m"]<=.5):raise ValueError(f"作业部 {name} 的质量或工作长度无效")
        if not tool["shapes"]:raise ValueError(f"作业部 {name} 没有形状")
        for shape in tool["shapes"]:
            if shape["type"] not in SHAPES or len(shape["size"])!=SHAPES[shape["type"]] or len(shape["pos"])!=3:raise ValueError(f"作业部 {name} 的形状须为 box、cylinder 或 capsule，并给出相应尺寸")
    return data


def names():
    return list(catalogue()["tools"])


def mounted(scene):
    """Which work part each end of the robot in a scene carries, None for none."""
    carried=getattr(scene,"tools",None) or {}
    return {end:carried.get(end) for end in ENDS}


def check(carried):
    """Refuse a statement of what the ends carry that names an end or a part there is not."""
    if not isinstance(carried,dict) or set(carried)-set(ENDS):raise ValueError("作业部须按 A、B 两端给出")
    for end,name in carried.items():
        if name is not None and name not in catalogue()["tools"]:raise ValueError("作业部类型不存在："+str(name))


#: How many holders a scene may have, and how far a holder stands off the surface it is on, m.
MAX_HOLDERS=4
HOLDER_STAND_M=.3
#: The room a holder keeps round a stored part: a cylinder of this radius along its axis.
HOLDER_RADIUS_M=.05
COUPLING_DEFAULTS={"standoff_m":.08,"position_tolerance_m":.003,"axis_tolerance_deg":2.,"roll_tolerance_deg":3.,"still_deg_s":2.}


def coupling_settings(config):
    """How closely an end must stand to a holder for a part to change hands. Placeholders until the real interface is known."""
    return {**COUPLING_DEFAULTS,**{key:value for key,value in config.raw.get("tool_coupling",{}).items() if key in COUPLING_DEFAULTS}}


def check_holders(holders):
    """Refuse holders that are ill-formed. Returns them as plain data: id, name, pose and the part stored, None for empty.

    A holder's pose is where the mounting face of a stored part is: its
    middle, with +Z pointing into the holder, the way the part points. An
    end comes to it flange first, from the -Z side, along that axis.
    """
    if not isinstance(holders,(list,tuple)) or len(holders)>MAX_HOLDERS:raise ValueError(f"工具座须为列表，最多 {MAX_HOLDERS} 个")
    plain=[]
    for holder in holders:
        pose=np.asarray(holder.get("pose"),dtype=float) if isinstance(holder,dict) else None
        if pose is None or pose.shape!=(4,4) or not np.isfinite(pose).all() or not isinstance(holder.get("id"),str) or not holder["id"].isidentifier():raise ValueError("工具座须有编号和 4×4 位姿")
        if holder.get("tool") is not None and holder["tool"] not in catalogue()["tools"]:raise ValueError("作业部类型不存在："+str(holder["tool"]))
        plain.append({"id":holder["id"],"name":holder.get("name",holder["id"]),"pose":pose.tolist(),"tool":holder.get("tool")})
    if len({holder["id"] for holder in plain})!=len(plain):raise ValueError("工具座编号重复")
    return plain


def roll_joint(end):
    """The joint that turns an end's docking interface about the docking axis and leaves its work part where it is."""
    return 0 if end=="A" else 6


def tcp_for_mount(kin,end,mount,q):
    """The pose of an end's docking interface that puts its mounting face at ``mount``, with the roll joint as it is in ``q``."""
    offset=catalogue()["mount"]["offset_m"];mount=np.asarray(mount,dtype=float);held=roll_joint(end)
    angle=float(kin.config.signs[held]*(q[held]-kin.config.zeros[held]));rz=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1.]])
    if end=="A":
        rotation=mount[:3,:3] @ (kin.first_frame @ rz).T
        joint=mount[:3,3]-(float(kin.link_offsets[0][2])+offset)*mount[:3,2]
        return transform(rotation,joint-rotation @ kin.base_joint_offset)
    housing=mount[:3,:3] @ FLIP;joint=mount[:3,3]+offset*housing[:,2];link=housing @ rz
    return transform(link @ kin.tcp_b_relative,joint+link @ kin.link_offsets[6])


def reach(name):
    """How far a mounted part stands out from the joint where the T meets the arm, m."""
    data=catalogue();tool=data["tools"][name]
    return data["mount"]["offset_m"]+max(tool["tip_m"],max(float(np.linalg.norm(shape["pos"])+np.linalg.norm(shape["size"])) for shape in tool["shapes"]))


def mount_pose(kin,q,support,anchor,end):
    """The mounting face of an end in the scene frame: its middle, with +Z pointing away from the arm."""
    world=kin.world(q,support,anchor);offset=catalogue()["mount"]["offset_m"]
    if end=="A":
        rotation=world.frames[0];origin=world.points[0]+(float(kin.link_offsets[0][2])+offset)*rotation[:,2]
        return transform(rotation,origin)
    # The T of end B belongs to the sixth link: the seventh joint turns the docking interface under it.
    rotation=world.frames[5] @ kin.bends[5]
    return transform(rotation @ FLIP,world.points[6]-offset*rotation[:,2])


def tip_pose(kin,q,support,anchor,end,name):
    """The working point of the part an end carries, +Z pointing out along the part."""
    pose=mount_pose(kin,q,support,anchor,end)
    return pose @ transform(position=[0,0,catalogue()["tools"][name]["tip_m"]])


def tip_in_tcp(kin,end,name):
    """The working point in the frame of the end's docking interface, the roll about the docking axis aside.

    The part stands on the docking axis, pointing the other way. Rolling the
    end about that axis leaves its working point and its direction where
    they are.
    """
    data=catalogue();axial=float(kin.base_joint_offset[2]+kin.link_offsets[0][2]) if end=="A" else float(kin.link_offsets[6][2])
    length=axial+data["mount"]["offset_m"]+data["tools"][name]["tip_m"]
    return transform(position=[0,0,length]) if end=="A" else transform(FLIP,[0,0,-length])
