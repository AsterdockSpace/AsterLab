"""Things the gripper can take hold of.

An object is a box with a handle: a bar on two posts that the two fingers of
the gripper close on. A scene lists its objects, each with the pose it is
seated at. Seated, an object is held where it is; gripped, it is carried by
the gripper; let go anywhere else, it is free.

The grasp frame of an object is given in the object's own frame: it is where
the working point of the gripper stands when the fingers are round the bar,
with +Z the way the gripper points and X the way the fingers close. The bar
is 20 mm short of the working point; the top of the box is 20 mm beyond it.
Shapes and masses are placeholders for the modules a real scene will have.
"""
from __future__ import annotations

import numpy as np

from .kinematics import transform

MAX_OBJECTS=4
#: The bar of a handle: how far short of the working point it lies, how long and how thick it is, m.
BAR_BEFORE_TIP_M=.02
BAR_HALF_LENGTH_M=.04
BAR_HALF_THICKNESS_M=.006
POST_HALF_M=(.005,.02)
GRASP_DEFAULTS={"standoff_m":.06,"position_tolerance_m":.004,"axis_tolerance_deg":3.,"roll_tolerance_deg":3.,"still_deg_s":2.,"hold_s":2.,"slip_tolerance_m":.002,"seat_tolerance_m":.004}


def grasp_settings(config):
    """How closely the gripper must stand to a handle, and what counts as having hold of an object. Placeholders."""
    return {**GRASP_DEFAULTS,**{key:value for key,value in config.raw.get("grasp",{}).items() if key in GRASP_DEFAULTS}}


MAX_SLOTS=8


def check_slots(slots):
    """Refuse slots that are ill-formed. Returns them as plain data: id, name and the pose an object seated there has."""
    if not isinstance(slots,(list,tuple)) or len(slots)>MAX_SLOTS:raise ValueError(f"槽位须为列表，最多 {MAX_SLOTS} 个")
    plain=[]
    for slot in slots:
        pose=np.asarray(slot.get("pose"),dtype=float) if isinstance(slot,dict) else None
        if pose is None or pose.shape!=(4,4) or not np.isfinite(pose).all() or not isinstance(slot.get("id"),str) or not slot["id"].isidentifier():raise ValueError("槽位须有编号和 4×4 位姿")
        plain.append({"id":slot["id"],"name":slot.get("name",slot["id"]),"pose":pose.tolist()})
    if len({slot["id"] for slot in plain})!=len(plain):raise ValueError("槽位编号重复")
    return plain


def check_objects(objects,slots=()):
    """Refuse objects that are ill-formed. Returns them as plain data.

    An object is seated at its ``pose``, or in the ``slot`` it names, whose
    pose it then takes. It can be put into another slot that is free.
    ``half_turn`` says it sits as well turned half way round the axis of its
    handle, as a box with a handle across its middle does.

    Beside what a scene file says of an object, the data carries where it is
    while the simulation runs: ``at``, its pose when it has been put down away
    from its seat, and ``held``, the end carrying it, its pose in the frame
    of that end's mounting face, and how it stood to the gripper when taken.
    """
    if not isinstance(objects,(list,tuple)) or len(objects)>MAX_OBJECTS:raise ValueError(f"可抓物体须为列表，最多 {MAX_OBJECTS} 个")
    plain=[]
    for item in objects:
        def matrix(value):
            pose=np.asarray(value,dtype=float)
            if pose.shape!=(4,4) or not np.isfinite(pose).all():raise ValueError("可抓物体的位姿须为 4×4 矩阵")
            return pose.tolist()
        if not isinstance(item,dict) or not isinstance(item.get("id"),str) or not item["id"].isidentifier():raise ValueError("可抓物体须有编号")
        if item.get("slot") is not None:
            seat=next((slot for slot in slots if slot["id"]==item["slot"]),None)
            if seat is None:raise ValueError(f"可抓物体 {item['id']} 所在的槽位 {item['slot']} 不存在")
            if item.get("held") is None and item.get("at") is None:item={**item,"pose":seat["pose"]}
        size=np.asarray(item.get("size_m",[]),dtype=float);handle=item.get("handle") or {}
        if size.shape!=(3,) or not (size>0).all() or not np.isfinite(item.get("mass_kg",np.nan)) or not 0<item["mass_kg"]<=20:raise ValueError(f"可抓物体 {item['id']} 需要三个正的尺寸和 20 kg 以内的质量")
        if not np.isfinite(handle.get("width_m",np.nan)) or not .005<=handle["width_m"]<=.03:raise ValueError(f"可抓物体 {item['id']} 的把手宽度须在 5 到 30 mm 之间")
        held=item.get("held")
        plain.append({"id":item["id"],"name":item.get("name",item["id"]),"pose":matrix(item.get("pose")),"slot":item.get("slot"),"faulty":bool(item.get("faulty",False)),"half_turn":bool(item.get("half_turn",False)),"size_m":size.tolist(),"mass_kg":float(item["mass_kg"]),
                      "handle":{"pose":matrix(handle.get("pose")),"width_m":float(handle["width_m"])},
                      "at":None if item.get("at") is None else matrix(item["at"]),
                      "held":None if held is None else {"end":held["end"],"offset":matrix(held["offset"]),"taken":matrix(held.get("taken",np.eye(4)))}})
    if len({item["id"] for item in plain})!=len(plain):raise ValueError("可抓物体编号重复")
    taken=[item["slot"] for item in plain if item["slot"] is not None]
    if len(set(taken))!=len(taken):raise ValueError("两个物体占了同一个槽位")
    return plain


def shapes(item):
    """The shapes of an object in its own frame: (name, half sizes, pose). The box, the bar of the handle and its two posts."""
    grasp=np.asarray(item["handle"]["pose"],dtype=float);half=item["handle"]["width_m"]/2
    bar=grasp @ transform(position=[0,0,-BAR_BEFORE_TIP_M])
    parts=[("body",np.asarray(item["size_m"],dtype=float)/2,np.eye(4)),("handle",np.array([half,BAR_HALF_LENGTH_M,BAR_HALF_THICKNESS_M]),bar)]
    for side in (-1,1):
        parts.append((f"post_{'ab'[side>0]}",np.array([half,POST_HALF_M[0],POST_HALF_M[1]]),grasp @ transform(position=[0,side*(BAR_HALF_LENGTH_M-POST_HALF_M[0]),0])))
    return parts


def seatings(item,seat):
    """The poses in which an object sits at a seat: as given, and for one that sits as well half way round, that way too."""
    seat=np.asarray(seat,dtype=float)
    if not item.get("half_turn"):return [seat]
    grasp=np.asarray(item["handle"]["pose"],dtype=float)
    return [seat,seat @ grasp @ np.diag([-1.,-1.,1.,1.]) @ np.linalg.inv(grasp)]


def where(item):
    """Where an object that nobody is carrying stands: where it was put down, or its seat."""
    return np.asarray(item["pose"] if item.get("at") is None else item["at"],dtype=float)


def extent(item):
    """How far any point of an object is from its own origin, at most, m."""
    return float(np.linalg.norm(np.asarray(item["size_m"])/2)+BAR_HALF_LENGTH_M+2*BAR_BEFORE_TIP_M)


# ---- sockets a plug goes into

MAX_SOCKETS=4
#: The bore of a socket and the funnel at its mouth: bore radius, wall thickness, how far the funnel opens and stands out, m.
BORE_RADIUS_M=.0085
WALL_M=.004
FUNNEL_M=.008
#: The room a socket keeps round itself in clearance checks: a cylinder of this radius.
SOCKET_RADIUS_M=.03
INSERT_DEFAULTS={"standoff_m":.03,"pace":.25,"stop_force_n":12.,"abort_force_n":40.,"comply_n_s_per_m":150.,"comply_limit_m":.004,"depth_tolerance_m":.002,"peak_force_n":25.,"hold_s":.5,"latch_before_bottom_m":.0015,"latch_across_m":.002}


def insert_settings(config):
    """How a plug is pushed home and what counts as its being in. Placeholders until the real connector is known."""
    return {**INSERT_DEFAULTS,**{key:value for key,value in config.raw.get("insert",{}).items() if key in INSERT_DEFAULTS}}


def check_sockets(sockets):
    """Refuse sockets that are ill-formed. Returns them as plain data.

    A socket's pose is the middle of its mouth, +Z pointing into it.
    ``misplaced_m`` is how far, across its mouth, the socket really stands
    from where the scene says it is. Planning goes by the scene; the contact
    in the simulation goes by where it really is. That is what a plug has to
    feel its way past.
    """
    if not isinstance(sockets,(list,tuple)) or len(sockets)>MAX_SOCKETS:raise ValueError(f"插座须为列表，最多 {MAX_SOCKETS} 个")
    plain=[]
    for item in sockets:
        pose=np.asarray(item.get("pose"),dtype=float) if isinstance(item,dict) else None
        if pose is None or pose.shape!=(4,4) or not np.isfinite(pose).all() or not isinstance(item.get("id"),str) or not item["id"].isidentifier():raise ValueError("插座须有编号和 4×4 位姿")
        depth=float(item.get("depth_m",.03));off=np.asarray(item.get("misplaced_m",[0,0]),dtype=float)
        if not .01<=depth<=.045 or off.shape!=(2,) or not np.isfinite(off).all() or np.linalg.norm(off)>.006+1e-9:raise ValueError(f"插座 {item['id']} 的深度须在 10 到 45 mm 之间，实际偏移不超过 6 mm")
        plain.append({"id":item["id"],"name":item.get("name",item["id"]),"pose":pose.tolist(),"depth_m":depth,"misplaced_m":off.tolist()})
    if len({item["id"] for item in plain})!=len(plain):raise ValueError("插座编号重复")
    return plain


def true_pose(socket):
    """Where a socket really stands."""
    return np.asarray(socket["pose"],dtype=float) @ transform(position=[socket["misplaced_m"][0],socket["misplaced_m"][1],0])


# ---- solar wings that unfold on a hinge

MAX_WINGS=2
WING_DEFAULTS={"standoff_m":.03,"push_m":.06,"pace":.25,"stop_force_n":15.,"abort_force_n":40.,"angle_tolerance_deg":2.,"peak_force_n":20.,"stall_s":1.5,"deploy_timeout_s":20.,"latch_deg":1.}


def wing_settings(config):
    """How a wing is helped open and what counts as its being open. Placeholders until the real mechanism is known."""
    return {**WING_DEFAULTS,**{key:value for key,value in config.raw.get("wing",{}).items() if key in WING_DEFAULTS}}


def check_wings(wings):
    """Refuse wings that are ill-formed. Returns them as plain data.

    A wing is one rigid panel on one hinge. The hinge frame has its origin
    on the hinge axis, +Z along it, and +X the way the panel points while it
    is stowed; the panel unfolds by turning about +Z. A spring turns it
    towards the deployed angle once it is released, and a latch catches it
    there. ``stuck`` puts a place on the way where something catches the
    wing: the angle it stops at, and the torque about the hinge it takes,
    over and above the spring, to break it free. Once free it goes on by
    itself. ``angle_deg`` is how
    far the wing has unfolded, as last reported, for planning round it.
    """
    if not isinstance(wings,(list,tuple)) or len(wings)>MAX_WINGS:raise ValueError(f"太阳翼须为列表，最多 {MAX_WINGS} 个")
    plain=[]
    for item in wings:
        hinge=np.asarray(item.get("hinge"),dtype=float) if isinstance(item,dict) else None
        if hinge is None or hinge.shape!=(4,4) or not np.isfinite(hinge).all() or not isinstance(item.get("id"),str) or not item["id"].isidentifier():raise ValueError("太阳翼须有编号和 4×4 的铰链位姿")
        size=[float(item.get("length_m",.3)),float(item.get("width_m",.2)),float(item.get("thickness_m",.01))];stuck=item.get("stuck")
        numbers=[*size,float(item.get("mass_kg",.5)),float(item.get("deployed_deg",90)),float(item.get("spring_nm_per_rad",.4)),float(item.get("damping_nm_s_per_rad",.3))]
        if not all(np.isfinite(numbers)) or min(numbers)<=0 or not 20<=numbers[4]<=180:raise ValueError(f"太阳翼 {item['id']} 的尺寸、质量、弹簧和阻尼须为正数，展开角在 20° 到 180° 之间")
        if stuck is not None and not (0<float(stuck["at_deg"])<numbers[4] and float(stuck["torque_nm"])>0):raise ValueError(f"太阳翼 {item['id']} 的卡滞点须在收拢与展开之间，阻力矩为正")
        entry={"id":item["id"],"name":item.get("name",item["id"]),"hinge":hinge.tolist(),"length_m":size[0],"width_m":size[1],"thickness_m":size[2],"mass_kg":numbers[3],
               "deployed_deg":numbers[4],"spring_nm_per_rad":numbers[5],"damping_nm_s_per_rad":numbers[6],
               "stuck":None if stuck is None else {"at_deg":float(stuck["at_deg"]),"torque_nm":float(stuck["torque_nm"])},
               "angle_deg":float(item.get("angle_deg",0.))}
        if item.get("push_along_m") is not None:
            push_along=float(item["push_along_m"])
            if not np.isfinite(push_along) or not 0<push_along<=size[0]:raise ValueError(f"太阳翼 {item['id']} 的推点距离须在面板长度之内")
            entry["push_along_m"]=push_along
        if item.get("meshes"):
            meshes=[]
            for mesh in item["meshes"]:
                if not isinstance(mesh,dict) or not isinstance(mesh.get("file"),str) or not mesh["file"]:raise ValueError(f"太阳翼 {item['id']} 的网格须指明文件")
                m_entry={"file":mesh["file"],"color":[float(v) for v in mesh.get("color",[.7,.72,.75,1])]}
                for attr in ("specular","shininess","reflectance"):
                    if attr in mesh:m_entry[attr]=float(mesh[attr])
                meshes.append(m_entry)
            entry["meshes"]=meshes
        plain.append(entry)
    if len({item["id"] for item in plain})!=len(plain):raise ValueError("太阳翼编号重复")
    return plain


MAX_INSPECTIONS=16


def check_inspections(inspections):
    """Refuse key module inspection targets that are ill-formed. Returns plain data: id, name, point, normal and optional distance_m."""
    if not isinstance(inspections,(list,tuple)) or len(inspections)>MAX_INSPECTIONS:raise ValueError(f"关键模块测点须为列表，最多 {MAX_INSPECTIONS} 个")
    plain=[]
    for item in inspections:
        if not isinstance(item,dict) or not isinstance(item.get("id"),str) or not item["id"].isidentifier():raise ValueError("关键模块测点须有有效编号")
        point=np.asarray(item.get("point",[]),dtype=float);normal=np.asarray(item.get("normal",[0,0,1]),dtype=float)
        if point.shape!=(3,) or normal.shape!=(3,) or not np.isfinite(point).all() or not np.isfinite(normal).all() or np.linalg.norm(normal)<1e-9:
            raise ValueError(f"关键模块测点 {item['id']} 须给出三维坐标与非零外法线")
        entry={"id":item["id"],"name":str(item.get("name",item["id"])),"point":point.tolist(),"normal":(normal/np.linalg.norm(normal)).tolist()}
        if item.get("distance_m") is not None:
            dist=float(item["distance_m"])
            if not .08<=dist<=1.:raise ValueError(f"关键模块测点 {item['id']} 的观察距离须在 0.08 到 1 m 之间")
            entry["distance_m"]=dist
        plain.append(entry)
    if len({item["id"] for item in plain})!=len(plain):raise ValueError("关键模块测点编号重复")
    return plain


def wing_pose(wing,angle_deg=None):
    """The frame of a wing's panel at an angle: origin on the hinge, +X along the panel, +Y the way its points move as it unfolds."""
    turn=np.deg2rad(wing["angle_deg"] if angle_deg is None else angle_deg)
    return np.asarray(wing["hinge"],dtype=float) @ transform(np.array([[np.cos(turn),-np.sin(turn),0],[np.sin(turn),np.cos(turn),0],[0,0,1.]]))


# ---- faults put into a scene

FAULTS=("anchor_failed","wing_stuck","module_fault","cell_damage")
#: How near, in view and unobstructed, a damaged cell must be for an observation to count as having found it, m.
DAMAGE_RANGE_M=.6


def check_faults(faults):
    """Refuse faults that are ill-formed. Returns them as plain data.

    ``anchor_failed``: an anchor no lock can bear on, from ``after_s`` of
    simulated time on. ``wing_stuck``: a wing that catches at an angle until
    pushed past a torque. ``module_fault``: a module reported as faulty, to
    be replaced. ``cell_damage``: a damaged solar cell, a mark at a point of
    a surface, for an inspection to find.
    """
    if not isinstance(faults,(list,tuple)) or len(faults)>16:raise ValueError("故障须为列表，最多 16 项")
    plain=[]
    for fault in faults:
        kind=fault.get("kind") if isinstance(fault,dict) else None
        if kind not in FAULTS:raise ValueError("不认识的故障："+str(kind))
        if kind=="anchor_failed":item={"kind":kind,"anchor":str(fault["anchor"]),"after_s":float(fault.get("after_s",0.))}
        elif kind=="wing_stuck":item={"kind":kind,"wing":str(fault["wing"]),"at_deg":float(fault["at_deg"]),"torque_nm":float(fault["torque_nm"])}
        elif kind=="module_fault":item={"kind":kind,"object":str(fault["object"])}
        else:
            point=np.asarray(fault.get("point"),dtype=float);normal=np.asarray(fault.get("normal",[0,0,1]),dtype=float)
            if point.shape!=(3,) or normal.shape!=(3,) or not np.isfinite(point).all() or np.linalg.norm(normal)<1e-9:raise ValueError("电池片损伤须给出表面上的点和法线")
            item={"kind":kind,"id":str(fault.get("id",f"damage_{len(plain)+1}")),"point":point.tolist(),"normal":(normal/np.linalg.norm(normal)).tolist()}
        plain.append(item)
    return plain
