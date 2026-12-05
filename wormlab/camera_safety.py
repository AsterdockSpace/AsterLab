"""Check the optical origin and near plane against visible solid geometry."""
from __future__ import annotations

import mujoco
import numpy as np

# Negative means behind the mating plane, inside the center optical opening.
LENS_AXIAL_OFFSET_M=-.035
NEAR_CLIP_M=.001
FAR_CLIP_M=50.


def signed_distance(local,size,kind,aabb=None):
    """Primitive SDF; a tight AABB for our rectangular logo mesh."""
    if kind==mujoco.mjtGeom.mjGEOM_PLANE:return float(local[2])
    if kind==mujoco.mjtGeom.mjGEOM_SPHERE:return float(np.linalg.norm(local)-size[0])
    if kind==mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(np.linalg.norm([local[0],local[1],max(abs(local[2])-size[1],0)])-size[0])
    if kind==mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return float((np.linalg.norm(local/size)-1)*np.min(size))
    if kind==mujoco.mjtGeom.mjGEOM_CYLINDER:
        q=np.array([np.linalg.norm(local[:2])-size[0],abs(local[2])-size[1]])
    elif kind==mujoco.mjtGeom.mjGEOM_BOX:q=np.abs(local)-size
    elif kind==mujoco.mjtGeom.mjGEOM_MESH and aabb is not None:q=np.abs(local-aabb[:3])-aabb[3:]
    else:return float("inf")
    return float(np.linalg.norm(np.maximum(q,0))+min(float(np.max(q)),0))


def blocked_geometry(physics,position,optical_rotation,*,width=480,height=320,fovy=80):
    model,data=physics.model,physics.data
    near=float(model.vis.map.znear*model.stat.extent)
    dy=near*np.tan(np.deg2rad(fovy)/2);dx=dy*width/height
    local_points=np.array([[0,0,0],[-dx,-dy,near],[-dx,dy,near],[dx,-dy,near],[dx,dy,near]])
    points=local_points @ optical_rotation.T+position
    blocked=[]
    reach=float(np.max(np.linalg.norm(local_points,axis=1)))+.00015
    for gid in range(model.ngeom):
        # Helpers have no physical appearance in the sensor image. Collision
        # masks do not determine visibility: sockets/housings are solids too.
        if model.geom_group[gid]>=3 or model.geom_rgba[gid,3]<=.01:continue
        delta=position-data.geom_xpos[gid];bound=float(model.geom_rbound[gid])+reach
        if model.geom_type[gid]!=mujoco.mjtGeom.mjGEOM_PLANE and delta @ delta>bound*bound:continue
        name=model.geom(gid).name
        ring=getattr(physics,"optical_annuli",{}).get(name)
        if ring:
            bid=int(model.geom_bodyid[gid]);body_rotation=data.xmat[bid].reshape(3,3)
            centre=data.xpos[bid]+body_rotation @ ring["position"]
            local=(points-centre) @ (body_rotation @ ring["rotation"])
            def ring_distance(p):
                radius=np.linalg.norm(p[:2]);q=np.array([max(ring["inner"]-radius,radius-ring["outer"]),abs(p[2])-ring["half"]])
                return np.linalg.norm(np.maximum(q,0))+min(float(np.max(q)),0)
            overlap=any(ring_distance(p)<.00015 for p in local)
        else:
            rotation=data.geom_xmat[gid].reshape(3,3);local=(points-data.geom_xpos[gid]) @ rotation
            overlap=any(signed_distance(p,model.geom_size[gid],model.geom_type[gid],model.geom_aabb[gid])<.00015 for p in local)
        if overlap:
            name=model.geom(gid).name or f"{model.body(int(model.geom_bodyid[gid])).name}_geom_{gid}"
            blocked.append(name)
    return blocked


def occlusion_reason(names):
    if any(n.startswith(("board_","logo_board","back_center_")) for n in names):return "展示牌或背面接口遮挡镜头"
    if any(n.startswith(("socket_","anchor_")) for n in names):return "锚座接口遮挡镜头"
    if any(n.startswith(("gripper_","link_","motor_","stator_","rigid_elbow_","joint_","rotor_","step_collision_part_","step_visual_","step_gear_")) for n in names):return "机器人结构遮挡镜头"
    return "镜头贴近实体表面"
