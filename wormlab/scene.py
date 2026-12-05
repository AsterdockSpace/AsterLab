from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .config import ROOT, RobotConfig
from .kinematics import Kinematics, transform
from .scenarios import MAX_ANCHORS, SceneSpec, legacy_scene
from .camera_safety import NEAR_CLIP_M,FAR_CLIP_M
from . import objects as things, tooling, viewing
from .optical_geometry import OpticalGeometry
from functools import lru_cache
from . import environment
from .planning_stats import measured,count
from .surfaces import surface_layout,resolved_obstacles

UNUSED_GROUP=5
GRIPPER_VISUAL_HALF_M=.018
GRIPPER_VISUAL_CENTER_M=.036
GRIPPER_FACE_OFFSET_M=GRIPPER_VISUAL_CENTER_M-GRIPPER_VISUAL_HALF_M


def numbers(values):
    return " ".join(f"{x:.12g}" for x in np.asarray(values).ravel())


def quaternion(rotation):
    return Rotation.from_matrix(rotation).as_quat(scalar_first=True)


def camera_quaternion(position,look_at):
    forward=np.asarray(look_at,dtype=float)-np.asarray(position,dtype=float)
    forward/=np.linalg.norm(forward)
    up=np.array([0.,1.,0.])
    right=np.cross(forward,up);right/=np.linalg.norm(right)
    return quaternion(np.column_stack([right,np.cross(right,forward),-forward]))


def box_inertia(mass,size):
    """Principal moments of a uniform box about its centre."""
    x,y,z=size
    return mass/12*np.array([y*y+z*z,x*x+z*z,x*x+y*y])


def _tool_bodies(parent,end,position,quat):
    """Every work part there is, on the mounting flange of an end. All are parked; the one carried is brought in later."""
    for name,tool in tooling.catalogue()["tools"].items():
        body=ET.SubElement(parent,"body",name=f"tool_{end}_{name}",pos=numbers(position),quat=quat)
        volumes=[{"box":8*np.prod(shape["size"]),"cylinder":2*np.pi*shape["size"][0]**2*shape["size"][1],"capsule":np.pi*shape["size"][0]**2*(2*shape["size"][1]+4*shape["size"][0]/3)}[shape["type"]] for shape in tool["shapes"]]
        for index,(shape,volume) in enumerate(zip(tool["shapes"],volumes)):
            ET.SubElement(body,"geom",name=f"tool_{end}_{name}_{index}",type=shape["type"],size=numbers(shape["size"]),pos=numbers(shape["pos"]),rgba=numbers(shape.get("color",[.5,.5,.5,1])),
                          mass=str(tool["mass_kg"]*volume/sum(volumes)),group=str(UNUSED_GROUP),contype="0",conaffinity="0")


#: The names the pictures of a place go by in a model.
SKY_FILE,GROUND_FILE="place_sky.png","place_ground.png"


def lights(lighting,cad=False):
    """What a scene's lighting comes to for the lamps of a model: the glow of the headlight and the light all round, the main lamp's strength and the way it shines, and whether its rays are parallel."""
    return {"headlight":float(lighting.get("headlight",.72 if cad else .75)),"ambient":float(lighting.get("ambient",.35)),"lamp":float(lighting.get("lamp",.74 if cad else .7)),
            "direction":[float(v) for v in lighting.get("direction",[-.35,.25,-1.] if cad else [-.3,.2,-1.])],"parallel":bool(lighting.get("parallel",False))}


def _lowest(obstacle):
    """How low an obstacle reaches in the scene frame, m."""
    turn=Rotation.from_euler("xyz",obstacle.get("rotation_deg",[0,0,0]),degrees=True).as_matrix();size=np.asarray(obstacle["size"],dtype=float)
    if obstacle["type"]=="box":reach=float(np.abs(turn[2]) @ size)
    elif obstacle["type"]=="cylinder":reach=float(abs(turn[2,2])*size[1]+size[0]*np.sqrt(max(0.,1-turn[2,2]**2)))
    else:reach=float(size.max())
    return float(obstacle["position"][2])-reach


@lru_cache(maxsize=None)
def _pictures(place_id):
    """The sky and the ground of a place as the bytes of picture files, read once."""
    import io
    from PIL import Image
    place=environment.load(place_id);ground=place["files"]["ground"]
    if ground is not None:return place["files"]["sky"].read_bytes(),ground.read_bytes()
    held=io.BytesIO();Image.fromarray(environment.chequered()).save(held,"PNG")
    return place["files"]["sky"].read_bytes(),held.getvalue()


def build_xml(config: RobotConfig, scene: SceneSpec | None = None, *, optical_annuli=None,collision_only=False):
    scene = scene or legacy_scene(config)
    k = Kinematics(config)
    root = ET.Element("mujoco", model="wormlab_inchworm")
    ET.SubElement(root,"compiler",angle="radian",autolimits="true")
    ET.SubElement(root,"option",timestep=str(config["timestep_s"]),gravity=numbers(config["gravity_m_s2"]),integrator="implicitfast",iterations="100",tolerance="1e-10")
    ET.SubElement(root,"size",njmax="1500",nconmax="300")
    default = ET.SubElement(root,"default")
    ET.SubElement(default,"joint",damping="0.5",armature="0.025")
    ET.SubElement(default,"geom",friction="0.7 0.01 0.001",solref="0.008 1",rgba="0.75 0.78 0.81 1")
    cad = config.cad_model
    visual = ET.SubElement(root,"visual")
    ET.SubElement(visual,"global",offwidth="1600",offheight="1000")
    ET.SubElement(visual,"quality",shadowsize="4096" if cad else "2048",offsamples="4")
    ET.SubElement(visual,"map",znear=".001",zfar="20")
    lighting=scene.lighting;lit=lights(lighting,bool(cad));place=None if collision_only else environment.of(scene)
    head_spec="0.62 0.65 0.70" if cad else "0.2 0.2 0.2"
    ET.SubElement(visual,"headlight",diffuse=numbers([lit["headlight"]]*3),ambient=numbers([lit["ambient"]]*3),specular=head_spec)
    if place is not None:ET.SubElement(visual,"rgba",haze=numbers([*place["ground"]["haze"],1.]))
    asset = ET.SubElement(root,"asset")
    segments_by_body = {seg["body"]:seg for seg in cad["segments"]} if cad else {}
    step_materials = {
        "shell": ("0.780392 0.80 0.839216 1", {"specular":"0.52","shininess":"0.65","reflectance":"0.06"}),
        "alloy": ("0.58 0.62 0.68 1", {"specular":"0.85","shininess":"0.76","reflectance":"0.11"}),
        "gear":  ("0.54 0.59 0.66 1", {"specular":"0.92","shininess":"0.84","reflectance":"0.13"}),
        "dark":  ("0.20 0.23 0.28 1", {"specular":"0.85","shininess":"0.78","reflectance":"0.09"}),
        "accent":("0.80 0.43 0.11 1", {"specular":"0.88","shininess":"0.75","reflectance":"0.08"}),
        "base":  ("0.34 0.38 0.44 1", {"specular":"0.80","shininess":"0.72","reflectance":"0.10"}),
    }
    if cad and not collision_only and cad.get("arm_logo_texture"):
        step_materials["logo"] = ("1 1 1 1", {"texture":"step_logo_tex","texuniform":"false","specular":"0.52","shininess":"0.65","reflectance":"0.06"})
    bores_by_geom = {}
    lock_gears = cad.get("lock_gears") if (cad and not collision_only) else None
    if cad:
        mesh_scale=cad["mesh_scale"]
        for mesh_name in cad["meshes"]:
            ET.SubElement(asset,"mesh",name=mesh_name,file=f"{cad['asset_dir']}/{mesh_name}.stl",scale=f"{mesh_scale} {mesh_scale} {mesh_scale}")
        for pieces in cad.get("collision_pieces",{}).values():
            for mesh_name in pieces:
                ET.SubElement(asset,"mesh",name=mesh_name,file=f"{cad['asset_dir']}/{mesh_name}.stl",scale=f"{mesh_scale} {mesh_scale} {mesh_scale}")
        if not collision_only:
            if cad.get("arm_logo_texture"):
                ET.SubElement(asset,"texture",name="step_logo_tex",type="2d",file=f"{cad['asset_dir']}/{cad['arm_logo_texture']}")
            for entries in cad.get("visual_meshes",{}).values():
                for item in entries:
                    ET.SubElement(asset,"mesh",name=item["mesh"],file=f"{cad['asset_dir']}/{item['mesh']}.msh",scale=f"{mesh_scale} {mesh_scale} {mesh_scale}",inertia="shell")
            if lock_gears:
                for gpart in lock_gears["parts"]:
                    ET.SubElement(asset,"mesh",name=gpart["mesh"],file=f"{cad['asset_dir']}/{gpart['mesh']}.msh",scale=f"{mesh_scale} {mesh_scale} {mesh_scale}",inertia="shell")
            for mat_key,(mat_rgba,mat_attrs) in step_materials.items():
                ET.SubElement(asset,"material",name=f"step_{mat_key}_mat",rgba=mat_rgba,**mat_attrs)
        for bore in cad.get("connector_bore",{}).values():
            bores_by_geom[bore["geom"]]=bore
            if optical_annuli is not None:
                optical_annuli[bore["geom"]]={"inner":float(bore["inner_m"]),"outer":float(bore["outer_m"]),"half":float(bore["half_m"]),
                                              "position":np.asarray(bore["pos_m"],dtype=float),"rotation":np.eye(3)}
    optics=OpticalGeometry(asset,{} if optical_annuli is None else optical_annuli)
    fovy=str(config.raw.get("camera_mount",{}).get("fovy_deg",120))
    ring_bore_rot=Rotation.from_euler("x",-90,degrees=True).as_matrix()
    gscale=float(config.raw.get("geometry_scale",1.))

    def add_cad_segment(parent_el,body_name):
        seg=segments_by_body.get(body_name)
        if seg is None:return
        cname=f"step_collision_part_{seg['part']}"
        vis_list=cad.get("visual_meshes",{}).get(seg["mesh"]) if not collision_only else None
        # A part that is not nearly convex collides as several hulls, each named after the part and its place among them.
        pieces=cad.get("collision_pieces",{}).get(seg["mesh"])
        for gname,mesh in ([(cname,seg["mesh"])] if not pieces else [(f"{cname}_{index}",mesh) for index,mesh in enumerate(pieces)]):
            ET.SubElement(parent_el,"geom",name=gname,type="mesh",mesh=mesh,
                          pos=numbers(seg["pos_m"]),quat=numbers(seg["quat_wxyz"]),rgba="0.88 0.90 0.93 1",
                          contype="1",conaffinity="1",mass="0",group="3" if vis_list else "0")
        if vis_list:
            bore=bores_by_geom.get(cname)
            for item in vis_list:
                if "parts" in item and seg["part"] not in item["parts"]:continue
                mat_key=item["material"];mat_rgba,_=step_materials[mat_key]
                gname=f"step_visual_{seg['part']}_{mat_key}"
                ET.SubElement(parent_el,"geom",name=gname,type="mesh",mesh=item["mesh"],material=f"step_{mat_key}_mat",
                              pos=numbers(seg["pos_m"]),quat=numbers(seg["quat_wxyz"]),rgba=mat_rgba,contype="0",conaffinity="0",mass="0",group="0")
                if optical_annuli is not None and bore is not None:
                    optical_annuli[gname]={"inner":float(bore["inner_m"]),"outer":float(bore["outer_m"]),"half":float(bore["half_m"]),
                                           "position":np.asarray(bore["pos_m"],dtype=float),"rotation":np.eye(3)}
        if lock_gears and seg["part"] in (1,8):
            end="A" if seg["part"]==1 else "B"
            frame_el=ET.SubElement(parent_el,"body",name=f"{body_name}_gears",pos=numbers(seg["pos_m"]),quat=numbers(seg["quat_wxyz"]))
            for gpart in lock_gears["parts"]:
                role=gpart["role"];mat_key=gpart["material"];mat_rgba,_=step_materials[mat_key]
                gpos=np.asarray(gpart["center_mm"],dtype=float)*mesh_scale
                gbody=ET.SubElement(frame_el,"body",name=f"{body_name}_{role}",pos=numbers(gpos))
                ET.SubElement(gbody,"inertial",pos="0 0 0",mass="1e-4",diaginertia="1e-7 1e-7 1e-7")
                ET.SubElement(gbody,"joint",name=f"lock_{end}_{role}",type="hinge",axis=numbers(gpart["axis"]),limited="false",damping="0.008",armature="0.0002")
                gname=f"step_gear_{seg['part']}_{role}"
                ET.SubElement(gbody,"geom",name=gname,type="mesh",mesh=gpart["mesh"],material=f"step_{mat_key}_mat",
                              rgba=mat_rgba,contype="0",conaffinity="0",mass="0",group="0")
                if optical_annuli is not None and role=="ring":
                    optical_annuli[gname]={"inner":.068*gscale,"outer":.092*gscale,"half":.030*gscale,
                                           "position":np.zeros(3),"rotation":ring_bore_rot}

    def eye(body,end):
        """The camera of an end, where ``viewing.mount`` has it. The model's camera looks down its own -Z with Y up; the optical frame looks along +Z with Y down."""
        optical=viewing.mount(config,end);turn=Rotation.from_matrix(optical[:3,:3] @ np.diag([1.,-1.,-1.])).as_quat()
        ET.SubElement(body,"camera",name="eye_"+end,pos=numbers(optical[:3,3]),fovy=fovy,quat=numbers(turn[[3,0,1,2]]))
    # The sky and the ground are those of the place the scene is in; they are put in afresh when the place is changed while the scene runs (``Physics.surround``).
    if collision_only:
        ET.SubElement(asset,"texture",name="sky",type="skybox",builtin="flat",rgb1=".005 .005 .005",width="16",height="16")
        ET.SubElement(asset,"texture",name="grid",type="2d",builtin="checker",rgb1=numbers(environment.CHEQUER[0]),rgb2=numbers(environment.CHEQUER[1]),width="512",height="512")
        ET.SubElement(asset,"material",name="floor_mat",texture="grid",texrepeat="10 10",reflectance="0.05")
    else:
        ET.SubElement(asset,"texture",name="sky",type="skybox",file=SKY_FILE,gridsize="6 1",gridlayout="RLUDFB")
        ET.SubElement(asset,"texture",name="grid",type="2d",file=GROUND_FILE)
        ET.SubElement(asset,"material",name="floor_mat",texture="grid",texrepeat=numbers([place["ground"]["repeat"]]*2),reflectance=str(place["ground"]["reflectance"]))
        # The ground of the place beyond what the scene itself has of one: a plane without end, only looked at. One metre of it takes one picture.
        ET.SubElement(asset,"material",name="terrain_mat",texture="grid",texrepeat="1 1",texuniform="true",reflectance=str(place["ground"]["reflectance"]))
    logo_file=scene.prop.get("texture","asterdock_logo.png") if scene.prop else "asterdock_logo.png"
    if logo_file not in ("asterdock_logo.png","asterdock_logo_blue.png"):
        raise ValueError("不支持的展示牌贴图")
    if scene.prop and (ROOT/"assets"/logo_file).is_file():
        ET.SubElement(asset,"texture",name="logo_texture",type="2d",file=logo_file)
        ET.SubElement(asset,"material",name="logo_material",texture="logo_texture",texuniform="false",reflectance="0",specular="0")
        width,thickness,height=scene.prop.get("size_m",[.4,.012,.104347826])
        w,h=width/2,height/2
        y=-thickness/2
        vertices=[[-w,y-.0006,-h],[w,y-.0006,-h],[w,y-.0006,h],[-w,y-.0006,h],[-w,y-.0002,-h],[w,y-.0002,-h],[w,y-.0002,h],[-w,y-.0002,h]]
        # The new blue reference is mapped in full, with its original aspect.
        uv=[[0,1],[1,1],[1,0],[0,0],[1,1],[0,1],[0,0],[1,0]] if logo_file=="asterdock_logo_blue.png" else [[.04,.60],[.96,.60],[.96,.36],[.04,.36],[.96,.60],[.04,.60],[.04,.36],[.96,.36]]
        faces=[0,1,2,0,2,3,4,7,6,4,6,5,0,4,5,0,5,1,1,5,6,1,6,2,2,6,7,2,7,3,3,7,4,3,4,0]
        ET.SubElement(asset,"mesh",name="logo_mesh",vertex=numbers(vertices),texcoord=numbers(uv),face=numbers(faces))
    world = ET.SubElement(root,"worldbody")
    if not collision_only:
        # Below everything the scene has, so that nothing of it is cut by the ground; hidden in a place that has none.
        low=min([0.]+[_lowest(obstacle) for obstacle in scene.obstacles])
        ET.SubElement(world,"geom",name="terrain",type="plane",pos=numbers([0,0,low-.002]),size="0 0 1",material="terrain_mat",rgba="1 1 1 1" if place["ground"]["terrain"] else "1 1 1 0",contype="0",conaffinity="0",group="1")
    if cad is not None:
        light_attrs={"pos":"1.4 -1.3 3.2","dir":numbers(lit["direction"]),"castshadow":"true",
                     "diffuse":numbers([lit["lamp"]]*3),"specular":"0.85 0.88 0.92"}
        if lit["parallel"]:light_attrs["type"]="directional"
        else:light_attrs["cutoff"]="75"
        ET.SubElement(world,"light",**light_attrs)
        ET.SubElement(world,"light",pos="-1.5 1.4 -1.0",dir="0.50 -0.45 0.74",type="directional",castshadow="false",diffuse="0.12 0.15 0.20",specular="0.28 0.34 0.42")
    else:
        ET.SubElement(world,"light",pos="1 -1 3",dir=numbers(lit["direction"]),castshadow="true",diffuse=numbers([lit["lamp"]]*3),**({"type":"directional"} if lit["parallel"] else {}))
    # The surfaces, anchors and everything fixed to them are one rigid body:
    # the craft the robot walks on. Its frame is the scene's frame. It is
    # appended after the robot so the robot's coordinates keep coming first.
    host = ET.Element("body",name="host",gravcomp="1")
    ET.SubElement(host,"freejoint",name="host_free")
    if scene.host:
        # The mass properties the scene brings with it, as of a real spacecraft.
        ET.SubElement(host,"inertial",pos=numbers(scene.host.get("com_m",[0,0,0])),mass=str(scene.host["mass_kg"]),diaginertia=numbers(scene.host["inertia_kg_m2"]))
    else:
        size=np.asarray(config["host_box_size_m"],dtype=float);mass=float(config["host_mass_kg"])
        ET.SubElement(host,"inertial",pos=numbers([0,0,-size[2]/2]),mass=str(mass),diaginertia=numbers(box_inertia(mass,size)))
    if scene.legacy:
        # A slab with its top face at z=0; a moving body cannot carry an infinite plane.
        ET.SubElement(host,"geom",name="ground",type="box",pos="0 0 -.1",size="4 4 .1",material="floor_mat",group="4")
        ET.SubElement(host,"geom",name="platform_visual",type="box",pos="0 0 -.03",size="3 3 .03",material="floor_mat",contype="0",conaffinity="0",mass="0")
    else:
        floor=surface_layout(scene)["ground"]
        ET.SubElement(host,"geom",name="ground",type="box",pos=numbers(floor["position"]),size=numbers(floor["size"]),material="floor_mat",group="4")
        ET.SubElement(host,"geom",name="platform_visual",type="box",pos=numbers(floor["position"]),size=numbers(floor["size"]),rgba="1 1 1 1" if floor["visible"] else "1 1 1 0",material="floor_mat",contype="0",conaffinity="0",mass="0")
    for i,obstacle in enumerate(resolved_obstacles(scene) if not scene.legacy else scene.obstacles):
        ET.SubElement(host,"geom",name=obstacle.get("name",f"obstacle_{i}"),type=obstacle["type"],pos=numbers(obstacle["position"]),size=numbers(obstacle["size"]),quat=numbers(quaternion(Rotation.from_euler("xyz",obstacle.get("rotation_deg",[0,0,0]),degrees=True).as_matrix())),rgba=numbers(obstacle.get("color",[.92,.40,.12,1])))
    if not collision_only:
        # The body as its CAD model shows it. It is only drawn: clearance is measured to the obstacles laid round it.
        for i,mesh in enumerate(scene.meshes):
            file=Path(mesh["file"]);file=file if file.is_absolute() else ROOT/file
            ET.SubElement(asset,"mesh",name=f"body_mesh_{i}",file=str(file),inertia="shell")
            mat_attrs={k:str(mesh[k]) for k in ("specular","shininess","reflectance") if k in mesh}
            if mat_attrs:ET.SubElement(asset,"material",name=f"body_mat_{i}",rgba=numbers(mesh.get("color",[.7,.72,.75,1])),**mat_attrs)
            ET.SubElement(host,"geom",name=f"body_mesh_{i}",type="mesh",mesh=f"body_mesh_{i}",rgba=numbers(mesh.get("color",[.7,.72,.75,1])),
                          contype="0",conaffinity="0",mass="0",**({"material":f"body_mat_{i}"} if mat_attrs else {}))
    if collision_only:
        # Space nobody has looked at. It is there only for clearance, where it is measured apart from the things of the scene.
        for i,box in enumerate(scene.unseen):ET.SubElement(host,"geom",name=f"unseen_{i}",type="box",pos=numbers(box[:3]),size=numbers(box[3:]),contype="0",conaffinity="0",mass="0",group="3")
    for i in range(MAX_ANCHORS):
        socket=ET.SubElement(host,"body",name=f"anchor_slot_{i}",pos="0 0 -10")
        if cad:
            anchor_base=cad["anchor_base"];bore=anchor_base["bore"];bottom_m=float(anchor_base["bottom_offset_m"])
            solid={} if collision_only else {"contype":"0","conaffinity":"0"}
            vis_base=cad.get("visual_meshes",{}).get(anchor_base["mesh"]) if not collision_only else None
            base_mesh=vis_base[0]["mesh"] if vis_base else anchor_base["mesh"]
            base_mat={"material":"step_base_mat"} if vis_base else {}
            ET.SubElement(socket,"geom",name=f"socket_{i}",type="mesh",mesh=base_mesh,pos=numbers(anchor_base["pos_m"]),
                          quat=numbers(anchor_base["quat_wxyz"]),rgba="0.34 0.38 0.44 1",mass="0",**base_mat,**solid)
            if optical_annuli is not None:
                optical_annuli[f"socket_{i}"]={"inner":float(bore["inner_m"]),"outer":float(bore["outer_m"]),"half":float(bore["half_m"]),
                                               "position":np.asarray(bore["pos_m"],dtype=float),"rotation":np.eye(3)}
            panel_mounted=i<len(scene.anchors) and scene.anchors[i].surface=="satellite"
            stand_h=float(scene.surfaces.get("stand_height_m",.12))
            if not scene.legacy and not panel_mounted and stand_h>bottom_m+.006:
                leg_r=float(anchor_base.get("support_radius_m",.037));leg_rad=max(.003,.006*gscale)
                for side in (-1,1):ET.SubElement(socket,"geom",name=f"socket_support_{i}_{side}",type="capsule",fromto=numbers([side*leg_r,0,-stand_h,side*leg_r,0,-bottom_m]),size=str(leg_rad),rgba=".34 .38 .44 1",mass="0",**solid)
        else:
            optics.annulus(socket,f"socket_{i}",.045,.021,.008,color=".25 .48 .60 1")
            optics.annulus(socket,f"socket_ring_{i}",.026,.0215,.004,position=(0,0,.009),color=".72 .85 .9 1")
            if not scene.legacy:
                # The dynamics hold a docked end by a weld, with no contact at the socket.
                # For clearance checks the anchor is a solid thing like any obstacle:
                # its two legs and the socket they carry.
                solid={} if collision_only else {"contype":"0","conaffinity":"0"}
                for side in (-1,1):ET.SubElement(socket,"geom",name=f"socket_support_{i}_{side}",type="capsule",fromto=numbers([side*.037,0,-.12,side*.037,0,-.012]),size=".006",rgba=".4 .48 .53 1",mass="0",**solid)
                if collision_only:ET.SubElement(socket,"geom",name=f"socket_solid_{i}",type="cylinder",fromto="0 0 -.008 0 0 .013",size=".045",mass="0")
            ET.SubElement(socket,"geom",type="box",pos=".034 0 .014",size=".008 .006 .004",rgba="1 .72 .2 1",contype="0",conaffinity="0",mass="0")
            for marker,angle in enumerate((0,120,240)):
                a=np.deg2rad(angle);ET.SubElement(socket,"geom",name=f"dock_feature_{i}_{marker}",type="cylinder",pos=numbers([.0235*np.cos(a),.0235*np.sin(a),.0155]),size=".0018 .0015",rgba=(".08 .09 .1 1" if marker!=1 else ".95 .95 .95 1"),contype="0",conaffinity="0",mass="0")
    for i,holder in enumerate(scene.holders):
        # A stand for one work part: a ring the part hangs in, on a post. Like an anchor it is only solid for clearance checks,
        # where the room it keeps round a stored part is one cylinder.
        pose=np.asarray(holder["pose"],dtype=float);stand=tooling.HOLDER_STAND_M
        rack=ET.SubElement(host,"body",name=f"holder_{i}",pos=numbers(pose[:3,3]),quat=numbers(quaternion(pose[:3,:3])))
        optics.annulus(rack,f"holder_ring_{i}",.044,.032,.005,position=(0,0,.032),color=".55 .62 .70 1")
        ET.SubElement(rack,"geom",name=f"holder_post_{i}",type="capsule",fromto=numbers([.05,0,.032,.05,0,stand]),size=".006",rgba=".4 .48 .53 1",contype="0",conaffinity="0",mass="0")
        ET.SubElement(rack,"geom",name=f"holder_foot_{i}",type="cylinder",pos=numbers([0,0,stand-.004]),size=".056 .004",rgba=".4 .48 .53 1",contype="0",conaffinity="0",mass="0")
        if collision_only:ET.SubElement(rack,"geom",name=f"holder_solid_{i}",type="cylinder",fromto=numbers([0,0,0,0,0,stand]),size=str(tooling.HOLDER_RADIUS_M),mass="0")
        for name,tool in tooling.catalogue()["tools"].items():
            stored=ET.SubElement(rack,"body",name=f"stored_{i}_{name}")
            for index,shape in enumerate(tool["shapes"]):
                ET.SubElement(stored,"geom",name=f"stored_{i}_{name}_{index}",type=shape["type"],size=numbers(shape["size"]),pos=numbers(shape["pos"]),rgba=numbers(shape.get("color",[.5,.5,.5,1])),
                              mass="0",group=str(UNUSED_GROUP),contype="0",conaffinity="0")
    for end,color in (("A","0.18 0.8 0.63 .6"),("B","0.2 0.55 0.95 .6")):
        fixture = ET.SubElement(host,"body",name=f"fixture_{end}",pos="0 0 -2")
        ET.SubElement(fixture,"geom",type="box",size="0.028 0.028 0.012",rgba=color if scene.legacy else "0 0 0 0",contype="0",conaffinity="0",mass="0",group="3")
        ET.SubElement(fixture,"site",name=f"fixture_site_{end}",size="0.007",rgba=color,group="3")
    target = ET.SubElement(host,"body",name="target",pos="0 0 -2")
    ET.SubElement(target,"site",name="target_site",type="sphere",size="0.012",rgba="1 .76 .2 .9",group="3")
    for i,color in enumerate(("1 .25 .2 1",".3 1 .4 1",".3 .65 1 1")):
        tip = np.zeros(3); tip[i] = .07
        ET.SubElement(target,"geom",type="capsule",size=".002",fromto=numbers(np.r_[np.zeros(3),tip]),rgba=color,contype="0",conaffinity="0",mass="0",group="3")
    base = ET.SubElement(world,"body",name="gripper_A",pos=numbers(config["root_position_m"]))
    ET.SubElement(base,"freejoint",name="floating_base")
    ET.SubElement(base,"geom",name="gripper_A_geom",type="box",size=".028 .023 .018",mass=str(config.gripper_mass["A"]),rgba=".17 .72 .58 1",group="4",**({} if cad is None else {"contype":"0","conaffinity":"0"}))
    add_cad_segment(base,"gripper_A")
    if cad is None:optics.annulus(base,"gripper_A_visual",.035,.0265,GRIPPER_VISUAL_HALF_M,position=(0,0,GRIPPER_VISUAL_CENTER_M),color=".17 .72 .58 1")
    ET.SubElement(base,"site",name="tcp_A",size=".009",rgba=".25 1 .75 1",group="3")
    eye(base,"A")
    colors = [".78 .83 .85 1",".25 .5 .7 1",".75 .8 .84 1",".9 .64 .21 1",".75 .8 .84 1",".25 .5 .7 1",".78 .83 .85 1"]
    parent = base
    for i in range(7):
        fixed = k.first_frame if i == 0 else k.bends[i-1]
        pos_i = k.base_joint_offset if i == 0 else k.link_offsets[i-1]
        # A rigid 90-degree bracket belongs to the upstream link. Its outgoing
        # motor axis has one hinge; no ball/universal joints are introduced.
        housing=ET.SubElement(parent,"body",name=f"motor_housing_{i+1}",pos=numbers(pos_i),quat=numbers(quaternion(fixed)))
        # The green gripper already encloses the first motor. A second dark
        # annulus overlapped it and protruded around the docking face.
        if cad is None:
            if i:ET.SubElement(housing,"geom",name=f"stator_{i+1}",type="cylinder",size=".026 .014",rgba=".15 .19 .22 1",contype="0",conaffinity="0",mass="0")
            if i:
                incoming=fixed.T @ np.array([0,0,-.035])
                ET.SubElement(housing,"geom",name=f"rigid_elbow_{i+1}",type="capsule",fromto=numbers(np.r_[incoming,[0,0,0]]),size=".017",rgba=".75 .81 .84 1",contype="0",conaffinity="0",mass="0")
            if i==0:optics.annulus(housing,"optical_neck_A",.030,.0255,.016,position=(0,0,.034),color=".75 .81 .84 1")
            else:ET.SubElement(housing,"geom",type="capsule",fromto="0 0 0 0 0 .035",size=".017",rgba=".75 .81 .84 1",contype="0",conaffinity="0",mass="0")
        attributes = {"name":f"link_{i+1}","pos":numbers(pos_i),"quat":numbers(quaternion(fixed))}
        body = ET.SubElement(parent,"body",**attributes)
        add_cad_segment(body,f"link_{i+1}")
        # For a nonzero encoder zero, the body reference includes Rz(-s*z).
        if abs(config.zeros[i]) > 1e-12:
            rz = Rotation.from_rotvec([0,0,-config.signs[i]*config.zeros[i]]).as_matrix()
            body.set("quat",numbers(quaternion(fixed @ rz)))
        joint_dynamics = config.raw.get("joint_dynamics") or {}
        joint_extra = {}
        if "damping_scale" in joint_dynamics:
            joint_extra["damping"] = str(.5 * float(joint_dynamics["damping_scale"]))
        if "frictionloss_nm" in joint_dynamics:
            joint_extra["frictionloss"] = str(float(joint_dynamics["frictionloss_nm"]))
        if not config.continuous[i]:joint_extra["range"]=numbers(config.limits[i])
        ET.SubElement(body,"joint",name=config.names[i],type="hinge",axis=numbers([0,0,config.signs[i]]),**joint_extra)
        # Trim the capsule ends slightly to avoid modelling overlapping joint housings as self-contact.
        direction = k.link_offsets[i]/k.lengths[i]
        trim = .019 if cad is None else min(.005,.2*float(k.lengths[i]))
        ET.SubElement(body,"geom",name=f"link_geom_{i+1}",type="capsule",fromto=numbers(np.r_[trim*direction,(k.lengths[i]-trim)*direction]),size=str(config["link_radius_m"]),mass=str(config["link_mass_kg"][i]),rgba=colors[i],group="4" if (cad is not None or i in (0,6)) else "0",**({} if cad is None else {"contype":"0","conaffinity":"0"}))
        if cad is None:
            if i in (0,6):optics.annulus(body,f"optical_tube_{i+1}",.028,.025,(k.lengths[i]-.038)/2,position=(0,0,k.lengths[i]/2),color=colors[i])
            if i==0:optics.annulus(body,"joint_visual_1",.033,.027,.004,position=(0,0,.020),color=colors[i])
            else:ET.SubElement(body,"geom",name=f"joint_visual_{i+1}",type="cylinder",pos="0 0 .017",size=".026 .004",rgba=colors[i],contype="0",conaffinity="0",mass="0")
            ET.SubElement(body,"geom",name=f"rotor_marker_{i+1}",type="box",pos=".029 0 .024" if i==0 else ".019 0 .022",size=".003 .003 .001" if i==0 else ".008 .003 .001",rgba="1 .72 .2 1",contype="0",conaffinity="0",mass="0")
        if i==0:_tool_bodies(body,"A",[0,0,float(k.link_offsets[0][2])+tooling.catalogue()["mount"]["offset_m"]],"1 0 0 0")
        # The T of end B is the bracket that carries the seventh joint; the docking interface turns under it.
        if i==6:_tool_bodies(housing,"B",[0,0,-tooling.catalogue()["mount"]["offset_m"]],"0 1 0 0")
        parent = body
    end_attrs = {"name":"gripper_B","pos":numbers(k.link_offsets[-1])}
    if not np.allclose(k.tcp_b_relative,np.eye(3),atol=1e-12):
        end_attrs["quat"]=numbers(quaternion(k.tcp_b_relative))
    end = ET.SubElement(parent,"body",**end_attrs)
    ET.SubElement(end,"geom",name="gripper_B_geom",type="box",size=".028 .023 .018",mass=str(config.gripper_mass["B"]),rgba=".18 .48 .85 1",group="4",**({} if cad is None else {"contype":"0","conaffinity":"0"}))
    if cad is None:optics.annulus(end,"gripper_B_visual",.035,.0265,GRIPPER_VISUAL_HALF_M,position=(0,0,-GRIPPER_VISUAL_CENTER_M),color=".18 .48 .85 1")
    ET.SubElement(end,"site",name="tcp_B",size=".009",rgba=".3 .7 1 1",group="3")
    eye(end,"B")
    if scene.prop:
        board=ET.SubElement(host,"body",name="logo_board",pos="0 0 -5")
        width,thickness,height=scene.prop.get("size_m",[.4,.012,.104347826])
        ET.SubElement(board,"geom",name="board_back",type="box",size=numbers([width/2,thickness/2,height/2]),rgba=".87 .89 .91 1",contype="0",conaffinity="0",mass="0")
        if (ROOT/"assets"/logo_file).is_file():
            ET.SubElement(board,"geom",type="mesh",mesh="logo_mesh",material="logo_material",contype="0",conaffinity="0",mass="0")
        if cad is not None:
            anchor_base=cad["anchor_base"];bore=anchor_base["bore"];bottom_m=float(anchor_base["bottom_offset_m"])
            port_in_board=np.linalg.inv(np.asarray(scene.prop["board_pose"],dtype=float)) @ scene.prop_grasp_pose("A")
            ab_local=port_in_board @ transform(Rotation.from_quat(anchor_base["quat_wxyz"],scalar_first=True).as_matrix(),anchor_base["pos_m"])
            vis_base=cad.get("visual_meshes",{}).get(anchor_base["mesh"]) if not collision_only else None
            base_mesh=vis_base[0]["mesh"] if vis_base else anchor_base["mesh"]
            base_mat={"material":"step_base_mat"} if vis_base else {}
            ET.SubElement(board,"geom",name="back_center_mount",type="mesh",mesh=base_mesh,pos=numbers(ab_local[:3,3]),
                          quat=numbers(quaternion(ab_local[:3,:3])),rgba="0.34 0.38 0.44 1",contype="0",conaffinity="0",mass="0",**base_mat)
            if optical_annuli is not None:
                bore_pos=port_in_board[:3,:3] @ np.asarray(bore["pos_m"],dtype=float)+port_in_board[:3,3]
                optical_annuli["back_center_mount"]={"inner":float(bore["inner_m"]),"outer":float(bore["outer_m"]),"half":float(bore["half_m"]),
                                                      "position":bore_pos,"rotation":port_in_board[:3,:3]}
            axis_out=port_in_board[:3,2];port_dist=float(port_in_board[:3,3] @ axis_out)
            gap=port_dist-bottom_m-thickness/2
            if gap>.003:
                c_inner=float(cad.get("connector_bore",{}).get("A",{}).get("inner_m",.011))
                c_outer=max(c_inner+.006,float(bore["inner_m"])*.95)
                c_mid=port_in_board[:3,3]-axis_out*(bottom_m+gap/2)
                optics.annulus(board,"back_center_collar",c_outer,c_inner,gap/2+.001,position=c_mid,rotation=port_in_board[:3,:3],color=".30 .33 .37 1")
        else:
            # The connector's original face is 18 mm behind its TCP. Extend the
            # board-side sleeve to meet that face without moving the end or lens.
            mount_base=.002;mount_tip=.05+GRIPPER_FACE_OFFSET_M
            optics.annulus(board,"back_center_mount",.026,.018,(mount_tip-mount_base)/2,position=(0,(mount_tip+mount_base)/2,0),rotation=Rotation.from_euler("x",90,degrees=True).as_matrix(),color=".1 .13 .16 1")
        ET.SubElement(board,"site",name="board_back_port",pos="0 .05 0",size=".006",rgba=".9 .7 .2 1",group="3")
    world.append(host)
    contact = ET.SubElement(root,"contact")
    if scene.prop:
        # Explicit pairs are required: the carried visual board belongs to the
        # host body, so MuJoCo otherwise filters its collisions with the surfaces.
        for surface in ["ground"]+[o.get("name",f"obstacle_{i}") for i,o in enumerate(scene.obstacles)]:
            ET.SubElement(contact,"pair",geom1="board_back",geom2=surface)
    for left,right in [("gripper_A","link_1"),("link_7","gripper_B")]+[(f"link_{i}",f"link_{i+1}") for i in range(1,7)]:
        ET.SubElement(contact,"exclude",body1=left,body2=right)
    if not collision_only:
        for fault in scene.faults:
            if fault["kind"]!="cell_damage":continue
            # A damaged cell: a scorched patch lying on the surface, to be seen and nothing more.
            normal=np.asarray(fault["normal"],dtype=float);side=np.cross(normal,[1.,0,0] if abs(normal[0])<.9 else [0,1.,0]);side/=np.linalg.norm(side)
            ET.SubElement(host,"geom",name=f"damage_{fault['id']}",type="box",size=".03 .02 .001",pos=numbers(np.asarray(fault["point"])+.0015*normal),
                          quat=numbers(quaternion(np.column_stack((side,np.cross(normal,side),normal)))),rgba=".75 .12 .08 1",contype="0",conaffinity="0",mass="0")
    for i,wing in enumerate(scene.wings):
        # A solar wing: one panel on one hinge. In the dynamics the hinge turns, under a spring that unfolds the panel;
        # for clearance checks the panel stands at the angle it was last reported at.
        length,width,thick=wing["length_m"],wing["width_m"],wing["thickness_m"]
        frame=np.asarray(wing["hinge"],dtype=float) if not collision_only else things.wing_pose(wing)
        panel=ET.SubElement(host,"body",name=f"wing_{i}",pos=numbers(frame[:3,3]),quat=numbers(quaternion(frame[:3,:3])),gravcomp="1")
        if not collision_only:
            ET.SubElement(panel,"joint",name=f"wing_hinge_{i}",type="hinge",axis="0 0 1",range=numbers([0,np.deg2rad(wing["deployed_deg"])]),limited="true",
                          stiffness=str(wing["spring_nm_per_rad"]),springref=str(np.deg2rad(wing["deployed_deg"])),damping=str(wing["damping_nm_s_per_rad"]),armature="0.001")
        wing_meshes=wing.get("meshes",[]) if not collision_only else []
        ET.SubElement(panel,"geom",name=f"wing_{i}_panel",type="box",size=numbers([length/2,thick/2,width/2]),pos=numbers([length/2+.012,0,0]),mass=str(wing["mass_kg"]),
                      rgba="0 0 0 0" if wing_meshes else ".13 .22 .45 1",**({"group":"4"} if wing_meshes else {}))
        if not wing_meshes:
            ET.SubElement(panel,"geom",name=f"wing_{i}_spar",type="capsule",fromto=numbers([0,0,-width/2,0,0,width/2]),size=".008",mass="0",rgba=".75 .78 .82 1",contype="0",conaffinity="0")
        for j,mesh in enumerate(wing_meshes):
            file=Path(mesh["file"]);file=file if file.is_absolute() else ROOT/file
            ET.SubElement(asset,"mesh",name=f"wing_{i}_mesh_{j}",file=str(file),inertia="shell")
            mat_attrs={k:str(mesh[k]) for k in ("specular","shininess","reflectance") if k in mesh}
            if mat_attrs:ET.SubElement(asset,"material",name=f"wing_{i}_mat_{j}",rgba=numbers(mesh.get("color",[.7,.72,.75,1])),**mat_attrs)
            ET.SubElement(panel,"geom",name=f"wing_{i}_mesh_{j}",type="mesh",mesh=f"wing_{i}_mesh_{j}",rgba=numbers(mesh.get("color",[.7,.72,.75,1])),
                          contype="0",conaffinity="0",mass="0",**({"material":f"wing_{i}_mat_{j}"} if mat_attrs else {}))
    for i,socket in enumerate(scene.sockets):
        # A socket for a plug. In the dynamics it is what it is: a bore with a funnel at its mouth, made of flat pieces,
        # standing where it really is. For clearance checks it is one cylinder where the scene says it is.
        depth=socket["depth_m"];bore=things.BORE_RADIUS_M;wall=things.WALL_M;funnel=things.FUNNEL_M
        pose=np.asarray(socket["pose"],dtype=float) if collision_only else things.true_pose(socket)
        outlet=ET.SubElement(host,"body",name=f"outlet_{i}",pos=numbers(pose[:3,3]),quat=numbers(quaternion(pose[:3,:3])))
        if collision_only:
            ET.SubElement(outlet,"geom",name=f"outlet_{i}_solid",type="cylinder",fromto=numbers([0,0,-funnel-.002,0,0,depth+2*wall]),size=str(things.SOCKET_RADIUS_M),mass="0")
        else:
            half=(bore+wall)*np.tan(np.pi/8)
            for k in range(8):
                turn=Rotation.from_euler("z",45*k,degrees=True)
                ET.SubElement(outlet,"geom",name=f"outlet_{i}_wall_{k}",type="box",size=numbers([wall/2,half,depth/2]),pos=numbers(turn.apply([bore+wall/2,0,depth/2])),quat=numbers(quaternion(turn.as_matrix())),rgba=".30 .36 .44 1",mass="0")
                lean=turn*Rotation.from_euler("y",-45,degrees=True)
                ET.SubElement(outlet,"geom",name=f"outlet_{i}_lip_{k}",type="box",size=numbers([wall/2,half+funnel*np.tan(np.pi/8),funnel*.75]),pos=numbers(turn.apply([bore+wall/2+funnel/2,0,-funnel/2])),quat=numbers(quaternion(lean.as_matrix())),rgba=".85 .62 .20 1",mass="0")
            ET.SubElement(outlet,"geom",name=f"outlet_{i}_floor",type="cylinder",pos=numbers([0,0,depth+wall/2+.001]),size=numbers([bore+wall,wall/2]),rgba=".30 .36 .44 1",mass="0")
    for i,item in enumerate(scene.objects):
        # A thing to be gripped: a body of its own. In the dynamics it is free, and held by a weld: to the host
        # while it is seated, to a gripper while it is carried. For clearance checks it is put wherever it is said to be.
        pose=things.where(item)
        thing=ET.SubElement(world,"body",name=f"object_{i}",pos=numbers(pose[:3,3]),quat=numbers(quaternion(pose[:3,:3])))
        if not collision_only:ET.SubElement(thing,"freejoint",name=f"object_free_{i}")
        parts=things.shapes(item);volumes=[8*np.prod(half) for _,half,_ in parts]
        for (name,half,place),volume in zip(parts,volumes):
            ET.SubElement(thing,"geom",name=f"object_{i}_{name}",type="box",size=numbers(half),pos=numbers(place[:3,3]),quat=numbers(quaternion(place[:3,:3])),
                          mass=str(item["mass_kg"]*volume/sum(volumes)),rgba=".80 .82 .86 1" if name=="body" else ".95 .55 .15 1")
    eq = ET.SubElement(root,"equality")
    if not collision_only:
        for i in range(len(scene.objects)):
            ET.SubElement(eq,"weld",name=f"object_seat_{i}",body1=f"object_{i}",body2="host",active="true",solref=".004 1",solimp=".99 .999 .001")
            for end in "AB":ET.SubElement(eq,"weld",name=f"object_grip_{i}_{end}",body1=f"object_{i}",body2=f"tool_{end}_gripper",active="false",solref=".004 1",solimp=".99 .999 .001")
        if lock_gears:
            ratios=lock_gears["ratios_from_motor"]
            r_idler=float(ratios["idler"]);r_ring_from_idler=float(ratios["ring"])/r_idler
            for end in "AB":
                ET.SubElement(eq,"joint",name=f"gear_stage1_{end}",joint1=f"lock_{end}_idler",joint2=f"lock_{end}_motor",
                              polycoef=f"0 {r_idler:.12g} 0 0 0",solref=".002 1",solimp=".999 .9999 .0001")
                ET.SubElement(eq,"joint",name=f"gear_stage2_{end}",joint1=f"lock_{end}_ring",joint2=f"lock_{end}_idler",
                              polycoef=f"0 {r_ring_from_idler:.12g} 0 0 0",solref=".002 1",solimp=".999 .9999 .0001")
    for end in "AB":
        ET.SubElement(eq,"weld",name=f"anchor_{end}",body1=f"gripper_{end}",body2=f"fixture_{end}",relpose="0 0 0 1 0 0 0",active="false",solref=".004 1",solimp=".99 .999 .001")
    # Holds the host where it is; released, the host floats free.
    ET.SubElement(eq,"weld",name="host_hold",body1="host",active="true",solref=".004 1",solimp=".99 .999 .001")
    actuators = ET.SubElement(root,"actuator")
    for name in config.names:
        ET.SubElement(actuators,"position",name=f"motor_{name}",joint=name,kp=str(config["servo_kp"]),kv=str(config["servo_kd"]),forcelimited="true",forcerange=numbers([-config["torque_limit_nm"],config["torque_limit_nm"]]))
    if lock_gears:
        lock_lim=float(config.clamp.get("torque_abort_nm",5.))
        for end in "AB":
            ET.SubElement(actuators,"position",name=f"lock_drive_{end}",joint=f"lock_{end}_motor",kp="4.0",kv="0.15",forcelimited="true",forcerange=numbers([-lock_lim,lock_lim]))
    return ET.tostring(root,encoding="unicode")


@dataclass
class CollisionResult:
    valid: bool
    reason: str = ""
    pairs: tuple[tuple[str,str,float], ...] = ()


class Physics:
    """A real MuJoCo integration. The only state placement is reset/static checking."""
    def __init__(self, config: RobotConfig, scene: SceneSpec | None = None,*,collision_only=False):
        self.config = config
        self.scene = scene or legacy_scene(config)
        self.kin = Kinematics(config)
        self.optical_annuli={}
        self.xml = build_xml(config,self.scene,optical_annuli=self.optical_annuli,collision_only=collision_only)
        logo_file=self.scene.prop.get("texture","asterdock_logo.png") if self.scene.prop else "asterdock_logo.png"
        # The pictures of the place the scene is in, as files; which place that is, is kept to tell when it has been changed.
        assets={};self.surroundings=None
        # Counted up whenever the sky, the ground or the lamps are changed, for whoever holds pictures of them on a graphics card.
        self.look=0
        if not collision_only:
            place=environment.of(self.scene);self.surroundings=place["id"]
            assets[SKY_FILE],assets[GROUND_FILE]=_pictures(place["id"])
        if config.cad_model is not None:
            asset_dir=config.cad_model["asset_dir"]
            for mesh_name in [*config.cad_model["meshes"],*(mesh for pieces in config.cad_model.get("collision_pieces",{}).values() for mesh in pieces)]:
                key=f"{asset_dir}/{mesh_name}.stl"
                assets[key]=(ROOT/"assets"/key).read_bytes()
            if not collision_only:
                for entries in config.cad_model.get("visual_meshes",{}).values():
                    for item in entries:
                        key=f"{asset_dir}/{item['mesh']}.msh"
                        assets[key]=(ROOT/"assets"/key).read_bytes()
                for gpart in config.cad_model.get("lock_gears",{}).get("parts",()):
                    key=f"{asset_dir}/{gpart['mesh']}.msh"
                    assets[key]=(ROOT/"assets"/key).read_bytes()
                if config.cad_model.get("arm_logo_texture"):
                    tex_key=f"{asset_dir}/{config.cad_model['arm_logo_texture']}"
                    assets[tex_key]=(ROOT/"assets"/tex_key).read_bytes()
        if self.scene.prop and (ROOT/"assets"/logo_file).is_file():assets[logo_file]=(ROOT/"assets"/logo_file).read_bytes()
        self.model = mujoco.MjModel.from_xml_string(self.xml,assets=assets)
        # MuJoCo scales these by stat.extent. Reserved mocap slots at z=-10 m
        # made the old nominal .001 become a 22 mm near clip. Use real meters.
        self.model.vis.map.znear=NEAR_CLIP_M/self.model.stat.extent
        self.model.vis.map.zfar=FAR_CLIP_M/self.model.stat.extent
        self.model.vis.map.shadowclip=2.5/self.model.stat.extent
        self.model.vis.map.shadowscale=0.45
        self.data = mujoco.MjData(self.model)
        self.joint_ids = np.array([self.model.joint(n).id for n in config.names])
        self.qadr = self.model.jnt_qposadr[self.joint_ids]
        self.vadr = self.model.jnt_dofadr[self.joint_ids]
        self._lock_gears = {}
        if not collision_only and config.cad_model and config.cad_model.get("lock_gears"):
            ratios=config.cad_model["lock_gears"]["ratios_from_motor"]
            for end in "AB":
                j_m,j_i,j_r=(self.model.joint(f"lock_{end}_{r}") for r in ("motor","idler","ring"))
                act_id=self.model.actuator(f"lock_drive_{end}").id
                self._lock_gears[end]={
                    "qadr":np.array([int(j_m.qposadr[0]),int(j_i.qposadr[0]),int(j_r.qposadr[0])]),
                    "vadr":np.array([int(j_m.dofadr[0]),int(j_i.dofadr[0]),int(j_r.dofadr[0])]),
                    "ratios":np.array([float(ratios["motor"]),float(ratios["idler"]),float(ratios["ring"])]),
                    "ctrl":int(act_id),
                    "clamp_deg":float(config.anchor_axes[end]["clamp_deg"]),
                }
        self.site_ids = {e:self.model.site(f"tcp_{e}").id for e in "AB"}
        self.eq_ids = {e:self.model.equality(f"anchor_{e}").id for e in "AB"}
        self.host_body = self.model.body("host").id
        self.host_qadr = int(self.model.jnt_qposadr[self.model.joint("host_free").id])
        self.host_vadr = int(self.model.jnt_dofadr[self.model.joint("host_free").id])
        self.host_hold = self.model.equality("host_hold").id
        self.floating = False
        self.fixture_bodies = {e:self.model.body(f"fixture_{e}").id for e in "AB"}
        self.target_body = self.model.body("target").id
        self.anchor_slots=[self.model.body(f"anchor_slot_{i}").id for i in range(MAX_ANCHORS)]
        slot_geoms=[np.flatnonzero(self.model.geom_bodyid==self.model.body(f"anchor_slot_{i}").id) for i in range(MAX_ANCHORS)]
        self._slot_geoms=[(ids,self.model.geom_group[ids].copy()) for ids in slot_geoms]
        self.prop_body=self.model.body("logo_board").id if self.scene.prop else None
        # Every work part on each end: its body, its shapes, and the mass and inertia it has when carried.
        self._tools={}
        for end in tooling.ENDS:
            for name in tooling.names():
                bid=self.model.body(f"tool_{end}_{name}").id
                self._tools[end,name]=(bid,np.flatnonzero(self.model.geom_bodyid==bid),float(self.model.body_mass[bid]),self.model.body_inertia[bid].copy())
        self._end_geoms={end:set(int(g) for g in np.flatnonzero(self.model.geom_bodyid==self.model.body(f"gripper_{end}").id)) for end in "AB"}
        # The parts each holder could be keeping, by holder and name.
        self._stored={(i,name):np.flatnonzero(self.model.geom_bodyid==self.model.body(f"stored_{i}_{name}").id) for i in range(len(self.scene.holders)) for name in tooling.names()}
        self._robot_geom=np.array([self.model.body(int(body)).name.startswith(("gripper_","link_","tool_","motor_housing_")) for body in self.model.geom_bodyid])
        self.sync_tools(recompute=False)
        # The things to be gripped: their bodies, and in the dynamics the welds that seat them and that fix them to a gripper.
        self.object_bodies=[self.model.body(f"object_{i}").id for i in range(len(self.scene.objects))]
        self.object_welds=[] if collision_only else [{"seat":self.model.equality(f"object_seat_{i}").id,**{end:self.model.equality(f"object_grip_{i}_{end}").id for end in "AB"}} for i in range(len(self.scene.objects))]
        # The hinges of the solar wings: the joint, and where its angle and its torque stand in the state.
        self.wing_hinges=[] if collision_only else [(joint.id,int(joint.qposadr[0]),int(joint.dofadr[0])) for joint in (self.model.joint(f"wing_hinge_{i}") for i in range(len(self.scene.wings)))]
        self._seats=[self.model.eq_data[welds["seat"]].copy() for welds in self.object_welds]
        # The fingers of each gripper, with where each stands when the gripper is fully open.
        self._fingers={}
        jaw=tooling.catalogue()["tools"].get("gripper",{}).get("jaw")
        if jaw:
            for end in tooling.ENDS:
                ids=[self.model.geom(f"tool_{end}_gripper_{index}").id for index in jaw["fingers"]]
                self._fingers[end]=(ids,self.model.geom_pos[ids].copy(),float(jaw["open_m"]))
        self.chain_bodies=[self.model.body(name).id for name in ["gripper_A",*[f"link_{i}" for i in range(1,8)],"gripper_B"]]
        self._jacp = np.zeros((3,self.model.nv))
        self._jacr = np.zeros((3,self.model.nv))
        self.desired = config.home.copy()
        self.desired_velocity = np.zeros(7)
        self._kp=float(config["servo_kp"]);self._kd=float(config["servo_kd"]);self._bias=np.zeros(7)
        self.reset()

    def _attach(self,body,pose):
        """Fix a body of the host at a pose given in the scene frame."""
        self.model.body_pos[body]=pose[:3,3]
        self.model.body_quat[body]=quaternion(pose[:3,:3])

    def host_pose(self,data=None):
        """Where the host, and with it the scene frame, is in the world."""
        data = self.data if data is None else data
        state=data.qpos[self.host_qadr:self.host_qadr+7];rotation=np.zeros(9)
        mujoco.mju_quat2Mat(rotation,state[3:])
        return transform(rotation.reshape(3,3),state[:3].copy())

    def to_world(self,pose):
        """A scene-frame pose as it stands in the world."""
        return self.host_pose() @ pose

    def host_state(self):
        """Pose and velocity of the host in the world, for display and recording."""
        velocity=self.data.qvel[self.host_vadr:self.host_vadr+6];state=self.data.qpos[self.host_qadr:self.host_qadr+7]
        rotation=self.host_pose()[:3,:3]
        # A free joint keeps its angular velocity in the body frame.
        return {"position_m":state[:3].tolist(),"quaternion_wxyz":state[3:].tolist(),
                "linear_velocity_m_s":velocity[:3].tolist(),"angular_velocity_rad_s":(rotation @ velocity[3:]).tolist()}

    def place(self, q, support, anchor, data=None):
        data = self.data if data is None else data
        w = self.kin.world(q,support,anchor)
        base = self.host_pose(data) @ w.a
        data.qpos[:3] = base[:3,3]
        data.qpos[3:7] = quaternion(base[:3,:3])
        data.qpos[self.qadr] = q
        data.qvel[:] = 0
        mujoco.mj_forward(self.model,data)

    def reset(self):
        mujoco.mj_resetData(self.model,self.data)
        # Every object is seated where the scene first had it.
        for welds,data in zip(self.object_welds,self._seats):self.model.eq_data[welds["seat"]]=data
        self.model.eq_data[self.host_hold,3:10]=[0,0,0,1,0,0,0]
        self.data.eq_active[self.host_hold]=0 if self.floating else 1
        anchor = self.scene.anchor(self.scene.start_anchor).mate("A")
        initial_q=np.deg2rad(self.scene.initial_q_deg)
        if not self.config.in_limits(initial_q):
            raise ValueError("场景初始姿态超出关节限位")
        self.place(initial_q,"A",anchor)
        self.set_fixture("A",anchor)
        self.data.eq_active[self.eq_ids["A"]] = 1
        self.data.eq_active[self.eq_ids["B"]] = 0
        if self._lock_gears:
            self.snap_lock_gears("A",float(self.config.anchor_axes["A"]["clamp_deg"]))
            self.snap_lock_gears("B",float(self.config.anchor_axes["B"]["release_deg"]))
        self.desired = initial_q.copy()
        self.desired_velocity = np.zeros(7)
        self.sync_anchors()
        if self.scene.prop:
            self.set_prop_pose(np.asarray(self.scene.prop["board_pose"]))
        self.observe()

    def sync_anchors(self,occupied=()):
        for i,mid in enumerate(self.anchor_slots):
            if i<len(self.scene.anchors):
                anchor=self.scene.anchors[i]
                self._attach(mid,anchor.pose)
                # Support status is an interface overlay, not a change to the
                # anchor's real optical appearance used for visual servoing.
                self.model.geom_rgba[self.model.geom(f"socket_{i}").id]=[.34,.38,.44,1] if self.config.cad_model is not None else [.25,.48,.60,1]
            else:
                self.model.body_pos[mid]=[0,0,-10]
            # A slot without an anchor is not part of the scene: it is neither
            # drawn nor lit. Only the anchors in use reach the renderer.
            ids,groups=self._slot_geoms[i]
            self.model.geom_group[ids]=groups if i<len(self.scene.anchors) else UNUSED_GROUP
        self.sync_surfaces()

    def sync_tools(self,recompute=True):
        """Bring in the work part each end carries, as the scene has it, and park the rest: unseen, untouchable and weightless."""
        carried=tooling.mounted(self.scene);changed=False
        for (end,name),(bid,geoms,mass,inertia) in self._tools.items():
            on=carried[end]==name
            changed|=bool(self.model.body_mass[bid]>0)!=on
            self.model.geom_group[geoms]=0 if on else UNUSED_GROUP
            self.model.geom_contype[geoms]=self.model.geom_conaffinity[geoms]=1 if on else 0
            self.model.body_mass[bid]=mass if on else 0;self.model.body_inertia[bid]=inertia if on else 0
        for (i,name),geoms in self._stored.items():
            self.model.geom_group[geoms]=0 if self.scene.holders[i]["tool"]==name else UNUSED_GROUP
        if changed:
            if recompute:self._recompute()
            else:mujoco.mj_setConst(self.model,self.data)
        return changed

    def sync_surfaces(self):
        if self.scene.legacy:return
        changed=False
        for key,surface in surface_layout(self.scene).items():
            for name in (("ground","platform_visual") if key=="ground" else (key,)):
                gid=self.model.geom(name).id
                if not np.allclose(self.model.geom_pos[gid],surface["position"],atol=1e-12) or not np.allclose(self.model.geom_size[gid],surface["size"],atol=1e-12):
                    self.model.geom_pos[gid]=surface["position"];self.model.geom_size[gid]=surface["size"];changed=True
                if name=="platform_visual":self.model.geom_rgba[gid,3]=float(surface["visible"])
        if changed:
            # Rebuild static collision bounds, preserving the live integration
            # state while changing only the supporting scene geometry.
            self._recompute()

    def set_prop_pose(self,pose):
        if self.prop_body is not None:
            self._attach(self.prop_body,pose)
            mujoco.mj_forward(self.model,self.data)

    def prop_pose(self):
        if self.prop_body is None:raise ValueError("没有展示牌")
        body=self.prop_body
        return transform(Rotation.from_quat(self.model.body_quat[body],scalar_first=True).as_matrix(),self.model.body_pos[body].copy())

    @property
    def q(self):
        return self.data.qpos[self.qadr].copy()

    @property
    def qvel(self):
        return self.data.qvel[self.vadr].copy()

    def tcp(self, end):
        """Pose of an end in the scene frame, the frame all planning uses."""
        sid = self.site_ids[end]
        rotation=self.data.xmat[self.host_body].reshape(3,3)
        return transform(rotation.T @ self.data.site_xmat[sid].reshape(3,3),rotation.T @ (self.data.site_xpos[sid]-self.data.xpos[self.host_body]))

    def body_pose(self,body):
        """Pose of a body in the scene frame."""
        rotation=self.data.xmat[self.host_body].reshape(3,3)
        return transform(rotation.T @ self.data.xmat[body].reshape(3,3),rotation.T @ (self.data.xpos[body]-self.data.xpos[self.host_body]))

    def wing_state(self,index):
        """How far a wing has unfolded and how fast it is turning, rad and rad/s."""
        _,position,velocity=self.wing_hinges[index]
        return float(self.data.qpos[position]),float(self.data.qvel[velocity])

    def confine_wing(self,index,low,high):
        """Let a wing's hinge turn only between two angles."""
        self.model.jnt_range[self.wing_hinges[index][0]]=[low,high]

    def wing_push(self,index):
        """The torque about a wing's hinge of whatever is touching its panel, N·m, positive the way it unfolds."""
        body=self.model.body(f"wing_{index}").id;geoms=set(int(g) for g in np.flatnonzero(self.model.geom_bodyid==body))
        origin=self.data.xpos[body];axis=self.data.xmat[body].reshape(3,3)[:,2];total=0.;wrench=np.zeros(6);data=self.data
        for number in range(data.ncon):
            contact=data.contact[number];first=contact.geom1 in geoms;second=contact.geom2 in geoms
            if first==second:continue
            mujoco.mj_contactForce(self.model,data,number,wrench)
            force=contact.frame.reshape(3,3).T @ wrench[:3]
            total+=float(np.cross(contact.pos-origin,force if second else -force) @ axis)
        return total

    def contact_force(self,geoms):
        """The sum of the contact forces on a set of shapes, N, in the scene frame."""
        total=np.zeros(3);wrench=np.zeros(6);data=self.data
        for index in range(data.ncon):
            contact=data.contact[index];first=contact.geom1 in geoms;second=contact.geom2 in geoms
            if first==second:continue
            mujoco.mj_contactForce(self.model,data,index,wrench)
            # The force is given in the contact's own frame, as geom1 acts on geom2.
            force=contact.frame.reshape(3,3).T @ wrench[:3]
            total+=force if second else -force
        return data.xmat[self.host_body].reshape(3,3).T @ total

    def end_wrench(self,end):
        """The six-component contact force and torque (N, N·m) on an end and any work part it carries, in its outward docking frame."""
        from .observation import docking_frame
        geoms=set(self._end_geoms[end])
        carried=self.scene.tools[end]
        if carried is not None:
            geoms.update(int(g) for g in self._tools[end,carried][1])
        frame=docking_frame(self.to_world(self.tcp(end)),end);origin=frame[:3,3];axes=frame[:3,:3]
        force_total=np.zeros(3);torque_total=np.zeros(3);wrench=np.zeros(6);data=self.data
        for index in range(data.ncon):
            contact=data.contact[index];first=contact.geom1 in geoms;second=contact.geom2 in geoms
            if first==second:continue
            mujoco.mj_contactForce(self.model,data,index,wrench)
            basis=contact.frame.reshape(3,3).T
            force=basis @ wrench[:3];moment=basis @ wrench[3:]
            if first:
                force=-force;moment=-moment
            force_total+=force
            torque_total+=moment+np.cross(contact.pos-origin,force)
        return np.r_[axes.T @ force_total,axes.T @ torque_total]

    def set_fingers(self,end,opening):
        """Show the fingers of an end's gripper this far apart."""
        ids,rest,wide=self._fingers[end]
        positions=rest.copy();positions[:,0]-=np.sign(rest[:,0])*(wide-opening)/2
        self.model.geom_pos[ids]=positions

    def place_object(self,index,pose):
        """Put an object at a pose in the scene frame, without moving it there."""
        address=int(self.model.jnt_qposadr[self.model.joint(f"object_free_{index}").id]);world=self.to_world(np.asarray(pose,dtype=float))
        self.data.qpos[address:address+3]=world[:3,3];self.data.qpos[address+3:address+7]=quaternion(world[:3,:3])
        mujoco.mj_forward(self.model,self.data)

    def seat_object(self,index,pose):
        """Make a pose in the scene frame the one an object is held at when it is seated."""
        back=np.linalg.inv(np.asarray(pose,dtype=float));weld=self.object_welds[index]["seat"]
        self.model.eq_data[weld,3:6]=back[:3,3];self.model.eq_data[weld,6:10]=quaternion(back[:3,:3])

    def weld_object(self,index,end):
        """Fix an object to an end's gripper as it stands to it now, and let its seat go."""
        welds=self.object_welds[index];model=self.model
        relative=np.linalg.inv(self.body_pose(self.object_bodies[index])) @ self.body_pose(model.body(f"tool_{end}_gripper").id)
        model.eq_data[welds[end],3:6]=relative[:3,3];model.eq_data[welds[end],6:10]=quaternion(relative[:3,:3])
        self.data.eq_active[welds[end]]=1;self.data.eq_active[welds["seat"]]=0

    def free_object(self,index,seated):
        """Take an object off whichever gripper has it. Seated, its seat holds it again; otherwise nothing does."""
        welds=self.object_welds[index]
        for end in "AB":self.data.eq_active[welds[end]]=0
        self.data.eq_active[welds["seat"]]=1 if seated else 0

    def set_fixture(self,end,pose):
        self._attach(self.fixture_bodies[end],pose)

    def set_target(self,pose):
        self._attach(self.target_body,pose)

    def _recompute(self):
        """Refresh quantities derived from the model, keeping the integration state."""
        specification=mujoco.mjtState.mjSTATE_INTEGRATION
        state=np.empty(mujoco.mj_stateSize(self.model,specification))
        mujoco.mj_getState(self.model,self.data,state,specification)
        # Recomputing the constants puts every weld back to how the bodies stood at the start.
        # Where things are held now, an object moved to another seat or carried in a gripper, is kept.
        welds=self.model.eq_data.copy()
        mujoco.mj_setConst(self.model,self.data)
        self.model.eq_data[:]=welds
        self.model.vis.map.znear=NEAR_CLIP_M/self.model.stat.extent
        self.model.vis.map.zfar=FAR_CLIP_M/self.model.stat.extent
        self.model.vis.map.shadowclip=2.5/self.model.stat.extent
        self.model.vis.map.shadowscale=0.45
        mujoco.mj_setState(self.model,self.data,state,specification)
        mujoco.mj_forward(self.model,self.data)

    def set_gravity(self,gravity):
        self.model.opt.gravity[:]=gravity

    def surround(self,place_id=None,lighting=None):
        """Put the scene, as it stands, in another place or under another light: the sky, the ground and the lamps of the model are changed, and whoever draws it is told by ``look``.

        The scene's own data is changed with them, so that what is recorded, and what a model made from the scene afresh would show, is the same.
        """
        from .scenarios import check_lighting
        model=self.model
        if place_id is not None and place_id!=(self.scene.environment or self.surroundings):
            place=environment.load(place_id);self.scene.environment=place["id"]
            if self.surroundings is not None and place["id"]!=self.surroundings:
                # The pictures as a model made afresh in that place would hold them, whatever order and sense it keeps a sky's faces in.
                sky,ground=_pictures(place["id"])
                fresh=mujoco.MjModel.from_xml_string(f'<mujoco><asset><texture name="sky" type="skybox" file="{SKY_FILE}" gridsize="6 1" gridlayout="RLUDFB"/><texture name="grid" type="2d" file="{GROUND_FILE}"/></asset></mujoco>',assets={SKY_FILE:sky,GROUND_FILE:ground})
                for name in ("sky","grid"):
                    here,there=model.texture(name).id,fresh.texture(name).id
                    size=int(model.tex_width[here])*int(model.tex_height[here])*int(model.tex_nchannel[here])
                    if size!=int(fresh.tex_width[there])*int(fresh.tex_height[there])*int(fresh.tex_nchannel[there]):raise ValueError(f"环境 {place['id']} 的贴图尺寸与当前环境不一致，不能在运行中换用")
                    model.tex_data[int(model.tex_adr[here]):int(model.tex_adr[here])+size]=fresh.tex_data[int(fresh.tex_adr[there]):int(fresh.tex_adr[there])+size]
                floor,terrain=model.material("floor_mat").id,model.material("terrain_mat").id
                model.mat_texrepeat[floor]=place["ground"]["repeat"];model.mat_reflectance[[floor,terrain]]=place["ground"]["reflectance"]
                model.geom_rgba[model.geom("terrain").id,3]=1. if place["ground"]["terrain"] else 0.
                model.vis.rgba.haze[:3]=place["ground"]["haze"]
                self.surroundings=place["id"]
        if lighting is not None:
            self.scene.lighting=check_lighting(lighting)
            if self.surroundings is not None:
                lit=lights(self.scene.lighting,self.config.cad_model is not None);towards=np.asarray(lit["direction"],dtype=float);towards/=np.linalg.norm(towards)
                model.vis.headlight.diffuse[:]=lit["headlight"];model.vis.headlight.ambient[:]=lit["ambient"]
                model.light_dir[0]=towards;model.light_dir0[0]=towards;model.light_diffuse[0]=lit["lamp"]
                model.light_type[0]=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL if lit["parallel"] else mujoco.mjtLightType.mjLIGHT_SPOT
                model.light_cutoff[0]=75. if self.config.cad_model is not None else 45.
        self.look+=1
        mujoco.mj_forward(model,self.data)

    def set_host(self,*,floating,mass_kg):
        """Let the host float free or hold it where it is, with the given mass."""
        if not np.isfinite(mass_kg) or mass_kg<=0:raise ValueError("航天器质量须为有限正数")
        if mass_kg!=self.model.body_mass[self.host_body]:
            self.model.body_mass[self.host_body]=mass_kg
            # A scene that brings its own inertia keeps its shape: the inertia goes with the mass.
            given=self.scene.host
            self.model.body_inertia[self.host_body]=np.asarray(given["inertia_kg_m2"],dtype=float)*mass_kg/given["mass_kg"] if given else box_inertia(mass_kg,np.asarray(self.config["host_box_size_m"],dtype=float))
            self._recompute()
        if not floating:
            # Hold it at its present pose, not back where it started.
            pose=np.linalg.inv(self.host_pose())
            self.model.eq_data[self.host_hold,3:6]=pose[:3,3];self.model.eq_data[self.host_hold,6:10]=quaternion(pose[:3,:3])
            self.data.qvel[self.host_vadr:self.host_vadr+6]=0
        self.floating=bool(floating)
        self.data.eq_active[self.host_hold]=0 if floating else 1
        mujoco.mj_forward(self.model,self.data)

    def snap_lock_gears(self,end,angle_deg):
        """Place an end's 3-gear locking train directly at the given motor angle (deg)."""
        info=self._lock_gears.get(end)
        if info is None:return
        delta=np.deg2rad(float(angle_deg)-info["clamp_deg"])
        self.data.qpos[info["qadr"]]=delta*info["ratios"]
        self.data.qvel[info["vadr"]]=0.
        self.data.ctrl[info["ctrl"]]=delta
        mujoco.mj_forward(self.model,self.data)

    def command_lock_motor(self,end,angle_deg):
        """Set the MuJoCo lock motor actuator target from the L0/L8 motor angle (deg)."""
        info=self._lock_gears.get(end)
        if info is not None:
            self.data.ctrl[info["ctrl"]]=np.deg2rad(float(angle_deg)-info["clamp_deg"])

    def advance(self):
        """One integration step towards the commanded joint state."""
        # MuJoCo integrates the affine PD actuator implicitly. Feedforward is
        # expressed as a position offset so the TOTAL actuator force remains capped.
        self.data.ctrl[:7] = self.desired+(self._kd*self.desired_velocity+self._bias)/self._kp
        mujoco.mj_step(self.model,self.data)

    def observe(self):
        """Bring positions and the gravity feedforward up to the integrated state."""
        # mj_step integrates qpos after computing kinematics; refresh the observation.
        mujoco.mj_forward(self.model,self.data)
        load=self.data.qfrc_bias.copy()
        # An object carried in a gripper is a known load: its weight is fed forward like the arm's own.
        for index,welds in enumerate(self.object_welds):
            for end in "AB":
                if self.data.eq_active[welds[end]]:
                    thing=self.object_bodies[index]
                    mujoco.mj_jac(self.model,self.data,self._jacp,self._jacr,self.data.xipos[thing],self.model.body(f"tool_{end}_gripper").id)
                    load-=self._jacp.T @ (self.model.body_mass[thing]*self.model.opt.gravity)
        bias=load[self.vadr].copy()
        if self.data.eq_active[self.eq_ids["B"]] and not self.data.eq_active[self.eq_ids["A"]]:
            # With B fixed, base motion is dependent on the seven joint
            # velocities: J_base v_base + J_joint qdot = 0. Project gravity
            # through that constraint; reusing A-fixed bias is incorrect.
            mujoco.mj_jacSite(self.model,self.data,self._jacp,self._jacr,self.site_ids["B"])
            jac=np.vstack((self._jacp,self._jacr))
            base_map=-np.linalg.solve(jac[:,:6],jac[:,self.vadr])
            bias+=base_map.T @ load[:6]
        self._bias=bias

    def step(self, steps=1):
        for _ in range(steps):self.advance()
        self.observe()

    def hold(self):
        self.desired = self.q
        self.desired_velocity[:] = 0

    @property
    def finite(self):
        return bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())

    def penetration(self):
        """How deep the deepest contact of the robot reaches into geometry, in metres; zero without one.

        What an object does to the scene when it is let go is not the robot's doing.
        """
        if not self.data.ncon:return 0.
        contact=self.data.contact;own=self._robot_geom[contact.geom1]|self._robot_geom[contact.geom2]
        return float(-contact.dist[own].min()) if own.any() else 0.

    def chain_positions(self):
        """World positions of the two ends and the seven links between them."""
        return self.data.xpos[self.chain_bodies]

    def arm_momentum(self,anchor):
        """The arm's angular momentum about an anchor given in the scene frame, and its linear momentum; world frame."""
        model,data=self.model,self.data
        mujoco.mj_subtreeVel(model,data)
        root=self.chain_bodies[0]
        linear=model.body_subtreemass[root]*data.subtree_linvel[root]
        x,y,z=data.subtree_com[root]-self.to_world(anchor)[:3,3]
        angular=data.subtree_angmom[root]+(y*linear[2]-z*linear[1],z*linear[0]-x*linear[2],x*linear[1]-y*linear[0])
        return angular,linear

    def capture(self):
        """The whole physical state: what is integrated, where the fixtures stand, what is commanded."""
        model=self.model;specification=mujoco.mjtState.mjSTATE_INTEGRATION
        state=np.empty(mujoco.mj_stateSize(model,specification));mujoco.mj_getState(model,self.data,state,specification)
        return {"state":state,"body_pos":model.body_pos.copy(),"body_quat":model.body_quat.copy(),"eq_data":model.eq_data.copy(),"jnt_range":model.jnt_range.copy(),
                "desired":self.desired.copy(),"desired_velocity":self.desired_velocity.copy(),"bias":self._bias.copy(),"floating":self.floating}

    def restore(self,snapshot):
        """Put a captured state back, exactly. Nothing is simulated in doing so."""
        model=self.model
        model.body_pos[:]=snapshot["body_pos"];model.body_quat[:]=snapshot["body_quat"];model.eq_data[:]=snapshot["eq_data"]
        if "jnt_range" in snapshot:model.jnt_range[:]=snapshot["jnt_range"]
        mujoco.mj_setState(model,self.data,snapshot["state"],mujoco.mjtState.mjSTATE_INTEGRATION)
        self.desired=snapshot["desired"].copy();self.desired_velocity=snapshot["desired_velocity"].copy();self._bias=snapshot["bias"].copy();self.floating=snapshot["floating"]
        mujoco.mj_forward(model,self.data)


class CollisionChecker:
    """Clearance queries for one support arrangement of one scene.

    A configuration is valid when every robot body keeps the configured motion
    clearance from the scene and from itself. A joint-space segment is valid
    when that holds along the whole segment: the checker advances by no more
    than the measured spare clearance allows any point of the robot to travel,
    so nothing between two queries can come closer than the clearance.
    """

    # Distances are measured up to this far; anything beyond is "at least this".
    HORIZON_M=.05
    # A carried board rests on the floor when it is picked up and put down.
    PAYLOAD_CONTACT_M=-.0002
    # Advancing by less than this means the segment grazes the clearance.
    MIN_ADVANCE_M=.00025

    @measured('collision_checker_builds','model_build_seconds')
    def __init__(self, config: RobotConfig, support="A", anchor=None, scene: SceneSpec | None = None, payload=None):
        self.physics = Physics(config,scene,collision_only=True)
        self.support = support
        self.anchor = transform(position=config["root_position_m"]) if anchor is None else anchor.copy()
        self.data = mujoco.MjData(self.physics.model)
        self.config = config
        self.calls = 0
        self._pose_cache={};self._edge_cache={}
        model=self.physics.model
        # A scene the robot has not yet been run in asks for more room than the usual.
        self.clearance_m=float(config["motion_clearance_m"])*self.physics.scene.clearance_factor
        self._robot_geoms=np.array([model.body(int(bid)).name.startswith(('gripper_','link_','tool_')) for bid in model.geom_bodyid])
        # An end meets an anchor only along the anchor's own axis: seated on it,
        # or on the straight line in or out. There the end and the link next to
        # it are let near that anchor; everywhere else the anchor is an obstacle.
        names=[model.body(int(bid)).name for bid in model.geom_bodyid]
        end_b=("gripper_B","link_7","link_6") if config.cad_model is not None else ("gripper_B","link_7")
        self._end_of_geom=np.array([0 if name in ("gripper_A","link_1") else 1 if name in end_b else -1 for name in names])
        # A work part belongs to the T of its end. Seen from the camera in the docking interface it is behind, never in the way.
        self._tool_end=np.array([0 if name.startswith("tool_A_") else 1 if name.startswith("tool_B_") else -1 for name in names])
        # A work part changes hands at a holder along the holder's own axis. There the T of the end, with what it
        # carries and the links next to it, is let near that holder; everywhere else the holder is an obstacle.
        flange_b=("link_5","link_6","link_7","gripper_B") if config.cad_model is not None else ("link_6","link_7","gripper_B")
        self._flange_of_geom=np.array([0 if name in ("gripper_A","link_1","link_2") or name.startswith("tool_A_") else 1 if name in flange_b or name.startswith("tool_B_") else -1 for name in names])
        self._holder_of_geom=np.array([int(name.split("_")[1]) if name.startswith(("holder_","stored_")) else -1 for name in names])
        self._holders=[np.asarray(holder["pose"],dtype=float) for holder in self.physics.scene.holders]
        self._flanges=[model.body(f"tool_{end}_{tooling.names()[0]}").id for end in tooling.ENDS]
        # Things to be gripped. One that is carried goes with the gripper that has it and is checked as part of what moves;
        # the others are obstacles, except to a gripper coming straight in on the handle.
        self._object_of_geom=np.array([int(name.split("_")[1]) if name.startswith("object_") else -1 for name in names])
        self._grasps=[np.asarray(item["handle"]["pose"],dtype=float) for item in self.physics.scene.objects]
        self._held=[(index,"AB".index(item["held"]["end"]),np.asarray(item["held"]["offset"],dtype=float)) for index,item in enumerate(self.physics.scene.objects) if item.get("held")]
        self._grippers=[model.body(f"tool_{end}_gripper").id if "gripper" in tooling.names() else -1 for end in tooling.ENDS]
        self._gripper_of_geom=np.array([0 if name=="tool_A_gripper" else 1 if name=="tool_B_gripper" else -1 for name in names])
        self._tip_m=float(tooling.catalogue()["tools"].get("gripper",{}).get("tip_m",0.))
        # A socket is an obstacle, except to a plug coming straight in along its axis.
        self._outlet_of_geom=np.array([int(name.split("_")[1]) if name.startswith("outlet_") else -1 for name in names])
        plug_a=("tool_A_plug","link_1") if config.cad_model is not None else ("tool_A_plug",)
        plug_b=("tool_B_plug","link_6") if config.cad_model is not None else ("tool_B_plug",)
        self._plug_of_geom=np.array([0 if name in plug_a else 1 if name in plug_b else -1 for name in names])
        self._outlets=[(np.asarray(socket["pose"],dtype=float),float(socket["depth_m"])) for socket in self.physics.scene.sockets]
        self._plugs=[model.body(f"tool_{end}_plug").id if "plug" in tooling.names() else -1 for end in tooling.ENDS]
        self._plug_tip_m=float(tooling.catalogue()["tools"].get("plug",{}).get("tip_m",0.))
        # A wing is an obstacle where it was last reported, except to a plug pushing square on its panel.
        self._wing_of_geom=np.array([int(name.split("_")[1]) if name.startswith("wing_") else -1 for name in names])
        self._wings=[(things.wing_pose(wing),wing["length_m"],wing["width_m"]) for wing in self.physics.scene.wings]
        slots={f"anchor_slot_{i}":i for i in range(len(self.physics.scene.anchors))}
        self._slot_of_geom=np.array([slots.get(name,-1) for name in names])
        self._axes=np.array([a.pose[:3,2] for a in self.physics.scene.anchors]);self._seats=np.array([a.pose[:3,3] for a in self.physics.scene.anchors])
        # An anchor known only from a drawing may stand a little way from where it is drawn. Where exactly cannot be checked:
        # an end brought to it by hand is let near it anywhere it may be.
        survey=config.raw.get("calibration",{});self._unsure=np.array([not a.surveyed for a in self.physics.scene.anchors],dtype=bool)
        self._survey_m=float(survey.get("survey_radius_m",0.));self._survey_cos=float(np.cos(np.deg2rad(survey.get("survey_angle_deg",0.))))
        self.payload=None if payload is None else np.asarray(payload,dtype=float).copy()
        # Farthest any point of the moving side can be from each joint axis.
        lengths=self.physics.kin.lengths
        perp=np.array([float(np.hypot(off[0],off[1])) for off in self.physics.kin.link_offsets])
        base_span=float(np.linalg.norm(self.physics.kin.base_joint_offset))
        own_body=.045 if config.cad_model is None else .11*float(config.raw.get("geometry_scale",1.))
        body=own_body+max((tooling.reach(name) for name in tooling.mounted(self.physics.scene).values() if name),default=0.)
        body+=max((float(np.linalg.norm(offset[:3,3]))+things.extent(self.physics.scene.objects[index]) for index,_,offset in self._held),default=0.)
        if self.payload is not None:
            if self.physics.prop_body is None:raise ValueError("载荷需要展示牌场景")
            gid=model.geom("board_back").id
            model.geom_contype[gid]=1
            model.geom_conaffinity[gid]=1
            body+=float(np.linalg.norm(self.payload[:3,3])+np.linalg.norm(model.geom_size[gid]))
        self._reach={"A":np.array([perp[i]+lengths[i+1:].sum() for i in range(7)])+body,"B":np.array([base_span+perp[i]+lengths[:i].sum() for i in range(7)])+body}
        self._pairs=self._candidates();self._span=np.zeros(6)
        self._fog=self._unlooked()
        self._place()

    def _candidates(self):
        """Every pair of shapes whose distance matters: the robot, or what it carries, against anything it may not touch.

        The pairs are those the simulation itself would let collide: of
        different bodies, not parent and child, not excluded by the model.
        """
        model=self.physics.model;carried=set() if self.payload is None else {model.geom("board_back").id}
        holder={int(g):end for index,end,_ in self._held for g in np.flatnonzero(self._object_of_geom==index)};carried|=set(holder)
        solid=[g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
        # Anchor slots beyond the scene's anchors are parked out of the way.
        solid=[g for g in solid if not model.body(int(model.geom_bodyid[g])).name.startswith("anchor_slot_") or self._slot_of_geom[g]>=0]
        # What moves: the robot and what it carries.
        self._moving={g for g in solid if self._robot_geoms[g] or g in carried}
        excluded={int(value) for value in model.exclude_signature}
        weld=model.body_weldid;parent=model.body_parentid;pairs=[]
        for i,a in enumerate(solid):
            for b in solid[i+1:]:
                if not (self._robot_geoms[a] or self._robot_geoms[b] or a in carried or b in carried):continue
                # What is carried does not move against the gripper that carries it.
                if (a in holder and self._gripper_of_geom[b]==holder[a]) or (b in holder and self._gripper_of_geom[a]==holder[b]):continue
                first,second=int(model.geom_bodyid[a]),int(model.geom_bodyid[b])
                if first==second or ((first<<16)+second) in excluded or ((second<<16)+first) in excluded:continue
                if not ((model.geom_contype[a]&model.geom_conaffinity[b]) or (model.geom_contype[b]&model.geom_conaffinity[a])):continue
                one,other=int(weld[first]),int(weld[second])
                # A work part and the link it is fixed to never move against each other.
                if one==other and self._robot_geoms[a] and self._robot_geoms[b]:continue
                # Parent and child do not collide, unless one of them is fixed to the world.
                if one!=other and one and other and (weld[parent[one]]==other or weld[parent[other]]==one):continue
                pairs.append((a,b))
        return np.array(pairs,dtype=int).reshape(-1,2)

    def _unlooked(self):
        """The space nobody has looked at, ready to be measured against: its boxes, and what moves cut into balls.

        There can be thousands of these boxes, far too many to measure one by one against every part of the robot. Each
        moving shape is covered by a row of balls; a box is measured exactly only against a shape one of whose balls comes near it.
        """
        model=self.physics.model;boxes=np.asarray(self.physics.scene.unseen,dtype=float).reshape(-1,6)
        if not len(boxes):return None
        ids=np.array([model.geom(f"unseen_{i}").id for i in range(len(boxes))]);centres=[];owners=[];radii=[]
        for geom in sorted(self._moving):
            centre,half=model.geom_aabb[geom,:3],model.geom_aabb[geom,3:];axis=int(np.argmax(half));thick=float(np.linalg.norm(np.delete(half,axis)))
            count=max(1,int(np.ceil(half[axis]/max(thick,.01))));piece=half[axis]/count
            for index in range(count):
                point=centre.copy();point[axis]+=piece*(2*index+1)-half[axis];centres.append(point);owners.append(geom);radii.append(float(np.hypot(thick,piece)))
        return {"ids":ids,"centre":boxes[:,:3],"half":boxes[:,3:],"local":np.array(centres),"owner":np.array(owners,dtype=int),"radius":np.array(radii)}

    def _near_unlooked(self):
        """The moving shapes that are near space nobody has looked at, each with the box it is near and how far off it is."""
        fog=self._fog;model,data=self.physics.model,self.data;owner=fog["owner"];radius=fog["radius"]
        points=data.geom_xpos[owner]+np.einsum("nij,nj->ni",data.geom_xmat[owner].reshape(-1,3,3),fog["local"])
        low=(points-radius[:,None]).min(axis=0)-self.HORIZON_M;high=(points+radius[:,None]).max(axis=0)+self.HORIZON_M
        close=np.flatnonzero(((fog["centre"]-fog["half"]<=high)&(fog["centre"]+fog["half"]>=low)).all(axis=1))
        if not len(close):return np.zeros((0,2),dtype=int),np.zeros(0)
        # No nearer than this: from the ball to the box, exactly, and the shape is inside its balls.
        gap=np.linalg.norm(np.maximum(np.abs(points[:,None,:]-fog["centre"][close][None])-fog["half"][close][None],0.),axis=2)-radius[:,None]
        ball,box=np.nonzero(gap<self.HORIZON_M)
        if not len(ball):return np.zeros((0,2),dtype=int),np.zeros(0)
        pairs=np.unique(np.column_stack((owner[ball],fog["ids"][close[box]])),axis=0)
        distance=np.array([mujoco.mj_geomDistance(model,data,int(a),int(b),self.HORIZON_M,self._span) for a,b in pairs])
        within=distance<self.HORIZON_M
        return pairs[within],distance[within]

    def _place(self):
        self._origin=np.array([0,0,0,1,0,0,0.]);self._quaternion=np.zeros(4)
        self._base=np.r_[self.anchor[:3,3],quaternion(self.anchor[:3,:3])]

    def with_support(self,support,anchor):
        """Share this immutable model, with independent query state and cache."""
        other=object.__new__(type(self))
        other.physics=self.physics;other.support=support;other.anchor=anchor.copy()
        other.data=mujoco.MjData(self.physics.model)
        other.config=self.config;other.calls=0;other.payload=self.payload
        other.clearance_m=self.clearance_m;other._robot_geoms=self._robot_geoms;other._reach=self._reach
        other._pairs=self._pairs;other._span=np.zeros(6)
        other._end_of_geom=self._end_of_geom;other._tool_end=self._tool_end;other._flange_of_geom=self._flange_of_geom;other._holder_of_geom=self._holder_of_geom;other._holders=self._holders;other._flanges=self._flanges;other._object_of_geom=self._object_of_geom;other._grasps=self._grasps;other._held=self._held;other._grippers=self._grippers;other._gripper_of_geom=self._gripper_of_geom;other._tip_m=self._tip_m;other._outlet_of_geom=self._outlet_of_geom;other._plug_of_geom=self._plug_of_geom;other._outlets=self._outlets;other._plugs=self._plugs;other._plug_tip_m=self._plug_tip_m;other._wing_of_geom=self._wing_of_geom;other._wings=self._wings;other._slot_of_geom=self._slot_of_geom;other._axes=self._axes;other._seats=self._seats
        other._unsure=self._unsure;other._survey_m=self._survey_m;other._survey_cos=self._survey_cos;other._fog=self._fog;other._moving=self._moving
        other._pose_cache={};other._edge_cache={}
        other._place()
        return other

    @measured('collision_checks','collision_seconds')
    def spare(self,q,clearance=None):
        """Spare clearance in metres and the pair that limits it.

        Negative when the configuration is too close. With nothing inside the
        horizon the result is that lower bound and no pair. ``clearance`` asks
        for more room than the configured minimum.
        """
        clearance=self.clearance_m if clearance is None else clearance
        self.calls += 1
        # Collision queries need world geometry, not the mass matrix, gravity,
        # sensors, constraint solution or actuator computations in mj_forward.
        model,data=self.physics.model,self.data
        data.qpos[self.physics.qadr]=q
        if self.support=="B":
            # Find where end A must stand for end B to sit on its anchor.
            data.qpos[:7]=self._origin
            mujoco.mj_kinematics(model,data)
            site=self.physics.site_ids["B"]
            rotation=self.anchor[:3,:3] @ data.site_xmat[site].reshape(3,3).T
            data.qpos[:3]=self.anchor[:3,3]-rotation @ data.site_xpos[site]
            mujoco.mju_mat2Quat(self._quaternion,rotation.ravel());data.qpos[3:7]=self._quaternion
        else:
            data.qpos[:7]=self._base
        mujoco.mj_kinematics(model,data)
        if self.payload is not None:
            site=self.physics.site_ids["B" if self.support=="A" else "A"]
            rotation=data.site_xmat[site].reshape(3,3)
            # The host stands at the origin in these queries, so the scene
            # frame is the world frame.
            board=self.physics.prop_body
            model.body_pos[board]=data.site_xpos[site]+rotation @ self.payload[:3,3]
            mujoco.mju_mat2Quat(self._quaternion,(rotation @ self.payload[:3,:3]).ravel());model.body_quat[board]=self._quaternion
            mujoco.mj_kinematics(model,data)
        if self._held:
            for index,end,offset in self._held:
                body=self._grippers[end];rotation=data.xmat[body].reshape(3,3);thing=self.physics.object_bodies[index]
                model.body_pos[thing]=data.xpos[body]+rotation @ offset[:3,3]
                mujoco.mju_mat2Quat(self._quaternion,(rotation @ offset[:3,:3]).ravel());model.body_quat[thing]=self._quaternion
            mujoco.mj_kinematics(model,data)
        # Distances are measured pair by pair, exactly. The simulation's own
        # contact search is built for shapes that touch; asked about shapes
        # that are merely near, it misses some pairs and misjudges others.
        first,second=self._pairs.T;centres=data.geom_xpos
        gap=np.linalg.norm(centres[first]-centres[second],axis=1)-model.geom_rbound[first]-model.geom_rbound[second]
        near=self._pairs[gap<self.HORIZON_M]
        distance=np.array([mujoco.mj_geomDistance(model,data,int(a),int(b),self.HORIZON_M,self._span) for a,b in near])
        within=distance<self.HORIZON_M
        self._near=near[within],distance[within]
        if self._fog is not None:
            more,off=self._near_unlooked()
            if len(more):self._near=np.concatenate((self._near[0],more)),np.concatenate((self._near[1],off))
        pairs,distance,spare=self._measured(clearance)
        if not len(spare):return self.HORIZON_M-clearance,None
        worst=int(np.argmin(spare))
        return float(spare[worst]),(int(pairs[worst,0]),int(pairs[worst,1]),float(distance[worst]))

    def sightline(self,q,origin,point,end):
        """What a straight line from inside an end to a point meets first, with the arm at q.

        Returns the name of the nearest shape on the line and how far along it
        stands, or None and the distance to the point if nothing is in the
        way. The end the line starts in and the link it is mounted on are not
        counted; markers and parked anchors have no substance.
        """
        self.spare(q)
        model,data=self.physics.model,self.data
        origin=np.asarray(origin,dtype=float);line=np.asarray(point,dtype=float)-origin;length=float(np.linalg.norm(line))
        if length<1e-9:return None,0.
        hit=np.array([-1],dtype=np.int32);groups=np.array([1,1,1,0,1,0],dtype=np.uint8)
        unit=line/length;own="AB".index(end);travelled=0.
        # The camera sits inside its own end, whose solid stand-ins fill the opening it looks through: pass out of them.
        for _ in range(8):
            distance=mujoco.mj_ray(model,data,origin+travelled*unit,unit,groups,1,-1,hit)
            if hit[0]<0 or travelled+distance>=length:break
            if self._end_of_geom[hit[0]]!=own and self._tool_end[hit[0]]!=own:
                return model.geom(int(hit[0])).name or model.body(int(model.geom_bodyid[hit[0]])).name,float(travelled+distance)
            travelled+=distance+1e-4
        return None,length

    ON_AXIS_M=.002
    ON_AXIS_COS=float(np.cos(np.deg2rad(2)))
    AXIS_REACH_M=.1

    def _on_axis(self,end,slot):
        """Whether an end stands on an anchor's axis, facing along it, within the length of the docking line."""
        site=self.physics.site_ids["AB"[end]]
        offset=self.data.site_xpos[site]-self._seats[slot];axis=self._axes[slot];along=float(offset @ axis)
        if self._unsure[slot]:
            return (-self._survey_m<=along<=self.AXIS_REACH_M and float(np.linalg.norm(offset-along*axis))<=self._survey_m
                    and abs(float(self.data.site_xmat[site].reshape(3,3)[:,2] @ axis))>=self._survey_cos)
        return (-self.ON_AXIS_M<=along<=self.AXIS_REACH_M and float(np.linalg.norm(offset-along*axis))<=self.ON_AXIS_M
                and abs(float(self.data.site_xmat[site].reshape(3,3)[:,2] @ axis))>=self.ON_AXIS_COS)

    #: How far out along a holder's axis an end, with the part it carries, counts as coming in or going out.
    HOLDER_REACH_M=.25

    def _at_holder(self,end,holder):
        """Whether the mounting face of an end stands on a holder's axis, facing along it, within the length of the line in and out."""
        body=self._flanges[end];pose=self._holders[holder];axis=pose[:3,2]
        offset=self.data.xpos[body]-pose[:3,3];along=float(offset @ axis)
        return (-self.HOLDER_REACH_M<=along<=self.ON_AXIS_M and float(np.linalg.norm(offset-along*axis))<=self.ON_AXIS_M
                and float(self.data.xmat[body].reshape(3,3)[:,2] @ axis)>=self.ON_AXIS_COS)

    #: How far out along the line into a handle a gripper counts as coming in or going out.
    GRASP_REACH_M=.15
    GRASP_ROLL_COS=float(np.cos(np.deg2rad(3)))

    def _at_grasp(self,end,index):
        """Whether an end's gripper stands on the line into an object's handle: on its axis, facing along it, its fingers either side of the bar."""
        body=self._grippers[end];thing=self.physics.object_bodies[index];rotation=self.data.xmat[body].reshape(3,3)
        frame=self.data.xmat[thing].reshape(3,3) @ self._grasps[index][:3,:3];origin=self.data.xpos[thing]+self.data.xmat[thing].reshape(3,3) @ self._grasps[index][:3,3]
        offset=self.data.xpos[body]+self._tip_m*rotation[:,2]-origin;along=float(offset @ frame[:,2])
        return (-self.GRASP_REACH_M<=along<=2*self.ON_AXIS_M and float(np.linalg.norm(offset-along*frame[:,2]))<=self.ON_AXIS_M
                and float(rotation[:,2] @ frame[:,2])>=self.ON_AXIS_COS and abs(float(rotation[:,0] @ frame[:,0]))>=self.GRASP_ROLL_COS)

    #: How far out along a socket's axis a plug counts as coming in or going out, and how far off the axis it may have been pushed.
    OUTLET_REACH_M=.12
    OUTLET_ACROSS_M=.0055
    OUTLET_COS=float(np.cos(np.deg2rad(3)))

    def _at_outlet(self,end,index):
        """Whether an end's plug stands on the line into a socket: near its axis, facing along it, no deeper than its floor."""
        body=self._plugs[end];pose,depth=self._outlets[index];rotation=self.data.xmat[body].reshape(3,3)
        offset=self.data.xpos[body]+self._plug_tip_m*rotation[:,2]-pose[:3,3];along=float(offset @ pose[:3,2])
        return (-self.OUTLET_REACH_M<=along<=depth+.004 and float(np.linalg.norm(offset-along*pose[:3,2]))<=self.OUTLET_ACROSS_M and float(rotation[:,2] @ pose[:3,2])>=self.OUTLET_COS)

    #: How far either side of a wing's panel a plug pushing on it may stand, and how square to the panel it must be.
    #: The panel turns away as it is pushed, so square is taken broadly.
    WING_REACH_M=.1
    WING_COS=float(np.cos(np.deg2rad(40)))

    def _at_wing(self,end,index):
        """Whether an end's plug stands to a wing as one pushing on its panel: over the panel, near its plane, pointing square at it."""
        body=self._plugs[end];pose,length,width=self._wings[index];rotation=self.data.xmat[body].reshape(3,3)
        local=pose[:3,:3].T @ (self.data.xpos[body]+self._plug_tip_m*rotation[:,2]-pose[:3,3])
        return 0<=local[0]<=length+.02 and abs(local[2])<=width/2 and abs(local[1])<=self.WING_REACH_M and float(rotation[:,2] @ pose[:3,1])>=self.WING_COS

    def _measured(self,clearance):
        pairs,distance=self._near
        # Leave out an end against the anchor whose axis it is on.
        ends=self._end_of_geom[pairs];slots=self._slot_of_geom[pairs]
        end=np.where(ends[:,0]>=0,ends[:,0],ends[:,1]);slot=np.where(slots[:,0]>=0,slots[:,0],slots[:,1])
        keep=np.ones(len(pairs),dtype=bool);known={}
        for i in np.flatnonzero((end>=0)&(slot>=0)):
            key=(int(end[i]),int(slot[i]))
            if key not in known:known[key]=self._on_axis(*key)
            keep[i]=not known[key]
        if self._holders:
            ends=self._flange_of_geom[pairs];racks=self._holder_of_geom[pairs];met={}
            end=np.where(ends[:,0]>=0,ends[:,0],ends[:,1]);rack=np.where(racks[:,0]>=0,racks[:,0],racks[:,1])
            for i in np.flatnonzero((end>=0)&(rack>=0)&keep):
                key=(int(end[i]),int(rack[i]))
                if key not in met:met[key]=self._at_holder(*key)
                keep[i]=not met[key]
        if self._wings:
            plugs=self._plug_of_geom[pairs];wings=self._wing_of_geom[pairs];met={}
            plug=np.where(plugs[:,0]>=0,plugs[:,0],plugs[:,1]);wing=np.where(wings[:,0]>=0,wings[:,0],wings[:,1])
            for i in np.flatnonzero((plug>=0)&(wing>=0)&keep):
                key=(int(plug[i]),int(wing[i]))
                if key not in met:met[key]=self._at_wing(*key)
                keep[i]=not met[key]
        if self._outlets:
            plugs=self._plug_of_geom[pairs];outlets=self._outlet_of_geom[pairs];met={}
            plug=np.where(plugs[:,0]>=0,plugs[:,0],plugs[:,1]);outlet=np.where(outlets[:,0]>=0,outlets[:,0],outlets[:,1])
            for i in np.flatnonzero((plug>=0)&(outlet>=0)&keep):
                key=(int(plug[i]),int(outlet[i]))
                if key not in met:met[key]=self._at_outlet(*key)
                keep[i]=not met[key]
        if self._grasps:
            hands=self._gripper_of_geom[pairs];things_=self._object_of_geom[pairs];met={}
            hand=np.where(hands[:,0]>=0,hands[:,0],hands[:,1]);thing=np.where(things_[:,0]>=0,things_[:,0],things_[:,1])
            for i in np.flatnonzero((hand>=0)&(thing>=0)&keep):
                key=(int(hand[i]),int(thing[i]))
                if key not in met:met[key]=self._at_grasp(*key)
                keep[i]=not met[key]
        pairs,distance=pairs[keep],distance[keep]
        required=np.where(self._robot_geoms[pairs].any(axis=1),clearance,self.PAYLOAD_CONTACT_M)
        return pairs,distance,distance-required

    def check(self,q):
        if not self.config.in_limits(q):
            return CollisionResult(False,"关节超限或包含非法数值")
        spare,worst=self.spare(q)
        if spare>=0:return CollisionResult(True)
        pairs,distance,margin=self._measured(self.clearance_m);name=lambda gid:self.physics.model.geom(int(gid)).name
        close=tuple((name(a),name(b),float(d)) for (a,b),d,m in zip(pairs,distance,margin) if m<0)
        # Space nobody has looked at is said to be that, not given a number.
        said=lambda gid:"未观测空间" if name(gid).startswith("unseen_") else name(gid)
        a,b,d=said(worst[0]),said(worst[1]),worst[2]
        if d>=0:return CollisionResult(False,f"安全间隙不足：{a} / {b}，仅 {d*1000:.1f} mm",close)
        return CollisionResult(False,f"碰撞：{a} / {b}，穿入 {-d*1000:.1f} mm",close)

    def valid(self,q):
        array=np.asarray(q,dtype=float)
        if array.shape!=(7,) or not np.isfinite(array).all():return False
        key=array.tobytes()
        if key in self._pose_cache:
            count('collision_cache_hits');return self._pose_cache[key]
        value=self.check(array).valid
        if len(self._pose_cache)>=32768:self._pose_cache.clear()
        self._pose_cache[key]=value
        return value

    @measured('edge_checks')
    def edge(self,a,b,clearance=None):
        """Whether the straight joint-space segment from a to b keeps clearance throughout."""
        a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
        if a.shape!=(7,) or b.shape!=(7,) or not np.isfinite(a).all() or not np.isfinite(b).all():return False
        clearance=self.clearance_m if clearance is None else clearance
        if clearance>=self.HORIZON_M:raise ValueError("要求的间隙超出了距离查询范围")
        # A segment is the same segment from either end: always sweep it from the same one,
        # so that a path found backwards is judged as it will be when checked forwards.
        if a.tobytes()>b.tobytes():a,b=b,a
        key=(a.tobytes(),b.tobytes(),clearance)
        if key in self._edge_cache:
            count('edge_cache_hits');return self._edge_cache[key]
        result=self._sweep(a,b,clearance)
        if len(self._edge_cache)>=4096:self._edge_cache.clear()
        self._edge_cache[key]=result
        return result

    def _sweep(self,a,b,clearance):
        if not self.config.in_limits(a) or not self.config.in_limits(b):return False
        # Metres travelled by the fastest point of the robot over the segment.
        travel=float(self._reach[self.support] @ np.abs(b-a))
        fraction=0.
        while True:
            spare,_=self.spare(a+(b-a)*fraction,clearance)
            if spare<0:return False
            if fraction>=1:return True
            if spare<self.MIN_ADVANCE_M:
                # Grazing: the end of the segment decides, nothing in between can gain clearance to spare.
                spare=self.MIN_ADVANCE_M
            fraction=min(1.,fraction+spare/travel) if travel>0 else 1.
