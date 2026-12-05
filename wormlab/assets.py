"""Spacecraft as data.

An asset is a folder with a manifest and four files, each standing on its
own: the shape, the mass properties, the anchors and interfaces, and the
moving parts. Each says whether it is a placeholder or measured, and where
it comes from. Putting real data in the place of a placeholder is a matter
of replacing a file; nothing here changes.

    manifest.json    which asset this is, and the names of the four files
    shape.json       the parts of the body: boxes and cylinders, which the robot keeps clear of; and, for a
                     body brought in from a CAD model, the meshes that are drawn in their place
    mass.json        mass, centre of mass and inertia of the whole
    interfaces.json  anchors to stand on, the way round them, tool holders and sockets
    moving.json      what moves: solar wings on hinges, things that can be taken off

An asset is loaded as a scene: its parts are what the robot must keep clear
of, its anchors are where the robot stands, and its mass properties are what
the robot's motion turns when it floats free.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from . import environment
from .config import RobotConfig
from .kinematics import Kinematics,transform
from .surfaces import ANCHOR_STAND_HEIGHT_M

SCHEMA="wormlab.asset/1"
FILES=("shape","mass","interfaces","moving")
STATUSES=("placeholder","measured")


def _frame(z,x=None):
    """A rotation with this +Z and, as nearly as that allows, this +X."""
    z=np.asarray(z,dtype=float);z=z/np.linalg.norm(z)
    x=np.asarray([1.,0,0] if x is None else x,dtype=float);x=x-(x @ z)*z
    if np.linalg.norm(x)<1e-6:x=np.cross(z,[0,1.,0]) if abs(z[1])<.9 else np.cross(z,[0,0,1.])
    x=x/np.linalg.norm(x)
    return np.column_stack((x,np.cross(z,x),z))


def load_asset(folder):
    """Read an asset: its manifest and its four files, checked for what every one of them must say."""
    folder=Path(folder);folder=folder.parent if folder.is_file() else folder
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema")!=SCHEMA:raise ValueError("不支持的资产格式")
    # ``environment`` names the place the asset is in by default (``wormlab.environment``); one that names none is a spacecraft in orbit.
    asset={"id":manifest["id"],"name":manifest["name"],"class":manifest.get("class",""),"note":manifest.get("note",""),"camera":manifest.get("camera",{}),"folder":str(folder),"environment":str(manifest.get("environment") or environment.UNBOUND[True])}
    for part in FILES:
        data=json.loads((folder/manifest["files"][part]).read_text(encoding="utf-8"))
        if data.get("status") not in STATUSES or not isinstance(data.get("source"),str) or not data["source"]:raise ValueError(f"资产 {asset['id']} 的 {part} 须写明 status（placeholder 或 measured）和 source")
        asset[part]=data
    return asset


def _stored(path):
    """A file of an asset as a scene names it: from the program's folder where it lies inside it, so that a scene saved here opens on another machine."""
    from .config import ROOT
    try:return path.relative_to(ROOT).as_posix()
    except ValueError:return str(path)


def provenance(asset):
    """Which of an asset's four files are placeholders and which measured, with where each comes from."""
    return {part:{"status":asset[part]["status"],"source":asset[part]["source"]} for part in FILES}


def _mesh_entry(folder,mesh):
    entry={"file":_stored(folder/mesh["file"]),"color":mesh.get("color",[.7,.72,.75,1])}
    for attr in ("specular","shininess","reflectance"):
        if attr in mesh:entry[attr]=float(mesh[attr])
    return entry


def scene_from_asset(asset,config=None):
    """An asset as a scene the robot can be put on, standing on its first anchor with the other end raised over the next."""
    from .scenarios import Anchor,SceneSpec
    from .scene import CollisionChecker
    config=config or RobotConfig();interfaces=asset["interfaces"];moving=asset["moving"];mass=asset["mass"]
    # A part that is there only to be kept clear of is not drawn: the meshes show the body in its place.
    obstacles=[{"name":part["name"],"type":part["type"],"position":part["position"],"size":part["size"],"rotation_deg":part.get("rotation_deg",[0,0,0]),"color":part.get("color",[.6,.62,.66,1]) if part.get("visible",True) else [0,0,0,0]} for part in asset["shape"]["parts"]]
    folder=Path(asset["folder"]).resolve();meshes=[_mesh_entry(folder,mesh) for mesh in asset["shape"].get("meshes",[])]
    anchors=[]
    for item in interfaces["anchors"]:
        rotation=_frame(item["normal"],item.get("forward"))
        # An anchor stands off the surface it is fixed to, on its two legs.
        anchors.append(Anchor(item["id"],item.get("name",item["id"]),transform(rotation,np.asarray(item["surface_point"],dtype=float)+ANCHOR_STAND_HEIGHT_M*rotation[:,2]),item.get("surface","asset")))
    wings=[]
    for wing in moving.get("wings",[]):
        hinge=wing["hinge"];rotation=_frame(hinge["axis"],hinge["stowed"]) if isinstance(hinge,dict) else None
        extra={"meshes":[_mesh_entry(folder,mesh) for mesh in wing["meshes"]]} if wing.get("meshes") else {}
        wings.append({**wing,"hinge":transform(rotation,hinge["origin"]).tolist() if rotation is not None else hinge,**extra})
    scene=SceneSpec(asset["id"],asset["name"],asset["note"],anchors,[0.]*7,list(interfaces.get("route",[])),interfaces["start"],obstacles,False,dict(asset["camera"]),
                    tools=dict(interfaces.get("tools",{})),holders=list(interfaces.get("holders",[])),objects=list(moving.get("objects",[])),sockets=list(interfaces.get("sockets",[])),wings=wings,
                    host={"mass_kg":float(mass["mass_kg"]),"inertia_kg_m2":[float(v) for v in mass["inertia_kg_m2"]],"com_m":[float(v) for v in mass.get("com_m",[0,0,0])],"asset":asset["id"],"provenance":provenance(asset)},slots=list(interfaces.get("slots",[])),meshes=meshes,inspections=list(interfaces.get("inspections",[])),environment=asset.get("environment",""))
    from .posture import Posture
    start=scene.anchor(scene.start_anchor);first=scene.anchor(scene.route[0]) if scene.route else None
    scale=float(config.raw.get("geometry_scale",1.))
    raised=(first.mate("B") if first is not None else start.mate("B") @ transform(position=[.5*float(np.linalg.norm(np.diff(config.points,axis=0),axis=1).sum()),0,0])).copy()
    raised[:3,3]+=ANCHOR_STAND_HEIGHT_M*scale*(first or start).pose[:3,2]
    kin=Kinematics(config);support_pose=start.mate("A");checker=CollisionChecker(config,"A",support_pose,scene)
    solved=kin.solve(raised,config.home,"A",support_pose,valid=checker.valid,max_attempts=12)
    if not solved.success:
        chosen=next((ik for ik in Posture(kin,"A",support_pose,config.home,[start.pose[:3,2]]).solutions(raised) if checker.valid(ik.q)),None)
        solved=chosen or kin.solve(raised,config.home,"A",support_pose,valid=checker.valid,max_attempts=20)
    if not solved.success:raise ValueError(f"资产 {asset['id']} 上找不到起始姿态：机器人站在 {start.name} 上够不到路线的第一个锚点上方")
    scene.initial_q_deg=[float(v) for v in np.rad2deg(solved.q)]
    return scene


@lru_cache(maxsize=None)
def _scene_data(folder,stamp,config_path=None):
    cfg=RobotConfig(config_path) if config_path else None
    return scene_from_asset(load_asset(folder),config=cfg).to_dict()


def load_asset_scene(path,config=None):
    """The scene of the asset at a path, to its folder or its manifest. Read again whenever one of its files has changed."""
    from .scenarios import SceneSpec
    folder=Path(path);folder=folder.parent if folder.is_file() else folder
    stamp=tuple(sorted((item.name,item.stat().st_mtime_ns) for item in folder.glob("*.json")))
    cfg_key=str(Path(config.path).resolve()) if config is not None else None
    return SceneSpec.from_dict(_scene_data(str(folder.resolve()),stamp,cfg_key))


def asset_folders():
    """The assets there are: those that come with the program, then those brought in on this machine from CAD models.

    What is brought in lies under assets/imported, which the repository leaves out: a customer's model is theirs to share.
    """
    from .config import ROOT
    return [folder for kept in ("satellites","imported") for folder in sorted((ROOT/"assets"/kept).glob("*")) if (folder/"manifest.json").is_file()]
