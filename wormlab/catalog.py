"""What there is to choose from: the robots and the scenes.

As prototypes and product lines multiply, each is a file put in a known
place, and this is where they are listed from. Nothing is registered in
code: a robot is a configuration file, a scene is a scene file or an asset
folder, and what kind of thing each is follows from where it lies.

    config/robot.json        the robot the program starts with, and that tools and evaluation use unless told otherwise
    config/robots/worm_2_0.json  a later robot; where this file is present the window opens on it
    config/robots/*.json     other robots: prototypes, later versions, product lines

    scenes/*.json            the scenes that come with the program
    scenes/examples/*.json   small scenes that each show one thing
    scenes/user/*.json       scenes saved on this machine
    assets/satellites/*      spacecraft that come with the program, placeholders
    assets/imported/*        spacecraft brought in from CAD models on this machine

A robot here is one of a family: seven single-axis joints in a chain, adjacent
joint axes at right angles, a lock at either end. Its lengths, offsets, CAD
shells, limits, masses and speeds are its own. A machine built otherwise is not
a file away.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import ROOT,RobotConfig

ROBOTS=ROOT/"config"/"robots"
#: What the window opens on where a machine has kept no choice of its own: a later robot where its file is present, otherwise config/robot.json. Tools, checks and evaluation keep to config/robot.json, which the scenes and the baselines were made with.
CURRENT=ROBOTS/"worm_2_0.json" if (ROBOTS/"worm_2_0.json").is_file() else ROOT/"config"/"robot.json"
#: The groups of scenes, in the order they are shown: a key, what the group is called, and where its scenes lie.
GROUPS=(("built_in","内置场景","scenes"),("examples","示例场景","scenes/examples"),("user","本机保存的场景","scenes/user"),
        ("satellites","航天器（占位资产）","assets/satellites"),("imported","航天器（由模型导入）","assets/imported"))


def robots():
    """Every robot there is to choose: the one the program starts with, then the others by file name."""
    found=[]
    for path in [ROOT/"config"/"robot.json",*sorted(ROBOTS.glob("*.json"))]:
        raw=json.loads(path.read_text(encoding="utf-8"));points=np.asarray(raw["zero_points_mm"],dtype=float)
        lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
        found.append({"path":path,"id":path.stem if path.parent==ROBOTS else "default","name":raw.get("name",path.stem),"note":raw.get("note",""),
                      "status":raw.get("calibration_status",""),"reach_m":float(lengths.sum())/1000,"links_mm":[float(v) for v in lengths],
                      "limits_deg":(lambda pairs:None if not pairs else [float(min(p[0] for p in pairs)),float(max(p[1] for p in pairs))])([p for p in raw["joint_limits_deg"] if p is not None]),
                      "continuous":[i+1 for i,p in enumerate(raw["joint_limits_deg"]) if p is None]})
    return found


def describe_robot(entry):
    """A robot in a few lines, for whoever is choosing."""
    lines=[f"臂展 {entry['reach_m']*1000:.0f} mm，七段长 "+" / ".join(f"{v:.0f}" for v in entry["links_mm"])+" mm",
           "、".join(part for part in ((f"关节限位 {entry['limits_deg'][0]:.0f}° 至 {entry['limits_deg'][1]:.0f}°" if entry["limits_deg"] else ""),
                                      ("七个关节均可连续旋转" if len(entry["continuous"])==7 else "J"+"、J".join(map(str,entry["continuous"]))+" 可连续旋转" if entry["continuous"] else "")) if part)]
    if entry["status"]:lines.append("标定状态："+{"geometry_reference_only":"几何取自显示模型，未经实物标定"}.get(entry["status"],entry["status"]))
    if entry["note"]:lines.append(entry["note"])
    return "\n".join(lines)


def bind(path,place_id):
    """Write the place a scene is in by default into its own file: a scene saved on this machine, or the manifest of a spacecraft brought in from a model.

    What comes with the program says where it is in the files that are kept with it, and is not changed from the window.
    """
    from . import environment
    from .intent import Refused
    path=Path(path).resolve();place=environment.load(place_id)["id"]
    kept=[(ROOT/"scenes"/"user").resolve(),(ROOT/"assets"/"imported").resolve()]
    if not any(folder in path.parents for folder in kept) or not path.is_file():
        raise Refused("仅本机保存的场景与由模型导入的航天器可设置默认环境；内置场景与随程序提供的资产的默认环境写定于其文件")
    data=json.loads(path.read_text(encoding="utf-8"));data["environment"]=place
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return place


def scenes():
    """Every scene there is to open, group by group: [{"group", "title", "entries": [{"name", "path", "detail"}]}]."""
    from .assets import load_asset,provenance
    listed=[]
    for key,title,place in GROUPS:
        folder=ROOT/place;entries=[]
        if key in ("satellites","imported"):
            for item in sorted(folder.glob("*")):
                if not (item/"manifest.json").is_file():continue
                asset=load_asset(item);marks=provenance(asset);placeholders=[part for part,mark in marks.items() if mark["status"]=="placeholder"]
                words={"shape":"外形","mass":"质量","interfaces":"锚点与接口","moving":"活动部件"}
                caps=[word for word,items in (("太阳翼",asset["moving"].get("wings")),("关键模块探伤点",asset["interfaces"].get("inspections")),("工具座",asset["interfaces"].get("holders")),("可换模块",asset["moving"].get("objects"))) if items]
                detail=asset["note"]+"\n"+f"{len(asset['interfaces']['anchors'])} 个锚点，质量 {asset['mass']['mass_kg']:.0f} kg"+("；含"+"、".join(caps) if caps else "")+"。"
                detail+=("占位数据："+"、".join(words[part] for part in placeholders)+"。" if placeholders else "四部分数据均有实测来源。")
                entries.append({"name":asset["name"],"path":item/"manifest.json","detail":detail})
        else:
            for item in sorted(folder.glob("*.json")):
                data=json.loads(item.read_text(encoding="utf-8"))
                if data.get("schema")!="wormlab.scene/1":continue
                has=[word for word,key_ in (("展示牌","prop"),("工具座","holders"),("可抓取的模块","objects"),("插座","sockets"),("太阳翼","wings")) if data.get(key_)]
                detail=(data.get("description") or "")+f"\n{len(data['anchors'])} 个锚点，{len(data.get('obstacles') or [])} 个障碍物"+("；包含"+"、".join(has) if has else "")+"。"
                entries.append({"name":data["name"],"path":item,"detail":detail.strip()})
        listed.append({"group":key,"title":title,"entries":entries})
    return listed


def stand(scene,config):
    """A scene with the robot of a configuration standing in it.

    A scene's starting posture is joint angles worked out for the robot it was
    made with. Another robot, with other lengths, is put on the same starting
    anchor with its free end raised over the first anchor of the route, as a
    spacecraft asset is opened. Refused where it cannot stand so.
    """
    from .kinematics import Kinematics,transform
    from .planning import LINE_TOLERANCE_M,_linear_cartesian
    from .posture import Posture
    from .scene import CollisionChecker
    from .surfaces import ANCHOR_STAND_HEIGHT_M
    scene=scene.clone();scene.initial_q_deg=[float(v) for v in np.rad2deg(config.home)]
    start=scene.anchor(scene.start_anchor);first=scene.anchor(scene.route[0]) if scene.route else None
    scale=float(config.raw.get("geometry_scale",1.))
    seat=first.mate("B") if first is not None else None
    raised=(seat if seat is not None else start.mate("B") @ transform(position=[.5*float(np.linalg.norm(np.diff(config.points,axis=0),axis=1).sum()),0,0])).copy()
    raised[:3,3]+=ANCHOR_STAND_HEIGHT_M*scale*(first or start).pose[:3,2]
    kin=Kinematics(config);support_pose=start.mate("A");checker=CollisionChecker(config,"A",support_pose,scene)
    chosen=None;fallback=None
    for ik in Posture(kin,"A",support_pose,config.home,[start.pose[:3,2]]).solutions(raised):
        if not checker.valid(ik.q):continue
        if fallback is None:fallback=ik
        if seat is None or _linear_cartesian(kin,checker,ik.q,raised,seat,"A",support_pose,tolerance=LINE_TOLERANCE_M)[0] is not None:
            chosen=ik;break
    solved=chosen or fallback or kin.solve(raised,config.home,"A",support_pose,valid=checker.valid,max_attempts=20)
    if not solved.success:raise ValueError(f"{config.raw.get('name','该型号')} 在场景“{scene.name}”中无法就位：自 {start.name} 无法到达路线首个锚点的上方")
    scene.initial_q_deg=[float(v) for v in np.rad2deg(solved.q)]
    return scene


def default_robot(config):
    """Whether a configuration is the robot the program starts with, which the scenes were made for."""
    return Path(config.path).resolve()==(ROOT/"config"/"robot.json").resolve()


def stand_if_needed(scene,config):
    """Keep a scene's authored posture for the default robot when valid; otherwise compute a valid standing posture."""
    if not default_robot(config):
        return stand(scene,config)
    if any(scene.initial_q_deg):
        q0=np.deg2rad(scene.initial_q_deg)
        if config.in_limits(q0):
            from .scene import CollisionChecker
            start=scene.anchor(scene.start_anchor)
            if CollisionChecker(config,"A",start.mate("A"),scene).valid(q0):
                return scene
    return stand(scene,config)
