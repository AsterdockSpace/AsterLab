"""Rectangular scene surfaces fitted to anchor feet, with editable dimensions."""
from __future__ import annotations

import copy
import numpy as np
from scipy.spatial.transform import Rotation

ANCHOR_STAND_HEIGHT_M=.12
MIN_MARGIN_M=.05
DEFAULT_MARGIN_M=.40


def validate_surface_settings(settings):
    if not isinstance(settings,dict):raise ValueError("表面设置须为对象")
    margin=settings.get("margin_m",DEFAULT_MARGIN_M)
    if not isinstance(margin,(int,float)) or not np.isfinite(margin) or not MIN_MARGIN_M<=margin<=2:
        raise ValueError("表面边距须为 50–2000 mm")
    stand_h=settings.get("stand_height_m",ANCHOR_STAND_HEIGHT_M)
    if not isinstance(stand_h,(int,float)) or not np.isfinite(stand_h) or not .02<=stand_h<=.5:
        raise ValueError("锚座支脚高度须为 20–500 mm")
    for key,value in settings.items():
        if key in ("margin_m","stand_height_m"):continue
        if not isinstance(value,dict):raise ValueError("表面尺寸设置须为对象")
        if "size_m" in value:
            size=np.asarray(value["size_m"],dtype=float)
            if size.shape!=(2,) or not np.isfinite(size).all() or (size<=0).any() or (size>20).any():
                raise ValueError("表面完整宽高须为两个有限正数，且不超过 20 m")


def _rectangle(points,margin,override):
    points=np.asarray(points,dtype=float)
    low,high=points.min(axis=0),points.max(axis=0)
    minimum=high-low+2*MIN_MARGIN_M
    size=high-low+2*margin
    if "size_m" in override:size=np.maximum(override["size_m"],minimum)
    return (low+high)/2,size,minimum


def surface_layout(scene):
    settings=scene.surfaces
    margin=settings.get("margin_m",DEFAULT_MARGIN_M)
    result={}
    floor=[a.pose[:2,3] for a in scene.anchors if a.surface=="floor" or
           (a.surface=="custom" and np.dot(a.pose[:3,2],[0,0,1])>.98)]
    if scene.prop:
        pose=np.asarray(scene.prop["board_pose"]);w,t,h=scene.prop.get("size_m",[.4,.012,.104347826])
        corners=np.array([[x,y,z] for x in (-w/2,w/2) for y in (-t/2,t/2) for z in (-h/2,h/2)])
        floor.extend((corners @ pose[:3,:3].T+pose[:3,3])[:,:2])
    if floor:
        center,size,minimum=_rectangle(floor,margin,settings.get("ground",{}))
        result["ground"]={"name":"地面","position":[*center,-.03],"size":[*(size/2),.03],
                          "size_m":size.tolist(),"minimum_size_m":minimum.tolist(),"visible":True}
    else:
        result["ground"]={"name":"地面","position":[0,0,-10],"size":[.01,.01,.03],
                          "size_m":[.02,.02],"minimum_size_m":[.02,.02],"visible":False}
    for i,obstacle in enumerate(scene.obstacles):
        key=obstacle.get("name",f"obstacle_{i}")
        if obstacle["type"]!="box" or not (key=="wall" or key.startswith("wall_") or obstacle.get("surface")=="wall"):continue
        rotation=Rotation.from_euler("xyz",obstacle.get("rotation_deg",[0,0,0]),degrees=True).as_matrix()
        half=np.asarray(obstacle["size"],dtype=float);thin=int(np.argmin(half));axes=[a for a in range(3) if a!=thin]
        center=np.asarray(obstacle["position"],dtype=float)
        anchors=[a for a in scene.anchors if a.surface in ("wall","custom") and abs(np.dot(a.pose[:3,2],rotation[:,thin]))>.98]
        if anchors:
            stand_h=float(settings.get("stand_height_m",ANCHOR_STAND_HEIGHT_M))
            feet=np.array([a.pose[:3,3]-stand_h*a.pose[:3,2] for a in anchors])
            local=(feet-center) @ rotation
            midpoint,size,minimum=_rectangle(local[:,axes],margin,settings.get(key,{}))
            shift=np.zeros(3);shift[axes]=midpoint
            sign=np.sign(np.dot(anchors[0].pose[:3,2],rotation[:,thin]))
            shift[thin]=np.median(local[:,thin])-sign*half[thin]
            center=center+rotation @ shift;half=half.copy();half[axes]=size/2
        else:
            size=half[axes]*2;minimum=size.copy()
        result[key]={"name":"墙面" if key=="wall" else key,"position":center.tolist(),"size":half.tolist(),
                     "size_m":size.tolist(),"minimum_size_m":minimum.tolist(),"visible":True}
    return result


def resolved_obstacles(scene):
    layout=surface_layout(scene);result=copy.deepcopy(scene.obstacles)
    for i,obstacle in enumerate(result):
        key=obstacle.get("name",f"obstacle_{i}")
        if key in layout:
            obstacle["position"]=layout[key]["position"];obstacle["size"]=layout[key]["size"]
    return result
