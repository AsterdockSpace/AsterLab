"""Task templates: the tasks a scene is there to rehearse, made for a particular scene.

A template looks at the scene, finds where the robot must stand and which
tools it needs, and writes the task out as the plain list of skills a task
is. What it writes can be read, edited and run like any other task.

Three templates: an inspection round, the replacement of a module, and
helping a solar wing to unfold.
"""
from __future__ import annotations

import numpy as np

from .intent import Refused
from .skills import navigation_route

#: How far from where the robot stands something may be for the free end to work on it, m, measured along the surface.
WORKING_REACH_M=.62


def _steps_to(scene,start,anchor):
    """How many handovers it takes to stand on an anchor, None if there is no way."""
    try:return len(navigation_route(scene,start,anchor))
    except Refused:return None


def standing_place(scene,point,*,tool_end=False,start=None):
    """The anchor to stand on to work at a point: the nearest within working reach.

    With ``tool_end`` the end that is free at the start, which is the one
    that fetched a work part, must be the free one there again: an even
    number of handovers away.
    """
    start=scene.start_anchor if start is None else start;point=np.asarray(point,dtype=float);best=None
    for station in scene.anchors:
        offset=point-station.pose[:3,3];along=float(offset @ station.pose[:3,2])
        distance=float(np.linalg.norm(offset-along*station.pose[:3,2]));reach=float(np.linalg.norm(offset))
        steps=_steps_to(scene,start,station.id)
        if steps is None or distance>WORKING_REACH_M or reach>WORKING_REACH_M+.06 or along<-.25 or distance<.18 or (tool_end and steps%2):continue
        if best is None or (distance,reach)<best[0]:best=((distance,reach),station.id)
    if best is None:raise Refused("无可达该位置的支撑锚点")
    return best[1]


def standing_place_for_view(scene,point,normal,distance_m=None,start=None):
    """The anchor to stand on to look face-on at a surface point: on the same face or an adjacent corner face within camera reach."""
    start=scene.start_anchor if start is None else start
    point=np.asarray(point,dtype=float);normal=np.asarray(normal,dtype=float);normal=normal/np.linalg.norm(normal)
    eye_goal=point+(0.25 if distance_m is None else float(distance_m))*normal;best=None
    for station in scene.anchors:
        steps=_steps_to(scene,start,station.id)
        if steps is None or float(station.pose[:3,2] @ normal)<-.15:continue
        if float((station.pose[:3,3]-point) @ normal)<-.28:continue
        eye_dist=float(np.linalg.norm(eye_goal-station.pose[:3,3]))
        pt_dist=float(np.linalg.norm(point-station.pose[:3,3]))
        if not .16<=eye_dist<=.68 or pt_dist<.14:continue
        score=(abs(eye_dist-.36)+.02*steps,steps)
        if best is None or score<best[0]:best=(score,station.id)
    if best is None:raise Refused("无可用于观察该关键模块的支撑锚点")
    return best[1]


def _holder_with(scene,tool):
    holder=next((holder for holder in scene.holders if holder["tool"]==tool),None)
    if holder is None:raise Refused("场景中无存放该作业部的工具座："+tool)
    return holder["id"]


def _with_tool(scene,tool,steps):
    """Fetch a work part from its holder, do the steps, and put the part back where it came from."""
    if scene.tools.get("B")==tool or scene.tools.get("A")==tool:return steps
    holder=_holder_with(scene,tool)
    return [{"skill":"take_tool","params":{"holder":holder},"retries":1},*steps,
            {"skill":"walk","params":{"to":scene.start_anchor},"retries":1},{"skill":"stow_tool","params":{"holder":holder},"retries":1}]


def patrol(scene,targets=None):
    """An inspection round: stand by each target in turn and bring the camera up to it.

    The targets are anchors; left out, every anchor but the first is looked
    at. A target that cannot be looked at is passed over and the round goes
    on. What damage the camera sees on the way is in the events.
    """
    targets=[station.id for station in scene.anchors if station.id!=scene.start_anchor] if targets is None else list(targets)
    steps=[]
    for target in targets:
        # Where to stand is left to the walk: beside the target, wherever that can still be done when the time comes.
        steps.append({"skill":"walk","params":{"beside":target},"retries":1,"on_failure":{"then":"skip"}})
        steps.append({"skill":"observe","params":{"target":target},"retries":1,"on_failure":{"then":"skip"}})
    steps.append({"skill":"walk","params":{"to":scene.start_anchor},"retries":1})
    return {"name":"巡检","steps":steps}


def replace_module(scene,module=None,spare=None,parking=None):
    """Take a module out of its slot, park it, and put the spare in its place.

    Left to itself it replaces the module reported as faulty, with the first
    other module there is, parking the old one in the first free slot.
    """
    faulty=[item for item in scene.objects if item["faulty"]]
    old=next((item for item in scene.objects if item["id"]==module),None) if module else (faulty[0] if faulty else next((item for item in scene.objects if item["slot"]),None))
    if old is None or old["slot"] is None:raise Refused("无位于槽位内、可更换的模块")
    new=next((item for item in scene.objects if item["id"]==(spare or "") or (spare is None and item["id"]!=old["id"] and not item["faulty"] and item["slot"])),None)
    if new is None:raise Refused("无可用的备用模块")
    taken={item["slot"] for item in scene.objects};free=parking or next((slot["id"] for slot in scene.slots if slot["id"] not in taken),None)
    if free is None:raise Refused("无可停放换下模块的空槽位")
    place=np.mean([np.asarray(next(slot for slot in scene.slots if slot["id"]==name)["pose"])[:3,3] for name in (old["slot"],new["slot"],free)],axis=0)
    stand=standing_place(scene,place,tool_end=True)
    steps=[{"skill":"walk","params":{"to":stand},"retries":1},
           {"skill":"grasp","params":{"object":old["id"]},"retries":0},{"skill":"place","params":{"object":old["id"],"slot":free},"retries":0},
           {"skill":"grasp","params":{"object":new["id"]},"retries":0},{"skill":"place","params":{"object":new["id"],"slot":old["slot"]},"retries":0}]
    return {"name":"模块更换","steps":_with_tool(scene,"gripper",steps)}


def assist_deployment(scene,wing=None):
    """Let a solar wing go and, if it sticks, push it past from behind."""
    panel=next((item for item in scene.wings if wing is None or item["id"]==wing),None)
    if panel is None:raise Refused("场景中无该太阳翼")
    stand=standing_place(scene,np.asarray(panel["hinge"],dtype=float)[:3,3],tool_end=True)
    steps=[{"skill":"walk","params":{"to":stand},"retries":1},
           {"skill":"deploy_wing","params":{"wing":panel["id"]},"retries":0,"on_failure":{"steps":[{"skill":"assist_wing","params":{"wing":panel["id"]}}],"then":"skip"}}]
    return {"name":"太阳翼辅助展开","steps":_with_tool(scene,"plug",steps)}


def inspect_modules(scene,targets=None):
    """Cross-surface key module inspection and flaw detection: walk to each key module's vantage anchor and inspect it face-on."""
    if not scene.inspections:raise Refused("场景中无关键模块测点")
    chosen=list(scene.inspections) if targets is None else [next((m for m in scene.inspections if m["id"]==t),None) for t in targets]
    if any(item is None for item in chosen) or not chosen:raise Refused("指定的关键模块测点不存在")
    steps=[];here=scene.start_anchor
    for item in chosen:
        stand=standing_place_for_view(scene,item["point"],item["normal"],item.get("distance_m"),start=here)
        if stand!=here:
            steps.append({"skill":"walk","params":{"to":stand},"retries":1,"on_failure":{"then":"skip"}})
            here=stand
        obs={"point":item["point"],"normal":item["normal"],"label":item["name"],**({"distance_m":item["distance_m"]} if "distance_m" in item else {})}
        steps.append({"skill":"observe","params":obs,"retries":1,"on_failure":{"then":"skip"}})
    if here!=scene.start_anchor:steps.append({"skill":"walk","params":{"to":scene.start_anchor},"retries":1})
    return {"name":"关键模块巡检探伤","steps":steps}


TEMPLATES={"patrol":patrol,"inspect_modules":inspect_modules,"replace_module":replace_module,"assist_deployment":assist_deployment}


def _fetching(scene,tools,tool,steps):
    """The steps, with the work part they need fetched first where neither end carries it."""
    return steps if tool in tools.values() else [{"skill":"take_tool","params":{"holder":_holder_with(scene,tool)},"retries":1},*steps]


def _stand_by(scene,point):
    """A walk to where the end that fetched a work part can work at a point; no walk where that is the starting anchor."""
    stand=standing_place(scene,point,tool_end=True)
    return [] if stand==scene.start_anchor else [{"skill":"walk","params":{"to":stand},"retries":1}]


def offers(scene,tools=None,held=None,selected=None,standing=None,floating=False,plugged=(),opened=()):
    """What can be asked for in a scene as it stands: each a line to show, a word on what will happen, and the task it is.

    Worked out from what the scene has in it: its route, anchors, tool holders, objects, sockets, wings and board,
    the work parts the ends carry, what the gripper holds, the sockets a plug is in, the wings already open, and the anchor
    picked. A thing a scene has nothing for is not offered.
    """
    from . import tooling
    tools=dict(scene.tools if tools is None else tools);held=dict(held or {});said=tooling.catalogue()["tools"];found=[]
    called=lambda tool:said.get(tool,{}).get("title",tool)

    def offer(title,tip,name,steps):
        found.append({"title":title,"tip":tip,"task":{"name":name,"steps":steps}})

    def attempt(title,tip,build):
        try:made=build()
        except Refused:return
        offer(title,tip,made["name"],made["steps"])

    if scene.route:offer("按场景路线行走","沿场景设定的路线逐锚点行走；场景含展示牌时拾取、展示并放回。与顶栏“运行路线”相同。","场景演示",[{"skill":"demonstrate","params":{}}])
    attempt("巡检全部锚点","依次行走至各锚点附近，以末端相机抵近观察；无法观察的锚点跳过，最后返回起点。",lambda:patrol(scene))
    if scene.inspections:
        attempt("关键模块巡检探伤","跨表面依次前往各关键模块附近，以末端相机正面抵近观察并检出表面损伤，最后返回起点。",lambda:inspect_modules(scene))
    attempt("更换故障模块","取抓手，取下故障模块并置于空槽位，将备用模块装入原位，最后放回抓手。",lambda:replace_module(scene))
    if any(wing["id"] not in opened for wing in scene.wings):attempt("太阳翼辅助展开","取插拔工具并释放太阳翼；太阳翼靠自身弹簧展开，发生卡滞时由活动端自背面将其推过卡滞点，最后放回工具。",lambda:assist_deployment(scene))
    for item in scene.inspections:
        def _inspect_one(item=item):
            origin=standing or scene.start_anchor
            stand=standing_place_for_view(scene,item["point"],item["normal"],item.get("distance_m"),start=origin)
            obs={"point":item["point"],"normal":item["normal"],"label":item["name"],**({"distance_m":item["distance_m"]} if "distance_m" in item else {})}
            walk=[] if stand==origin else [{"skill":"walk","params":{"to":stand},"retries":1}]
            return {"name":f"探伤检查 {item['name']}","steps":[*walk,{"skill":"observe","params":obs,"retries":1}]}
        attempt(f"探伤检查 {item['name']}","跨表面行走至可达锚点，以末端相机对该关键模块正面抵近观察并检出表面损伤。",_inspect_one)
    if selected is not None and selected!=standing:
        station=scene.anchor(selected)
        offer(f"走到 {station.name}","按锚点间距自动选路，逐步交接支撑，行走至该锚点。",f"走到 {station.name}",[{"skill":"walk","params":{"to":selected},"retries":1}])
        offer(f"抵近观察 {station.name}","先行走至其附近，再以末端相机自正上方抵近观察。",f"观察 {station.name}",[{"skill":"walk","params":{"beside":selected},"retries":1},{"skill":"observe","params":{"target":selected},"retries":1}])
    carried=next((tool for tool in tools.values() if tool),None)
    for holder in scene.holders:
        if holder["tool"] and carried is None:
            offer(f"取{called(holder['tool'])}（{holder['name']}）","活动端转向并对准工具座，沿直线进入、接合作业部后退出。",f"取{called(holder['tool'])}",[{"skill":"take_tool","params":{"holder":holder["id"]},"retries":1}])
        elif not holder["tool"] and carried is not None:
            offer(f"将{called(carried)}放回 {holder['name']}","返回起点，将活动端的作业部放回该空置工具座。",f"放回{called(carried)}",[{"skill":"walk","params":{"to":scene.start_anchor},"retries":1},{"skill":"stow_tool","params":{"holder":holder["id"]},"retries":1}])
    for item in scene.objects:
        if item["id"] in held.values():
            offer(f"放回 {item['name']}","将抓手内的物体放回原位，张开抓手并退出。",f"放回 {item['name']}",[{"skill":"place","params":{"object":item["id"]}}])
        elif not any(held.values()) and carried in (None,"gripper"):
            attempt(f"抓取 {item['name']}","未安装抓手时先行取用；行走至可达的锚点，夹持把手并提起物体。",
                    lambda item=item:{"name":f"抓取 {item['name']}","steps":_fetching(scene,tools,"gripper",[*_stand_by(scene,np.asarray(item["pose"],dtype=float)[:3,3]),{"skill":"grasp","params":{"object":item["id"]}}])})
    for socket in scene.sockets:
        if socket["id"] in plugged:
            offer(f"自 {socket['name']} 拔出插头","沿插座轴线直线拔出。",f"拔出 {socket['name']}",[{"skill":"extract","params":{"socket":socket["id"]}}])
        elif carried in (None,"plug"):attempt(f"向 {socket['name']} 插入插头","未安装插拔工具时先行取用；行走至可达的锚点，对准插座，以侧向柔顺方式插入到底。",
                lambda socket=socket:{"name":f"插入 {socket['name']}","steps":_fetching(scene,tools,"plug",[*_stand_by(scene,np.asarray(socket["pose"],dtype=float)[:3,3]),{"skill":"insert","params":{"socket":socket["id"]}}])})
    if scene.prop:offer("拾取并展示展示牌","对接展示牌背面接口，举起并翻转展示后放回原位。","展示展示牌",[{"skill":"show_board","params":{}}])
    if floating:offer("基座回正","用于航天器姿态受机械臂运动扰动之后：机械臂原地执行回环动作，使航天器回到初始朝向。","基座回正",[{"skill":"restore_host","params":{}}])
    return found


def where_to(scenes,name):
    """The first scene of a list in which a template can be carried out, None if there is none."""
    for scene in scenes:
        try:TEMPLATES[name](scene);return scene
        except Refused:continue
    return None
