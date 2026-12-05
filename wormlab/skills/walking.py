"""Getting about: docking to an anchor, walking a route of anchors, turning a floating host back."""
from __future__ import annotations

import heapq

import numpy as np

from ..intent import Refused,Transfer
from .base import Call,Failed,Move,Ready,Record,Settle,Skill,skill


def navigation_route(scene,start,destination,max_step=.74,avoid=()):
    """Conservative anchor graph; each edge still needs actual IK/path checks. Anchors in ``avoid`` are not stood on."""
    scene.anchor(start);scene.anchor(destination)
    if destination in avoid:raise Refused(f"目的锚点 {destination} 已判为失效")
    if start==destination:return []
    queue=[(0.,start,[])];best={start:0.}
    while queue:
        cost,node,path=heapq.heappop(queue)
        if node==destination:return path
        if cost>best[node]+1e-9:continue
        for station in scene.anchors:
            if station.id==node or station.id in avoid:continue
            here_pose=scene.anchor(node).pose;cos_n=float(station.pose[:3,2] @ here_pose[:3,2])
            if cos_n<-.2:continue
            delta=station.pose[:3,3]-here_pose[:3,3];distance=float(np.linalg.norm(delta))
            if cos_n<.5:
                edge=np.cross(here_pose[:3,2],station.pose[:3,2]);enorm=float(np.linalg.norm(edge))
                if distance>min(max_step,.49) or (enorm>1e-6 and abs(float(delta @ edge)/enorm)>.15):continue
            elif distance>max_step:continue
            next_cost=cost+distance+.05
            if next_cost<best.get(station.id,float("inf")):
                best[station.id]=next_cost
                heapq.heappush(queue,(next_cost,station.id,path+[station.id]))
    raise Refused("所选锚点与当前位置之间缺少间距足够近的中间锚点，请补充锚点或手动规划验证")


def _station(c,anchor_id):
    try:return c.scene.anchor(anchor_id)
    except ValueError as missing:raise Refused(str(missing)) from None


def _dockable(c,anchor_id):
    """An anchor that may be docked to without a person seating the end: nothing is planned onto one known only from a drawing, which may not be where it is drawn."""
    station=_station(c,anchor_id)
    if not station.surveyed:raise Refused(f"锚点 {station.name} 尚未标定，不可自动对接")
    return station


def _hands_free(c):
    if c.prop_held:raise Refused("请先将展示牌放回")


@skill
class Dock(Skill):
    """Bring the free end to an anchor and hand the support over to it."""
    name="dock";title="对接锚点"
    needs="锚点已标定且未失效；未握持展示牌";proves="支撑已交接至该锚点"
    params={"anchor":"要对接的锚点编号"}
    contacts=("anchor",)

    def ready(self,c):
        if "anchor" not in self.args:raise Refused("对接需要指定锚点")
        _dockable(c,self.args["anchor"]);_hands_free(c)
        if self.args["anchor"] in c.bad_anchors:raise Refused(f"锚点 {self.args['anchor']} 已判为失效")

    def run(self,c):
        station=c.scene.anchor(self.args["anchor"]);c.select_anchor(station.id)
        # On a reversal the just-released end is often still seated in the
        # requested old socket. Verify it and exchange support without an
        # unnecessary 80 mm withdrawal/reinsertion or a new planner call.
        seated=c.docking_status(station.id) if c.anchor_ids[c.free_end]==station.id else None
        if seated and seated["ready"]:
            end=c.free_end;support=c.support;p,r=seated["position_error_m"],seated["orientation_error_rad"]
            c.submit(Transfer(self.source,station.id)).require()
            yield Record({"kind":"handoff_existing","anchor_id":station.id,"support":support,"success":True,"motion_skipped":True,"position_error_m":p,"orientation_error_rad":r,"sim_duration_s":0.})
            c.event("docking_already_aligned",anchor_id=station.id,end=end,position_error_m=p,orientation_error_rad=r,planning_calls=0)
            c.message=f"已在 {station.name} 对接位：跳过抬起和重新插入，直接验证交接"
        else:
            yield Move("dock",station.mate(c.free_end),{"anchor_id":station.id})
            c.submit(Transfer(self.source,station.id)).require()
        yield Settle("transfer")

    def achieved(self,c):
        if c.anchor_ids[c.support]!=self.args["anchor"]:raise Failed("换支撑后支撑端不在目标锚点 "+self.args["anchor"])

    def describe(self):
        return f"对接 {self.args.get('anchor','?')}"


@skill
class Walk(Skill):
    """Walk along anchors, one handover at a time: a given route, or the shortest one to an anchor.

    Tried again after a failure, a given route is taken up at the anchor it
    had reached; the way to an anchor is found afresh from where the robot stands.
    Returns False if it was already standing where the route leads.
    """
    name="walk";title="行走"
    needs="途经锚点均已标定且未失效；未握持展示牌";proves="支撑端位于终点，或位于目标一步范围之内"
    params={"route":"依次经过的锚点编号","to":"目的锚点编号；不给路线时按锚点间距自动选路","beside":"行走至该锚点附近：支撑于其一步范围内、路径最短的锚点"}
    #: How far from an anchor the robot may stand and still count as beside it, m.
    BESIDE_M=.62
    contacts=("anchor",)

    def __init__(self,**params):
        super().__init__(**params)
        self.route=list(self.args["route"]) if "route" in self.args else None;self.index=0

    def ready(self,c):
        if sum(key in self.args for key in ("route","to","beside"))!=1:raise Refused("行走需要给出路线、目的锚点或要走到其旁边的锚点之一")
        _hands_free(c)
        if "beside" in self.args:
            target=_station(c,self.args["beside"]);here=c.anchor_ids[c.support];ways=[]
            for station in c.scene.anchors:
                if station.id==target.id or station.id in c.bad_anchors or np.linalg.norm(station.pose[:3,3]-target.pose[:3,3])>self.BESIDE_M:continue
                try:ways.append(navigation_route(c.scene,here,station.id,avoid=c.bad_anchors))
                except Refused:pass
            if not ways:raise Refused(f"无可支撑于 {target.name} 旁边的锚点")
            # Found afresh on every attempt: the nearest place beside it that can still be stood on.
            self.route=min(ways,key=len);self.index=0
        elif "to" in self.args:
            _station(c,self.args["to"])
            # Found afresh on every attempt, from wherever the robot stands by then.
            self.route=navigation_route(c.scene,c.anchor_ids[c.support],self.args["to"],avoid=c.bad_anchors);self.index=0
        elif not self.route:raise Refused("场景路线为空，请先设置锚点路线")
        for anchor_id in self.route:_dockable(c,anchor_id)
        failed=[anchor_id for anchor_id in self.route[self.index:] if anchor_id in c.bad_anchors]
        if failed:raise Refused("路线经过已判为失效的锚点："+"、".join(failed))

    def run(self,c):
        route=self.route
        while self.index<len(route):
            yield Ready()
            skipped=0
            while self.index<len(route) and route[self.index]==c.anchor_ids[c.support]:
                self.index+=1;skipped+=1
            if self.index>=len(route):return skipped!=len(route)
            yield Call(Dock(anchor=route[self.index]))
            self.index+=1
        return True

    def achieved(self,c):
        if "beside" in self.args:
            target=c.scene.anchor(self.args["beside"]);here=c.scene.anchor(c.anchor_ids[c.support])
            if here.id==target.id or np.linalg.norm(here.pose[:3,3]-target.pose[:3,3])>self.BESIDE_M:raise Failed("行走结束时不在 "+target.id+" 旁边")
            return
        goal=self.route[-1] if self.route else self.args.get("to")
        if goal and c.anchor_ids[c.support]!=goal:raise Failed("行走结束时支撑端不在 "+goal)

    def describe(self):
        if "beside" in self.args:return "走到 "+self.args["beside"]+" 旁边"
        return "走到 "+self.args["to"] if "to" in self.args else "行走 "+" → ".join(self.route or [])


@skill
class RestoreHost(Skill):
    """Turn a free-floating host back to its initial attitude, by closed motions of the arm that end where they began."""
    name="restore_host";title="基座回正"
    needs="在轨模式，且仅单端支撑";proves="航天器剩余偏转小于 0.02°"
    # A host within this of its initial attitude counts as restored; more loops than this is not converging.
    RESTORED_RAD=np.deg2rad(.02)
    RESTORE_LOOPS=24

    def __init__(self,**params):
        super().__init__(**params);self.loops=0

    def ready(self,c):
        c.host_turn_wanted()

    def run(self,c):
        self.loops=0
        while True:
            yield Ready()
            wanted=c.host_turn_wanted();left=float(np.linalg.norm(wanted))
            if left<self.RESTORED_RAD or self.loops>=self.RESTORE_LOOPS:
                restored=left<self.RESTORED_RAD
                c.message=f"基座已回正：剩余偏转 {np.rad2deg(left):.3f}°，共 {self.loops} 个回环" if restored else f"回正未收敛：{self.loops} 个回环后剩余偏转 {np.rad2deg(left):.3f}°"
                c.event("host_restored",loops=self.loops,remaining_turn_rad=left,restored=restored)
                return restored
            # The arm ends each loop where it began, so the target is where the free end already is.
            yield Move("restore",c.free_pose(),{"host_turn_rad":wanted})
            self.loops+=1

    def achieved(self,c):
        left=float(np.linalg.norm(c.host_turn_wanted()))
        if left>=self.RESTORED_RAD:raise Failed(f"回正未收敛：{self.loops} 个回环后剩余偏转 {np.rad2deg(left):.3f}°")
