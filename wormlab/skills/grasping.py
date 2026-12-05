"""Taking hold of an object with the gripper, and putting it back on its seat."""
from __future__ import annotations

import numpy as np

from .. import tooling
from ..intent import Grip,Refused,Ungrip
from ..kinematics import pose_error
from ..objects import grasp_settings
from .base import Dwell,Failed,Move,Settle,Skill,skill
from .walking import _hands_free


@skill
class GraspObject(Skill):
    """Take hold of an object by its handle and lift it off its seat.

    The gripper comes to a point out on the line into the handle, moves
    straight in until its fingers are either side of the bar, and closes.
    Once the fingers are found to hold, the object is lifted straight back
    out and held for a while, to see that it comes along and does not slip.
    """
    name="grasp";title="抓取"
    needs="活动端已安装抓手且抓手为空；该物体未被夹持";proves="物体位于抓手内，夹持力处于保持范围，无滑移，且已离开座位"
    params={"object":"要抓的物体编号"}
    contacts=("object",)

    def __init__(self,**params):
        super().__init__(**params);self.held=None

    def ready(self,c):
        if "object" not in self.args:raise Refused("需要指定要抓的物体")
        item=c.thing(self.args["object"]);_hands_free(c)
        if c.object_held[c.free_end]:raise Refused("抓手内已有物体")
        if item["held"]:raise Refused(f"{item['name']} 已被夹持")
        c.grasp_pose(self.args["object"])

    def run(self,c):
        name=self.args["object"];limits=grasp_settings(c.config);details={"object":name};reason=None
        # Two fingers hold a bar either way round: try the other way if the first cannot be reached.
        for turned in (False,True):
            pose,lock=c.grasp_pose(name,limits["standoff_m"],turned);reach,_=c.grasp_pose(name,0.,turned)
            try:
                yield Move("grasp_approach",pose,{**details,"lock":lock,"onward":reach});break
            except Failed as failure:reason=str(failure)
        else:raise Failed(f"抓手自两个方向均无法到达把手：{reason}")
        pose,lock=c.grasp_pose(name,0.,turned)
        yield Move("grasp_reach",pose,{**details,"lock":lock,"line":True})
        c.submit(Grip(self.source,name)).require()
        yield Settle("gripping")
        pose,lock=c.seat_pose(name,limits["standoff_m"])
        yield Move("grasp_lift",pose,{**details,"lock":lock,"line":True})
        yield Dwell(limits["hold_s"],"holding")
        self.held=c.object_status(name)
        c.message=f"已抓起 {c.thing(name)['name']}：保持 {limits['hold_s']:.0f} s，滑移 {self.held['slip_m']*1000:.2f} mm"
        c.event("object_lifted",**self.request(),**{key:self.held[key] for key in ("held","seat_error_m","slip_m","slip_rad","grip_force_n")})
        return self.held

    def achieved(self,c):
        status=c.object_status(self.args["object"]);limits=grasp_settings(c.config);jaw=tooling.catalogue()["tools"]["gripper"]["jaw"]
        if status["held"]!=c.free_end:raise Failed("物体不在抓手内")
        if status["slip_m"]>limits["slip_tolerance_m"] or status["slip_rad"]>np.deg2rad(limits["axis_tolerance_deg"]):
            raise Failed(f"物体在抓手内滑移 {status['slip_m']*1000:.1f} mm / {np.rad2deg(status['slip_rad']):.1f}°")
        if abs(status["grip_force_n"]-jaw["grip_force_n"])>jaw["force_tolerance_n"]:raise Failed(f"夹持力 {status['grip_force_n']:.1f} N 不在保持范围内")
        if status["seat_error_m"]<limits["standoff_m"]/2:raise Failed("物体未离开座位")

    def describe(self):
        return f"抓取 {self.args.get('object','?')}"


@skill
class PlaceObject(Skill):
    """Put the object the gripper carries back on its seat, or into a free slot, let go of it, and draw the gripper back."""
    name="place";title="放置"
    needs="抓手内有物体；目标槽位为空";proves="物体已就位于座位或指定槽位，抓手已张开"
    params={"object":"要放的物体编号；缺省为抓手里的那个","slot":"要放进的槽位编号；缺省放回它原来的座位"}
    contacts=("object",)

    def _name(self,c):
        name=self.args.get("object",c.object_held[c.free_end])
        if name is None or c.object_held[c.free_end]!=name:raise Refused("抓手内无该物体")
        return name

    def ready(self,c):
        self.object=self._name(c);slot=self.args.get("slot")
        if slot is not None and c.slot_holder(slot) not in (None,self.object):raise Refused(f"{c.slot(slot)['name']} 内已有物体")

    def run(self,c):
        name=self.object;limits=grasp_settings(c.config);details={"object":name};slot=self.args.get("slot")
        # An object that sits as well half way round is put down that way where the arm cannot reach the first.
        ways=(False,True) if c.thing(name)["half_turn"] else (False,);reason=None
        for turned in ways:
            pose,lock=c.seat_pose(name,limits["standoff_m"],slot,turned);seat,_=c.seat_pose(name,0.,slot,turned)
            apart=pose_error(c.free_pose(),pose)
            if apart[0]<=.001 and apart[1]<=np.deg2rad(.3):break
            try:
                yield Move("place_approach",pose,{**details,"lock":lock,"onward":seat});break
            except Failed as failure:reason=str(failure)
        else:raise Failed(f"携带物体无法到达放置位置上方：{reason}")
        pose,lock=c.seat_pose(name,0.,slot,turned)
        yield Move("place_lower",pose,{**details,"lock":lock,"line":True})
        c.submit(Ungrip(self.source,slot)).require()
        yield Settle("releasing")
        # Straight back out, the way round the gripper stands.
        ways=[c.grasp_pose(name,limits["standoff_m"],turned) for turned in (False,True)]
        pose,lock=min(ways,key=lambda way:pose_error(c.free_pose(),way[0])[1])
        yield Move("place_retreat",pose,{**details,"lock":lock,"line":True})
        return c.object_status(name)

    def achieved(self,c):
        status=c.object_status(self.object)
        if status["held"] is not None or not status["seated"] or not status["at_seat"]:raise Failed(f"物体未回到座位：偏差 {status['seat_error_m']*1000:.1f} mm")
        if self.args.get("slot") is not None and status["slot"]!=self.args["slot"]:raise Failed("物体未就位于指定槽位")

    def describe(self):
        return f"放置 {self.args.get('object','抓着的物体')}"+(f" → {self.args['slot']}" if "slot" in self.args else "")
