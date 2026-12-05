"""The work part on the free end: bringing it to bear on a target."""
from __future__ import annotations

import numpy as np

from .. import tooling
from ..intent import Refused,StowTool as Stow,TakeTool as Take
from ..tooling import aim_settings
from ..viewing import ROLLS_DEG
from .base import Failed,Move,Ready,Skill,skill
from .observing import aim
from .walking import _hands_free


@skill
class AimTool(Skill):
    """Turn the free end over and bring its work part to bear on a target: pointing straight at it, the working point a set distance short.

    The work part sits on the back of the end, facing away from whatever the
    end docks to. This is the step before anything is done with it. The
    target is an anchor, or a point with, if known, the outward normal of its
    surface. The roll of the part about its own axis is left as it comes.
    """
    name="aim_tool";title="作业部对准"
    needs="活动端已安装作业部；未握持展示牌";proves="作业部工作点至目标的距离在容差内，轴线对准，机械臂已停稳"
    params={"target":"要对准的锚点编号","point":"要对准的点，场景坐标系 [x, y, z]，m","normal":"该点所在表面的外法线，可选",
            "standoff_m":"作业部工作点到目标的距离，m；缺省取配置值"}
    #: How many poses are handed to the planner before giving up.
    ATTEMPTS=4

    def __init__(self,**params):
        super().__init__(**params);self.reached=None;self.viewpoint=None

    def _aim(self,c):
        return aim(self,c,"对准","支撑端所在锚点不可达")

    def _wanted(self,c):
        limits=aim_settings(c.config);standoff=float(self.args.get("standoff_m",limits["standoff_m"]))
        if not .01<=standoff<=.5:raise Refused("作业部到目标的距离须在 0.01 到 0.5 m 之间")
        return standoff,limits

    def _judge(self,c,reached):
        """Why the part is not properly brought to bear, or None if it is."""
        standoff,limits=self._wanted(c)
        if abs(reached["distance_m"]-standoff)>limits["standoff_tolerance_m"]:return f"作业部工作点距目标 {reached['distance_m']*1000:.1f} mm，要求 {standoff*1000:.0f}±{limits['standoff_tolerance_m']*1000:.0f} mm"
        if reached["off_axis_rad"]>np.deg2rad(limits["axis_tolerance_deg"]):return f"作业部轴线偏离目标 {np.rad2deg(reached['off_axis_rad']):.1f}°，超过 {limits['axis_tolerance_deg']:.0f}°"
        if not reached["still"]:return "机械臂尚未停稳"
        return None

    def ready(self,c):
        self._aim(c);self._wanted(c);_hands_free(c)
        if c.tools[c.free_end] is None:raise Refused("活动端未安装作业部")

    def run(self,c):
        point,towards=self._aim(c);standoff,_=self._wanted(c)
        yield Ready()
        if self._judge(c,c.tool_aim(point)) is not None:
            skip=0;reason="机械臂无法到达使作业部对准目标的位姿"
            for _ in range(self.ATTEMPTS):
                found=c.toolpoint(point,towards,standoff,skip)
                if found is None:raise Failed(reason)
                self.viewpoint,pose=found
                try:
                    yield Move("aim",pose,{"viewpoint":self.viewpoint});break
                except Failed as failure:
                    reason=str(failure);skip=(self.viewpoint//len(ROLLS_DEG)+1)*len(ROLLS_DEG)
            else:raise Failed(f"试过 {self.ATTEMPTS} 个位姿均未到达：{reason}")
        self.reached=c.tool_aim(point)
        c.message=f"作业部已对准：工作点距目标 {self.reached['distance_m']*1000:.1f} mm，轴线偏离 {np.rad2deg(self.reached['off_axis_rad']):.2f}°"
        c.event("tool_aimed",**self.request(),viewpoint=self.viewpoint,point=point.tolist(),**self.reached)
        return self.reached

    def achieved(self,c):
        reason=self._judge(c,c.tool_aim(self._aim(c)[0]))
        if reason:raise Failed(reason)

    def describe(self):
        return "作业部对准 "+self.args["target"] if "target" in self.args else "作业部对准 "+"、".join(f"{v:.2f}" for v in self.args.get("point",[]))


class _Exchange(Skill):
    """Bring the free end's mounting face to a holder, pass a work part across, and draw back.

    The end comes to a point out on the holder's axis, moves in along the
    axis in a straight line, and goes out the same way. The joint that only
    turns the docking interface is kept still throughout, so the six others
    settle the mounting face, its roll about the axis included.
    """
    params={"holder":"工具座编号"}
    contacts=("holder",)
    take=True
    #: How far beyond its working point a carried part is kept clear of the holder before and after the straight line, m.
    CLEAR_M=.04

    def _state(self,c):
        """The holder, the part that is to change hands, and why it cannot, if it cannot."""
        if "holder" not in self.args:raise Refused("需要指定工具座")
        holder=c.holder(self.args["holder"]);carried=c.tools[c.free_end];stored=holder["tool"]
        if self.take:reason="活动端已安装作业部" if carried else f"{holder['name']} 是空的" if stored is None else None
        else:reason="活动端未安装作业部" if carried is None else f"{holder['name']} 内已有作业部" if stored else None
        return holder,(stored if self.take else carried),reason

    def ready(self,c):
        _,_,reason=self._state(c);_hands_free(c)
        if reason:raise Refused(reason)

    def run(self,c):
        holder,name,_=self._state(c);self.part=name;limits=tooling.coupling_settings(c.config)
        clear=tooling.catalogue()["tools"][name]["tip_m"]+self.CLEAR_M
        # With a part on the flange the straight line has to begin, or end, far enough out for the part to be clear of the holder.
        before,after=(limits["standoff_m"],clear) if self.take else (clear,limits["standoff_m"])
        details={"holder":holder["id"]}
        pose,lock=c.coupling(holder["id"],before);seat,_=c.coupling(holder["id"])
        yield Move("tool_approach",pose,{**details,"lock":lock,"onward":seat})
        pose,lock=c.coupling(holder["id"])
        yield Move("tool_couple",pose,{**details,"lock":lock,"line":True})
        c.submit((Take if self.take else Stow)(self.source,holder["id"])).require()
        pose,lock=c.coupling(holder["id"],after)
        yield Move("tool_withdraw",pose,{**details,"lock":lock,"line":True})
        return name

    def achieved(self,c):
        holder=c.holder(self.args["holder"]);carried=c.tools[c.free_end]
        if self.take and (carried!=self.part or holder["tool"] is not None):raise Failed("作业部未安装至活动端")
        if not self.take and (carried is not None or holder["tool"]!=self.part):raise Failed("作业部未留在工具座内")

    def describe(self):
        return f"{self.title} {self.args.get('holder','?')}"


@skill
class TakeTool(_Exchange):
    """Fetch the work part kept in a holder: the free end turns its mounting face to it, moves straight in, couples and draws back with it."""
    name="take_tool";title="取作业部";take=True
    needs="工具座存有作业部；活动端未安装作业部";proves="作业部已安装于活动端，工具座为空"


@skill
class StowTool(_Exchange):
    """Put the free end's work part back in an empty holder and draw back without it."""
    name="stow_tool";title="放回作业部";take=False
    needs="活动端所装作业部与该工具座匹配；工具座为空";proves="作业部已放回工具座，活动端未安装作业部"
