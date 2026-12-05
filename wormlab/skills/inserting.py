"""Putting the plug into a socket by feel, and taking it out again."""
from __future__ import annotations

from ..intent import Refused
from ..objects import insert_settings
from .base import Dwell,Failed,Move,Skill,skill
from .walking import _hands_free

ROLLS_DEG=(0,90,180,270)


def _guard(limits,stop):
    return {"stop_force_n":limits["stop_force_n"] if stop else None,"abort_force_n":limits["abort_force_n"],"comply_n_s_per_m":limits["comply_n_s_per_m"],"comply_limit_m":limits["comply_limit_m"]}


@skill
class Insert(Skill):
    """Push the free end's plug home into a socket.

    The plug is brought to a point out on the socket's axis, as the scene
    has it, and pushed in along the axis slowly. On the way it yields
    sideways to what it touches, so the funnel at the mouth can lead it in
    where the socket is not quite where the scene says, and it stops if the
    force against it rises to the stop force. If that happens short of home
    the plug is drawn out again and the skill fails.
    """
    name="insert";title="插入"
    needs="活动端已安装插拔工具；插头不在该插座内";proves="插入深度达标，有锁紧信号，过程接触力未超限"
    params={"socket":"插座编号"}
    contacts=("socket",)

    def __init__(self,**params):
        super().__init__(**params);self.pushed=None;self.status=None

    def ready(self,c):
        if "socket" not in self.args:raise Refused("需要指定插座")
        c.outlet(self.args["socket"]);_hands_free(c);status=c.insertion_status(self.args["socket"])
        if status["depth_m"]>0 and status["across_m"]<.01:raise Refused("插头已在该插座内")

    def run(self,c):
        name=self.args["socket"];limits=insert_settings(c.config);home=c.outlet(name)["depth_m"]-.001;details={"socket":name};reason=None
        for roll in ROLLS_DEG:
            pose,lock=c.insertion_pose(name,-limits["standoff_m"],roll);seat,_=c.insertion_pose(name,home,roll)
            try:
                yield Move("insert_approach",pose,{**details,"lock":lock,"onward":seat});break
            except Failed as failure:reason=str(failure)
        else:raise Failed(f"插头无法到达插座口外的进入点：{reason}")
        pose,lock=c.insertion_pose(name,home,roll)
        self.pushed=yield Move("insert_push",pose,{**details,"lock":lock,"line":True,"pace":limits["pace"],"guard":_guard(limits,True)})
        yield Dwell(limits["hold_s"],"seating")
        self.status=c.insertion_status(name)
        c.event("plug_inserted",**self.request(),depth_m=self.status["depth_m"],across_m=self.status["across_m"],latched=self.status["latched"],
                peak_force_n=self.pushed["peak_force_n"],yielded_m=self.pushed["yielded_m"],stopped_by_force=self.pushed["stopped_by_force"])
        if self.status["depth_m"]<home-limits["depth_tolerance_m"]:
            # Stuck short of home: out again, the way it came, before saying so.
            pose,lock=c.withdrawal_pose(name)
            yield Move("insert_withdraw",pose,{**details,"lock":lock,"line":True,"pace":limits["pace"],"guard":_guard(limits,False)})
            raise Failed(f"卡阻：插入 {self.status['depth_m']*1000:.1f} mm 后阻力达到 {self.pushed.get('contact_force_n',self.pushed['peak_force_n']):.1f} N，要求插到 {home*1000:.0f} mm")
        c.message=f"插头已插到 {self.status['depth_m']*1000:.1f} mm，锁紧信号{'有' if self.status['latched'] else '无'}，最大接触力 {self.pushed['peak_force_n']:.1f} N"
        return self.status

    def achieved(self,c):
        status=c.insertion_status(self.args["socket"]);limits=insert_settings(c.config)
        if status["depth_m"]<status["wanted_m"]-limits["depth_tolerance_m"]:raise Failed(f"插入深度 {status['depth_m']*1000:.1f} mm 不足")
        if not status["latched"]:raise Failed("插座未给出锁紧信号")
        if self.pushed["peak_force_n"]>limits["peak_force_n"]:raise Failed(f"插入过程中接触力达到 {self.pushed['peak_force_n']:.1f} N，超过 {limits['peak_force_n']:.0f} N")

    def describe(self):
        return f"插入 {self.args.get('socket','?')}"


@skill
class Extract(Skill):
    """Draw the free end's plug straight out of the socket it is in, yielding sideways on the way."""
    name="extract";title="拔出"
    needs="插头位于该插座内";proves="插头已完全拔出，锁紧信号消失，过程接触力未超限"
    params={"socket":"插座编号"}
    contacts=("socket",)

    def __init__(self,**params):
        super().__init__(**params);self.pulled=None

    def ready(self,c):
        if "socket" not in self.args:raise Refused("需要指定插座")
        status=c.insertion_status(self.args["socket"])
        if status["depth_m"]<=0 or status["across_m"]>.01:raise Refused("插头不在该插座内")

    def run(self,c):
        name=self.args["socket"];limits=insert_settings(c.config)
        pose,lock=c.withdrawal_pose(name)
        self.pulled=yield Move("extract_pull",pose,{"socket":name,"lock":lock,"line":True,"pace":limits["pace"],"guard":_guard(limits,False)})
        status=c.insertion_status(name)
        c.event("plug_extracted",**self.request(),depth_m=status["depth_m"],peak_force_n=self.pulled["peak_force_n"])
        return status

    def achieved(self,c):
        status=c.insertion_status(self.args["socket"]);limits=insert_settings(c.config)
        if status["depth_m"]>-limits["standoff_m"]/2 or status["latched"]:raise Failed("插头未完全拔出")
        if self.pulled["peak_force_n"]>limits["peak_force_n"]:raise Failed(f"拔出过程中接触力达到 {self.pulled['peak_force_n']:.1f} N")

    def describe(self):
        return f"拔出 {self.args.get('socket','?')}"
