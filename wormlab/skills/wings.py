"""Solar wings: letting one unfold, and helping one that has stuck."""
from __future__ import annotations

import numpy as np

from ..intent import Refused,ReleaseWing
from ..objects import wing_settings
from .. import tooling
from ..viewing import ROLLS_DEG
from .base import Failed,Move,Skill,Wait,skill


def _settled(name):
    """Whether a wing has stopped moving for good: latched open, or come to a stop short of it."""
    def check(c):
        status=c.wing_status(name)
        return status["latched"] or status["stalled"]
    return check


def _open(c,name):
    """Raise ``Failed`` unless the wing is open: at its deployed angle, with its latch caught."""
    status=c.wing_status(name);limits=wing_settings(c.config)
    if not status["latched"]:raise Failed(f"展开卡滞：停于 {status['angle_deg']:.0f}°（要求 {status['deployed_deg']:.0f}°），无锁定信号")
    if abs(status["angle_deg"]-status["deployed_deg"])>limits["angle_tolerance_deg"]:raise Failed(f"展开角 {status['angle_deg']:.1f}° 不在 {status['deployed_deg']:.0f}° 的容差内")
    return status


@skill
class DeployWing(Skill):
    """Let a stowed solar wing go and wait for it to unfold and latch. Fails if it comes to a stop short of open."""
    name="deploy_wing";title="展开太阳翼"
    needs="太阳翼尚未展开锁定";proves="展开角达标，且有锁定信号"
    params={"wing":"太阳翼编号"}

    def ready(self,c):
        if "wing" not in self.args:raise Refused("需要指定太阳翼")
        if c.wing_status(self.args["wing"])["latched"]:raise Refused("太阳翼已展开并锁定")

    def run(self,c):
        name=self.args["wing"]
        if not c.wing_status(name)["released"]:c.submit(ReleaseWing(self.source,name)).require()
        yield Wait(_settled(name),wing_settings(c.config)["deploy_timeout_s"],"deploying")
        status=_open(c,name)
        c.message=f"{c.wing(name)['name']} 已展开至 {status['angle_deg']:.1f}° 并锁定"
        c.event("wing_deployed",**self.request(),angle_deg=status["angle_deg"],assisted=False)
        return status

    def achieved(self,c):
        _open(c,self.args["wing"])

    def describe(self):
        return f"展开 {self.args.get('wing','?')}"


@skill
class AssistWing(Skill):
    """Help a solar wing that has stuck part way: push on the back of its panel, the way it unfolds, until it goes on by itself.

    The free end's plug tool is the pusher. It comes up behind the panel
    where the panel has stopped, pushes straight on slowly, and stops if the
    panel resists more than the stop force. Past the sticking place the
    panel's own spring takes it on and it leaves the pusher behind. If one
    push only takes it part of the way it pushes again from where the panel
    then stands, for as long as each push gains ground.
    """
    name="assist_wing";title="辅助展开太阳翼"
    needs="太阳翼已释放且未锁定；活动端已安装插拔工具";proves="展开角达标，有锁定信号，推动接触力未超限"
    params={"wing":"太阳翼编号"}
    contacts=("wing",)
    ATTEMPTS=4
    #: How many times it pushes at most, and how many degrees a push must gain for another to be worth making.
    PUSHES=5
    GAIN_DEG=2.

    def __init__(self,**params):
        super().__init__(**params);self.pushed=None;self.stuck_at=None;self.pushes=0;self.peak_force_n=0.

    def ready(self,c):
        if "wing" not in self.args:raise Refused("需要指定太阳翼")
        status=c.wing_status(self.args["wing"])
        if not status["released"]:raise Refused("太阳翼尚未释放")
        if status["latched"]:raise Refused("太阳翼已展开并锁定")
        if c.tools[c.free_end]!="plug":raise Refused("活动端未安装插拔工具，无法推动太阳翼")

    def run(self,c):
        name=self.args["wing"];limits=wing_settings(c.config);details={"wing":name}
        yield Wait(_settled(name),limits["deploy_timeout_s"],"deploying")
        status=c.wing_status(name)
        if not status["latched"]:
            self.stuck_at=status["angle_deg"];c.message=f"{c.wing(name)['name']} 展开至 {self.stuck_at:.0f}° 卡滞；活动端前往其背面推点，推过卡滞点后由弹簧完成展开"
        # Push, draw back, see how far it went; again from where it then stands, for as long as each push gains ground.
        while not status["latched"] and self.pushes<self.PUSHES:
            before=status["angle_deg"];point,way=c.wing_push(name);skip=0;reason="机械臂无法到达太阳翼背面的推点"
            step_vec=(limits["standoff_m"]+limits["push_m"])*np.asarray(way,dtype=float)/max(float(np.linalg.norm(way)),1e-9)
            for _ in range(self.ATTEMPTS*len(ROLLS_DEG)):
                found=c.toolpoint(point,way,limits["standoff_m"],skip)
                if found is None:raise Failed(reason)
                index,pose=found;end_goal=pose.copy();end_goal[:3,3]+=step_vec
                try:
                    yield Move("wing_approach",pose,{**details,"viewpoint":index,"lock":tooling.roll_joint(c.free_end),"onward":end_goal});break
                except Failed as failure:reason=str(failure);skip=index+1
            else:raise Failed(f"试过多个位姿均未到达推点：{reason}")
            pose,lock=c.straight_pose(way,limits["standoff_m"]+limits["push_m"])
            pushed=yield Move("wing_push",pose,{**details,"lock":lock,"line":True,"pace":limits["pace"],"guard":{"stop_force_n":limits["stop_force_n"],"abort_force_n":limits["abort_force_n"]}})
            self.pushes+=1;self.peak_force_n=max(self.peak_force_n,pushed["peak_force_n"]);self.pushed=pushed
            pose,lock=c.straight_pose(-way,max(pushed["travel_m"],.005))
            yield Move("wing_retreat",pose,{**details,"lock":lock,"line":True})
            yield Wait(_settled(name),limits["deploy_timeout_s"],"deploying")
            status=c.wing_status(name)
            if not status["latched"] and (pushed["stopped_by_force"] or status["angle_deg"]-before<self.GAIN_DEG):break
        c.event("wing_deployed",**self.request(),angle_deg=status["angle_deg"],assisted=self.pushes>0,stuck_at_deg=self.stuck_at,pushes=self.pushes,
                peak_force_n=self.peak_force_n,stopped_by_force=bool(self.pushed and self.pushed["stopped_by_force"]))
        if not status["latched"] and self.pushed and self.pushed["stopped_by_force"]:
            raise Failed(f"无法推动：太阳翼在 {status['angle_deg']:.0f}° 处的阻力达到 {self.pushed.get('contact_force_n',self.pushed['peak_force_n']):.1f} N")
        _open(c,name)
        c.message=f"{c.wing(name)['name']} 在 {self.stuck_at:.0f}° 处卡滞，推动 {self.pushes} 次后展开至 {status['angle_deg']:.1f}° 并锁定" if self.pushes else f"{c.wing(name)['name']} 已自行展开并锁定"
        return status

    def achieved(self,c):
        _open(c,self.args["wing"]);limits=wing_settings(c.config)
        if self.peak_force_n>limits["peak_force_n"]:raise Failed(f"推动过程中接触力达到 {self.peak_force_n:.1f} N，超过 {limits['peak_force_n']:.0f} N")

    def describe(self):
        return f"辅助展开 {self.args.get('wing','?')}"
