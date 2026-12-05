"""Getting out of a contact that went wrong: backing straight out, and putting a target where it was seen to be.

When the free end is stopped close to an anchor or a socket and cannot go on,
what is safe is to back straight out along the docking axis, the way it came
in, yielding to what it touches. And when the target is not where the scene has
it, by warping in the heat or a mount that gave, whoever looked at it says by
how much, and the scene is corrected by that before the end goes in again.
Both are small things a plan from the ground is made of.
"""
from __future__ import annotations

import numpy as np

from ..intent import EndPose,Refused
from ..kinematics import transform
from ..observation import ACTION_HZ,apply_local_delta
from ..so3 import rotation
from .base import Dwell,Failed,Ready,Settle,Skill,skill

#: How far one step of backing out goes, m: 15 mm/s at the rate actions are taken.
STEP_M=.0015


def back_out(c,source,distance_m,lock=None,yielding=True):
    """Back the free end straight out of the mouth by steps, each asked for and checked like any other motion. A generator for a skill's body: it returns how far the end got before a step was refused."""
    backed=0.
    sensed=c.snapshot()["ee_wrench_local"][c.free_end] is not None
    guard={key:c.JOG_GUARD[key] for key in ("comply_n_s_per_m","comply_rot_nm_s_per_rad")} if yielding and sensed else None
    while backed<distance_m-1e-9 and c.phase in ("IDLE","JOGGING"):
        step=min(STEP_M,distance_m-backed)
        out=apply_local_delta(c.snapshot()["command_ee_support"],[0.,0.,-step,0.,0.,0.],c.free_end)
        if not c.submit(EndPose(source,c.anchor @ out,within_s=1/ACTION_HZ,guard=guard,lock=lock)):break
        backed+=step
        yield Dwell(1/ACTION_HZ-1e-6,"retract")
    return backed


@skill
class Retract(Skill):
    name="retract";title="沿对接轴退回"
    needs="机器人静止";proves="活动端已沿对接轴向外退回所要求的距离"
    params={"distance_m":"退回的距离，m，默认 0.02，不超过 0.05","comply":"退回时是否顺应接触力，默认是"}

    def _distance(self):
        distance=self.args.get("distance_m",.02)
        if isinstance(distance,bool) or not isinstance(distance,(int,float)) or not 0<distance<=.05:raise Refused("退回距离须在 0 到 0.05 m 之间")
        return float(distance)

    def ready(self,c):
        self._distance()

    def run(self,c):
        yield Ready()
        self.backed=yield from back_out(c,self.source,self._distance(),yielding=bool(self.args.get("comply",True)))
        yield Settle("settling")

    def achieved(self,c):
        if self.backed<self._distance()-1e-3:raise Failed(f"只退回了 {self.backed*1000:.0f} mm，其后被拒绝：{c.message}")


@skill
class ApplyRefinement(Skill):
    name="apply_refinement";title="按实测修正目标位姿"
    needs="目标已标定，且不是当前支撑锚点";proves="目标位姿已按给出的偏差修正"
    params={"anchor":"要修正的锚点编号","socket":"要修正的插座编号","delta":"目标实际位置相对场景所载位置的偏差，在目标自身坐标系下：三个平移（m）和旋转向量（rad）"}

    def _target(self):
        if ("anchor" in self.args)==("socket" in self.args):raise Refused("修正位姿须指定锚点（anchor）或插座（socket）之一")
        delta=np.asarray(self.args.get("delta",()),dtype=float)
        if delta.shape!=(6,) or not np.isfinite(delta).all():raise Refused("偏差须为六个有限数")
        kind="anchor" if "anchor" in self.args else "socket"
        return kind,self.args[kind],delta

    def ready(self,c):
        self._target()

    def run(self,c):
        kind,target_id,delta=self._target()
        yield Ready()
        stands=c.scene.anchor(target_id).pose if kind=="anchor" else np.asarray(c.outlet(target_id)["pose"],dtype=float)
        # The controller keeps the correction within what it allows of one, and refuses more.
        try:c.refine_target(kind,target_id,stands @ transform(rotation(delta[3:]),delta[:3]),source=self.source)
        except Refused as refusal:raise Failed(str(refusal)) from None
