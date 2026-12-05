"""Close observation: bringing the free end's camera up to a target and holding it in view."""
from __future__ import annotations

import numpy as np

from ..intent import Refused
from ..viewing import ROLLS_DEG,settings
from .base import Dwell,Failed,Move,Ready,Skill,skill
from .walking import _hands_free,_station


def aim(skill,c,verb,occupied):
    """What a skill is pointed at: the point, and the direction to come at it from, or None for whichever side the end is on.

    An anchor is come at along its axis; a point along the inward normal of
    its surface, if one is given.
    """
    args=skill.args
    if ("target" in args)==("point" in args):raise Refused(verb+"需要给出锚点或目标点之一")
    if "target" in args:
        station=_station(c,args["target"])
        if c.anchor_ids[c.support]==station.id:raise Refused(occupied)
        return station.pose[:3,3].copy(),-station.pose[:3,2]
    try:
        point=np.asarray(args["point"],dtype=float);normal=None if "normal" not in args else np.asarray(args["normal"],dtype=float)
    except (TypeError,ValueError):raise Refused(verb+"目标点和法线须为数值") from None
    if point.shape!=(3,) or not np.isfinite(point).all():raise Refused(verb+"目标点须为三个有限坐标")
    if normal is not None and (normal.shape!=(3,) or not np.isfinite(normal).all() or np.linalg.norm(normal)<1e-9):raise Refused("法线须为非零的三维向量")
    return point,None if normal is None else -normal


@skill
class Observe(Skill):
    """Bring the free end's camera to look straight at a target from a set distance, hold it there, and check what the camera sees.

    The target is an anchor, or a point in the scene with, if known, the
    outward normal of the surface it lies on. With a normal the target is
    looked at face on; without one, from the side the camera is on. Where the
    arm cannot reach or see from there, views from further and further to the
    side are tried.
    """
    name="observe";title="抵近观察"
    needs="目标为场景锚点或给定点；未握持展示牌";proves="目标位于画面中心附近，距离在容差内，视线无遮挡，机械臂已停稳"
    params={"target":"要观察的锚点编号","point":"要观察的点，场景坐标系 [x, y, z]，m","normal":"该点所在表面的外法线，可选",
            "distance_m":"相机到目标的距离，m；缺省取配置值","hold_s":"到位后保持的时间，s；缺省取配置值","label":"观察目标名称，可选"}
    #: How many observation poses are handed to the planner before giving up.
    ATTEMPTS=4

    def __init__(self,**params):
        super().__init__(**params);self.seen=None;self.viewpoint=None

    def _aim(self,c):
        return aim(self,c,"观察","支撑端所在的锚点不在活动端相机的视野里")

    def _wanted(self,c):
        limits=settings(c.config)
        distance=float(self.args.get("distance_m",limits["distance_m"]));hold=float(self.args.get("hold_s",limits["hold_s"]))
        if not .08<=distance<=1. or not 0<=hold<=60:raise Refused("观察距离须在 0.08 到 1 m 之间，保持时间在 60 s 以内")
        return distance,hold,limits

    def _judge(self,c,seen):
        """Why what the camera sees is not a good view, or None if it is one."""
        distance,_,limits=self._wanted(c)
        if not seen["in_view"]:return "目标不在画面内"
        if seen["offset"]>limits["centre_tolerance"]:return f"目标偏离画面中心 {seen['offset']:.2f} 个半幅高，超过 {limits['centre_tolerance']:.2f}"
        if abs(seen["distance_m"]-distance)>limits["distance_tolerance_m"]:return f"相机距目标 {seen['distance_m']*1000:.0f} mm，要求 {distance*1000:.0f}±{limits['distance_tolerance_m']*1000:.0f} mm"
        if seen["blocked_by"]:return f"视线被 {seen['blocked_by']} 遮挡"
        if not seen["still"]:return "机械臂尚未停稳，画面不清晰"
        return None

    def ready(self,c):
        self._aim(c);self._wanted(c);_hands_free(c)

    def run(self,c):
        point,towards=self._aim(c);distance,hold,_=self._wanted(c)
        yield Ready()
        # Already looking at it properly: nothing to move.
        if self._judge(c,c.sight(point)) is not None:
            skip=0;reason="机械臂无法到达可观察目标的位姿"
            for _ in range(self.ATTEMPTS):
                found=c.viewpoint(point,towards,distance,skip)
                if found is None:raise Failed(reason)
                self.viewpoint,pose=found
                try:
                    yield Move("observe",pose,{"viewpoint":self.viewpoint});break
                except Failed as failure:
                    # No way there: the same view rolled differently is unlikely to fare better, so go on to the next line of sight.
                    reason=str(failure);skip=(self.viewpoint//len(ROLLS_DEG)+1)*len(ROLLS_DEG)
            else:raise Failed(f"试过 {self.ATTEMPTS} 个观察位姿均未到达：{reason}")
        yield Dwell(hold,"observing")
        self.seen=c.sight(point);label=self.args.get("label");head=f"抵近观察（{label}）" if label else "抵近观察"
        c.message=f"{head}：目标距相机 {self.seen['distance_m']*1000:.0f} mm，偏离画面中心 {self.seen['offset']:.2f} 个半幅高" if self.seen["in_view"] else f"{head}：目标不在画面内"
        # What the camera has in view beside the target: damage an inspection is there to find.
        self.seen["findings"]=c.findings()
        if self.seen["findings"]:c.message+=f"；检出损伤：{'、'.join(self.seen['findings'])}"
        c.event("observed",**self.request(),viewpoint=self.viewpoint,point=point.tolist(),**self.seen)
        return self.seen

    def achieved(self,c):
        reason=self._judge(c,c.sight(self._aim(c)[0]))
        if reason:raise Failed(reason)

    def describe(self):
        if self.args.get("label"):return "探伤观察 "+str(self.args["label"])
        return "观察 "+self.args["target"] if "target" in self.args else "观察 "+"、".join(f"{v:.2f}" for v in self.args.get("point",[]))
