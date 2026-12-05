"""L4 structured-light pose refinement skill: observe an anchor or socket with RGB-D and refine its live pose."""
from __future__ import annotations

import numpy as np

from ..intent import Refused
from ..viewing import ROLLS_DEG
from .base import Dwell, Failed, Move, Ready, Skill, skill
from .walking import _dockable, _hands_free


@skill
class RefineTarget(Skill):
    """Aim the free end's RGB-D sensor at a surveyed anchor or socket, estimate its 3D pose from structured light, and refine it."""
    name = "refine_target"
    title = "视觉精修位姿"
    needs = "已指定锚点或插座之一；末端配置有 RGB-D 相机源；未握持展示牌"
    proves = "已由结构光点云解算目标三维偏差并在线更新位姿"
    params = {
        "anchor": "要精修的已标定锚点编号",
        "socket": "要精修的插座编号",
        "distance_m": "结构光观测距离，m，默认 0.16",
    }
    ATTEMPTS = 4

    def __init__(self, **params):
        super().__init__(**params)
        self.measured = None

    def _target_spec(self, c):
        has_anchor = "anchor" in self.args
        has_socket = "socket" in self.args
        if has_anchor == has_socket:
            raise Refused("视觉精修需要指定锚点（anchor）或插座（socket）之一")
        distance = float(self.args.get("distance_m", .16))
        if not .09 <= distance <= .40:
            raise Refused("结构光观测距离须在 0.09 到 0.40 m 之间")
        if has_anchor:
            station = _dockable(c, self.args["anchor"])
            if c.anchor_ids[c.support] == station.id:
                raise Refused("不能在线精修当前支撑端所在的锚点")
            # Anchor +Z points outward from surface, so camera looks along -Z.
            return "anchor", station.id, station.pose[:3, 3].copy(), -station.pose[:3, 2], distance
        outlet = c.outlet(self.args["socket"])
        pose = np.asarray(outlet["pose"], dtype=float)
        # Socket +Z points into the bore, so camera looks along +Z into the socket mouth.
        return "socket", outlet["id"], pose[:3, 3].copy(), pose[:3, 2], distance

    def ready(self, c):
        self._target_spec(c)
        _hands_free(c)
        if c.rgbd() is None or c.rgbd()[2] is None:
            raise Refused("当前未接入带深度的末端相机源，无法执行结构光位姿精修")

    def run(self, c):
        kind, target_id, point, towards, distance = self._target_spec(c)
        yield Ready()
        seen = c.sight(point)
        if not (seen["in_view"] and seen["offset"] <= .22 and .08 <= seen["distance_m"] <= .32 and not seen["blocked_by"]):
            skip = 0
            reason = "无法到达结构光观测位姿"
            for _ in range(self.ATTEMPTS):
                found = c.viewpoint(point, towards, distance, skip)
                if found is None:
                    raise Failed(reason)
                idx, pose = found
                try:
                    yield Move("refine_observe", pose, {"viewpoint": idx})
                    break
                except Failed as failure:
                    reason = str(failure)
                    skip = (idx // len(ROLLS_DEG) + 1) * len(ROLLS_DEG)
            else:
                raise Failed(f"尝试 {self.ATTEMPTS} 个观测位姿均不可达：{reason}")
        yield Dwell(.15, "sensing")
        try:
            self.measured = c.perceive_target(kind, target_id, apply=True)
        except (Refused, ValueError) as failure:
            raise Failed("结构光位姿解算未通过：" + str(failure)) from None
        return self.measured

    def achieved(self, c):
        if self.measured is None:
            raise Failed("未完成目标位姿精修")

    def describe(self):
        return "视觉精修 " + (self.args.get("anchor") or self.args.get("socket") or "?")
