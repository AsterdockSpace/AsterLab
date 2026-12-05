"""Bringing the free end to a pose given outright."""
from __future__ import annotations

import numpy as np

from ..intent import Refused
from ..kinematics import Kinematics,pose_error
from .base import Failed,Move,Ready,Skill,skill
from .walking import _hands_free

#: How far a given rotation may be from a true one, as the largest entry of RᵀR − I: numbers written out to a few places are taken and set right.
ORTHONORMAL_TOLERANCE=1e-3
#: How near the end has to come to the pose for the work to count as done, m and degrees; the motion itself is carried out to tighter.
POSITION_TOLERANCE_M,ANGLE_TOLERANCE_DEG=.005,3.
#: Joint speed below which the arm counts as at rest, deg/s.
STILL_DEG_S=1.5
#: A pose this near an anchor's docking pose is a docking, which is not this skill's to make, m.
DOCKING_NEAR_M=.002


def pose_given(value):
    """A pose as given in a plan, checked: a 4×4 homogeneous matrix of finite numbers, its rotation proper. Returned with the rotation set exactly right."""
    if isinstance(value,(str,bytes,dict)):raise Refused("目标位姿 pose 须为 4×4 的数值矩阵（嵌套列表）")
    try:pose=np.array(value,dtype=float)
    except (TypeError,ValueError):raise Refused("目标位姿 pose 须为 4×4 的数值矩阵（嵌套列表）") from None
    if pose.shape!=(4,4):raise Refused(f"目标位姿 pose 须为 4×4 矩阵，实为 {'×'.join(map(str,pose.shape)) or '标量'}")
    if not np.isfinite(pose).all():raise Refused("目标位姿 pose 含非有限数")
    if np.abs(pose[3]-[0.,0.,0.,1.]).max()>1e-9:raise Refused("目标位姿 pose 的末行须为 [0, 0, 0, 1]")
    turn=pose[:3,:3];off=float(np.abs(turn.T @ turn-np.eye(3)).max())
    if off>ORTHONORMAL_TOLERANCE:raise Refused(f"目标位姿 pose 的旋转部分不是正交矩阵：RᵀR 偏离单位阵 {off:.1e}，容差 {ORTHONORMAL_TOLERANCE:.0e}")
    if np.linalg.det(turn)<0:raise Refused("目标位姿 pose 的旋转部分行列式为负，是镜像而不是旋转")
    u,_,vt=np.linalg.svd(turn);pose[:3,:3]=u @ vt
    return pose


@skill
class Reach(Skill):
    """Bring the free end to a pose given outright: where its docking interface is to stand and which way it is to face.

    The pose is a 4×4 homogeneous matrix in the scene's frame, metres, of the
    free end's tool centre point as the controller reports it (``tcp_A_world``,
    ``tcp_B_world`` in a snapshot). Nothing about it is worked out here: the
    planner finds a way of standing there within the joint limits and clear of
    the scene, and a path to it, or says why there is none. A pose on an
    anchor's docking pose is refused: docking is what ``dock`` is for.
    """
    name="reach";title="末端到位"
    needs="目标位姿为有效的 4×4 齐次矩阵，在臂展之内且不在锚点对接位上；未握持展示牌"
    proves=f"活动端到达目标位姿：位置误差不超过 {POSITION_TOLERANCE_M*1000:.0f} mm，姿态误差不超过 {ANGLE_TOLERANCE_DEG:.0f}°，机械臂已停稳"
    params={"pose":"活动端工具中心点的目标位姿：场景坐标系下的 4×4 齐次矩阵（嵌套列表，平移单位 m）","label":"目标名称，可选"}

    def __init__(self,**params):
        super().__init__(**params)
        # Checked when the plan is written, not only when the step comes.
        if "pose" not in self.args:raise Refused("末端到位需要给出目标位姿 pose")
        self.pose=pose_given(self.args["pose"]);self.reached=None
        # As plain data, whatever it was given as: the request goes into events and down the link.
        self.args["pose"]=np.asarray(self.args["pose"],dtype=float).tolist()

    def ready(self,c):
        _hands_free(c)
        far,most=float(np.linalg.norm(self.pose[:3,3]-c.anchor[:3,3])),Kinematics(c.config).max_reach
        if far>most:raise Refused(f"目标位姿超出机械臂可达范围：距支撑锚点 {far:.3f} m，臂展至多 {most:.3f} m")
        for station in c.scene.anchors:
            if np.linalg.norm(station.mate(c.free_end)[:3,3]-self.pose[:3,3])<DOCKING_NEAR_M:raise Refused(f"目标位姿落在锚点 {station.name} 的对接位上，对接请用 dock")

    def _judge(self,c):
        """Why the end is not at the pose, or None if it is."""
        seen=c.snapshot();apart,turned=pose_error(np.asarray(seen[f"tcp_{c.free_end}_world"]),self.pose)
        if apart>POSITION_TOLERANCE_M:return f"活动端距目标位姿 {apart*1000:.1f} mm，超过 {POSITION_TOLERANCE_M*1000:.0f} mm"
        if np.rad2deg(turned)>ANGLE_TOLERANCE_DEG:return f"活动端姿态偏离目标 {np.rad2deg(turned):.1f}°，超过 {ANGLE_TOLERANCE_DEG:.0f}°"
        if np.max(np.abs(seen["qd_rad_s"]))>=np.deg2rad(STILL_DEG_S):return "机械臂尚未停稳"
        return None

    def run(self,c):
        yield Ready()
        # Already there: nothing to move.
        if self._judge(c) is not None:
            try:yield Move("reach",self.pose.copy(),{"label":self.args.get("label")})
            except Failed as failure:raise Failed(f"无法到达目标位姿：{failure}") from None
        seen=c.snapshot();apart,turned=pose_error(np.asarray(seen[f"tcp_{c.free_end}_world"]),self.pose)
        self.reached={"end":c.free_end,"position_error_m":float(apart),"orientation_error_rad":float(turned)}
        c.message=f"末端已到位：位置误差 {apart*1000:.2f} mm，姿态误差 {np.rad2deg(turned):.2f}°"
        c.event("reached",**self.request(),**self.reached)
        return self.reached

    def achieved(self,c):
        reason=self._judge(c)
        if reason:raise Failed(reason)

    def describe(self):
        return "末端到位"+(f" {self.args['label']}" if self.args.get("label") else " "+"、".join(f"{v:.2f}" for v in self.pose[:3,3]))
