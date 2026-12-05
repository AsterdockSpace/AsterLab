"""What one instant of the robot is written down as, and what an action is.

The same fields are shown on screen, recorded and handed to a policy. They are
versioned: a change of meaning, unit or frame is a new version, because data
recorded under the old one would otherwise be read wrongly.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA = "wormlab.observation/2"
EPISODE_SCHEMA = "wormlab.episode/4"
#: The rate the action is defined at. Observations are sampled at the same rate.
ACTION_HZ = 10
#: Turns end A's body frame (+Z into link 1) into its outward docking frame (+X camera right, +Y camera down, +Z forward out of the docking mouth), matching end B's.
OUTWARD_A = np.diag([1., -1., -1., 1.])

# name: (unit, frame, meaning). Angles in rad, lengths in m, time in s throughout.
FIELDS = {
    "schema": ("-", "-", "版本号，本文件的 SCHEMA"),
    "source": ("-", "-", "状态来自哪个后端：simulation、replay、hardware"),
    "sim_time_s": ("s", "-", "状态的时间戳；仿真里是仿真时间"),
    "stale": ("bool", "-", "这一帧状态是上一次读数的重复，后端没有新数据"),
    "scene_id": ("-", "-", "场景标识"),
    "frame": ("-", "-", "位姿所用的坐标系名；scene 表示随基座运动的场景坐标系"),
    "support": ("A|B", "-", "支撑端"),
    "free_end": ("A|B", "-", "活动端"),
    "phase": ("-", "-", "控制器阶段：IDLE、MOVING、TRANSFER、JOGGING、HELD"),
    "transfer_stage": ("-", "-", "换支撑进行到哪一步：clamping 夹紧、confirming 承载确认、releasing 松开原支撑；不在换支撑时为 null"),
    "attached": ("bool×2", "-", "两端是否被锁紧机构固定在锚点上"),
    "clamp": ("-", "锁紧轴", "两端锁紧轴 L0、L8：状态 state（released、clamping、clamped、releasing、failed、stopped）、电机角度 angle_rad、自松开位起的行程 travel_rad、扭矩 torque_nm、是否压住锚点 engaged、指令 wanted"),
    "anchor_ids": ("-", "-", "两端各自所在或最后离开的锚点"),
    "prop_held": ("A|B|null", "-", "握持展示牌的端"),
    "q_rad": ("rad×7", "关节", "J1–J7 实测角度"),
    "qd_rad_s": ("rad/s×7", "关节", "J1–J7 实测角速度"),
    "actuator_torque_nm": ("N·m×7", "关节", "J1–J7 驱动力矩"),
    "command_q_rad": ("rad×7", "关节", "观测时刻的关节位置指令"),
    "command_qd_rad_s": ("rad/s×7", "关节", "观测时刻的关节速度前馈"),
    "tcp_A_world": ("4×4", "scene", "A 端位姿"),
    "tcp_B_world": ("4×4", "scene", "B 端位姿"),
    "target_world": ("4×4", "scene", "活动端目标位姿"),
    "ee_pose_support": ("4×4", "支撑端", "活动端实测位姿，在支撑端坐标系下"),
    "command_ee_support": ("4×4", "支撑端", "关节位置指令对应的活动端位姿，在支撑端坐标系下"),
    "tools": ("-", "-", "两端各装的作业部名称，按 A、B 给出；没有装则为 null"),
    "holders": ("-", "-", "各工具座里存放的作业部名称，按工具座编号给出；空着为 null"),
    "tool_force_n": ("N", "场景", "两端作业部受到的接触力，三个分量；没有装作业部或后端不提供时为 null"),
    "ee_wrench_local": ("N, N·m×6", "末端对接系", "两端受到的六维接触力与力矩（fx、fy、fz、tx、ty、tz），在各自朝外的末端对接坐标系下；后端不提供时为 null"),
    "fiducial_local": ("m×3, rad×3, 0|1, 0–1", "末端对接系", "活动端相机对所寻找二维码的读数：二维码在活动端朝外对接坐标系下的位置与旋转向量、是否读到、重投影置信度；没有读到时八个数全为 0，没有在寻找或后端没有检测器时为 null"),
    "stand_off": ("0|0.5|1", "-", "驱动方此刻对能否继续的判断：0 继续，0.5 要求原地驻留，1 要求先沿对接轴退出再驻留。逐个动作更新；执行方在它连续这样要求一段时间后才真正驻留，解除保持后归零"),
    "anchors_failed": ("-", "-", "夹紧失败后被判为失效、行走时绕开的锚点编号"),
    "wings": ("rad", "铰链", "各太阳翼：展开角 angle_rad、角速度 rate_rad_s、是否已释放 released、锁定信号 latched"),
    "sockets": ("m", "插座", "各插座的状态：插头插入的深度 depth_m、偏离轴线 across_m、锁紧信号 latched；没有插头靠近时深度为 null"),
    "jaw": ("-", "抓手", "两端抓手的状态：state（open、closing、gripping、opening、empty、stopped）、两指间距 opening_m、夹持力 force_n、是否要求合拢 wanted；没有装抓手的一端为 null"),
    "objects": ("m", "场景", "各可抓物体：位姿 pose（4×4）、被哪一端抓着 held（没有则为 null）、是否在座位上 seated、所在槽位 slot、是否报了故障 faulty"),
    "assist": ("-", "-", "对接辅助：是否开启 on、正在收拢到哪个锚点 anchor（没有则为 null）"),
    "intent_source": ("-", "-", "当前运动由谁发起：keyboard、mouse、panel、gamepad、route、skill:…、policy:…；没有则为 null"),
    "takeover": ("bool", "-", "这一帧处在人工接管段内"),
    "message": ("-", "-", "控制器给操作员的说明"),
    "revision": ("-", "-", "场景或支撑关系每变一次加一"),
    "motion": ("-", "-", "本段与累计的关节转角、扫掠距离、角动量与线动量"),
    "environment": ("-", "-", "重力与基座设置"),
    "host": ("-", "world", "基座位姿与速度"),
    "velocity_limit_rad_s": ("rad/s", "关节", "当前关节最大速度"),
}


def docking_frame(pose, end):
    """The outward docking frame of an end: +X camera right, +Y camera down, +Z straight out of the docking mouth, the same for A and B."""
    pose = np.asarray(pose, dtype=float)
    return pose @ OUTWARD_A if end == "A" else pose.copy()


def local_pose_delta(before, after, end):
    """What takes one pose of ``end`` to another, expressed in the starting pose's outward docking frame: six numbers, independent of the reference frame."""
    start = docking_frame(before, end)
    finish = docking_frame(after, end)
    relative = np.linalg.inv(start) @ finish
    return np.r_[relative[:3, 3], Rotation.from_matrix(relative[:3, :3]).as_rotvec()]


def apply_local_delta(pose, delta, end):
    """Move a pose of ``end`` by six numbers given in its outward docking frame."""
    delta = np.asarray(delta, dtype=float)
    step = np.eye(4)
    step[:3, :3] = Rotation.from_rotvec(delta[3:]).as_matrix()
    step[:3, 3] = delta[:3]
    moved = docking_frame(pose, end) @ step
    return moved @ OUTWARD_A if end == "A" else moved


def pose_delta(before, after):
    """What takes one pose to another in their common frame: a translation and a rotation vector, six numbers."""
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    turn = Rotation.from_matrix(after[:3, :3] @ before[:3, :3].T).as_rotvec()
    return np.r_[after[:3, 3] - before[:3, 3], turn]


def action(row, following):
    """The action taken at one observation: what was commanded by the time of the next.

    The local form is the change of the commanded free-end pose in its own
    outward docking frame, invariant to which end holds and how the surface is
    turned; the support-frame form and the joint targets are kept beside it.
    Working a lock or changing the support is a discrete action: a lock is
    commanded closed or open and runs its own procedure. So is standing off:
    whoever drives has said it cannot go on, and holds, or backs out and holds. Across a change of
    support the pose change has no meaning and is left out.
    """
    same = row["support"] == following["support"] and row["anchor_ids"][row["support"]] == following["anchor_ids"][following["support"]]
    return {
        "dt_s": float(following["sim_time_s"]) - float(row["sim_time_s"]),
        "ee_delta_local": local_pose_delta(row["command_ee_support"], following["command_ee_support"], row["free_end"]).tolist() if same else None,
        "ee_delta_support": pose_delta(row["command_ee_support"], following["command_ee_support"]).tolist() if same else None,
        "q_target_rad": list(following["command_q_rad"]),
        "attached": dict(following["attached"]),
        "clamp_wanted": {end: bool(lock["wanted"]) for end, lock in following["clamp"].items()},
        # What whoever drove made of going on when it was shown this very sample: it answers before the sample is taken.
        "retract_or_hold": float(row.get("stand_off") or 0.),
        "support": following["support"],
    }
