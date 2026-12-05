from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


class RobotConfig:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else ROOT / "config" / "robot.json"
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.raw = json.loads(raw)
        self.points = np.asarray(self.raw["zero_points_mm"], dtype=float) / 1000
        self.base_tcp_offset = np.asarray(self.raw.get("base_tcp_offset_m", [0, 0, 0]), dtype=float)
        self.joint_axes = None if "joint_axes" not in self.raw else np.asarray(self.raw["joint_axes"], dtype=float)
        tcp_axes = self.raw.get("tcp_axes")
        self.tcp_axes = None if tcp_axes is None else {end: np.asarray(tcp_axes[end], dtype=float) for end in ("A", "B")}
        self.cad_model = self.raw.get("cad_model")
        self.names = tuple(self.raw["joint_names"])
        self.signs = np.asarray(self.raw["spin_sign"], dtype=float)
        self.zeros = np.deg2rad(self.raw["spin_zero_deg"])
        # A joint written without limits turns without end, as one fed through a slip ring does: its range is the whole line, and a whole turn away is the same posture.
        self.limits = np.deg2rad([[-np.inf, np.inf] if pair is None else pair for pair in self.raw["joint_limits_deg"]])
        self.continuous = ~np.isfinite(self.limits).any(axis=1) if self.limits.shape == (7, 2) else np.zeros(7, dtype=bool)
        self.home = np.deg2rad(self.raw["home_deg"])
        self.vmax = np.deg2rad(float(self.raw["velocity_limit_deg_s"]))
        self.amax = np.deg2rad(float(self.raw["acceleration_limit_deg_s2"]))
        # One mass for the body at either end, or one for each: on a robot whose last segment is one body with the link behind it, end B carries none of its own.
        mass = self.raw["gripper_mass_kg"]
        self.gripper_mass = {end: float(mass[end] if isinstance(mass, dict) else mass) for end in ("A", "B")}
        self.mass = float(sum(self.raw["link_mass_kg"]) + sum(self.gripper_mass.values()))
        # The lock of each end, L0 on A and L8 on B, and how it is worked. Angles of the lock motors stay in degrees, as the motors report them.
        self.anchor_axes = {end: dict(axis) for end, axis in self.raw["anchor_axes"].items()}
        self.clamp = dict(self.raw["clamp"])
        self.validate()

    def validate(self):
        if self.points.shape != (8, 3) or not np.isfinite(self.points).all():
            raise ValueError("几何必须是八个有限三维点")
        vectors = np.diff(self.points, axis=0)
        lengths = np.linalg.norm(vectors, axis=1)
        if (lengths <= 0).any():
            raise ValueError("段长必须为正，相邻杆段须固定垂直")
        if self.joint_axes is None:
            if not np.allclose(np.sum(vectors[:-1]*vectors[1:], axis=1), 0, atol=1e-8):
                raise ValueError("段长必须为正，相邻杆段须固定垂直")
        else:
            if self.joint_axes.shape != (7, 3) or not np.isfinite(self.joint_axes).all() or (np.linalg.norm(self.joint_axes, axis=1) <= 1e-6).any():
                raise ValueError("关节轴须为七个非零有限三维向量")
            axes = self.joint_axes / np.linalg.norm(self.joint_axes, axis=1, keepdims=True)
            if not np.allclose(np.sum(axes[:-1]*axes[1:], axis=1), 0, atol=1e-8):
                raise ValueError("相邻关节轴须固定垂直")
        if self.base_tcp_offset.shape != (3,) or not np.isfinite(self.base_tcp_offset).all():
            raise ValueError("A 端基座 TCP 偏置须为有限三维向量")
        if self.tcp_axes is not None:
            for r in self.tcp_axes.values():
                if r.shape != (3, 3) or not np.isfinite(r).all() or not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(r), 1, atol=1e-6):
                    raise ValueError("末端局部坐标轴须为有效旋转矩阵")
        if self.cad_model is not None:
            asset_dir = ROOT / "assets" / self.cad_model.get("asset_dir", "")
            if len(self.cad_model.get("segments", ())) != 8 or "anchor_base" not in self.cad_model:
                raise ValueError("STEP 模型配置须包含八个臂段与锚点底座定义")
            for mesh in self.cad_model.get("meshes", ()):
                if not (asset_dir / f"{mesh}.stl").is_file():
                    raise ValueError(f"缺少网格文件：{asset_dir / (mesh + '.stl')}")
            for mesh in (mesh for pieces in self.cad_model.get("collision_pieces", {}).values() for mesh in pieces):
                if not (asset_dir / f"{mesh}.stl").is_file():
                    raise ValueError(f"缺少分段碰撞网格文件：{asset_dir / (mesh + '.stl')}")
            for entries in self.cad_model.get("visual_meshes", {}).values():
                for item in entries:
                    if not (asset_dir / f"{item['mesh']}.msh").is_file():
                        raise ValueError(f"缺少视觉网格文件：{asset_dir / (item['mesh'] + '.msh')}")
            for item in self.cad_model.get("lock_gears", {}).get("parts", ()):
                if not (asset_dir / f"{item['mesh']}.msh").is_file():
                    raise ValueError(f"缺少锁紧齿轮网格文件：{asset_dir / (item['mesh'] + '.msh')}")
        if len(self.names) != 7 or len(set(self.names)) != 7:
            raise ValueError("需要七个唯一关节名称")
        if self.signs.shape != (7,) or not np.isin(self.signs, [-1, 1]).all():
            raise ValueError("旋转方向必须是七个 +1/-1")
        if self.zeros.shape != (7,) or not np.isfinite(self.zeros).all():
            raise ValueError("关节零点无效")
        bounded = self.limits[~self.continuous] if self.limits.shape == (7, 2) else self.limits
        if self.limits.shape != (7, 2) or np.isnan(self.limits).any() or not np.isfinite(bounded).all() or not (self.limits[:, 0] < self.limits[:, 1]).all():
            raise ValueError("关节限位无效")
        if np.any(bounded[:,0]<-np.deg2rad(190)-1e-12) or np.any(bounded[:,1]>np.deg2rad(190)+1e-12):
            raise ValueError('有限位的关节不得超出用户确认的绝对角度机械限位 ±190°；可连续旋转的关节不写限位')
        if not self.in_limits(self.home):
            raise ValueError("初始姿态超出关节限位")
        masses = [*self.raw["link_mass_kg"], *self.gripper_mass.values()]
        if len(self.raw["link_mass_kg"]) != 7 or not all(np.isfinite(m) and m >= 0 for m in masses) or min(self.raw["link_mass_kg"]) <= 0 or self.gripper_mass["A"] <= 0:
            raise ValueError("七段连杆与 A 端的质量须为正，B 端的质量不得为负")
        if self.vmax <= 0 or self.amax <= 0:
            raise ValueError("速度与加速度上限必须为正")
        if set(self.anchor_axes) != {"A", "B"} or len({axis["name"] for axis in self.anchor_axes.values()}) != 2:
            raise ValueError("两端各需要一个名称不同的锁紧轴")
        for axis in self.anchor_axes.values():
            travel = abs(float(axis["clamp_deg"]) - float(axis["release_deg"]))
            if not np.isfinite(travel) or not self.clamp["free_travel_deg"] < travel < self.clamp["max_travel_deg"]:
                raise ValueError("锁紧轴的夹紧位须落在自由行程与最大行程之间")
            if not 0 < self.clamp["simulated"]["contact_before_clamp_deg"] < travel - self.clamp["free_travel_deg"]:
                raise ValueError("仿真的接触位置须在自由行程之后、夹紧位之前")
        clamp = self.clamp
        if not 0 < clamp["torque_hold_lo_nm"] < clamp["torque_hold_hi_nm"] < clamp["torque_stop_nm"] < clamp["torque_abort_nm"]:
            raise ValueError("夹紧扭矩须满足 0 < 保持下限 < 保持上限 < 停止 < 安全上限")
        if min(clamp["fast_speed_deg_s"], clamp["slow_speed_deg_s"], clamp["release_speed_deg_s"], clamp["timeout_s"], clamp["tol_deg"]) <= 0 or not 0 < clamp["free_travel_deg"] < clamp["max_travel_deg"]:
            raise ValueError("夹紧速度、行程、容差和超时须为正，自由行程须小于最大行程")
        if clamp["simulated"]["stiffness_nm_per_deg"] <= 0 or not 0 <= clamp["simulated"]["friction_nm"] < clamp["torque_hold_lo_nm"]:
            raise ValueError("仿真的锁紧刚度须为正，摩擦须小于保持下限")
        camera=self.raw.get("camera_mount",{})
        recess=float(camera.get("recess_behind_tcp_m",.035));fovy=float(camera.get("fovy_deg",120))
        if not np.isfinite(recess) or not 0<=recess<=.1 or not np.isfinite(fovy) or not 30<=fovy<=150:
            raise ValueError("中心孔相机内缩距离或视场角无效")

    def in_limits(self, q):
        a = np.asarray(q, dtype=float)
        return a.shape == (7,) and np.isfinite(a).all() and bool(((a >= self.limits[:, 0]-1e-9) & (a <= self.limits[:, 1]+1e-9)).all())

    def around(self, q, margin=0.):
        """Finite bounds to look for a joint angle within: its limits drawn in by a margin, or for a joint that turns without end, half a turn either side of where it is."""
        q = np.asarray(q, dtype=float)
        return np.where(self.continuous, q - np.pi, self.limits[:, 0] + margin), np.where(self.continuous, q + np.pi, self.limits[:, 1] - margin)

    def nearest(self, q, to):
        """The same posture with each joint that turns without end brought to the whole turn nearest ``to``; the others are left as they are."""
        q, to = np.asarray(q, dtype=float), np.asarray(to, dtype=float)
        return np.where(self.continuous, to + (q - to + np.pi) % (2 * np.pi) - np.pi, q)

    def __getitem__(self, key):
        return self.raw[key]
