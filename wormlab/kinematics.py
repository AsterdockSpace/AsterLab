from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .config import RobotConfig
from .planning_stats import count,measured


def transform(rotation=None, position=None):
    t = np.eye(4)
    if rotation is not None:
        t[:3, :3] = rotation
    if position is not None:
        t[:3, 3] = position
    return t


def inverse(t):
    out = np.eye(4)
    out[:3, :3] = t[:3, :3].T
    out[:3, 3] = -out[:3, :3] @ t[:3, 3]
    return out


def validate_pose(t):
    t = np.asarray(t, dtype=float)
    if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0,0,0,1]):
        raise ValueError("目标位姿须为有限的 4×4 齐次矩阵")
    if not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-6):
        raise ValueError("目标旋转矩阵无效")
    return t


def pose_error(actual, target):
    """Distance and rotation angle between two poses."""
    r = target[:3,:3] @ actual[:3,:3].T
    sine = .5*np.sqrt((r[2,1]-r[1,2])**2+(r[0,2]-r[2,0])**2+(r[1,0]-r[0,1])**2)
    cosine = .5*(r[0,0]+r[1,1]+r[2,2]-1)
    return float(np.linalg.norm(actual[:3,3]-target[:3,3])), float(np.arctan2(sine,cosine))


def rotation_vector(r):
    """Axis times angle of a rotation matrix."""
    v = np.array([r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1]])
    sine = .5*np.sqrt(v @ v)
    cosine = .5*(r[0,0]+r[1,1]+r[2,2]-1)
    if sine < 1e-6:
        # Half a turn has no unique axis in this form; identity needs none.
        return .5*v if cosine > 0 else Rotation.from_matrix(r).as_rotvec()
    return v*(np.arctan2(sine, cosine)/(2*sine))


def skew(v):
    x,y,z=v
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def rotation_log_jacobian(rotvec,angular):
    """Derivative of log(R_target R_actual.T), with spatial angular columns."""
    squared=float(rotvec@rotvec);matrix=skew(rotvec)
    coefficient=(1/12+squared/720+squared*squared/30240) if squared<1e-6 else (1-.5*np.sqrt(squared)/np.tan(.5*np.sqrt(squared)))/squared
    return -(np.eye(3)+.5*matrix+coefficient*(matrix@matrix))@angular


def pose_values(t):
    # At ±90° about Y the first and third angles turn about the same axis and only their sum is fixed.
    # SciPy then gives the third as zero, which is as good a reading as any; there is nothing to warn of.
    return np.r_[t[:3,3]*1000, Rotation.from_matrix(t[:3,:3]).as_euler("xyz", degrees=True, suppress_warnings=True)]


def pose_from_values(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("请输入六个有限的位置与姿态数值")
    return transform(Rotation.from_euler("xyz", values[3:], degrees=True).as_matrix(), values[:3]/1000)


@dataclass
class WorldPose:
    a: np.ndarray
    b: np.ndarray
    points: np.ndarray
    frames: list[np.ndarray]


@dataclass
class IKResult:
    success: bool
    q: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    attempts: int
    elapsed_s: float
    message: str


class Kinematics:
    def __init__(self, config: RobotConfig):
        self.config = config
        vectors = np.diff(config.points, axis=0)
        self.lengths = np.linalg.norm(vectors, axis=1)
        directions = vectors/self.lengths[:, None] if config.joint_axes is None else config.joint_axes/np.linalg.norm(config.joint_axes, axis=1, keepdims=True)
        self.zero_frames = []
        for direction in directions:
            helper = np.array([0.,1.,0.])
            if abs(helper @ direction) > .95:
                helper = np.array([1.,0.,0.])
            x = helper - direction*(helper @ direction)
            x /= np.linalg.norm(x)
            self.zero_frames.append(np.column_stack((x, np.cross(direction,x), direction)))
        self.bends = [self.zero_frames[i-1].T @ self.zero_frames[i] for i in range(1,7)]
        self.link_offsets = [self.zero_frames[i].T @ vectors[i] for i in range(7)]
        self.tcp_a = np.eye(3) if config.tcp_axes is None else config.tcp_axes["A"]
        tcp_b = self.zero_frames[6] if config.tcp_axes is None else config.tcp_axes["B"]
        self.base_joint_offset = self.tcp_a.T @ (config.points[0]-config.base_tcp_offset)
        self.first_frame = self.tcp_a.T @ self.zero_frames[0]
        self.tcp_b_relative = self.zero_frames[6].T @ tcp_b
        self.max_reach = float(np.linalg.norm(self.base_joint_offset)+self.lengths.sum())

    @measured('fk_calls')
    def local(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("需要七个有限关节角")
        frames, points = [], [self.base_joint_offset.copy()]
        angles=self.config.signs*(q-self.config.zeros);cosines=np.cos(angles);sines=np.sin(angles)
        for i in range(7):
            cs,sn=cosines[i],sines[i]
            rz = np.array([[cs,-sn,0],[sn,cs,0],[0,0,1]])
            r = (self.first_frame if i == 0 else frames[-1] @ self.bends[i-1]) @ rz
            frames.append(r)
            points.append(points[-1]+r @ self.link_offsets[i])
        return np.asarray(points), frames, transform(frames[-1] @ self.tcp_b_relative,points[-1])

    def world(self, q, support="A", anchor=None):
        if support not in ("A", "B"):
            raise ValueError("支撑端只能为 A 或 B")
        anchor = np.eye(4) if anchor is None else anchor
        points, frames, ab = self.local(q)
        wa = anchor if support == "A" else anchor @ inverse(ab)
        wb = wa @ ab
        return WorldPose(wa, wb, (wa[:3,:3] @ points.T).T+wa[:3,3], [wa[:3,:3] @ r for r in frames])

    def free_pose(self, q, support, anchor):
        w = self.world(q, support, anchor)
        return w.b if support == "A" else w.a

    def jacobian(self, q, support="A", anchor=None):
        return self.pose_and_jacobian(q,support,np.eye(4) if anchor is None else anchor)[1]

    def pose_and_jacobian(self,q,support,anchor):
        if support not in ('A','B'):raise ValueError('支撑端只能为 A 或 B')
        points,frames,ab=self.local(q)
        wa=anchor if support=='A' else anchor@inverse(ab)
        pose=wa@ab if support=='A' else wa
        axes=np.asarray(frames)[:,:,2]@wa[:3,:3].T*self.config.signs[:,None]
        origins=points[:-1]@wa[:3,:3].T+wa[:3,3]
        linear=np.cross(axes,pose[:3,3]-origins)
        jac=np.vstack((linear.T,axes.T))
        if support=='B':jac=-jac
        return pose,jac

    @measured('residual_evaluations')
    def _ik_residual(self,actual,target,orientation):
        position=actual[:3,3]-target[:3,3]
        if orientation:return np.r_[position,.20*rotation_vector(target[:3,:3]@actual[:3,:3].T)]
        return position

    @measured('ik_calls','ik_seconds')
    def solve(self, target, q0, support, anchor, *, orientation=True, valid=None, max_attempts=12, seed=7, cancel=None, max_evaluations=160, local=False, lock=None):
        """``lock`` holds one joint at a value while the others reach the target: (joint index, angle)."""
        started = time.perf_counter()
        target = validate_pose(target)
        anchor = validate_pose(anchor)
        q0 = np.asarray(q0, dtype=float)
        if not self.config.in_limits(q0):
            raise ValueError("当前关节角无效或越限")
        # Loose but safe geometric reach rejection for either anchored direction.
        if np.linalg.norm(target[:3,3]-anchor[:3,3]) > self.max_reach+1e-6:
            return IKResult(False,q0.copy(),float("inf"),float("inf"),0,time.perf_counter()-started,"目标超出几何最大伸展范围")
        rng = np.random.default_rng(seed)
        # Leave servo tracking room inside the physical hard stops. Solving
        # exactly at a hard limit can trigger a stop under gravity tracking error.
        margin=np.minimum(np.deg2rad(1),np.diff(self.config.limits,axis=1).ravel()*.02)
        lo=self.config.limits[:,0]+margin;hi=self.config.limits[:,1]-margin
        if lock is not None:
            held,value=int(lock[0]),float(lock[1])
            if not lo[held]<=value<=hi[held]:return IKResult(False,q0.copy(),float("inf"),float("inf"),0,time.perf_counter()-started,"锁定的关节角越限")
            lo=lo.copy();hi=hi.copy();lo[held]=value-1e-7;hi[held]=value+1e-7
            q0=q0.copy();q0[held]=value
        best, best_cost = None, float("inf")
        pos_tol = self.config["ik_position_tolerance_m"]
        rot_tol = np.deg2rad(self.config["ik_orientation_tolerance_deg"])
        cached_q=None;cached_pose=None;cached_jac=None
        def evaluate(q):
            nonlocal cached_q,cached_pose,cached_jac
            if cached_q is None or not np.array_equal(q,cached_q):
                cached_pose,cached_jac=self.pose_and_jacobian(q,support,anchor);cached_q=q.copy()
            return cached_pose,cached_jac
        def residual(q):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("已取消规划")
            actual,_ = evaluate(q)
            return self._ik_residual(actual,target,orientation)
        def derivative(q):
            count('analytic_jacobians')
            actual,jac=evaluate(q)
            if lock is not None:jac=jac.copy();jac[:,held]=0
            if not orientation:return jac[:3]
            error=rotation_vector(target[:3,:3]@actual[:3,:3].T)
            return np.vstack((jac[:3],.20*rotation_log_jacobian(error,jac[3:])))
        if local:
            # Continuation on a nearby Cartesian target. Keep the same branch,
            # solve the small task-space system, and fall back to bounded TRF
            # if a limit, singularity or rejected collision obstructs progress.
            q=np.clip(q0,lo+1e-8,hi-1e-8)
            for _ in range(14):
                count('local_ik_iterations')
                value=residual(q);actual,_=evaluate(q)
                p,r=pose_error(actual,target)
                if p<=1e-7 and (not orientation or r<=1e-6):
                    if valid is None or valid(q):
                        count('local_ik_successes')
                        return IKResult(True,q,p,r,1,time.perf_counter()-started,'连续逆解通过精度、限位及碰撞验证')
                    break
                jac=derivative(q)
                damping=1e-5
                delta=-jac.T@np.linalg.solve(jac@jac.T+np.eye(len(value))*damping**2,value)
                largest=float(np.max(np.abs(delta)))
                if largest>.12:delta*=.12/largest
                accepted=False;cost=float(value@value)
                for scale in (1.,.5,.25,.125):
                    candidate=np.clip(q+delta*scale,lo+1e-8,hi-1e-8)
                    v=residual(candidate)
                    if float(v@v)<cost:
                        q=candidate;accepted=True;break
                if not accepted:break
            count('local_ik_fallbacks')
        for attempt in range(max_attempts):
            if attempt == 0:
                initial = np.clip(q0,lo+1e-8,hi-1e-8)
            elif attempt < 5:
                initial = np.clip(q0+rng.normal(0,.35,7),lo+1e-8,hi-1e-8)
            else:
                initial = np.clip(rng.uniform(*self.config.around(q0,margin)),lo,hi)
            count('optimizer_attempts')
            solution = least_squares(residual,initial,jac=derivative,bounds=(lo,hi),max_nfev=max_evaluations,ftol=1e-9,xtol=1e-9,gtol=1e-9)
            count('solver_nfev',int(solution.nfev));count('solver_njev',int(solution.njev or 0))
            p,r = pose_error(self.free_pose(solution.x,support,anchor),target)
            cost = p+(.20*r if orientation else 0)
            if cost < best_cost:
                best_cost = cost; best = (solution.x.copy(),p,r,attempt+1)
            if p <= pos_tol and (not orientation or r <= rot_tol) and (valid is None or valid(solution.x)):
                return IKResult(True,solution.x,p,r,attempt+1,time.perf_counter()-started,"找到满足误差与限位要求的逆解")
        q,p,r,attempts = best
        return IKResult(False,q,p,r,max_attempts,time.perf_counter()-started,"未找到满足精度、限位及碰撞约束的逆解；可调整朝向或目标")
