"""L5 reduced-order physical world model for pre-execution task rollout and momentum stabilization.

Before a sequence of skills is handed to the robot, ``WorldModel`` rolls the
task forward in fast reduced-order kinematics, collision-free posture selection
and free-floating momentum conservation (``Reaction``):
- checks tool, reachability and state preconditions across steps;
- predicts cumulative 3-axis spacecraft attitude drift (deg) on floating hosts;
- bounds worst-case induced joint torque (N·m) from contact operations against
  the robot's actuator torque limit (e.g. 60 N·m vs 150 N·m on ``anchor_05m``);
- optionally injects ``restore_host`` momentum-desaturation steps where drift
  would exceed the spacecraft's attitude pointing budget.
"""
from __future__ import annotations

import copy
import numpy as np

from .config import RobotConfig
from .kinematics import Kinematics
from .objects import insert_settings, wing_settings
from .posture import Posture, outward
from .reaction import Reaction
from .scene import CollisionChecker, Physics
from .scenarios import SceneSpec
from .skills.walking import navigation_route


class WorldModel:
    """Fast reduced-order physical rollout of multi-step skill plans."""

    def __init__(self, config: RobotConfig, scene: SceneSpec, environment: dict | None = None):
        self.config = config
        self.scene = scene.clone()
        self.environment = dict(environment or {})
        self.floating = bool(self.environment.get("floating_base", bool(scene.host)))
        self.host_mass_kg = float(self.environment.get("host_mass_kg", scene.host["mass_kg"] if scene.host else config["host_mass_kg"]))
        self.kin = Kinematics(config)
        self._collision_physics = Physics(config, self.scene, collision_only=True) if self.floating else None

    def _estimate_contact_torque_nm(self, q, support, anchor_pose, force_n):
        if force_n <= 0:
            return 0.
        _, jac = self.kin.pose_and_jacobian(q, support, anchor_pose)
        # Upper bound on induced joint torque ||J_pos^T f||_inf for any unit force direction of magnitude ``force_n``.
        row_norms = np.linalg.norm(jac[:3, :].T, axis=1)
        return float(np.max(row_norms) * force_n)

    def _solve_posture(self, q, support, anchor_pose, target_pose, host_drift):
        checker = CollisionChecker(self.config, support, anchor_pose, self.scene)
        reaction = Reaction(self._collision_physics, support, anchor_pose, self.host_mass_kg, host_drift) if self.floating else None
        posture = Posture(self.kin, support, anchor_pose, q, [outward(anchor_pose, support)], reaction)
        for sol in posture.solutions(target_pose):
            if checker.valid(sol.q):
                drift = reaction.drift(np.vstack([q, sol.q])) if reaction is not None else np.zeros(3)
                return sol.q, drift
        return None, np.zeros(3)

    def rollout(self, q0, support, anchor_id, steps, *, tools=None, holders=None, host_offset=(0., 0., 0.), max_drift_deg=1.0):
        """Simulate a sequence of ``wormlab.task/1`` steps in reduced-order physics and return feasibility & physical envelopes."""
        q = np.asarray(q0, dtype=float).copy()
        sup = str(support)
        standing = str(anchor_id)
        carried = dict(tools or self.scene.tools)
        stowed = dict(holders or {h["id"]: h["tool"] for h in self.scene.holders})
        drift = np.asarray(host_offset, dtype=float).copy()
        torque_limit = float(self.config["torque_limit_nm"])
        peak_torque = 0.
        max_drift = float(np.rad2deg(np.linalg.norm(drift)))
        predictions = []
        issues = []

        def free_of(s):
            return "B" if s == "A" else "A"

        def anchor_pose_of(s, aid):
            return self.scene.anchor(aid).mate(s)

        for idx, step in enumerate(steps):
            name = step["skill"]
            params = step.get("params") or {}
            free = free_of(sup)
            anc_pose = anchor_pose_of(sup, standing)
            step_torque = 0.
            ok = True
            note = "可行"

            if name in ("dock", "walk", "follow_policy") and "socket" not in params:
                if name == "walk":
                    if "to" in params:
                        try:
                            legs = navigation_route(self.scene, standing, params["to"])
                        except Exception as exc:
                            legs = []
                            ok = False
                            note = str(exc)
                    elif "route" in params:
                        legs = list(params["route"])
                    else:
                        legs = []
                else:
                    legs = [params["anchor"]]
                for target_aid in legs:
                    if target_aid == standing:
                        continue
                    target_pose = self.scene.anchor(target_aid).mate(free)
                    q_next, d_turn = self._solve_posture(q, sup, anc_pose, target_pose, drift)
                    if q_next is None:
                        ok = False
                        note = f"自 {standing} 无法无碰撞到达锚点 {target_aid}"
                        break
                    q = q_next
                    drift = drift + d_turn
                    sup = free
                    standing = target_aid
                    free = free_of(sup)
                    anc_pose = anchor_pose_of(sup, standing)

            elif name == "take_tool":
                hid = params.get("holder")
                tool_name = stowed.get(hid)
                if carried.get(free) is not None:
                    ok = False
                    note = f"活动端 {free} 已装有作业部 {carried[free]}"
                elif not tool_name:
                    ok = False
                    note = f"工具座 {hid} 为空"
                else:
                    carried[free] = tool_name
                    stowed[hid] = None

            elif name == "stow_tool":
                hid = params.get("holder")
                if carried.get(free) is None:
                    ok = False
                    note = f"活动端 {free} 未装作业部"
                elif stowed.get(hid) is not None:
                    ok = False
                    note = f"工具座 {hid} 已被占用"
                else:
                    stowed[hid] = carried[free]
                    carried[free] = None

            elif name == "insert" or (name == "follow_policy" and "socket" in params):
                sid = params.get("socket")
                if carried.get(free) != "plug":
                    ok = False
                    note = f"插入插座 {sid} 需要活动端安装插拔工具（plug），当前为 {carried.get(free)}"
                else:
                    lim = insert_settings(self.config)
                    step_torque = self._estimate_contact_torque_nm(q, sup, anc_pose, lim["peak_force_n"])

            elif name == "extract":
                lim = insert_settings(self.config)
                step_torque = self._estimate_contact_torque_nm(q, sup, anc_pose, lim["peak_force_n"])

            elif name == "grasp":
                if carried.get(free) != "gripper":
                    ok = False
                    note = f"抓取物体需要活动端安装抓手（gripper），当前为 {carried.get(free)}"

            elif name == "assist_wing":
                if carried.get(free) != "plug":
                    ok = False
                    note = "辅助展开太阳翼需要活动端安装推杆/插拔工具"
                else:
                    lim = wing_settings(self.config)
                    step_torque = self._estimate_contact_torque_nm(q, sup, anc_pose, lim["peak_force_n"])

            elif name == "restore_host":
                if not self.floating:
                    ok = False
                    note = "固定基座无需执行基座回正"
                else:
                    drift = np.zeros(3)

            if step_torque > torque_limit:
                ok = False
                note = f"预计接触关节力矩 {step_torque:.1f} N·m 超过机型上限 {torque_limit:.1f} N·m"

            cur_drift_deg = float(np.rad2deg(np.linalg.norm(drift)))
            peak_torque = max(peak_torque, step_torque)
            max_drift = max(max_drift, cur_drift_deg)
            if not ok:
                issues.append({"step": idx, "skill": name, "reason": note})
            predictions.append({
                "step": idx,
                "skill": name,
                "feasible": ok,
                "support_after": sup,
                "anchor_after": standing,
                "tools_after": copy.deepcopy(carried),
                "host_drift_deg": round(cur_drift_deg, 4),
                "estimated_peak_torque_nm": round(step_torque, 2),
                "note": note,
            })

        return {
            "feasible": len(issues) == 0,
            "floating_base": self.floating,
            "torque_limit_nm": torque_limit,
            "predicted_peak_torque_nm": round(peak_torque, 2),
            "torque_margin_ratio": round(peak_torque / max(torque_limit, 1e-6), 4),
            "predicted_max_drift_deg": round(max_drift, 4),
            "final_drift_deg": round(float(np.rad2deg(np.linalg.norm(drift))), 4),
            "drift_exceeds_budget": bool(self.floating and max_drift > max_drift_deg),
            "issues": issues,
            "steps": predictions,
        }


def stabilize_steps(config, scene, environment, q0, support, anchor_id, steps, *, tools=None, holders=None, host_offset=(0., 0., 0.), max_drift_deg=1.0):
    """Run ``WorldModel.rollout`` and inject ``restore_host`` steps whenever floating-host attitude drift exceeds ``max_drift_deg``."""
    wm = WorldModel(config, scene, environment)
    initial = wm.rollout(q0, support, anchor_id, steps, tools=tools, holders=holders, host_offset=host_offset, max_drift_deg=max_drift_deg)
    if not wm.floating or not initial["feasible"] or not initial["drift_exceeds_budget"]:
        return list(steps), initial
    stabilized = []
    for item, pred in zip(steps, initial["steps"]):
        stabilized.append(item)
        if pred["host_drift_deg"] > max_drift_deg and item["skill"] != "restore_host":
            stabilized.append({"skill": "restore_host", "params": {}})
    after = wm.rollout(q0, support, anchor_id, stabilized, tools=tools, holders=holders, host_offset=host_offset, max_drift_deg=max_drift_deg)
    after["stabilized_from_drift_deg"] = initial["predicted_max_drift_deg"]
    after["injected_restore_steps"] = len(stabilized) - len(steps)
    return stabilized, after
