"""A model of the arm as it should be, run beside the arm as it is.

What goes wrong in orbit is seldom what was drawn. A blanket lifted by the
heat stands in the arm's way; a joint runs stiff in the cold; an anchor has
crept with the temperature from where the drawing has it. A limit on motor
current notices only when damage is near. A shadow notices sooner, by four
things that should agree with a model of the arm and its scene and are
watched for parting company with it:

- the torque of the joints. From where the joints are, how fast they turn
  and how they are speeding up, the model says what torque each would need if
  nothing touched the arm that the scene does not show; what the joints give
  beyond that is something pushing back.
- how far the free end lags what it is commanded. An end held back falls
  behind its command further than the joints' own slowness accounts for.
- where the camera reads the tag of the target against where the drawing and
  the joints put it. They part when the anchor is not where it was drawn.
- the angular momentum of the arm and its host together, where the host
  floats. Nothing the arm does by itself changes it; what does is outside.

The shadow is given what a real arm can measure, and nothing of the simulation
it may be watching: joint angles and rates, the torque of each joint, what is
commanded, which end holds where, what the end camera reads, and how the host
stands and turns. It judges only an arm held by one end and moving freely; with
both ends locked the joints strain against each other and their torques say
nothing of the world. Whichever end holds, the sum is the same one: what the
whole arm needs for its motion, less what reaches it through the holding end.

When they part the arm is stopped and held. Where it is the torque or the lag
that says so, the arm has run into something, and the controller first takes
it back a little the way it came (``Controller.watch_shadow``).
"""
from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

from .kinematics import transform
from .observation import docking_frame
from .scene import Physics
from .so3 import rotation

#: The levels at which the arm is stopped, and for how many control periods running one has to stand: one period's spike is noise.
#: ``hold_nm``: torque a joint gives beyond what the model accounts for. ``lag_m``: how far the free end is behind its command.
#: ``visual_m``: how far across the camera puts the tag from where the drawing has it; depth and tilt are too poorly read to judge by.
#: ``momentum_nms``: how far the angular momentum of arm and host has moved from what it was when the motion began.
#: All placeholders until the levels are measured on the bench against joint speed and temperature.
LIMITS = {"hold_nm": 5., "lag_m": .002, "visual_m": .003, "momentum_nms": .02, "periods": 3, "retreat_s": .5}
HOLD_NM, PERIODS = LIMITS["hold_nm"], LIMITS["periods"]
#: Which of them mean the arm has run into something, and is to be taken back the way it came before it is held: to where it was commanded
#: ``retreat_s`` before, and for no longer than ``RETREAT_MOST_S``.
PUSHED = ("torque", "lag")
RETREAT_MOST_S = 3.


class Shadow:
    def __init__(self, config, scene):
        self.physics = Physics(config, scene.clone())
        model = self.physics.model
        self.dofs = [int(model.jnt_dofadr[model.joint(name).id]) for name in config.names]
        setting = {**LIMITS, **config.raw.get("shadow", {})}
        self.hold_nm, self.periods, self.retreat_s = float(setting["hold_nm"]), int(setting["periods"]), float(setting["retreat_s"])
        self.limits = {"torque": self.hold_nm, "lag": float(setting["lag_m"]), "visual": float(setting["visual_m"]), "momentum": float(setting["momentum_nms"])}
        self.base = np.arange(6) + int(model.jnt_dofadr[model.joint("floating_base").id])
        # Nothing touches the model: what it would take to move it is worked out from its masses alone.
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        # The period before: when it was, how fast the joints turned, how the model stood and how its base was moving.
        self._before, self.residual, self._told = None, None, None
        # The last readings of where the camera puts the anchor it looks for, and what they come to.
        self._reads, self.measured = deque(maxlen=10), None
        # How far each of the four stands from the model now (None where it is not judged), for how many periods running each has stood
        # over its level, which one stopped the arm, and the angular momentum the motion began with.
        self.residuals, self.over, self.tripped, self._began = dict.fromkeys(self.limits), dict.fromkeys(self.limits, 0), None, None

    def _rest(self):
        self._before, self.residual, self._began = None, None, None
        self.residuals, self.over = dict.fromkeys(self.limits), dict.fromkeys(self.limits, 0)

    def watch(self, c):
        """Take one control period's measurements from a controller. Returns the reason to stop, when one of the four has stood over its level long enough; otherwise None.

        ``residuals`` is left at how far each stands from the model, and ``residual`` at what each joint gives beyond what the model accounts
        for, N·m; None where it is not judged. ``tripped`` says which one stopped the arm.
        """
        physics, data, free = self.physics, self.physics.data, "B" if c.support == "A" else "A"
        judged = c.phase in ("MOVING", "JOGGING") and c.attached[c.support] and not c.attached[free] and c.backend.clamps[free]["state"] == "released"
        if not judged:
            self._rest()
            return None
        # The model is stood as the joints say, on a host that stands and moves as the host is measured to. Its base is the A end: held
        # by the far end, B, the base moves as the joints turn, and how fast, and how it speeds up, is read off where the base stood
        # the period before and the one before that.
        now, qd = c.time, c.backend.qvel.copy()
        if c.environment != self._told:
            # The model is under the gravity the arm is said to be under, on a host as heavy and as free as it is said to be.
            self._told = dict(c.environment)
            physics.set_gravity([0, 0, 0 if self._told["microgravity"] else -self._told["gravity_m_s2"]])
            physics.set_host(floating=self._told["floating_base"], mass_kg=self._told["host_mass_kg"])
        host = c.backend.host_state()
        if host is not None:
            data.qpos[physics.host_qadr:physics.host_qadr + 7] = np.r_[host["position_m"], host["quaternion_wxyz"]]
        physics.place(c.backend.q, c.support, c.anchor)
        stands, before = data.qpos.copy(), self._before
        self.residuals["lag"] = self._lag(c)
        self.residuals["visual"] = self._seen(c, free)
        moving = None
        if before is not None and now > before[0] and before[4] == c.support:
            moving = np.zeros(physics.model.nv)
            mujoco.mj_differentiatePos(physics.model, moving, now - before[0], before[2], stands)
            moving = moving[self.base]
        self._before = (now, qd, stands, moving, c.support)
        if moving is None or before[3] is None:
            self.residual, self.residuals["torque"], self.residuals["momentum"] = None, None, None
            return self._judge(c)
        span = now - before[0]
        self.residuals["momentum"] = self._momentum(c, host, moving, qd)
        data.qvel[:] = 0.
        data.qacc[:] = 0.
        data.qvel[self.base], data.qacc[self.base] = moving, (moving - before[3]) / span
        data.qvel[self.dofs], data.qacc[self.dofs] = qd, (qd - before[1]) / span
        for end in "AB":
            data.eq_active[physics.eq_ids[end]] = 0
        # What every freedom of the model needs for this motion, the base's six included. The base has no motor: what it needs
        # comes through the end that holds, as a force and a torque there, and those reach the joints too. Taking them out
        # leaves what the joints' own motors have to give.
        mujoco.mj_inverse(physics.model, data)
        needs = data.qfrc_inverse
        along, about = np.zeros((3, physics.model.nv)), np.zeros((3, physics.model.nv))
        mujoco.mj_jacSite(physics.model, data, along, about, physics.site_ids[c.support])
        held = np.vstack((along, about))
        through = np.linalg.solve(held[:, self.base].T, needs[self.base])
        self.residual = c.backend.torque - (needs[self.dofs] - held[:, self.dofs].T @ through)
        self.residuals["torque"] = float(np.abs(self.residual).max())
        return self._judge(c)

    def _lag(self, c):
        """How far the free end stands from where it is commanded to be, m."""
        kin = self.physics.kin
        return float(np.linalg.norm(kin.free_pose(c.backend.desired, c.support, c.anchor)[:3, 3] - kin.free_pose(c.backend.q, c.support, c.anchor)[:3, 3]))

    def _seen(self, c, free):
        """How far across the docking line the camera puts the tag of the anchor it looks for from where the drawing and the joints put it, m. None when it looks for none or reads none.

        ``measured`` is left at where that puts the anchor from where it was drawn, as ``apply_refinement`` takes it: six numbers in the anchor's
        own frame, of which only the two across the docking axis are filled, averaged over the last readings.
        """
        if c.sought is None or c.sought[0] != "anchor":
            self._reads.clear()
            self.measured = None
            return None
        read = c.fiducial()
        if read is None or not read[6]:
            return None
        # The drawing is the controller's, as it stands now: an anchor corrected since the shadow was made is judged where it was corrected to.
        station = c.scene.anchor(c.sought[1])
        tip, seat = docking_frame(self.physics.kin.free_pose(c.backend.q, c.support, c.anchor), free), docking_frame(station.mate(free), free)
        drawn = np.linalg.inv(tip) @ seat
        # Where the reading puts the anchor: the end's docking frame, the tag as read in it, and back from the tag's frame to the anchor's.
        off = np.linalg.inv(station.pose) @ tip @ transform(rotation(np.asarray(read[3:6], dtype=float)), read[:3]) @ np.linalg.inv(seat) @ station.pose
        if self._reads and self._reads[0][0] != station.id:
            self._reads.clear()
        self._reads.append((station.id, off[:2, 3].copy()))
        self.measured = {"anchor": station.id, "delta": [*(float(value) for value in np.mean([across for _, across in self._reads], axis=0)), 0., 0., 0., 0.], "readings": len(self._reads)}
        return float(np.linalg.norm(np.asarray(read[:2]) - drawn[:2, 3]))

    def _momentum(self, c, host, moving, qd):
        """How far the angular momentum of the arm and its host together has moved from what it was when the motion began, N·m·s. None on a host that does not float."""
        if host is None or not c.environment.get("floating_base"):
            self._began = None
            return None
        physics, data = self.physics, self.physics.data
        data.qvel[:] = 0.
        # A free joint keeps its angular velocity in the frame of its body.
        data.qvel[physics.host_vadr:physics.host_vadr + 6] = np.r_[host["linear_velocity_m_s"], physics.host_pose()[:3, :3].T @ host["angular_velocity_rad_s"]]
        data.qvel[self.base], data.qvel[self.dofs] = moving, qd
        mujoco.mj_fwdPosition(physics.model, data)
        mujoco.mj_fwdVelocity(physics.model, data)
        mujoco.mj_subtreeVel(physics.model, data)
        carried = data.subtree_angmom[0].copy()
        if self._began is None:
            self._began = carried
        return float(np.linalg.norm(carried - self._began))

    def _judge(self, c):
        """Count how long each has stood over its level, and say why the arm is to be stopped when one has stood long enough."""
        for name, level in self.limits.items():
            value = self.residuals[name]
            self.over[name] = self.over[name] + 1 if value is not None and value > level else 0
        self.tripped = next((name for name in self.limits if self.over[name] >= self.periods), None)
        if self.tripped == "torque":
            worst = int(np.argmax(np.abs(self.residual)))
            return f"关节力矩与模型不符：{c.config.names[worst]} 多出 {abs(self.residual[worst]):.1f} N·m，疑似碰到场景里没有的东西"
        if self.tripped == "lag":
            return f"活动端落后指令 {self.residuals['lag'] * 1000:.1f} mm，超出模型能解释的范围，疑似被场景里没有的东西挡住"
        if self.tripped == "visual":
            return f"相机读到的锚点位置与图纸相差 {self.residuals['visual'] * 1000:.1f} mm，锚点可能不在图纸所在的位置"
        if self.tripped == "momentum":
            return f"机械臂与基座的总角动量变化了 {self.residuals['momentum']:.3f} N·m·s，有模型之外的力矩作用"
        return None
