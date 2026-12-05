from __future__ import annotations

import numpy as np
from wormcontrol.core.clamp import ClampController, ClampTuning

from ..config import RobotConfig


class LockRing:
    """The lock of one end in simulation: a motor turning a ring, the torque it meets, and whether the end is held.

    Clamping follows the torque procedure of the real host program, by the
    same state machine: run fast through the free travel, creep until the
    stop torque, back off into the holding window. Releasing is a move to the
    learned release position. Where the ring meets the anchor, how stiff that
    is and the friction on the way are assumptions of the simulation.
    """

    #: The clamp procedure is run at the rate of the real control thread.
    PERIOD_S = 1 / 30

    def __init__(self, config: RobotConfig, end: str):
        axis = config.anchor_axes[end]
        clamp = config.clamp
        assumed = clamp["simulated"]
        self.name = axis["name"]
        self.release_deg = float(axis["release_deg"])
        self.clamp_deg = float(axis["clamp_deg"])
        self.direction = 1 if self.clamp_deg > self.release_deg else -1
        self.tuning = ClampTuning(direction=self.direction, fast_speed_deg_s=clamp["fast_speed_deg_s"], slow_speed_deg_s=clamp["slow_speed_deg_s"],
                                  stop_nm=clamp["torque_stop_nm"], hold_hi_nm=clamp["torque_hold_hi_nm"], hold_lo_nm=clamp["torque_hold_lo_nm"], abort_nm=clamp["torque_abort_nm"],
                                  free_travel_deg=clamp["free_travel_deg"], max_travel_deg=clamp["max_travel_deg"], timeout_s=clamp["timeout_s"],
                                  release_deg=self.release_deg, clamp_deg=self.clamp_deg, tol_deg=clamp["tol_deg"])
        self.release_speed = float(clamp["release_speed_deg_s"])
        # Travel from the release position at which the ring meets the anchor.
        self.contact_deg = abs(self.clamp_deg - self.release_deg) - float(assumed["contact_before_clamp_deg"])
        self.stiffness = float(assumed["stiffness_nm_per_deg"])
        self.friction = float(assumed["friction_nm"])
        #: Whether there is an anchor under the ring to lock onto, and whether that anchor can still bear a lock.
        self.present = True
        self.sound = True
        self.place(False)

    def place(self, closed):
        """Put the ring at its clamped or its released position, without turning it there."""
        self.angle_deg = self.clamp_deg if closed else self.release_deg
        self.state = "clamped" if closed else "released"
        self.detail = ""
        self.wanted = bool(closed)
        self._procedure = None
        self._target = None
        self._speed = 0.
        self._moving = False
        self._since = 0.

    @property
    def travel_deg(self):
        return self.direction * (self.angle_deg - self.release_deg)

    @property
    def torque_nm(self):
        pressed = self.stiffness * max(self.travel_deg - self.contact_deg, 0.) if self.present and self.sound else 0.
        return pressed + (self.friction if self._moving else 0.)

    @property
    def engaged(self):
        """The ring bears on the anchor: the end is held to it."""
        return self.present and self.sound and self.travel_deg >= self.contact_deg

    def close(self, now):
        if self.state in ("clamping", "clamped"):
            return
        self.wanted = True
        self.state = "clamping"
        self.detail = ""
        self._procedure = ClampController(self.tuning)
        self._since = 0.
        self._take(self._procedure.begin(now, self.angle_deg, self.torque_nm))
        self._follow()

    def open(self):
        if self.state in ("releasing", "released"):
            return
        self.cancel("改为松开")
        self.wanted = False
        self.state = "releasing"
        self.detail = ""
        self._target = self.release_deg
        self._speed = self.release_speed

    def cancel(self, reason):
        """Stop turning and stay put. A ring that had finished is left as it is."""
        if self.state == "clamping":
            self._procedure.cancel(reason)
        if self.state in ("clamping", "releasing"):
            self.state = "stopped"
            self.detail = reason
        self._target = None
        self._moving = False

    def advance(self, dt, now):
        if self._target is not None:
            left = self._target - self.angle_deg
            step = self._speed * dt
            self._moving = abs(left) > 1e-9
            self.angle_deg = self._target if abs(left) <= step else self.angle_deg + np.sign(left) * step
        else:
            self._moving = False
        if self.state == "clamping":
            self._since += dt
            if self._since >= self.PERIOD_S:
                self._since = 0.
                self._take(self._procedure.update(now, self.angle_deg, self.torque_nm))
                self._follow()
        elif self.state == "releasing" and abs(self.angle_deg - self.release_deg) < 1e-9:
            self.state = "released"
            self._target = None
            self._moving = False

    def _take(self, step):
        self._target = None if step.hold or step.target_deg is None else float(step.target_deg)
        self._speed = float(step.speed_deg_s)

    def _follow(self):
        status = self._procedure.status()
        self.detail = status.phase if status.active else status.reason
        if not status.active:
            self.state = "clamped" if status.clamped else "failed"
            self._target = None
            self._moving = False

    def report(self):
        return {"name": self.name, "state": self.state, "detail": self.detail, "wanted": self.wanted, "engaged": bool(self.engaged),
                "angle_rad": float(np.deg2rad(self.angle_deg)), "travel_rad": float(np.deg2rad(self.travel_deg)), "torque_nm": float(self.torque_nm)}
