from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import RobotConfig
from ..scene import Physics
from ..scenarios import load_scene
from .base import Backend


def stand(physics, scene, row):
    """Stand a displayed model where a sample says the robot was: the host, the arm on its supporting end, what is locked to what, and the lock gears."""
    host = row["host"]
    physics.data.qpos[physics.host_qadr:physics.host_qadr + 3] = host["position_m"]
    physics.data.qpos[physics.host_qadr + 3:physics.host_qadr + 7] = host["quaternion_wxyz"]
    # The supporting end goes where it was measured, not where its anchor nominally is: a clamp gives a little.
    support = row["support"]
    physics.place(np.asarray(row["q_rad"], dtype=float), support, np.asarray(row[f"tcp_{support}_world"], dtype=float))
    for end, held in row["attached"].items():
        if held:
            physics.set_fixture(end, scene.anchor(row["anchor_ids"][end]).mate(end))
        physics.data.eq_active[physics.eq_ids[end]] = 1 if held else 0
    for end, info in (row.get("clamp") or {}).items():
        if end in ("A", "B") and "angle_rad" in info:
            physics.snap_lock_gears(end, float(np.rad2deg(info["angle_rad"])))
    physics.desired = np.asarray(row["command_q_rad"], dtype=float)
    physics.desired_velocity = np.asarray(row["command_qd_rad_s"], dtype=float)


class ReplayBackend(Backend):
    """A recorded episode as a backend: it reports the recorded state and takes no commands.

    The controller, the display and the recorder read it as they read any
    backend. Between two recorded samples it repeats the earlier one and says
    so by ``stale``.
    """

    source = "replay"
    passive = True

    def __init__(self, config: RobotConfig, scene, rows):
        if len(rows) < 1:
            raise ValueError("片段里没有样本")
        self.physics = Physics(config, scene)
        self.scene = scene
        self.rows = rows
        self.times = np.asarray([row["sim_time_s"] for row in rows], dtype=float)
        self.dt = float(config["timestep_s"])
        self.reset()

    @classmethod
    def open(cls, path):
        """An episode directory as written by the recorder."""
        path = Path(path)
        rows = [json.loads(line) for line in (path / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
        return cls(RobotConfig(path / "robot_config.json"), load_scene(path / "scene.json"), rows)

    @property
    def frame(self):
        """The recorded sample in force now."""
        return self.rows[self.index]

    @property
    def finished(self):
        return self.clock >= self.times[-1]

    @property
    def time(self):
        return self.clock

    @property
    def q(self):
        return np.asarray(self.frame["q_rad"], dtype=float)

    @property
    def qvel(self):
        return np.asarray(self.frame["qd_rad_s"], dtype=float)

    @property
    def torque(self):
        return np.asarray(self.frame["actuator_torque_nm"], dtype=float)[:7]

    def tcp(self, end):
        return np.asarray(self.frame[f"tcp_{end}_world"], dtype=float)

    @property
    def attached(self):
        return dict(self.frame["attached"])

    @property
    def clamps(self):
        return {end: dict(lock) for end, lock in self.frame["clamp"].items()}

    def host_pose(self):
        return self.physics.host_pose()

    def host_state(self):
        return dict(self.frame["host"])

    def tool_force(self, end):
        force = (self.frame.get("tool_force_n") or {}).get(end)
        return None if force is None else np.asarray(force, dtype=float)

    def end_wrench(self, end):
        wrench = (self.frame.get("ee_wrench_local") or {}).get(end)
        return None if wrench is None else np.asarray(wrench, dtype=float)

    @property
    def stale(self):
        return self._stale

    # Commands are not carried out. They are counted, so that whoever sent them can be told.
    @property
    def desired(self):
        return np.asarray(self.frame["command_q_rad"], dtype=float)

    @desired.setter
    def desired(self, q):
        self.ignored += 1

    @property
    def desired_velocity(self):
        return np.asarray(self.frame["command_qd_rad_s"], dtype=float)

    @desired_velocity.setter
    def desired_velocity(self, qd):
        self.ignored += 1

    def hold(self):
        self.ignored += 1

    def attach(self, end, pose):
        self.ignored += 1

    def detach(self, end):
        self.ignored += 1

    def advance(self):
        self.clock += self.dt
        # The sample in force is the last one taken at or before now.
        self.index = max(int(np.searchsorted(self.times, self.clock + 1e-9, side="right")) - 1, 0)

    def observe(self):
        self._stale = self.index == self._shown
        if not self._stale:
            self._show()

    def seek(self, index):
        """Go to a recorded sample, whichever way: for looking back over an episode."""
        self.index = int(np.clip(index, 0, len(self.rows) - 1))
        self.clock = float(self.times[self.index])
        self._stale = False
        self._show()

    def capture(self):
        return {"sample": self.index}

    def restore(self, state):
        self.seek(state["sample"])

    def reset(self):
        self.clock = float(self.times[0])
        self.index = 0
        self.ignored = 0
        self._stale = False
        self._show()

    def _show(self):
        """Stand the displayed model where the sample in force says the robot was."""
        stand(self.physics, self.scene, self.frame)
        self._shown = self.index
