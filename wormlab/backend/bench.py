"""A simulated world that is not quite as the drawing says."""
from __future__ import annotations

import copy

import numpy as np

from ..config import RobotConfig
from ..kinematics import inverse, pose_error
from ..scenarios import SceneSpec
from .sim import SimBackend


class BenchBackend(SimBackend):
    """The simulation of a bench whose anchors do not stand exactly where the controller's scene has them.

    The world is built from the scene as it really stands. The controller
    works on another: the drawing, or what has been surveyed so far. Two
    things are then as they are on a real robot and not as in the plain
    simulation.

    The robot does not know where it is in the world. The pose of an end is
    reported from the joint angles and from where the controller has said the
    end it stands on is held: right only as far as that is right.

    A lock closes on what is really under it. Where the end stands within
    what an anchor's cone takes in, it is drawn onto that anchor's seat,
    wherever the controller believes the anchor to be. With no anchor under
    it the lock finds nothing to bear on and fails.
    """

    source = "simulation:bench"

    def __init__(self, config: RobotConfig, world: SceneSpec, datum=None):
        #: Where the controller takes the fixture of the first support to be; by default where it really is.
        self._datum = None if datum is None else np.asarray(datum, dtype=float).copy()
        self._capture_m = float(config["attachment_position_tolerance_m"])
        self._capture_rad = float(np.deg2rad(config["attachment_orientation_tolerance_deg"]))
        super().__init__(config, world)

    def _start(self):
        for ring in self.rings.values():
            ring.present = ring.sound = True
        super()._start()
        scene = self.physics.scene
        seat = scene.anchor(scene.start_anchor).mate("A")
        # For each end: where its fixture really is, and where the controller has said it is.
        self._held = {"A": seat, "B": None}
        self._said = {"A": seat.copy() if self._datum is None else self._datum.copy(), "B": None}
        #: The end whose fixture the reported poses are reckoned from.
        self._reference = "A"

    def _shift(self):
        """From the world to the frame the robot reports in: the end it is reckoned from is taken to be exactly where its fixture was said to be, and the rest follows from the joints."""
        return self._said[self._reference] @ inverse(self.physics.tcp(self._reference))

    def tcp(self, end):
        return self._shift() @ self.physics.tcp(end)

    def _eye(self, end):
        from ..viewing import camera_pose
        real = camera_pose(self.physics.config, end, self.physics.tcp(end))
        # The readings are taken where the sensor really is; where that is, the robot can only reckon.
        return real, self._shift() @ real

    def locate(self, pose):
        """Where something standing at a pose in the world is, in the frame the robot reports in.

        The robot has no way of knowing this. It stands for what a person sees who looks at the bench, or what a camera would find.
        """
        return self._shift() @ np.asarray(pose, dtype=float)

    def attach(self, end, pose):
        actual = self.physics.tcp(end)
        scene = self.physics.scene
        under = None
        for station in scene.anchors:
            apart, askew = pose_error(actual, station.mate(end))
            if apart <= self._capture_m and askew <= self._capture_rad and (under is None or apart < under[0]):
                under = (apart, station)
        ring = self.rings[end]
        ring.present = under is not None
        failed = {fault["anchor"] for fault in scene.faults if fault["kind"] == "anchor_failed" and self.time >= fault["after_s"]}
        ring.sound = under is None or under[1].id not in failed
        self._held[end] = under[1].mate(end) if under else actual.copy()
        self._said[end] = np.asarray(pose, dtype=float).copy()
        self.physics.set_fixture(end, self._held[end])
        ring.close(self.time)

    def register(self, end, pose):
        self._said[end] = np.asarray(pose, dtype=float).copy()

    def detach(self, end):
        super().detach(end)
        other = "B" if end == "A" else "A"
        # The robot is reckoned from the end that goes on holding it.
        if end == self._reference and self._held[other] is not None and self.rings[other].engaged:
            self._reference = other

    def relocate(self, q, end, pose):
        raise NotImplementedError("实验台上的机器人不能被搬到别处")

    def capture(self):
        return {**super().capture(), "bench": copy.deepcopy((self._held, self._said, self._reference))}

    def restore(self, state):
        super().restore(state)
        self._held, self._said, self._reference = copy.deepcopy(state["bench"])
