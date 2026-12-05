from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Backend(ABC):
    """Reads the robot's state, takes its commands, works the two end clamps, reports faults.

    A backend decides nothing. It carries out the command it is given and
    reports what it measures, including that a reading is an old one. Whether
    a command is safe is settled by the controller before it gets here.

    The commands are separate channels: the joint position target
    (``desired``), the joint velocity that goes with it (``desired_velocity``)
    and the clamp of each end (``attach`` / ``detach``). A clamp takes time:
    asking for it starts it, and ``clamps`` says how far it has got. A new kind of actuator
    adds a channel; it does not change the ones that exist.

    ``physics`` is the model the state is shown on. A simulation integrates
    it; any other backend places it at what it measured.
    """

    #: Where the state comes from; written into every observation.
    source = "unknown"
    #: True for a backend that only reports recorded state and takes no commands.
    passive = False

    # ---- state -------------------------------------------------------
    @property
    @abstractmethod
    def time(self) -> float:
        """Seconds on the clock the state is stamped with."""

    @property
    @abstractmethod
    def q(self) -> np.ndarray:
        """Joint angles, rad."""

    @property
    @abstractmethod
    def qvel(self) -> np.ndarray:
        """Joint velocities, rad/s."""

    @property
    @abstractmethod
    def torque(self) -> np.ndarray:
        """Joint torques, N·m."""

    @abstractmethod
    def tcp(self, end) -> np.ndarray:
        """Pose of an end in the scene frame."""

    @property
    @abstractmethod
    def attached(self) -> dict:
        """Which ends are clamped to a fixture."""

    @property
    @abstractmethod
    def clamps(self) -> dict:
        """The lock of each end: its state, its motor angle and torque, and whether it holds the end.

        ``state`` is one of released, clamping, clamped, releasing, failed, stopped.
        """

    @abstractmethod
    def host_pose(self) -> np.ndarray:
        """Where the host, and with it the scene frame, is in the world."""

    @abstractmethod
    def host_state(self) -> dict:
        """Pose and velocity of the host, for display and recording."""

    @property
    def stale(self) -> bool:
        """The state last read is a repeat of an older reading."""
        return False

    @property
    def finite(self) -> bool:
        """The state is a set of finite numbers."""
        return bool(np.isfinite(self.q).all() and np.isfinite(self.qvel).all())

    def fault(self) -> str | None:
        """What the backend itself found wrong with the robot, if anything."""
        return None

    # ---- commands ----------------------------------------------------
    desired: np.ndarray
    desired_velocity: np.ndarray

    @abstractmethod
    def hold(self):
        """Command the joints to stay where they are, and any clamp on its way to stop where it is."""

    @abstractmethod
    def attach(self, end, pose):
        """Start clamping an end to the fixture at a pose given in the scene frame."""

    @abstractmethod
    def detach(self, end):
        """Start opening the clamp of an end."""

    def register(self, end, pose):
        """Be told where the fixture an end is clamped to is now taken to be, when that was found out by measuring.

        A backend that reports poses from the joint angles and from where its ends are said to be held needs this. One whose world is as the scene says has nothing to learn from it.
        """

    # ---- time --------------------------------------------------------
    @abstractmethod
    def advance(self):
        """Send the present command and move on by one step of the clock."""

    @abstractmethod
    def observe(self):
        """Bring the reported state up to the present."""

    @abstractmethod
    def reset(self):
        """Back to the start of the scene."""

    # ---- what only some backends can do --------------------------------
    def set_environment(self, *, gravity, floating, host_mass_kg):
        raise NotImplementedError("这个后端不能改变重力或基座")

    def surround(self, place_id, lighting):
        """Put the robot in another place (``wormlab.environment``) or under another light. Only a simulation can: where the robot really is, the place and the light are what they are."""

    def set_tools(self, carried):
        """Fit the work parts the ends are to carry, or take them off: {"A": name or None, "B": name or None}."""
        raise NotImplementedError("这个后端不能换装作业部")

    #: The gripper of each end that carries one: its state, the gap between its fingers and the force they press with; None for an end without.
    jaws = {"A": None, "B": None}

    #: The sockets of the scene as the backend finds them: how deep a plug stands in each, how far off its axis, and whether its latch has caught.
    sockets = {}

    #: The solar wings as the backend finds them: how far each has unfolded, how fast it turns, whether it was released and whether its latch has caught.
    wings = {}

    def release_wing(self, wing_id):
        """Let a stowed solar wing go, to unfold under its own spring."""
        raise NotImplementedError("这个后端不能释放太阳翼")

    def tool_force(self, end):
        """The force of contact on the work part an end carries, N, in the scene frame; None where it is not sensed."""
        return None

    def end_wrench(self, end):
        """The six-component contact force and torque (N, N·m) on an end in its outward docking frame; None where it is not sensed."""
        return None

    def ranges(self, end):
        """What the range sensor in an end reads, looking out along the docking axis; None where there is no such sensor.

        ``pose`` is the sensor's optical frame in the scene frame, ``directions`` the unit vectors its readings look along in
        that frame, ``range_m`` how far along each something stands, infinite where nothing does within ``max_m``, and ``own``
        whether a reading ended on the robot's own body.
        """
        return None

    def fiducial(self, end, kind, target_id, clear=False):
        """What the camera of an end reads off the tag of an anchor or a socket (``kind`` is "anchor" or "socket"): the eight numbers of ``wormlab.fiducial``, all zero when the tag is not read; None where there is no tag detector.

        ``clear`` asks what a detector free of glare, lost readings and noise would read from where the tag truly stands: whether the tag can be read from here at all. Only a simulation can say.
        """
        return None

    def grip(self, end):
        """Drive the fingers of an end's gripper together on whatever is between them."""
        raise NotImplementedError("这个后端没有抓手")

    def ungrip(self, end):
        """Drive the fingers of an end's gripper apart."""
        raise NotImplementedError("这个后端没有抓手")

    def carry(self, end, object_id):
        """Have an object go with an end's gripper from now on, as it stands to it at this moment."""
        raise NotImplementedError("这个后端不能携带物体")

    def let_go(self, object_id, seated):
        """Have an object no longer go with the gripper. ``seated`` holds it where it is seated; otherwise it is free."""
        raise NotImplementedError("这个后端不能携带物体")

    def reseat(self, object_id, pose):
        """Make a pose, in the scene frame, the place an object is held at when it is seated."""
        raise NotImplementedError("这个后端不能改变物体的座位")

    def object_pose(self, object_id):
        """Where an object is, in the scene frame, as measured."""
        raise NotImplementedError("这个后端不报告物体的位置")

    def relocate(self, q, end, pose):
        """Put the robot down at a pose without moving it there."""
        raise NotImplementedError("这个后端不能直接摆放机器人")

    def stand(self, q, support, pose):
        """Begin again with the robot at rest in a posture, held by one end at a pose and the other free."""
        raise NotImplementedError("这个后端不能按给定的姿态和支撑重新开始")

    def capture(self) -> dict:
        """The physical state, to be put back later."""
        raise NotImplementedError("这个后端不能保存和恢复状态")

    def restore(self, state):
        raise NotImplementedError("这个后端不能保存和恢复状态")
