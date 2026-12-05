from __future__ import annotations

import copy

from ..config import RobotConfig
from ..scene import Physics
from ..scenarios import SceneSpec
import numpy as np

from .. import tooling
from ..objects import insert_settings, true_pose, wing_settings
from ..kinematics import inverse, rotation_vector, transform
from .base import Backend
from .jaw import Jaw
from .lock import LockRing


class SimBackend(Backend):
    """The MuJoCo simulation as a backend.

    Each end has a lock that takes time to close and to open. While it bears
    on its anchor the end is held there by an ideal weld.
    """

    source = "simulation"

    def __init__(self, config: RobotConfig, scene: SceneSpec | None = None):
        self.physics = Physics(config, scene)
        self.rings = {end: LockRing(config, end) for end in "AB"}
        spec = tooling.catalogue()["tools"].get("gripper", {}).get("jaw")
        # The fingers of the gripper each end may carry. They only mean something on an end that carries it.
        self._jaws = {end: Jaw(spec) for end in "AB"} if spec else {}
        self._dt = float(config["timestep_s"])
        self._start()

    def _start(self):
        """As a scene begins: A locked to its anchor, B free."""
        self.rings["A"].place(True)
        self.rings["B"].place(False)
        for end, ring in self.rings.items():
            self.physics.snap_lock_gears(end, ring.angle_deg)
        for end, jaw in self._jaws.items():
            jaw.place()
            self.physics.set_fingers(end, jaw.opening_m)
        # Every wing stowed and held down.
        self._wing_states = [{"released": False, "latched": False, "snagged": False, "freed": False} for _ in self.physics.scene.wings]
        for index in range(len(self._wing_states)):
            self.physics.confine_wing(index, 0., 5e-4)

    #: How far the fingers may stand off a handle and still close on it: across it, m, and in angle, rad.
    CAPTURE_M = .008
    CAPTURE_RAD = np.deg2rad(8)

    @property
    def jaws(self):
        carried = self.physics.scene.tools
        return {end: self._jaws[end].report() if carried[end] == "gripper" and end in self._jaws else None for end in "AB"}

    def _between(self, end):
        """The width of whatever handle stands between the fingers of an end's gripper, None if none does."""
        physics = self.physics
        tip = physics.body_pose(physics.model.body(f"tool_{end}_gripper").id) @ transform(position=[0, 0, tooling.catalogue()["tools"]["gripper"]["tip_m"]])
        for index, item in enumerate(physics.scene.objects):
            apart = inverse(physics.body_pose(physics.object_bodies[index]) @ np.asarray(item["handle"]["pose"], dtype=float)) @ tip
            turn = rotation_vector(apart[:3, :3])
            # Two fingers: half a turn about the gripper's own axis is the same grip.
            roll = abs((turn[2] + np.pi / 2) % np.pi - np.pi / 2)
            if np.linalg.norm(apart[:3, 3]) <= self.CAPTURE_M and np.linalg.norm(turn[:2]) <= self.CAPTURE_RAD and roll <= self.CAPTURE_RAD:
                return item["handle"]["width_m"]
        return None

    @property
    def sockets(self):
        """Where a plug really stands in each socket. The latch catches when the plug is nearly home and on the axis."""
        physics = self.physics
        limits = insert_settings(physics.config)
        report = {}
        for socket in physics.scene.sockets:
            pose = true_pose(socket)
            depth, across = -1., None
            for end in "AB":
                if physics.scene.tools[end] != "plug":
                    continue
                tip = physics.body_pose(physics.model.body(f"tool_{end}_plug").id) @ transform(position=[0, 0, tooling.catalogue()["tools"]["plug"]["tip_m"]])
                offset = tip[:3, 3] - pose[:3, 3]
                along = float(offset @ pose[:3, 2])
                if along > depth:
                    depth, across = along, float(np.linalg.norm(offset - along * pose[:3, 2]))
            latched = across is not None and depth >= socket["depth_m"] - limits["latch_before_bottom_m"] and across <= limits["latch_across_m"]
            report[socket["id"]] = {"depth_m": depth if across is not None else None, "across_m": across, "latched": bool(latched)}
        return report

    @property
    def wings(self):
        report = {}
        for index, (wing, state) in enumerate(zip(self.physics.scene.wings, self._wing_states)):
            angle, rate = self.physics.wing_state(index)
            report[wing["id"]] = {"angle_rad": angle, "rate_rad_s": rate, "released": state["released"], "latched": state["latched"]}
        return report

    def release_wing(self, wing_id):
        index = next(i for i, wing in enumerate(self.physics.scene.wings) if wing["id"] == wing_id)
        self._wing_states[index]["released"] = True
        self.physics.confine_wing(index, 0., np.deg2rad(self.physics.scene.wings[index]["deployed_deg"]))

    def _turn_wings(self):
        """What acts on each wing that was released: whatever catches it at its sticking place, and the latch once it is open."""
        physics = self.physics
        latch = np.deg2rad(wing_settings(physics.config)["latch_deg"])
        for index, (wing, state) in enumerate(zip(physics.scene.wings, self._wing_states)):
            if not state["released"] or state["latched"]:
                continue
            angle, _ = physics.wing_state(index)
            open_at = np.deg2rad(wing["deployed_deg"])
            if angle >= open_at - latch:
                state["latched"] = True
                physics.confine_wing(index, open_at - latch, open_at)
                continue
            stuck = wing["stuck"]
            if stuck is None or state["freed"]:
                continue
            # Something catches the wing at its sticking place and holds it there until it is pushed on
            # with more than the torque it takes to break free.
            caught_at = np.deg2rad(stuck["at_deg"])
            if not state["snagged"] and angle >= caught_at - np.deg2rad(.5):
                state["snagged"] = True
                physics.confine_wing(index, 0., caught_at)
            elif state["snagged"] and physics.wing_push(index) >= stuck["torque_nm"]:
                state["snagged"] = False
                state["freed"] = True
                physics.confine_wing(index, 0., open_at)

    def tool_force(self, end):
        name = self.physics.scene.tools[end]
        if name is None:
            return None
        return self.physics.contact_force(set(int(g) for g in self.physics._tools[end, name][1]))

    def end_wrench(self, end):
        return self.physics.end_wrench(end)

    def grip(self, end):
        if self.jaws[end] is None:
            raise NotImplementedError("这一端没有装抓手")
        self._jaws[end].close(self._between(end))

    def ungrip(self, end):
        if self.jaws[end] is None:
            raise NotImplementedError("这一端没有装抓手")
        self._jaws[end].open()

    def _index(self, object_id):
        return next(i for i, item in enumerate(self.physics.scene.objects) if item["id"] == object_id)

    def carry(self, end, object_id):
        self.physics.weld_object(self._index(object_id), end)

    def let_go(self, object_id, seated):
        self.physics.free_object(self._index(object_id), seated)

    def reseat(self, object_id, pose):
        self.physics.seat_object(self._index(object_id), pose)

    def object_pose(self, object_id):
        return self.physics.body_pose(self.physics.object_bodies[self._index(object_id)])

    def _hold_ends(self):
        """An end is welded to its fixture for as long as its lock bears on the anchor."""
        physics = self.physics
        for end, ring in self.rings.items():
            physics.data.eq_active[physics.eq_ids[end]] = 1 if ring.engaged else 0

    @property
    def clamps(self):
        return {end: ring.report() for end, ring in self.rings.items()}

    @property
    def time(self):
        return float(self.physics.data.time)

    @property
    def q(self):
        return self.physics.q

    @property
    def qvel(self):
        return self.physics.qvel

    @property
    def torque(self):
        return self.physics.data.actuator_force[:7].copy()

    def tcp(self, end):
        return self.physics.tcp(end)

    @property
    def attached(self):
        physics = self.physics
        return {end: bool(physics.data.eq_active[physics.eq_ids[end]]) for end in "AB"}

    def _eye(self, end):
        """Where the range sensor of an end really is, and where it is reported to be. In this simulation they are the same."""
        from ..viewing import camera_pose
        real = camera_pose(self.physics.config, end, self.physics.tcp(end))
        return real, real

    def fiducial(self, end, kind, target_id, clear=False):
        """A tag detector behind the camera of an end, read off where the tag stands in the simulation with a detector's errors (``wormlab.fiducial``).

        Its settings are data, ``camera_mount.fiducial`` of the configuration: ``picture`` the width and height it reads through the end's lens
        (the end camera's own picture unless given), ``noise_px`` how closely it finds a corner, ``lost`` the share of bursts in which it loses
        the tag, ``seed`` what its errors are drawn from. The pose is given as if the lens sat where it was drawn, so a mounting error shows in
        the reading as it would on the bench. The same instant always reads the same. ``clear`` leaves the glare, the lost readings and the
        noise out: what is left says whether the tag can be read from where the end stands.
        """
        from .. import fiducial
        from ..kinematics import inverse
        from ..viewing import IMAGE, camera_pose
        physics = self.physics
        scene, mount = physics.scene, physics.config.raw.get("camera_mount", {})
        spec = mount.get("fiducial", {})
        seed, recess = int(spec.get("seed", 0)), float(mount.get("recess_behind_tcp_m", .035))
        if not clear and fiducial.lost(self.time, float(spec.get("lost", 0.)), seed):
            return fiducial.EMPTY.tolist()
        stands = scene.anchor(target_id).pose if kind == "anchor" else next(np.asarray(socket["pose"], dtype=float) for socket in scene.sockets if socket["id"] == target_id)
        eye = camera_pose(physics.config, end, physics.tcp(end))
        sun = -eye[:3, :3].T @ np.asarray(scene.lighting["direction"], dtype=float) if scene.lighting.get("parallel") and "direction" in scene.lighting else None
        picture = spec.get("picture", IMAGE)
        focal = .5 * picture[1] / np.tan(np.deg2rad(float(mount.get("fovy_deg", 120))) / 2)
        found = fiducial.detect(inverse(eye) @ stands @ fiducial.FACE, focal, picture, recess, noise_px=0. if clear else float(spec.get("noise_px", .35)),
                                rng=np.random.default_rng([seed, int(round(self.time * 1000))]), sun=None if clear else sun)
        return fiducial.reading(found, recess).tolist()

    def ranges(self, end):
        """A range sensor where the camera of an end is, read off the simulation by casting lines into it.

        It stands in for a sensor not yet chosen: exact, with no noise, no gaps and nothing it cannot make out.
        """
        spec = self.physics.config.raw.get("range_sensor")
        if not spec:
            return None
        import mujoco
        physics = self.physics
        model, data = physics.model, physics.data
        columns, rows = spec["rays"]
        across = np.tan(np.deg2rad(spec["fov_deg"][0]) / 2) * np.linspace(-1, 1, columns)
        down = np.tan(np.deg2rad(spec["fov_deg"][1]) / 2) * np.linspace(-1, 1, rows)
        directions = np.array([[x, y, 1.] for y in down for x in across])
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        real, reported = self._eye(end)
        far = float(spec["max_m"])
        names = [model.body(int(body)).name for body in model.geom_bodyid]
        # The sensor sits inside its own end and looks out through it: the end it is in, and what that end carries, are passed through.
        own_prefixes = ("gripper_" + end, "link_1" if end == "A" else "link_7", "motor_housing_1" if end == "A" else "motor_housing_7", "tool_" + end + "_")
        housing = np.array([name.startswith(own_prefixes) for name in names])
        hit = np.array([-1], dtype=np.int32)
        groups = np.array([1, 1, 1, 0, 1, 0], dtype=np.uint8)
        reach = np.full(len(directions), np.inf)
        own = np.zeros(len(directions), dtype=bool)
        for index, unit in enumerate(directions @ real[:3, :3].T):
            travelled = 0.
            for _ in range(8):
                distance = mujoco.mj_ray(model, data, real[:3, 3] + travelled * unit, unit, groups, 1, -1, hit)
                if hit[0] < 0 or travelled + distance > far:
                    break
                if not housing[hit[0]]:
                    reach[index] = travelled + distance
                    own[index] = bool(physics._robot_geom[hit[0]])
                    break
                travelled += distance + 1e-4
        return {"pose": reported, "directions": directions, "range_m": reach, "own": own, "max_m": far}

    def host_pose(self):
        return self.physics.host_pose()

    def host_state(self):
        return self.physics.host_state()

    @property
    def finite(self):
        return self.physics.finite

    def fault(self):
        if self.physics.penetration() > .002:
            return "检测到超过 2mm 的几何穿入"
        return None

    @property
    def desired(self):
        return self.physics.desired

    @desired.setter
    def desired(self, q):
        self.physics.desired = q

    @property
    def desired_velocity(self):
        return self.physics.desired_velocity

    @desired_velocity.setter
    def desired_velocity(self, qd):
        self.physics.desired_velocity = qd

    def hold(self):
        self.physics.hold()
        for ring in self.rings.values():
            ring.cancel("保持")
        for jaw in self._jaws.values():
            jaw.cancel()

    def attach(self, end, pose):
        self.physics.set_fixture(end, pose)
        # A lock closes on whatever is there. On an anchor that has failed there is nothing for it to bear on.
        scene = self.physics.scene
        failed = {fault["anchor"] for fault in scene.faults if fault["kind"] == "anchor_failed" and self.time >= fault["after_s"]}
        self.rings[end].sound = not any(station.id in failed and np.linalg.norm(station.mate(end)[:3, 3] - np.asarray(pose)[:3, 3]) < 1e-3 for station in scene.anchors)
        self.rings[end].close(self.time)

    def detach(self, end):
        self.rings[end].open()

    def advance(self):
        now = self.time
        for end, ring in self.rings.items():
            ring.advance(self._dt, now)
            self.physics.command_lock_motor(end, ring.angle_deg)
        for end, jaw in self._jaws.items():
            if jaw.state in ("closing", "opening"):
                jaw.advance(self._dt)
                self.physics.set_fingers(end, jaw.opening_m)
        if self._wing_states:
            self._turn_wings()
        self._hold_ends()
        self.physics.advance()

    def observe(self):
        self.physics.observe()

    def reset(self):
        self.physics.reset()
        self._start()

    def set_environment(self, *, gravity, floating, host_mass_kg):
        self.physics.set_gravity(gravity)
        self.physics.set_host(floating=floating, mass_kg=host_mass_kg)

    def surround(self, place_id, lighting):
        self.physics.surround(place_id, lighting)

    def set_tools(self, carried):
        self.physics.scene.tools = dict(carried)
        # What the holders keep is read from the scene at the same time.
        self.physics.sync_tools()

    def relocate(self, q, end, pose):
        physics = self.physics
        physics.place(q, end, pose)
        physics.set_fixture(end, pose)
        physics.hold()

    def stand(self, q, support, pose):
        self.reset()
        for end, ring in self.rings.items():
            ring.place(end == support)
            self.physics.snap_lock_gears(end, ring.angle_deg)
            self.physics.data.eq_active[self.physics.eq_ids[end]] = 1 if end == support else 0
        self.relocate(np.asarray(q, dtype=float), support, pose)

    def capture(self):
        return {**self.physics.capture(), "rings": copy.deepcopy(self.rings), "jaws": copy.deepcopy(self._jaws), "wing_states": copy.deepcopy(self._wing_states)}

    def restore(self, state):
        self.rings = copy.deepcopy(state["rings"])
        self._jaws = copy.deepcopy(state.get("jaws", self._jaws))
        self._wing_states = copy.deepcopy(state.get("wing_states", self._wing_states))
        for end, jaw in self._jaws.items():
            self.physics.set_fingers(end, jaw.opening_m)
        self.physics.restore(state)
