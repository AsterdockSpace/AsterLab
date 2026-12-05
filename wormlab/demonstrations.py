"""Corrective funnel demonstrations with varied anchor poses, lighting, camera mount and thermal joint dynamics.

The task to be learnt inside the local contact funnel is precision alignment
and docking: once the free end is in the target anchor's funnel (brought there
by the planner when starting far away, as under ``support="B"``), the funnel
teacher guides it along a smooth corrective curve onto the axis with 6D
admittance compliance active, then locks and hands over support.

What is varied from one seed to the next (all entering simulation purely as
scene / robot configuration data):
- where the anchor to be docked to stands, and which way it is turned;
- how the arm is posed when it sets out (inducing off-axis & angular offsets);
- the light: headlight, ambient and lamp direction;
- how the end camera sits in its mount (offset and tilt);
- thermal joint dynamics: damping scale and dry friction loss (-55°C ~ 160°C).

Every sample records both the end camera's RGB picture and its near-range
metric depth map, alongside 6D local contact wrench and local action steps.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import catalog
from .config import ROOT, RobotConfig
from .controller import Controller
from .exporting import HOLD
from .intent import JointTarget
from .kinematics import transform
from .observation import ACTION_HZ
from .recording import Recorder, export_npz, validate_episode
from .rendering import View
from .scenarios import SceneSpec, load_scene
from .scene import CollisionChecker
from .skills import Runner, make

#: The task, as it is named in the episodes and told to a model.
TASK = {"id": "dock_to_anchor", "instruction": "A 端保持支撑，把 B 端对接到指定锚点"}
#: The same task as it is told when the other end holds.
INSTRUCTIONS = {"A": TASK["instruction"], "B": "B 端保持支撑，把 A 端对接到指定锚点"}
#: Who made the episode.
OPERATOR = "planner"
RANGES = {
    "anchor_shift_m": .06,
    "anchor_yaw_deg": 25.,
    "start_joint_deg": 10.,
    "headlight": (.45, .95),
    "ambient": (.2, .5),
    "lamp_swing": .6,
    "camera_offset_m": .002,
    "camera_tilt_deg": 1.5,
    "damping_scale": (.7, 1.4),
    "frictionloss_nm": (0., .25),
    # The share of half-second bursts in which the end camera loses the tag of its target. None are lost unless a run asks for it.
    "tag_lost": 0.,
    "status": "placeholder_pending_real_robot",
}
#: Stage S1 multi-surface, dual-support deterministic 20-slot sampling cycle (40% ground, 30% wall, 15% transition, 15% cylinder).
_WALL_RANGES = {"anchor_shift_m": .045, "anchor_yaw_deg": 20., "start_joint_deg": 8.}
_CURVED_RANGES = {"anchor_shift_m": .035, "anchor_yaw_deg": 15., "start_joint_deg": 6.}
S1_SCHEDULE = (
    ("01_ground", "A", {}),
    ("01_ground", "B", {}),
    ("02_wall", "A", _WALL_RANGES),
    ("02_wall", "B", _WALL_RANGES),
    ("03_transition", "A", _CURVED_RANGES),
    ("09_cylinder", "A", _CURVED_RANGES),
    ("01_ground", "A", {}),
    ("01_ground", "B", {}),
    ("02_wall", "A", _WALL_RANGES),
    ("03_transition", "B", _CURVED_RANGES),
    ("01_ground", "A", {}),
    ("01_ground", "B", {}),
    ("02_wall", "B", _WALL_RANGES),
    ("09_cylinder", "B", _CURVED_RANGES),
    ("01_ground", "A", {}),
    ("01_ground", "B", {}),
    ("02_wall", "A", _WALL_RANGES),
    ("02_wall", "B", _CURVED_RANGES),
    ("03_transition", "A", _CURVED_RANGES),
    ("09_cylinder", "A", _CURVED_RANGES),
)
MIX_PRESETS = {"s1": S1_SCHEDULE}
#: The size of the overview picture kept with each sample.
OVERVIEW = (640, 430)


def _robot_path(robot=None):
    if robot in (None, "default"):
        return ROOT / "config" / "robot.json"
    candidate = Path(robot)
    if candidate.is_file():
        return candidate
    if (ROOT / candidate).is_file():
        return ROOT / candidate
    named = ROOT / "config" / "robots" / f"{robot}.json"
    if named.is_file():
        return named
    raise ValueError(f"未找到机器人型号配置：{robot}")


def _robot_config_sha256(robot=None):
    """SHA-256 of the static robot configuration file before per-seed randomization."""
    return hashlib.sha256(_robot_path(robot).read_bytes()).hexdigest()


def _scene_path(base="01_ground"):
    candidate = Path(base)
    if candidate.suffix:
        return candidate if candidate.is_absolute() else ROOT / candidate
    for prefix in (ROOT / "scenes", ROOT / "scenes" / "examples"):
        if (prefix / f"{base}.json").is_file():
            return prefix / f"{base}.json"
    return ROOT / "scenes" / f"{base}.json"


def schedule_item(index, bases=("01_ground",), support="A", mix=None):
    """Resolve ``(base, support, ranges)`` for item ``index`` in a batch collection run."""
    if mix and mix != "none":
        if mix not in MIX_PRESETS:
            raise ValueError(f"未知采集配比预设：{mix}")
        base, sup, extra = MIX_PRESETS[mix][index % len(MIX_PRESETS[mix])]
        return base, sup, dict(extra)
    chosen_base = bases[index % len(bases)]
    chosen_support = ("A", "B")[index % 2] if support == "AB" else support
    extra = {}
    if chosen_base == "02_wall":
        extra = dict(_WALL_RANGES)
    elif chosen_base in ("03_transition", "09_cylinder"):
        extra = dict(_CURVED_RANGES)
    return chosen_base, chosen_support, extra


def vary(seed, ranges=None):
    """What one demonstration is made in, drawn deterministically from a seed."""
    limits = {**RANGES, **(ranges or {})}
    rng = np.random.default_rng(seed)
    even = lambda size, count=None: rng.uniform(-size, size, count)
    anchor = {"shift_m": even(limits["anchor_shift_m"], 2).tolist(), "yaw_deg": float(even(limits["anchor_yaw_deg"]))}
    start_joints = even(limits["start_joint_deg"], 7).tolist()
    lighting = {
        "headlight": float(rng.uniform(*limits["headlight"])),
        "ambient": float(rng.uniform(*limits["ambient"])),
        "direction": (np.array([-.3, .2, -1.]) + np.r_[even(limits["lamp_swing"], 2), 0.]).tolist(),
    }
    camera_mount = {"offset_m": even(limits["camera_offset_m"], 2).tolist(), "tilt_deg": even(limits["camera_tilt_deg"], 2).tolist()}
    if limits["tag_lost"] > 0:
        # Which bursts are lost is drawn from the seed as well, by the detector.
        camera_mount["fiducial"] = {"lost": float(limits["tag_lost"]), "seed": int(seed)}
    joint_dynamics = {
        "damping_scale": round(float(rng.uniform(*limits["damping_scale"])), 4),
        "frictionloss_nm": round(float(rng.uniform(*limits["frictionloss_nm"])), 4),
    }
    return {
        "seed": int(seed),
        "anchor": anchor,
        "start_joint_deg": start_joints,
        "lighting": lighting,
        "camera_mount": camera_mount,
        "joint_dynamics": joint_dynamics,
    }


def stage(variation, work, base="01_ground", support="A", robot=None):
    """The robot configuration and scene of one demonstration."""
    if support not in ("A", "B"):
        raise ValueError("支撑端须为 A 或 B")
    scene = load_scene(_scene_path(base))
    data = scene.to_dict()
    if scene.id == "transition" and len(scene.route) >= 3:
        # 03_transition walks t0->t1->t2 on floor, then climbs t2->t3 across the 90° wall corner.
        start_id, via, target = ("t2", None, "t3") if support == "A" else ("t1", "t2", "t3")
    else:
        start_id = scene.start_anchor
        ahead = list(dict.fromkeys(anchor for anchor in scene.route if anchor != start_id))
        if support == "A":
            via, target = None, ahead[0]
        else:
            if len(ahead) < 2:
                raise ValueError(f"场景 {base} 缺少供 B 端支撑演示的第二跳锚点")
            via, target = ahead[0], ahead[1]
    kept = [anchor for anchor in data["anchors"] if anchor["id"] in (start_id, via, target)]
    moved = (
        np.asarray(next(anchor for anchor in kept if anchor["id"] == target)["pose"], dtype=float)
        @ transform(
            Rotation.from_euler("z", variation["anchor"]["yaw_deg"], degrees=True).as_matrix(),
            [*variation["anchor"]["shift_m"], 0.],
        )
    ).tolist()
    data.update(
        id=f"{TASK['id']}_{variation['seed']}",
        name=f"对接示范 {variation['seed']}",
        start_anchor=start_id,
        anchors=kept,
        route=[target] if via is None else [via, target],
        loop=False,
        lighting=variation["lighting"],
        prop=None,
    )
    source_robot = _robot_path(robot)
    raw = json.loads(source_robot.read_text(encoding="utf-8"))
    scale = float(raw.get("geometry_scale", 1.))
    cam_offset = (np.asarray(variation["camera_mount"]["offset_m"], dtype=float) * scale).tolist()
    raw["camera_mount"] = {**raw["camera_mount"], **variation["camera_mount"], "offset_m": cam_offset}
    if "joint_dynamics" in variation:
        raw["joint_dynamics"] = dict(variation["joint_dynamics"])
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    path = work / "robot_config.json"
    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    cfg = RobotConfig(path)
    spec = SceneSpec.from_dict(data)
    if start_id != scene.start_anchor or robot not in (None, "default"):
        spec = catalog.stand(spec, cfg)
    elif base != "01_ground":
        spec = catalog.stand_if_needed(spec, cfg)
    # The robot is stood ready over the target where the scene has it, and only then is the target moved: the shift and the turn are what the
    # free end has to make up. Standing it over the target once moved would take them away again, for every robot but the one the scenes were made for.
    laid = spec.to_dict()
    laid["anchors"] = [{**anchor, "pose": moved} if anchor["id"] == target else anchor for anchor in laid["anchors"]]
    spec = SceneSpec.from_dict(laid)
    if not CollisionChecker(cfg, "A", spec.anchor(start_id).mate("A"), spec).valid(np.deg2rad(spec.initial_q_deg)):
        raise ValueError(f"种子 {variation['seed']} 的布置里，锚点移动后起始姿态与场景发生碰撞")
    return cfg, spec, target


def _set_out(c, offsets_deg):
    """Pose the arm as varied before anything is recorded; less far if it cannot go that far."""
    home = c.backend.desired.copy()
    for share in (1., .5, .25):
        if c.submit(JointTarget("demonstration", home + np.deg2rad(offsets_deg) * share)):
            while c.phase == "JOGGING":
                c.step(50)
            if c.phase == "IDLE":
                return share
            c.reset()
    return 0.


def prepare(seed, work, ranges=None, base="01_ground", support="A", robot=None):
    """Stand the robot ready for one attempt at the task in the setting of a seed."""
    variation = vary(seed, ranges)
    work = Path(work)
    shares = (1.,) if (base == "01_ground" and robot in (None, "default")) else (1., .5, 0.)
    last_error = None
    for share in shares:
        trial = variation if share == 1. else {
            **variation,
            "anchor": {
                "shift_m": (np.asarray(variation["anchor"]["shift_m"], dtype=float) * share).tolist(),
                "yaw_deg": float(variation["anchor"]["yaw_deg"] * share),
            },
        }
        try:
            config, scene, target = stage(trial, work, base, support, robot=robot)
            variation = trial
            break
        except ValueError as err:
            last_error = err
    else:
        raise last_error
    c = Controller(config=config, scene=scene)
    view = View(c.physics, *OVERVIEW)
    if support == "B":
        step = Runner(c, make("dock", {"anchor": scene.route[0]}))
        step.start()
        if not step.run() or c.support != "B":
            view.close()
            raise RuntimeError(f"种子 {seed} 的布置里，让 B 端支撑的那一步没有走成：{step.failure}")
    shutil.rmtree(work, ignore_errors=True)
    try:
        work.parent.rmdir()
    except OSError:
        pass

    def seen(end):
        if view._closed:
            return None
        image, depth = view.render_first_person_rgbd(end)
        return image, view.first_person_calibration(end, status=view.eye_status[end]), depth

    c.camera = seen
    return c, view, target, variation, _set_out(c, variation["start_joint_deg"])


def recording(c, view, output, task, operator=OPERATOR, overview=False, compact=False, on_sample=None, pod=None):
    """Begin an episode of a robot standing ready, recording RGB + metric depth at 10 Hz. ``pod`` is the collection pod it is recorded in, where it is recorded in one."""
    recorder = Recorder(
        c.config,
        task=task,
        output=output,
        replace=True,
        operator=operator,
        compress_level=4 if compact else 1,
        compact_vision=compact,
        pod=pod,
    )
    c.scene.save(recorder.path / "scene.json")
    last = [-1.]

    def sample(force=False):
        if c.time <= last[0] or not force and c.time - last[0] < 1 / ACTION_HZ - 1e-9:
            return
        picture, camera, depth = c.rgbd()
        if overview:
            view.update_camera(0.)
            recorder.capture(c.snapshot(), view.render(), view.calibration(), picture, camera, depth)
        else:
            recorder.capture(c.snapshot(), None, None, picture, camera, depth)
        last[0] = c.time
        if on_sample is not None:
            on_sample()

    return recorder, sample


def setting(target, variation, reached, generator=OPERATOR, base="01_ground", support="A", failure=None, robot="default", compact=False):
    """What an episode says of the setting it was made in and of who drove."""
    return {
        "task_id": TASK["id"],
        "generator": generator,
        "scene_base": base,
        "support": support,
        "robot": robot or "default",
        "source_robot_config_sha256": _robot_config_sha256(robot),
        "compact": bool(compact),
        "target_anchor": target,
        "variation": variation,
        "start_reached": reached,
        "ranges_status": RANGES["status"],
        "failure": failure,
    }


def teach(c, view, target, variation, reached, output, overview=False, base="01_ground", support="A", robot=None, compact=False, generator=OPERATOR, teacher="teacher", **more):
    """Have a teacher dock a robot standing ready in a funnel, and record it as an episode. ``more`` is written into the episode beside what it says of its setting.

    ``teacher`` names the scripted policy that drives: the teacher, or the wary one that stands off when it cannot read the tag. An episode in
    which it stood off ends there, a few samples on, and says so: it is a demonstration of stopping, not a docking that failed.
    """
    transfer_samples = [0]

    def count_post_lock():
        if c.phase == "TRANSFER" or c.anchor_ids[c.support] == target:
            transfer_samples[0] += 1

    recorder, sample = recording(
        c,
        view,
        output,
        INSTRUCTIONS[support],
        overview=overview,
        compact=compact,
        on_sample=count_post_lock if compact else None,
    )
    first = len(c.events)
    runner = Runner(c, make("follow_policy", {"policy": f"local:{teacher}", "anchor": target, "instruction": INSTRUCTIONS[support], "privileged": True, "funnel": False}))
    runner.start()
    sample(True)
    stop_early = (lambda: transfer_samples[0] >= HOLD + 1) if compact else None
    finished = runner.run(until=stop_early, each=sample)
    stood = bool(c.standing_off and c.phase == "HELD")
    if compact and transfer_samples[0] >= HOLD + 1:
        runner.stop()
        docked = True
    else:
        sample(True)
        docked = bool(finished and c.anchor_ids[c.support] == target)
    if stood and not docked:
        # Held where it stood off, for as many samples more as are kept of one.
        for _ in range(HOLD + 1):
            c.step(round(1 / ACTION_HZ / c.config["timestep_s"]))
            sample()
    recorder.metadata["demonstration"] = setting(
        target,
        variation,
        reached,
        generator,
        base=base,
        support=support,
        failure=runner.failure,
        robot=robot or "default",
        compact=compact,
    )
    recorder.metadata.update(more)
    path = recorder.close(c.events[first:], outcome="success" if docked else "stood_off" if stood else "failure")
    validation = validate_episode(path)
    if validation["success"]:
        export_npz(path)
    return {
        "path": str(path),
        "seed": int(variation["seed"]),
        "base": base,
        "support": support,
        "robot": robot or "default",
        "compact": bool(compact),
        "docked": docked,
        "stood_off": bool(stood and not docked),
        "valid": validation["success"],
        "errors": validation.get("errors", []),
        "samples": validation["samples"],
        "sim_seconds": round(float(c.time), 2),
        "failure": runner.failure,
    }


def record(seed, output, ranges=None, overview=False, base="01_ground", support="A", robot=None, compact=False, teacher="teacher"):
    """Make and record one corrective funnel demonstration.

    ``teacher`` is the scripted policy that drives it (see ``teach``).

    When starting outside the target's funnel (as under ``support="B"`` or
    cross-surface scenes), the planner first brings the free end to the funnel
    entrance with perturbations applied before recording begins, so the recorded
    episode captures pure local funnel alignment, contact compliance and lock.
    When ``compact=True``, images are stored directly as 160x160 RGB + 3-scale
    visible depth ROIs and simulation stops ``HOLD`` samples after lock gating,
    avoiding the 44-second stationary handover wait while keeping identical
    training samples.
    """
    output = Path(output)
    c, view, target, variation, reached = prepare(
        seed,
        output.parent / ".stage" / output.name,
        ranges,
        base=base,
        support=support,
        robot=robot,
    )
    try:
        station = c.scene.anchor(target)
        skill = make("follow_policy", {"policy": "local:teacher", "anchor": target, "instruction": INSTRUCTIONS[support], "privileged": True})
        if not skill._in_funnel(c, station):
            seat = station.mate(c.free_end)
            scale = float(c.config.raw.get("geometry_scale", 1.))
            base_standoff = skill.FUNNEL_STANDOFF_M * min(1., max(.7, scale))
            plan_res = None
            for factor in (1., .82):
                entry = seat.copy()
                entry[:3, 3] += (base_standoff * factor) * station.pose[:3, 2]
                plan_res = c.plan_target(entry, onward=seat)
                if plan_res.success:
                    break
            if not plan_res.success:
                raise RuntimeError(f"种子 {seed}（{base}/{support}）无法到达漏斗入口：{plan_res.message}")
            from .intent import Trajectory
            c.set_target(entry)
            c.submit(Trajectory("demonstration", plan_res)).require()
            while c.phase == "MOVING":
                c.step(25)
            if support != "A" or base != "01_ground":
                reached = _set_out(c, np.asarray(variation["start_joint_deg"]) * .35)
        return teach(c, view, target, variation, reached, output, overview, base, support, robot, compact, teacher=teacher)
    finally:
        view.close()
