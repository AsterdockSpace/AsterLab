"""Episodes turned into what a Physical AI training framework reads.

A set of episodes, as its manifest lists them, is laid out for LeRobot
(``wormlab.lerobot_export/3``):
- ``observation.images.active_end``: 160x160 native-resolution center RGB ROI
  of the free end's camera, the only picture: the flight arm has no depth sensor;
- ``observation.state``: 44 numbers in the free end's outward docking frame.
  The first 32 are morphology- and surface-invariant (6D tracking lag, 6D
  contact wrench, lock torque, joint limit margin, and 3-step RMA lag history
  for online friction/thermal adaptation). Then gravity as the docking frame
  feels it (3), how freely the host floats (1), and what the camera reads off
  the target's tag (8, ``wormlab.fiducial``);
- ``action``: 8 numbers — 6D pose step ``ee_delta_local`` in the free end's
  outward docking frame, ``clamp_free_end``, and ``retract_or_hold``.

The format before it, ``/2``, is this one cut short: its state is the first 32
numbers, its action the first 7, and it had a depth picture beside the camera's.
Models trained on it are still served, by cutting what they are shown to size.

This module is read in both simulation and training environments, so it uses
nothing beyond NumPy and Pillow.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from . import fiducial
from .so3 import quaternion_rotation, rotation, rotvec

#: Export schema version and sampling rate.
FORMAT = "wormlab.lerobot_export/3"
FPS = 10
ROBOT = "wormlab_inchworm_7dof"
ROI_SIZE = 160
DEPTH_SCALE = 10000.
RMA_STEPS = 3
HOLD = 5

OUTWARD_A = np.diag([1., -1., -1., 1.])

LAG_NAMES = ["lag_x", "lag_y", "lag_z", "lag_rx", "lag_ry", "lag_rz"]
WRENCH_NAMES = ["fx_local", "fy_local", "fz_local", "tx_local", "ty_local", "tz_local"]
HIST_NAMES = [f"hist{step}_{name}" for step in range(1, RMA_STEPS + 1) for name in LAG_NAMES]
GRAVITY_NAMES = ["gravity_x_local", "gravity_y_local", "gravity_z_local"]
TAG_NAMES = ["tag_x", "tag_y", "tag_z", "tag_rx", "tag_ry", "tag_rz", "tag_visible", "tag_confidence"]
STATE_NAMES = LAG_NAMES + WRENCH_NAMES + ["clamp_torque_nm", "joint_margin"] + HIST_NAMES + GRAVITY_NAMES + ["host_mass_tier"] + TAG_NAMES
ACTION_NAMES = ["dx_local", "dy_local", "dz_local", "drx_local", "dry_local", "drz_local", "clamp_free_end", "retract_or_hold"]
#: Collection pods whose episodes never go into training: the one kept for validation and the one kept, frozen, for the final test.
#: The library that divides a set reads this; the export checks a manifest against it again.
HELD_OUT = {"pod_19": "val", "pod_20": "test"}
#: The settings of the exam: a policy is evaluated in these seeds and no episode made in one is ever trained on. Recording, mining, writing a
#: manifest and exporting each refuse them, so that no route into a set lets one in.
EXAM_SEEDS = range(3000, 3200)


def exam_seeds_in(seeds):
    """Those of these seeds that belong to the exam, sorted."""
    return sorted({int(seed) for seed in seeds if seed is not None and int(seed) in EXAM_SEEDS})


#: A hand that hesitates: for more than ``run`` samples on end nothing is asked of the free end and it does not move, by less than these from one
#: sample to the next (1.5 mm/s and 0.4 deg/s at the rate samples are taken). Placeholders until there are episodes driven by people to set them by.
HESITATION = {"step_m": .00015, "step_rad": float(np.deg2rad(.04)), "run": 3}
#: A host of this mass counts as half free: the tier is ``FREE_HOST_KG / (FREE_HOST_KG + mass)``, 0 for a host that does not float.
FREE_HOST_KG = 50.


class Contract(NamedTuple):
    """What a model is fed and answers with, under one version of the format: the width of its state and action, and whether it also takes a depth picture."""
    format: str
    state: int
    action: int
    depth: bool


#: The format now, and the one before it that models already trained still speak.
CONTRACTS = (Contract(FORMAT, len(STATE_NAMES), len(ACTION_NAMES), False), Contract("wormlab.lerobot_export/2", 32, 7, True))


def contract(state_dim, action_dim, depth):
    """The contract a model of these shapes was trained under; a state width of None matches any. ValueError if there is none."""
    for known in CONTRACTS:
        if (known.action, known.depth) == (int(action_dim), bool(depth)) and state_dim in (None, known.state):
            return known
    raise ValueError("状态 {}、动作 {}、{}深度画面的组合不属于任何导出契约：".format("不限" if state_dim is None else state_dim, action_dim, "带" if depth else "不带") + "，".join(
        f"{known.format} 为 {known.state}/{known.action}/{'带' if known.depth else '不带'}" for known in CONTRACTS))

IMAGE = "observation.images.active_end"
DEPTH_IMAGE = "observation.images.active_end_depth"


def checkpoint_renames(folder):
    """The names a trained model's preprocessing gives our features before the model sees them (LeRobot's ``rename_map``), read from the checkpoint folder."""
    try:
        steps = json.loads((Path(folder) / "policy_preprocessor.json").read_text(encoding="utf-8")).get("steps") or []
    except (OSError, ValueError, AttributeError):
        return {}
    for step in steps:
        if isinstance(step, dict) and step.get("registry_name") == "rename_observations_processor":
            return dict((step.get("config") or {}).get("rename_map") or {})
    return {}


def checkpoint_contract(config, renamed=None):
    """The contract a trained model's ``config.json`` puts it under, read off the shapes of what it takes and gives. ValueError, saying what does not fit, if none.

    ``renamed`` is the model's ``rename_map`` (:func:`checkpoint_renames`): a model fine-tuned from a pretrained one keeps that one's
    feature names and shapes. One that scales pictures to its own size (``resize_imgs_with_padding``) takes ours at any size, and one
    that pads or cuts the state to a width of its own (``max_state_dim``) is fed the whole state of the contract its action belongs to.
    """
    takes, gives = config.get("input_features") or {}, config.get("output_features") or {}
    renamed = renamed or {}
    shape = lambda held, key: list((held.get(key) or {}).get("shape") or [])
    roi = [3, ROI_SIZE, ROI_SIZE]
    image, depth = renamed.get(IMAGE, IMAGE), renamed.get(DEPTH_IMAGE, DEPTH_IMAGE)
    resizes = config.get("resize_imgs_with_padding") is not None
    for key in (image, depth):
        if key == image or key in takes:
            got = shape(takes, key)
            if not (got == roi or (resizes and len(got) == 3 and got[0] == 3)):
                raise ValueError(f"{key} 的尺寸为 {got}，须为 {roi}")
    state, action = shape(takes, "observation.state"), shape(gives, "action")
    if len(state) != 1 or len(action) != 1:
        raise ValueError(f"observation.state 为 {state}、action 为 {action}，都须是一维")
    return contract(None if config.get("max_state_dim") else state[0], action[0], depth in takes)


def docking_frame(pose, end):
    """Outward docking frame of ``end`` (+X right, +Y down, +Z out of the docking mouth)."""
    pose = np.asarray(pose, dtype=np.float64)
    return pose @ OUTWARD_A if end == "A" else pose.copy()


def local_delta(before, after, end):
    """Pose step from ``before`` to ``after`` in ``before``'s outward docking frame."""
    start = docking_frame(before, end)
    finish = docking_frame(after, end)
    rel = np.linalg.inv(start) @ finish
    return np.r_[rel[:3, 3], rotvec(rel[:3, :3])]


def ee_lag_local(row):
    """6D tracking lag from measured free-end pose to commanded pose in the outward docking frame."""
    return local_delta(row["ee_pose_support"], row["command_ee_support"], row["free_end"])


def crop_roi(array, size=ROI_SIZE):
    """Center square crop at native sensor resolution (pads symmetrically if input is smaller than ``size``)."""
    array = np.asarray(array)
    h, w = array.shape[:2]
    if h < size or w < size:
        pad_y = max(0, size - h)
        pad_x = max(0, size - w)
        pads = [(pad_y // 2, pad_y - pad_y // 2), (pad_x // 2, pad_x - pad_x // 2)] + [(0, 0)] * (array.ndim - 2)
        array = np.pad(array, pads, mode="edge")
        h, w = array.shape[:2]
    top = (h - size) // 2
    left = (w - size) // 2
    return np.ascontiguousarray(array[top:top + size, left:left + size])


def encode_depth_rgb(depth_m, size=ROI_SIZE):
    """Encode metric depth (m) into a 3-scale structured-light uint8 image (400 mm, 120 mm, 40 mm)."""
    if depth_m is None:
        return np.zeros((size, size, 3), dtype=np.uint8)
    roi = crop_roi(np.asarray(depth_m, dtype=np.float32), size)
    coarse = np.clip((1. - roi / .40) * 255., 0., 255.)
    medium = np.clip((1. - roi / .12) * 255., 0., 255.)
    fine = np.clip((1. - roi / .04) * 255., 0., 255.)
    return np.round(np.stack([coarse, medium, fine], axis=-1)).astype(np.uint8)


def load_depth_png(path):
    """Load a 16-bit depth PNG (0.1 mm units) as float32 metres."""
    if path is None:
        return None
    return np.asarray(Image.open(path), dtype=np.uint16).astype(np.float32) / DEPTH_SCALE


def depth_roi(path, size=ROI_SIZE):
    """Read a recorded depth PNG (either pre-encoded 3-scale RGB uint8 or 16-bit metric) as a 3-scale uint8 ROI."""
    if path is None:
        return np.zeros((size, size, 3), dtype=np.uint8)
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim == 3 and array.shape[2] >= 3:
        return crop_roi(array[..., :3].astype(np.uint8, copy=False), size)
    return encode_depth_rgb(array.astype(np.uint16).astype(np.float32) / DEPTH_SCALE, size)


def features(height=ROI_SIZE, width=ROI_SIZE):
    """What each sample holds, as LeRobot is told."""
    return {
        "observation.state": {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": list(STATE_NAMES)},
        "action": {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": list(ACTION_NAMES)},
        IMAGE: {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]},
    }


def gravity_local(row):
    """Gravity (m/s²) as the free end's outward docking frame feels it: zero in orbit, along the axis on a floor, across it on a wall."""
    end, setting = row["free_end"], row.get("environment") or {}
    if setting.get("microgravity"):
        return np.zeros(3)
    down = np.array([0., 0., -float(setting.get("gravity_m_s2", 9.81))])
    turned = (row.get("host") or {}).get("quaternion_wxyz")
    if turned is not None:
        down = quaternion_rotation(turned).T @ down
    return docking_frame(row[f"tcp_{end}_world"], end)[:3, :3].T @ down


def host_mass_tier(row):
    """How freely what the robot stands on floats, from 0 for a fixed stand or a station towards 1 for a host much lighter than ``FREE_HOST_KG``."""
    setting = row.get("environment") or {}
    return FREE_HOST_KG / (FREE_HOST_KG + float(setting["host_mass_kg"])) if setting.get("floating_base") else 0.


def state(row, history=None):
    """The 44 numbers of one sample: the invariant Physical AI state, then gravity, the host and the tag reading."""
    end = row["free_end"]
    lag = ee_lag_local(row)
    wrench_raw = (row.get("ee_wrench_local") or {}).get(end)
    wrench = np.zeros(6, dtype=np.float64) if wrench_raw is None else np.asarray(wrench_raw, dtype=np.float64)
    clamp_torque = float(row["clamp"][end]["torque_nm"])
    margin = float(np.max(np.abs(row["q_rad"])) / np.pi)
    past = [np.asarray(item, dtype=np.float64) for item in (history or ())][-RMA_STEPS:]
    while len(past) < RMA_STEPS:
        past.insert(0, lag)
    ordered_hist = np.concatenate(list(reversed(past)))
    tag = row.get("fiducial_local")
    return np.r_[lag, wrench, clamp_torque, margin, ordered_hist, gravity_local(row), host_mass_tier(row), fiducial.EMPTY if tag is None else tag].astype(np.float32)


def _fallback_local_delta(row):
    """Recover ``ee_delta_local`` for a legacy episode row that only stored ``ee_delta_support``."""
    delta = row["action"].get("ee_delta_support")
    if delta is None:
        return [0.] * 6
    delta = np.asarray(delta, dtype=np.float64)
    before = np.asarray(row["command_ee_support"], dtype=np.float64)
    after = before.copy()
    after[:3, 3] += delta[:3]
    after[:3, :3] = rotation(delta[3:]) @ before[:3, :3]
    return local_delta(before, after, row["free_end"])


def taken(row):
    """The 8 numbers of the action of one sample: the local pose step, whether the free end's lock was wanted closed, and whether the robot stood off (0 carried on, .5 held where it was, 1 backed out)."""
    act = row["action"]
    local = act["ee_delta_local"] if "ee_delta_local" in act else _fallback_local_delta(row)
    return np.r_[[0.] * 6 if local is None else local, float(act["clamp_wanted"][row["free_end"]]), float(act.get("retract_or_hold", 0.))].astype(np.float32)


def read_tags(episode, rows):
    """Tag readings for an episode recorded before the camera read tags, made afterwards from where its target anchor stood and where the camera was, with a detector's errors. Rows that have a reading keep it."""
    told = json.loads((episode / "metadata.json").read_text(encoding="utf-8")).get("demonstration") or {}
    places = json.loads((episode / "scene.json").read_text(encoding="utf-8")).get("anchors", ())
    stands = next((np.asarray(anchor["pose"], dtype=np.float64) for anchor in places if anchor["id"] == told.get("target_anchor")), None)
    seed = int((told.get("variation") or {}).get("seed", 0))
    for row in rows:
        camera = row.get("first_person_camera") or {}
        if "fiducial_local" in row or stands is None or "camera_optical_to_world" not in camera:
            continue
        recess = -float(camera.get("mount_axial_offset_m", -.035))
        found = fiducial.detect(np.linalg.inv(camera["camera_optical_to_world"]) @ stands @ fiducial.FACE, float(camera["intrinsics"][0][0]),
                                (camera["width"], camera["height"]), recess, noise_px=.35, rng=np.random.default_rng([seed, int(row["sample_index"])]))
        row["fiducial_local"] = fiducial.reading(found, recess).tolist()


def by_hand(told):
    """Whether an episode, by what it says of itself, was driven by a person through a device."""
    return str((told.get("demonstration") or {}).get("generator") or "").startswith("teleop:")


def hesitating(rows):
    """Which samples of an episode are a hand hesitating: one flag to each row.

    A sample is still when its action asks the free end for next to nothing and the end, by the next sample, has moved next to
    nothing, before any lock is wanted closed. A run of more than
    ``HESITATION["run"]`` still samples is a hesitation, the whole of it. What it leaves out tells a model nothing but to wait:
    the sample before it and the sample after it are what was seen and what was done, unchanged.
    """
    limits = HESITATION

    def small(step):
        return step is not None and float(np.linalg.norm(step[:3])) < limits["step_m"] and float(np.linalg.norm(step[3:])) < limits["step_rad"]

    still, locking = [], False
    for row, following in zip(rows, rows[1:]):
        act = row["action"]
        # Once the lock is asked for the hand has done its part: what follows is the handing over and the rest after it, which is cut off on its own account.
        locking = locking or act is None or bool(act["clamp_wanted"][row["free_end"]])
        if locking or row["phase"] not in ("IDLE", "JOGGING") or following["support"] != row["support"]:
            still.append(False)
            continue
        here, there = np.asarray(row["ee_pose_support"], dtype=float), np.asarray(following["ee_pose_support"], dtype=float)
        moved = np.r_[there[:3, 3] - here[:3, 3], rotvec(there[:3, :3] @ here[:3, :3].T)]
        still.append(small(np.asarray(act["ee_delta_local"], dtype=float) if act.get("ee_delta_local") is not None else None) and small(moved))
    still.append(False)
    flags, index = [False] * len(rows), 0
    while index < len(rows):
        end = index
        while end < len(rows) and still[end]:
            end += 1
        if end - index > limits["run"]:
            flags[index:end] = [True] * (end - index)
        index = max(end, index + 1)
    return flags


def samples(episode, trim="lock"):
    """The samples of an episode that go into a set, in order. Of an episode driven by hand, those in which the hand hesitated are left out."""
    if trim not in ("lock", "none"):
        raise ValueError("裁剪方式须为 lock 或 none")
    episode = Path(episode)
    rows = [json.loads(line) for line in (episode / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    waits = hesitating(rows) if by_hand(json.loads((episode / "metadata.json").read_text(encoding="utf-8"))) else [False] * len(rows)
    for row, waited in zip(rows, waits):
        row["_hesitating"] = waited
    rows = [row for row in rows if row["action"] is not None]
    read_tags(episode, rows)
    if trim == "lock":
        # Held at the asking of whoever drove, there is no more to learn from: asking is all it had to do, and it is cut off there.
        held = next((index for index, row in enumerate(rows) if row["phase"] == "HELD" and row.get("stand_off")), None)
        if held is not None:
            rows = rows[:held]
        # Once the lock is asked for, what the one who drives had to do is done: a few samples more and the rest is left out.
        asked = next((index for index, row in enumerate(rows) if row["action"]["clamp_wanted"][row["free_end"]]), None)
        if asked is not None:
            rows = rows[:asked + 1 + HOLD]
    kept = []
    history = []
    last_support = None
    for row in rows:
        if not row.get("first_person_image_path"):
            raise ValueError(f"片段 {episode.name} 的样本 {row['sample_index']} 没有末端相机画面")
        support_key = (row["support"], row["anchor_ids"][row["support"]])
        if support_key != last_support:
            history = []
            last_support = support_key
        current_state = state(row, history)
        history.append(ee_lag_local(row))
        history = history[-RMA_STEPS:]
        # What went before a sample is what truly went before it, whether or not that is kept.
        if row["_hesitating"]:
            continue
        kept.append({
            "sample": row["sample_index"],
            "time_s": row["sim_time_s"],
            "state": current_state,
            "action": taken(row),
            "image": episode / row["first_person_image_path"],
        })
    if not kept:
        raise ValueError(f"片段 {episode.name} 没有可导出的样本")
    return kept


def layout(manifest):
    """The episodes of a set in the order they are written: train, then val, then test."""
    manifest = Path(manifest)
    listed = json.loads(manifest.read_text(encoding="utf-8"))
    if listed.get("schema") != "wormlab.dataset/1" or listed.get("kind") != "dataset":
        raise ValueError("这不是数据集清单")
    # A set is checked where it is made, and again here where it is used: a manifest can be edited by hand.
    astray = [item["episode"] for item in listed["episodes"] if HELD_OUT.get(item.get("pod_id"), item["part"]) != item["part"]]
    if astray:
        raise ValueError(f"清单里留出舱的片段被划到了别的部分：{len(astray)} 条，如 {astray[0]}")
    examined = [item["episode"] for item in listed["episodes"] if exam_seeds_in([item.get("seed")])]
    if examined:
        raise ValueError(f"清单里有在考题种子（{EXAM_SEEDS.start}–{EXAM_SEEDS.stop - 1}）上录的片段：{len(examined)} 条，如 {examined[0]}；考题种子不进训练")
    root = manifest.parent.parent
    order = []
    parts = {}
    for part in ("train", "val", "test"):
        members = [item for item in listed["episodes"] if item["part"] == part]
        parts[part] = [len(order), len(order) + len(members)]
        order += [{**item, "path": root / item["episode"]} for item in members]
    return listed, order, parts
