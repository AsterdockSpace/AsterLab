"""A person at a desk drives the robot through a device in the hand, and what they do is recorded as a demonstration.

The operator looks at a picture of the robot drawn somewhere else, a browser
on their own machine, and holds a six-axis mouse that the same browser reads;
or, with no mouse plugged in, drives from a control on that screen, or drags
the end where they want it in the picture.
Here is the rest: the simulation, the controller with its checks, the table
that says what the device means, the end camera and the recorder. What reads
the device hands over readings as it reads them (``hear``); time goes by in
``advance``, which leads the free end by the newest reading for as long as
readings keep coming and stops leading when they do not. A browser that is
closed, or a tab left for another, must not go on driving. Nor does the device
lead once the end is docked where it was to be: the setting is done with, and
the next begins with ``reset``.

The robot is stood ready as a demonstration by the planner is
(``demonstrations.prepare``): the same task, the same varied settings by seed,
the same account of the setting written into the episode. An episode driven by
hand is a sample like any other, and tells who drove it.

``wormlab.cli data teleop`` stands this up as a service; this module knows
nothing of how it is reached.
"""
from __future__ import annotations

from datetime import datetime, timezone
import io
import os
from pathlib import Path
import shutil
import time

import numpy as np

from . import twin
from .config import ROOT
from .handheld import FRAMES, PACES, looking
from .intent import EndPose, Refused, Resume, Stop, Transfer
from .kinematics import inverse, validate_pose
from .spacemouse import OnScreen, SpaceMouse, describe, on_screen, reading

SCHEMA = "wormlab.teleop/1"
#: How long the device may go unheard before it is taken to be at rest with nothing held, s by the clock on the wall.
SILENT_S = .25
#: How often the newest reading is turned into a request, s of the simulation's time.
PERIOD_S = .02
#: Who made an episode driven through a device, as the episode says it: the kinds of device it was driven through, after this.
GENERATOR = "teleop:"


class Teleop:
    """One operator's desk: a robot stood ready, the device that drives it, and the recording of what is driven."""

    def __init__(self, base="01_ground", support="A", robot=None, seed=0, library=None, pod=None, operator=None, table=None, clock=time.monotonic):
        self.library = Path(library) if library else ROOT / "outputs" / "teleop"
        self.pod, self.operator, self._clock = pod, operator, clock
        # The devices the robot can be driven through: the mouse, and a control on the operator's screen that stands in for it. The one last heard from drives.
        self.devices, self.kind = {"spacemouse": SpaceMouse(table), "screen": OnScreen(table)}, "spacemouse"
        self.told = {"base": base, "support": support, "robot": robot or "default", "seed": int(seed)}
        # What this desk keeps beside the episodes: the model a viewer draws, written anew with every setting.
        self.kept = self.library / ".teleop" / str(os.getpid())
        self.revision, self.c, self.view = 0, None, None
        # The newest reading with whichever way the operator looks, when it came, and the buttons seen held since the last request was made of it.
        self._reading, self._heard_at, self._tapped, self.heard = None, -np.inf, set(), 0
        # Where the operator is dragging the end to on their screen, in the scene frame, while they drag. The kinds of device heard from while recording.
        self._lead, self._drove = None, set()
        self._owed = 0.
        self.recorder, self._sample, self._first, self._began = None, None, 0, 0.
        self.last_episode = None
        self._picture = (None, None)

    # The setting

    def reset(self, seed=None, base=None, support=None, robot=None):
        """Stand the robot ready in the setting of a seed: the one after the last unless told. Not while recording: an episode is of one setting."""
        from .demonstrations import prepare, schedule_item

        if self.recorder is not None:
            raise Refused("录制期间不能重新布置，请先结束或丢弃录制")
        told = {"base": base or self.told["base"], "support": support or self.told["support"], "robot": robot or self.told["robot"],
                "seed": int(self.told["seed"] + (1 if self.c is not None else 0) if seed is None else seed)}
        try:
            # The ranges a setting is varied within are those the planner's demonstrations of the same scene are made in.
            c, view, target, variation, reached = prepare(told["seed"], self.kept / "stage", schedule_item(0, (told["base"],), told["support"])[2],
                                                          base=told["base"], support=told["support"], robot=None if told["robot"] == "default" else told["robot"])
        except (OSError, RuntimeError, ValueError) as failure:
            raise Refused(f"种子 {told['seed']} 的布置没有摆成：{failure}")
        if self.view is not None:
            self.view.close()
        self.c, self.view, self.told = c, view, told
        self.target, self.variation, self.reached = target, variation, reached
        # The end camera looks for the tag of the anchor the end is to be docked to, as it does when a policy drives.
        c.seek("anchor", target)
        self.mouse.let_go(c)
        self._reading, self._lead, self._tapped, self._owed, self._picture = None, None, set(), 0., (None, None)
        shutil.rmtree(self.kept / "model", ignore_errors=True)
        twin.write_model(c.physics, self.kept / "model", told["robot"])
        self.revision += 1
        return self.state()

    @property
    def docked(self):
        """Whether the end that was free now holds the robot on the anchor it was to be docked to."""
        c = self.c
        return bool(c.anchor_ids[c.support] == self.target and c.attached[c.support] and c.phase != "TRANSFER")

    def model(self, name):
        """A file of the model a viewer draws (``wormlab.twin_model/1``), by its name within the model's folder."""
        folder = (self.kept / "model").resolve()
        file = (folder / name).resolve()
        if folder not in file.parents or not file.is_file():
            raise KeyError(name)
        return file

    # The device

    def hear(self, kind, axes, buttons=(), view=None):
        """Take a reading of the device as whatever reads it hands it over. ``view`` says which way the operator looks at their picture of the scene, where they drive by that."""
        if kind not in self.devices:
            raise Refused(f"没有这种设备：{kind}")
        pushed, held = reading(axes, buttons) if kind == "spacemouse" else on_screen(axes, buttons)
        looking(view)
        self._drive(kind)
        self._reading, self._lead, self._heard_at = (pushed, held, view), None, self._clock()
        self._tapped |= held
        self.heard += 1
        return self.heard

    def lead(self, pose):
        """Take where the operator is dragging the free end to on their screen: a pose in the world frame their picture is drawn in. Asked again for as long as they drag, like a reading; the end is led there no faster than it can follow."""
        try:
            wanted = validate_pose(np.asarray(pose, dtype=float))
        except (TypeError, ValueError):
            raise Refused("拖动的目标须为 4×4 位姿矩阵")
        self._drive("screen")
        # The picture is drawn in the world frame, in which the scene stands where its host does.
        self._lead, self._reading, self._heard_at = inverse(self.c.physics.host_pose()) @ wanted, None, self._clock()
        self.heard += 1
        return self.heard

    def _drive(self, kind):
        """Have the device of a kind drive from here on, at the pace and in the frame set; what was held on the one before is let go."""
        if kind != self.kind:
            before, self.kind = self.mouse, kind
            self.mouse.pace, self.mouse.frame = before.pace, before.frame
            before.let_go(self.c)
            self._tapped = set()
        if self.recorder is not None:
            self._drove.add(kind)

    @property
    def mouse(self):
        """The device that drives now."""
        return self.devices[self.kind]

    @property
    def _view(self):
        return None if self._reading is None else self._reading[2]

    def settle(self, frame=None, pace=None, assist=None):
        """Set what the operator sets from the screen rather than from the device: the frame driven in, the pace, the docking assist."""
        if frame is not None:
            if frame not in self.mouse.frames(self._view):
                raise Refused("视角坐标须由操控界面随设备读数给出视角" if frame == "view" else f"没有这种坐标系：{frame}")
            self.mouse.frame = frame
        if pace is not None:
            if isinstance(pace, bool) or not isinstance(pace, int) or not 0 <= pace < len(PACES):
                raise Refused(f"速度档须为 0 到 {len(PACES) - 1} 的整数")
            self.mouse.pace = pace
        if assist is not None and bool(assist) != self.c.assist_on:
            self.c.set_assist(bool(assist))
        return self.state()

    def stop(self, reason=None):
        self.c.submit(Stop("teleop", reason or "操作员停止")).require()
        return self.state()

    def resume(self):
        self.c.submit(Resume("teleop")).require()
        return self.state()

    def dock(self, anchor=None):
        """Clamp the free end to an anchor, the one it is to be docked to unless told, and hand the support over."""
        self.c.submit(Transfer("teleop", anchor or self.target)).require()
        return self.state()

    # Time

    def advance(self, seconds):
        """Let time go by: the newest reading leads the free end, the simulation steps, and a sample is recorded when one is due."""
        c = self.c
        self._owed += float(seconds)
        steps = max(1, round(PERIOD_S / c.config["timestep_s"]))
        while self._owed >= PERIOD_S:
            self._owed -= PERIOD_S
            if self._clock() - self._heard_at > SILENT_S:
                # Not heard from: the device is taken to be at rest, and a robot taken over with it is given back.
                self._reading, self._lead, self._tapped = None, None, set()
                self.mouse.feed(c, None, (), PERIOD_S)
            elif self.docked:
                # The end is docked and what was to be done is done. The end that held the robot is free now, and a hand still on the cap is not to drag it off.
                self._tapped = set()
                self.mouse.feed(c, None, (), PERIOD_S)
            elif self._reading is not None:
                pushed, held, view = self._reading
                self.mouse.feed(c, pushed, held | self._tapped, PERIOD_S, view)
                self._tapped = set()
            elif self._lead is not None and c.phase in ("IDLE", "JOGGING"):
                c.submit(EndPose("screen", self._lead, led=True))
            c.step(steps)
            if self._sample is not None:
                self._sample()

    # The recording

    def record(self, action, operator=None, outcome=None, note=None, tags=None):
        """Begin an episode, finish it, or throw away the one being recorded. Finished, it says whether the end was docked unless the operator says otherwise."""
        from . import library
        from .demonstrations import INSTRUCTIONS, recording, setting
        from .recording import export_npz, validate_episode

        c, told = self.c, self.told
        if action == "start":
            if self.recorder is not None:
                raise Refused("已在录制中")
            name = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{Path(told['base']).stem}_{told['support']}_s{told['seed']}"
            self.recorder, self._sample = recording(c, self.view, self.library / name, INSTRUCTIONS[told["support"]], operator=operator or self.operator, compact=True, pod=self.pod)
            self._first, self._began, self._drove = len(c.events), c.time, set()
            self._sample(True)
        elif action in ("finish", "discard"):
            if self.recorder is None:
                raise Refused("当前没有在录制")
            if outcome not in (None, "success", "failure"):
                raise Refused("成败标注须为 success 或 failure")
            recorder, sample = self.recorder, self._sample
            self.recorder, self._sample = None, None
            if action == "discard":
                recorder.abandon()
                return self.state()
            sample(True)
            outcome = outcome or ("success" if self.docked else "failure")
            recorder.metadata.update(
                demonstration=setting(self.target, self.variation, self.reached, GENERATOR + ("+".join(sorted(self._drove)) or "untouched"), told["base"], told["support"], None if outcome == "success" else (note or "操作员判为失败"), told["robot"], True),
                teleop={"schema": SCHEMA, "devices": sorted(self._drove), "mapping": self.mouse.table, "docked": self.docked, "note": note})
            path = recorder.close(c.events[self._first:], outcome=outcome)
            checked = validate_episode(path)
            if checked["success"]:
                export_npz(path)
            if tags:
                library.label(path, tags=list(tags))
            self.last_episode = {"episode": path.name, "path": str(path), "outcome": outcome, "samples": checked["samples"], "valid": bool(checked["success"]), "errors": checked.get("errors", [])}
        else:
            raise Refused(f"录制没有这个动作：{action}")
        return self.state()

    # What is shown

    def camera(self):
        """What the free end's camera sees now, as a JPEG picture."""
        from PIL import Image

        if self._picture[0] != (self.revision, self.c.time):
            held = io.BytesIO()
            Image.fromarray(np.asarray(self.view.render_first_person(self.c.free_end))[..., :3]).save(held, "JPEG", quality=80)
            self._picture = ((self.revision, self.c.time), held.getvalue())
        return self._picture[1]

    def mapping(self):
        """What each axis and button of the device means now, for the screen to show."""
        return describe(self.mouse.table)

    def state(self):
        """How the desk stands, for the operator's screen."""
        c, p, mouse = self.c, self.c.backend, self.mouse
        # The controller keeps its poses in the scene frame; the screen draws in the world frame, in which the scene stands where its host does.
        host = c.physics.host_pose()
        age = self._clock() - self._heard_at
        refusal = next((event for event in reversed(c.events[-200:]) if event["kind"] == "intent" and not event["accepted"]), None)
        aligned = c.alignment()
        pace = PACES[mouse.pace]
        return {
            "schema": SCHEMA, "time_s": float(c.time), "phase": c.phase, "message": c.message, "support": c.support, "free_end": c.free_end,
            "attached": dict(c.attached), "anchor_ids": dict(c.anchor_ids), "clamp": p.clamps,
            "q_rad": p.q.tolist(), "qd_rad_s": p.qvel.tolist(), "actuator_torque_nm": p.torque.tolist(),
            "poses": twin.poses(c.physics).round(6).tolist(), "target_world": (host @ c.target).tolist(), "tcp_world": (host @ p.tcp(c.free_end)).tolist(),
            "setting": {"revision": self.revision, **self.told, "scene_id": c.scene.id, "target_anchor": self.target, "instruction": self.instruction},
            "docked": self.docked,
            "refused": None if refusal is None else {"reason": refusal["reason"], "intent": refusal["intent"], "source": refusal["source"], "count": 1 + refusal.get("repeats", 0),
                                                     "time_s": refusal.get("until_s", refusal["sim_time_s"]), "current": not (c.last_intent or {}).get("accepted", True)},
            "assist": {"on": bool(c.assist_on), "anchor": c.assist_anchor,
                       "alignment": None if aligned is None else {key: aligned[key] for key in ("across_m", "height_m", "angle_deg", "on_line")}},
            "takeover": bool(c.takeover),
            "device": {"kind": self.kind, "connected": bool(age <= SILENT_S), "age_s": None if not np.isfinite(age) else float(age), "heard": self.heard,
                       "frame": mouse.frame if mouse.frame in mouse.frames(self._view) else "scene", "frames": {name: FRAMES[name] for name in mouse.frames(self._view)},
                       "pace": mouse.pace, "paces": list(PACES), "speed_m_s": mouse.table["speed_m_s"] * pace, "turn_deg_s": mouse.table["turn_deg_s"] * pace},
            "recording": None if self.recorder is None else {"episode": (self.recorder._final or self.recorder.path).name, "samples": self.recorder.count, "seconds": float(c.time - self._began)},
            "last_episode": self.last_episode,
        }

    @property
    def instruction(self):
        from .demonstrations import INSTRUCTIONS

        return INSTRUCTIONS[self.told["support"]]

    def close(self):
        """Leave the desk: an episode still being recorded is thrown away, since nobody said how it ended."""
        if self.recorder is not None:
            self.recorder.abandon()
            self.recorder, self._sample = None, None
        if self.view is not None:
            self.view.close()
            self.view = None
        shutil.rmtree(self.kept, ignore_errors=True)
        try:
            self.kept.parent.rmdir()
        except OSError:
            pass
