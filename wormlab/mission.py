"""The two ends of a mission and the link between them, run together to rehearse it.

On board is the controller with whatever it is carrying out, exactly as on the
bench, and beside it something that packs its state into frames and hands them
to the link: once a second when the robot cruises or rests, five times while it
is in contact or changing its support. On the ground there is nothing of the
robot but the bytes that came down. The ground stands a model of its own where
the newest frame says the robot was, and knows how old that frame is.

What the ground sends up is not motion but a plan (``wormlab.uplink_plan/1``):
a task, the state the robot has to be in for it to begin, and a budget of time.
On board it is begun only if the robot is in that state, since a plan may
arrive late or twice; where the task has a gate the robot stops and waits to be
approved; and how the plan fares comes down as reports
(``wormlab.downlink_report/1``), ahead of everything else.

When the robot stops and holds, it sends down a snapshot of the moment
(``wormlab.fault_snapshot/1``): what its two cameras saw, and the last five
seconds of its joints, forces and lag, in no more than 50 kB. Until then no
picture is taken: the seconds are kept as numbers only.

Nothing crosses between the two except through the link, so what a console
shows here is what it would show of a robot in orbit, late and with gaps.
``wormlab.cli._ops.rehearse`` stands a rehearsal up as a local service a console can be the face of.
"""
from __future__ import annotations

import base64
from collections import deque
from dataclasses import replace
import io
import json
import struct

import numpy as np

from . import telemetry, twin
from .backend.replay import stand
from .exporting import ee_lag_local
from .controller import Controller
from .intent import Refused, Resume, Stop
from .link import ALARM, PRESETS, SNAPSHOT as LATER, STATE, LinkEmulator
from .scene import Physics
from .skills import Runner
from .tasks import REPEAT_MOST, Task

SCHEMA = "wormlab.rehearsal/1"
PLAN = "wormlab.uplink_plan/1"
#: How many of the plans it sent, and of its trials of plans, the ground keeps.
PLANS_KEPT = 8
REPORT = "wormlab.downlink_report/1"
SNAPSHOT = "wormlab.fault_snapshot/1"
#: A snapshot keeps this many samples, taken this often, and is no larger than this.
KEPT, KEPT_HZ, MOST_BYTES = 50, 10., 50_000
#: What each kept sample holds, in order, and how many numbers of each.
MECHANICS = (("time_s", 1), ("q_rad", 7), ("qd_rad_s", 7), ("actuator_torque_nm", 7), ("ee_wrench_local", 6), ("ee_lag_local", 6), ("clamp_torque_nm", 2))
#: How long the robot goes on trying to come out of a hold it was told to leave, s: a lock stopped half closed has to open first.
REGAIN_S = 60.
#: How far a joint may be from where a plan expects it, rad, unless the plan says.
Q_TOLERANCE_RAD = .015
#: Frames sent down per second: while cruising or at rest, and while in contact or changing support.
CRUISE_HZ, CONTACT_HZ = 1., 5.


class Differs(Refused):
    """The robot is not in the state a plan was made for. ``differs`` lists what is not as expected: {"what", "wanted", "found"}."""

    def __init__(self, where, differs):
        super().__init__(where + "：" + "；".join(f"{item['what']} 应为 {item['wanted']}，实为 {item['found']}" for item in differs))
        self.differs = differs


def differing(state, wanted):
    """What of a state is not as a plan's precondition has it. A state is an observation or a frame's worth of one; what it does not hold is not judged."""
    found = [{"what": key, "wanted": wanted[key], "found": state[key]} for key in ("scene_id", "revision", "support", "anchor_ids", "tools")
             if key in wanted and key in state and state[key] != wanted[key]]
    if "q_rad" in wanted and state.get("q_rad") is not None:
        off = float(np.max(np.abs(np.asarray(state["q_rad"], dtype=float) - np.asarray(wanted["q_rad"], dtype=float))))
        if off > float(wanted.get("q_tol_rad", Q_TOLERANCE_RAD)):
            found.append({"what": "q_rad", "wanted": [round(float(q), 4) for q in wanted["q_rad"]], "found": [round(float(q), 4) for q in state["q_rad"]]})
    return found


def expects(state):
    """The precondition a plan made from this state carries: what the robot has to be in for the plan to begin."""
    return {key: state[key] for key in ("scene_id", "revision", "support", "anchor_ids", "tools", "q_rad") if state.get(key) is not None}


def ends_on(steps):
    """The anchor a round of steps leaves the support on, by what the steps say outright: None if none of them moves the support, False if one may and does not say where."""
    at = None
    for step in steps:
        params = step.get("params") or {}
        if step["skill"] == "dock":
            at = params.get("anchor")
        elif step["skill"] == "walk" and "beside" not in params:
            at = params.get("to") or (list(params.get("route") or []) or [None])[-1]
        elif step["skill"] == "task" or set(params) & {"anchor", "to", "route", "beside"}:
            return False
    return at


def check_plan(plan):
    """A plan checked for form. Returns the task it asks for; refused, with the reason, if it is not a plan.

    ``repeat`` asks for the steps to be gone through that many times in one go. Each round has to end where it began; where the steps say
    outright that one does not, the plan is refused here, and otherwise the task itself stops before a round that would not begin where the first did.
    """
    if not isinstance(plan, dict) or plan.get("schema") != PLAN:
        raise Refused("不是 " + PLAN)
    unknown = set(plan) - {"schema", "plan_id", "issued_utc", "precondition", "preview_digest", "steps", "budget_s", "on_abort", "repeat"}
    if unknown:
        raise Refused("指令包含无法识别的字段：" + "、".join(sorted(unknown)))
    if not isinstance(plan.get("plan_id"), str) or not plan["plan_id"]:
        raise Refused("指令包须有编号 plan_id")
    if not isinstance(plan.get("precondition", {}), dict):
        raise Refused("指令包的前置状态须为键值表")
    budget = plan.get("budget_s")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, float)) or not 0 < budget <= 86400):
        raise Refused("指令包的时间预算须为 0 到 86400 秒之间的数")
    if plan.get("on_abort", "SAFE_HOLD") != "SAFE_HOLD":
        raise Refused("中止后的处置只能是 SAFE_HOLD：刹停并保持")
    repeat = plan.get("repeat", 1)
    if isinstance(repeat, bool) or not isinstance(repeat, int) or not 1 <= repeat <= REPEAT_MOST:
        raise Refused(f"指令包的循环轮数 repeat 须为 1 到 {REPEAT_MOST} 之间的整数")
    task = Task(name=plan["plan_id"], steps=plan.get("steps") or [], repeat=repeat)
    if not task.steps:
        raise Refused("指令包没有步骤")
    wanted = plan.get("precondition", {})
    began = (wanted.get("anchor_ids") or {}).get(wanted.get("support")) if isinstance(wanted.get("anchor_ids"), dict) else None
    ends = ends_on(task.steps) if repeat > 1 and began else None
    if ends and ends != began:
        raise Refused(f"循环执行要求每轮结束时支撑端回到起始锚点 {began}，而这组步骤最后停在 {ends}，接不上下一轮")
    return task


class Onboard:
    """The end in orbit: a controller, the task it carries out if it has one, and the frames of its state handed to the link."""

    def __init__(self, controller, link, task=None):
        self.c, self.link = controller, link
        self.names = telemetry.names(controller.scene)
        # A robot that rests is not stepped, and one never stepped has no joint torques to report but what the model reads before it is commanded: the limits. One control period, and it holds.
        if controller.time == 0.:
            controller.step(controller.CONTROL_STEPS)
        # Time that went by with the robot at rest and the simulation not stepped.
        self.rested = 0.
        self.sequence, self._due = 0, 0.
        # The plan in hand: its number and when its time is up. The numbers of plans already heard, so that one heard twice is begun once.
        self.runner, self.plan, self.heard, self._told = None, None, set(), None
        # Told to leave a hold: until when it goes on trying, when it tries next, and why it could not yet.
        self._regain = None
        # The last seconds as numbers, for the snapshot sent down when the robot stops and holds. The view its pictures are taken with is made when first needed.
        self.kept, self._keep_at, self._held, self.view = deque(maxlen=KEPT), 0., controller.phase == "HELD", None
        # Whether the robot was ever left with no end locked to anything: the one thing that must never happen.
        self.adrift = False
        if task is not None:
            self._begin("onboard", task, None)

    @property
    def now(self):
        return self.c.time + self.rested

    @property
    def resting(self):
        """Nothing is under way: time can go by without the simulation being stepped. A lock still closing or opening is under way, though the arm holds."""
        still = all(lock["state"] not in ("clamping", "releasing") for lock in self.c.backend.clamps.values())
        return (self.runner is None or not self.runner.active or self.runner.gate is not None) and self.c.phase in ("IDLE", "HELD") and still and self._regain is None

    def _recover(self):
        """Go on trying to leave a hold the ground said to leave. The first asking sets a lock stopped half closed to opening; once it is open the robot is free."""
        if self._regain is None:
            return
        until, again, why = self._regain
        if self.c.phase != "HELD":
            self._regain = None
            self._tell(None, "resumed")
        elif self.now > until:
            self._regain = None
            self._tell(None, "refused", why)
        elif self.now >= again:
            verdict = self.c.submit(Resume("ground"))
            self._regain = (until, self.now + 1., verdict.reason or why)

    def _keep(self):
        """Keep a sample of the mechanics if one is due, and send a snapshot down at the moment the robot comes to be stopped and holding."""
        c = self.c
        if self.now + 1e-9 >= self._keep_at:
            row = c.snapshot()
            wrench = row["ee_wrench_local"][row["free_end"]] or [np.nan] * 6
            self.kept.append(np.r_[self.now, row["q_rad"], row["qd_rad_s"], row["actuator_torque_nm"], wrench, ee_lag_local(row), [row["clamp"][end]["torque_nm"] for end in "AB"]].astype("<f4"))
            self._keep_at = self.now + 1. / KEPT_HZ
        self.adrift = self.adrift or not c.attached[c.support]
        held, was = c.phase == "HELD", self._held
        self._held = held
        if held and not was:
            self.link.downlink(self.now, self.snapshot(), "snapshot", LATER)

    def pictures(self):
        """What the free end's camera and a camera looking on see now, as RGB arrays; none where no picture can be taken."""
        try:
            if self.view is None:
                from .rendering import View

                self.view = View(self.c.physics, 480, 320)
            return {"end": self.view.render_first_person(self.c.free_end), "overview": self.view.render()}
        except Exception:
            return {}

    def close(self):
        """Let go of the view the pictures were taken with, on the thread that made it."""
        if self.view is not None:
            self.view.close()
            self.view = None

    def snapshot(self):
        """The moment as it goes down: a header saying what follows, the kept samples, and the pictures packed small enough for the whole to fit."""
        from PIL import Image

        c, mechanics, seen = self.c, np.asarray(self.kept, dtype="<f4").tobytes(), self.pictures()
        for quality in (72, 60, 48, 36, 24, 14):
            packed = {}
            for name, picture in seen.items():
                held = io.BytesIO()
                Image.fromarray(np.asarray(picture)[..., :3]).save(held, "JPEG", quality=quality)
                packed[name] = held.getvalue()
            if len(mechanics) + sum(map(len, packed.values())) + 800 <= MOST_BYTES:
                break
        # What the shadow found, when it is the shadow that stopped the arm: the hold comes a moment after, once the arm has been taken back.
        tripped = next((event for event in reversed(c.events[-40:]) if event["kind"] == "shadow_tripped" and c.time - event["sim_time_s"] < 5.), {})
        head = {"schema": SNAPSHOT, "time_s": self.now, "reason": c.message, "support": c.support, "free_end": c.free_end, "anchor_ids": dict(c.anchor_ids),
                "residual_nm": tripped.get("residual_nm"), "tripped_by": tripped.get("by"), "residuals": tripped.get("residuals"), "measured": tripped.get("measured"),
                "plan_id": self.plan["plan_id"] if self.plan else None, "rate_hz": KEPT_HZ, "columns": [list(item) for item in MECHANICS],
                "mechanics": {"dtype": "<f4", "samples": len(self.kept), "bytes": len(mechanics)},
                "pictures": [{"name": name, "format": "jpeg", "bytes": len(data), "width": int(np.shape(seen[name])[1]), "height": int(np.shape(seen[name])[0])} for name, data in packed.items()]}
        told = json.dumps(head, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return struct.pack("<I", len(told)) + told + mechanics + b"".join(packed.values())

    def _begin(self, plan_id, task, budget_s):
        runner = Runner(self.c, task)
        runner.start()
        self.runner, self.plan = runner, {"plan_id": plan_id, "until": None if budget_s is None else self.now + float(budget_s)}
        self._follow()

    def _tell(self, plan_id, status, reason=None, **more):
        """Send down how a plan stands. It goes ahead of everything else."""
        report = {"schema": REPORT, "time_s": self.now, "plan_id": plan_id, "status": status, "reason": reason, "step": None, "steps": None, "skill": None, "gate": None, "cycle": None, "cycles": None, "differs": None, **more}
        self.link.downlink(self.now, json.dumps(report, ensure_ascii=False).encode("utf-8"), "report", ALARM)

    def _follow(self):
        """Report the plan in hand whenever where it stands has changed, and hold the robot if its time is up or it has failed."""
        runner, plan = self.runner, self.plan
        if plan is None:
            return
        if runner.active and plan["until"] is not None and self.now > plan["until"]:
            runner.fail("剧本超出时间预算")
        task = runner.skill
        # A plan gone through for rounds says which round it is in, from 0, beside which step of it.
        at = {"step": min(task.index, len(task.steps) - 1), "steps": len(task.steps), "skill": task.steps[min(task.index, len(task.steps) - 1)]["skill"], "gate": runner.gate,
              "cycle": min(task.cycle, task.repeat - 1), "cycles": task.repeat}
        status = "gate" if runner.gate else "running" if runner.active else "completed" if runner.failure is None else "failed"
        if (status, at["cycle"], at["step"], runner.gate and runner.gate["name"]) != self._told:
            self._told = (status, at["cycle"], at["step"], runner.gate and runner.gate["name"])
            self._tell(plan["plan_id"], status, runner.failure, **at)
        if not runner.active:
            if runner.failure is not None and self.c.phase not in ("HELD",):
                # A plan given up leaves the robot stopped and holding, whatever it was doing.
                self.c.submit(Stop("onboard", "剧本中止：" + runner.failure))
            self.plan = None

    def hear(self):
        """Take what has come up the link: a plan, the approval of a gate, or the order to stop."""
        for _, kind, payload in self.link.arrived(self.now, "up"):
            sent = json.loads(payload.decode("utf-8"))
            if kind == "stop":
                self.c.submit(Stop("ground", sent.get("reason") or "地面要求停止"))
            elif kind == "resume":
                self._regain = (self.now + REGAIN_S, self.now, None)
            elif kind == "approve":
                try:
                    if self.runner is None:
                        raise Refused("没有正在执行的剧本")
                    self.runner.approve(sent.get("gate"))
                except Refused as refusal:
                    self._tell(self.plan["plan_id"] if self.plan else None, "refused", str(refusal), gate_asked=sent.get("gate"))
            elif kind == "plan" and sent.get("plan_id") not in self.heard:
                self.heard.add(sent.get("plan_id"))
                try:
                    task = check_plan(sent)
                    if self.plan is not None:
                        raise Refused(f"星上正在执行剧本 {self.plan['plan_id']}")
                    differs = differing(self.c.snapshot(), sent.get("precondition", {}))
                    if differs:
                        raise Differs("前置状态不符", differs)
                    self._begin(sent["plan_id"], task, sent.get("budget_s"))
                except Refused as refusal:
                    self._tell(sent.get("plan_id"), "refused", str(refusal), differs=getattr(refusal, "differs", None))

    def report(self):
        """Hand the link a frame of the state, if one is due."""
        if self.now + 1e-9 < self._due:
            return
        c, last = self.c, self.c.last_intent
        # What an observation does not hold: the room the arm has, how many times running its last request was turned down, and how the policy in hand last answered.
        asked = next((skill.report for skill in reversed(self.runner.skills) if isinstance(getattr(skill, "report", None), dict)), None) if self.runner is not None else None
        frame = telemetry.pack({**c.snapshot(), "sim_time_s": self.now}, self.names, self.sequence,
                               clearance_m=c._checker().spare(c.backend.q)[0] + c._checker().clearance_m,
                               refused=0 if last is None or last["accepted"] or c._noted is None else 1 + c._noted.get("repeats", 0),
                               policy=None if not asked or not asked.get("latency_s") else {"chunk": asked.get("chunk"), "latency_s": asked["latency_s"][-1]})
        self.link.downlink(self.now, frame, "state", STATE, fresh=True)
        self.sequence += 1
        self._due = self.now + 1. / (CONTACT_HZ if self.c.phase in ("JOGGING", "TRANSFER") else CRUISE_HZ)

    def step(self):
        """One stretch of the controller's time, with the task driven as a batch run drives it."""
        self.hear()
        if self.runner is not None and self.runner.active and not self.runner.waiting:
            once = iter((False, True))
            self.runner.run(self.c.CONTROL_STEPS, until=lambda: next(once))
        else:
            self.c.step(self.c.CONTROL_STEPS)
        self._recover()
        self._follow()
        self._keep()
        self.report()

    def rest(self, seconds):
        """Let time go by with the robot at rest. Frames still go down, each at its time."""
        until = self.now + seconds
        while self._due <= until:
            self.rested += max(0., self._due - self.now)
            self.report()
        self.rested += until - self.now
        self.hear()
        self._follow()
        self._keep()


def open_snapshot(payload):
    """A snapshot as it came down, taken apart: its header, the kept samples as rows of numbers, and each picture's bytes by name."""
    (size,) = struct.unpack_from("<I", payload)
    head = json.loads(payload[4:4 + size].decode("utf-8"))
    at = 4 + size
    width = sum(count for _, count in head["columns"])
    rows = np.frombuffer(payload, dtype=head["mechanics"]["dtype"], count=head["mechanics"]["samples"] * width, offset=at).reshape(-1, width)
    at += head["mechanics"]["bytes"]
    pictures = {}
    for picture in head["pictures"]:
        pictures[picture["name"]] = payload[at:at + picture["bytes"]]
        at += picture["bytes"]
    if at != len(payload):
        raise ValueError("快照长度与其头部所述不符")
    return head, rows, pictures


class Ground:
    """The end on the ground: a model stood where the newest frame says the robot was. It is given the scene and the robot's configuration, as a control room has them, and after that only what the link brings."""

    def __init__(self, config, scene, link):
        self.physics, self.scene, self.link, self.config = Physics(config, scene), scene, link, config
        self.names = telemetry.names(scene)
        self._released = {end: np.deg2rad(config.anchor_axes[end]["release_deg"]) for end in "AB"}
        self.frame, self.received, self.damaged = None, 0, 0
        # How the plan last reported on stands, and the reports before it, newest last.
        self.plan, self.reports = None, []
        # The newest snapshot of the robot stopped and holding, as it came down, and when it came.
        self.snapshot, self.snapshot_at = None, None
        # What the ground itself made: the steps of the plans it sent up and the newest trials of plans, by the plan's name. A console draws the way a plan was tried beside the way it goes.
        self.sent, self.tried = {}, {}

    def receive(self, now):
        for when, kind, payload in self.link.arrived(now, "down"):
            if kind == "report":
                self.reports = (self.reports + [json.loads(payload.decode("utf-8"))])[-20:]
                self.plan = max(self.reports, key=lambda report: report["time_s"])
            if kind == "snapshot":
                self.snapshot, self.snapshot_at = payload, float(when)
            if kind != "state":
                continue
            try:
                frame = telemetry.unpack(payload, self.names)
            except ValueError:
                self.damaged += 1
                continue
            self.received += 1
            # Frames of the past, sent down after the newest, are kept count of and do not put the model back.
            if self.frame is None or frame["sim_time_s"] >= self.frame["sim_time_s"]:
                self.frame = frame
                self._stand(frame)

    def _stand(self, frame):
        support, physics = frame["support"], self.physics
        if frame["anchor_ids"][support] is None:
            return
        turned = frame["host"]["rotation_vector_rad"]
        angle = 0. if turned is None else float(np.linalg.norm(turned))
        facing = [1., 0., 0., 0.] if angle < 1e-12 else [np.cos(angle / 2), *(np.sin(angle / 2) * np.asarray(turned) / angle)]
        # A frame says which anchor the supporting end is on, not where that end was measured: the model stands on the anchor as the scene has it.
        stand(physics, self.scene, {
            "host": {"position_m": physics.data.qpos[physics.host_qadr:physics.host_qadr + 3].copy(), "quaternion_wxyz": facing},
            "support": support, "q_rad": frame["q_rad"], f"tcp_{support}_world": self.scene.anchor(frame["anchor_ids"][support]).mate(support),
            "attached": frame["attached"], "anchor_ids": frame["anchor_ids"],
            "clamp": {end: {"angle_rad": self._released[end] + lock["travel_rad"]} for end, lock in frame["clamp"].items() if lock["travel_rad"] is not None},
            "command_q_rad": frame["q_rad"], "command_qd_rad_s": frame["qd_rad_s"],
        })

    def seen(self, now):
        """What the ground has of the robot now: the newest frame as an observation's worth, how old it is, where every body of the model stands by it, and how the link stands."""
        return {"schema": SCHEMA, "now_s": float(now), "link": self.link.status(now), "frame": self.frame,
                "age_s": None if self.frame is None else float(now - self.frame["sim_time_s"]),
                "poses": twin.poses(self.physics).round(6).tolist(), "received": self.received, "damaged": self.damaged,
                "plan": self.plan, "reports": self.reports, "expects": None if self.frame is None else expects(self.frame),
                # The steps of the plan reported on, where the ground sent it; and whether it has the trial of it still.
                "steps": None if self.plan is None else self.sent.get(self.plan["plan_id"]), "tried": None if self.plan is None else self.plan["plan_id"] in self.tried,
                "snapshot": None if self.snapshot is None else {"received_s": self.snapshot_at, "bytes": len(self.snapshot), **{key: open_snapshot(self.snapshot)[0][key] for key in ("time_s", "reason", "plan_id")}}}

    def snapshot_seen(self):
        """The newest snapshot for a console: its header, its samples as rows under ``mechanics.rows``, and its pictures as base64 under ``pictures[].base64``. None when none has come."""
        if self.snapshot is None:
            return None
        head, rows, pictures = open_snapshot(self.snapshot)
        return {**head, "received_s": self.snapshot_at, "bytes": len(self.snapshot), "mechanics": {**head["mechanics"], "rows": [[None if not np.isfinite(value) else float(value) for value in row] for row in rows]},
                "pictures": [{**picture, "base64": base64.b64encode(pictures[picture["name"]]).decode("ascii")} for picture in head["pictures"]]}

    def refinement(self, anchor, centre_px, along_px):
        """How far an anchor stands from where the scene has it, worked out from two points a person marks on the end camera's picture in the newest snapshot: the anchor's true centre, and a point along its X axis from there.

        The picture gives the offset across and the turn about the docking axis; how far off the anchor is along that axis it does not, and
        the scene's distance is taken. Returns the six numbers ``apply_refinement`` takes, in the anchor's own frame, and their size.
        """
        from .kinematics import inverse
        from .so3 import rotvec
        from .viewing import camera_pose

        if self.snapshot is None:
            raise Refused("还没有收到驻留快照")
        head, rows, _ = open_snapshot(self.snapshot)
        seen = next((picture for picture in head["pictures"] if picture["name"] == "end"), None)
        if seen is None:
            raise Refused("这份快照里没有末端相机的画面")
        support, end = head["support"], head["free_end"]
        tip = self.physics.kin.free_pose(rows[-1][1:8].astype(float), support, self.scene.anchor(head["anchor_ids"][support]).mate(support))
        drawn = inverse(camera_pose(self.config, end, tip)) @ self.scene.anchor(anchor).pose
        depth = float(drawn[2, 3])
        if depth <= 0:
            raise Refused("这个锚点不在末端相机前方")
        focal = .5 * seen["height"] / np.tan(np.deg2rad(float(self.config.raw.get("camera_mount", {}).get("fovy_deg", 120))) / 2)
        middle = np.array([seen["width"], seen["height"]], dtype=float) / 2
        centre, along = np.asarray(centre_px, dtype=float), np.asarray(along_px, dtype=float)
        if centre.shape != (2,) or along.shape != (2,) or np.linalg.norm(along - centre) < 3:
            raise Refused("须给出两个像素点，且相距至少 3 个像素")
        # The marked centre, at the scene's distance; and the anchor turned about the line of sight until its X axis points the way that was marked.
        truly = drawn.copy()
        truly[:2, 3] = (centre - middle) * depth / focal
        wanted, has = along - centre, drawn[:2, 0]
        turn = np.arctan2(wanted[1], wanted[0]) - np.arctan2(has[1], has[0])
        about = np.array([[np.cos(turn), -np.sin(turn), 0.], [np.sin(turn), np.cos(turn), 0.], [0., 0., 1.]])
        truly[:3, :3] = about @ drawn[:3, :3]
        off = inverse(drawn) @ truly
        delta = np.r_[off[:3, 3], rotvec(off[:3, :3])]
        return {"anchor": anchor, "delta": [round(float(value), 6) for value in delta], "shift_mm": round(float(np.linalg.norm(delta[:3])) * 1000, 2),
                "turn_deg": round(float(np.rad2deg(np.linalg.norm(delta[3:]))), 2), "depth_mm": round(depth * 1000, 1), "mm_per_px": round(depth / focal * 1000, 3)}

    def preview(self, plan):
        """Try a plan out here before sending it: carried out in a simulation of the ground's own from the state the robot was last seen in, and measured (``wormlab.preview``)."""
        from .preview import rehearse

        task = check_plan(plan)
        if self.frame is None:
            raise Refused("还没有收到遥测帧，不知道从什么状态预演")
        differs = differing(self.frame, plan.get("precondition", {}))
        if differs:
            raise Differs("前置状态与地面所见不符", differs)
        tried = rehearse(self.config, self.scene, self.frame, plan["plan_id"], task, plan.get("budget_s"))
        self.tried = {**{name: kept for name, kept in list(self.tried.items())[-(PLANS_KEPT - 1):] if name != plan["plan_id"]}, plan["plan_id"]: tried}
        return tried

    def uplink(self, now, plan):
        """Send a plan up. Refused if it is not a plan, if the robot as the ground last saw it is not in the state the plan is for, or if there is no contact. Returns what was sent and when it should arrive."""
        check_plan(plan)
        differs = [] if self.frame is None else differing(self.frame, plan.get("precondition", {}))
        if differs:
            raise Differs("前置状态与地面所见不符", differs)
        self.sent = {**dict(list(self.sent.items())[-(PLANS_KEPT - 1):]), plan["plan_id"]: plan["steps"]}
        return self._up(now, plan, "plan", plan_id=plan["plan_id"])

    def _up(self, now, sent, kind, **said):
        payload = json.dumps(sent, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        arrives = self.link.uplink(now, payload, kind)
        # Whether the link loses it is not for the ground to know: it is told when the message should arrive.
        return {"sent": kind, "bytes": len(payload), "arrives_s": float(now + self.link.link.up_s if arrives is None else arrives), **said}

    def approve(self, now, gate):
        return self._up(now, {"gate": gate}, "approve", gate=gate)

    def stop(self, now, reason=None):
        return self._up(now, {"reason": reason}, "stop")

    def resume(self, now):
        return self._up(now, {}, "resume")


class Rehearsal:
    """A mission rehearsed: the robot on board, the ground, and a link of a chosen kind between them, on one clock."""

    def __init__(self, config, scene, link="LOCAL_BENCH", task=None, seed=0, hidden=()):
        """``hidden`` are obstacles that stand in the robot's world and in nobody's scene: neither the robot's nor the ground's."""
        self.config, self.scene, self.seed, self.space = config, scene, seed, None
        self.restart(link, task, hidden)

    def restart(self, link=None, task=None, hidden=()):
        """Begin again from the scene's first state, on the same kind of link unless another is named."""
        from .backend import SimBackend
        from .scenarios import SceneSpec
        from .shadow import Shadow

        if self.space is not None:
            self.space.close()
            link = link or self.link.link.name
        world = self.scene.to_dict()
        world["obstacles"] = list(world.get("obstacles", [])) + list(hidden)
        # The world the robot is in is a scene of its own: it may hold what the drawing does not, and come to differ from it by a fault put in.
        controller = Controller(config=self.config, scene=self.scene, backend=SimBackend(self.config, SceneSpec.from_dict(world)))
        # The robot watches its joints against the scene it was given, which is how it comes to know of what the scene does not show.
        controller.watch_shadow(Shadow(self.config, controller.scene))
        self.link = LinkEmulator(link, self.seed)
        self.space = Onboard(controller, self.link, task)
        # The ground has the scene as it was drawn, a copy of its own: what is corrected on board it learns of only by what comes down.
        self.ground = Ground(self.config, self.scene.clone(), self.link)
        # What whoever is at the console did, and when: a drill is judged by it.
        self.log, self.drill = [], None

    @property
    def now(self):
        return self.space.now

    def advance(self, seconds):
        """Let this much time go by at both ends. While the robot rests the simulation is not stepped, so a gap of hours passes at once."""
        until = self.now + float(seconds)
        while self.now < until - 1e-9:
            arrives = self.link.next_arrival("up")
            if self.space.resting and (arrives is None or arrives > self.now + 1e-9):
                # At rest time is passed over, but no further than to when something sent up arrives.
                self.space.rest(min(until, until if arrives is None else arrives) - self.now)
            else:
                self.space.step()
        self.ground.receive(self.now)

    def to_contact(self):
        """Go on to when contact is next regained; nothing happens while there is contact."""
        if not self.link.in_contact(self.now):
            # A hair past the moment, so that stepping the simulation up to it cannot stop just short.
            self.advance(self.link.until_change(self.now) + 1e-6)

    def relink(self, preset):
        """Change the kind of link, a contact beginning now. What was on its way or waiting on the old link is gone with it."""
        if preset not in PRESETS:
            raise Refused("没有这个链路预设：" + str(preset))
        self.link = self.space.link = self.ground.link = LinkEmulator(preset, self.seed, epoch_s=self.now)

    def state(self):
        self.ground.receive(self.now)
        return self.ground.seen(self.now)

    def fault(self, kind, **how):
        """Put a fault in, for a drill: ``loss`` of a ``share`` of messages; a ``blackout`` beginning ``in_s`` from now, earlier than the pass would end;
        the tag detector ``blind`` (``on`` true or false); a ``clamp`` that finds nothing to bear on at an ``anchor``; or an ``offset`` of an
        ``anchor`` from where it was drawn, by ``shift_m`` in the scene frame, as heat moves one: the drawing stays as it was."""
        if kind == "loss":
            if not 0 <= float(how["share"]) <= .5:
                raise Refused("丢包比例须在 0 到 0.5 之间")
            self.link.link = replace(self.link.link, loss=float(how["share"]))
        elif kind == "blackout":
            link = self.link.link
            if not link.gap_s:
                raise Refused(f"链路 {link.name} 没有通联间隔，不能提前断联")
            if not self.link.in_contact(self.now) or not 0 <= float(how["in_s"]) <= self.link.until_change(self.now):
                raise Refused("只能在通联中把断联提前到本次通联结束之前")
            self.link.epoch = self.now + float(how["in_s"]) - link.contact_s
        elif kind == "blind":
            mount = self.space.c.config.raw.setdefault("camera_mount", {})
            mount["fiducial"] = {**mount.get("fiducial", {}), "lost": 1. if how.get("on", True) else 0.}
        elif kind == "clamp":
            scene = self.space.c.backend.physics.scene
            scene.anchor(how["anchor"])
            scene.faults.append({"kind": "anchor_failed", "anchor": how["anchor"], "after_s": 0.})
        elif kind == "offset":
            c = self.space.c
            station = c.backend.physics.scene.anchor(how["anchor"])
            shift = np.asarray(how["shift_m"], dtype=float)
            if shift.shape != (3,) or not np.isfinite(shift).all() or np.linalg.norm(shift) > .02:
                raise Refused("锚点偏移须为三个分量，总量不超过 20 mm")
            if any(held and c.anchor_ids[end] == station.id for end, held in c.attached.items()):
                raise Refused("不能偏移正被机器人锁住的锚点")
            station.pose[:3, 3] += shift
            c.backend.physics.sync_anchors([c.anchor_ids[end] for end, held in c.attached.items() if held])
            how = {"anchor": station.id, "shift_m": shift.tolist()}
        else:
            raise Refused("没有这种故障：" + str(kind))
        return {"kind": kind, **how}

    def _note(self, action, **what):
        self.log.append({"time_s": self.now, "action": action, "contact": bool(self.link.in_contact(self.now)),
                         "until_change_s": float(self.link.until_change(self.now)) if self.link.link.gap_s else None, **what})

    def preview(self, plan):
        tried = self.ground.preview(plan)
        self._note("preview", plan_id=plan.get("plan_id"), steps=plan.get("steps"), repeat=plan.get("repeat", 1), ok=tried["ok"])
        return tried

    def uplink(self, plan):
        sent = self.ground.uplink(self.now, plan)
        self._note("uplink", plan_id=plan.get("plan_id"), steps=plan.get("steps"), repeat=plan.get("repeat", 1))
        return sent

    def approve(self, gate):
        self._note("approve", gate=gate)
        return self.ground.approve(self.now, gate)

    def stop(self, reason=None):
        self._note("stop")
        return self.ground.stop(self.now, reason)

    def resume(self):
        self._note("resume")
        return self.ground.resume(self.now)

    def refinement(self, anchor, centre_px, along_px):
        found = self.ground.refinement(anchor, centre_px, along_px)
        self._note("refine", anchor=anchor)
        return found
