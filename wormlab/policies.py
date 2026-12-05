"""Stand-ins and privileged funnel teachers for ``wormlab.policy/3``.

None of these scripts has learnt anything:
- ``servo`` steers the free end in its invariant outward docking frame using
  privileged target relative pose, hovering until aligned and then descending;
- ``teacher`` sweeps a smooth 3D funnel recovery curve from perturbed initial
  offsets directly onto the docking axis with 6D compliance active, producing
  corrective demonstration trajectories whose dynamics match policy execution;
- ``wary`` is the teacher made to ask for a hold when it cannot read the
  target's tag;
- ``replay`` plays back the recorded local actions of an episode in order.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .exporting import _fallback_local_delta
from .observation import ACTION_HZ
from .policy import Policy, local


def _pose_from_delta(delta):
    delta = np.asarray(delta, dtype=float)
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_rotvec(delta[3:]).as_matrix()
    mat[:3, 3] = delta[:3]
    return mat


def _step_towards(cmd_to_m, goal_in_m, speed_m_s, turn_rad_s, dt):
    """Compute one rate-limited local pose step in the command's outward docking frame and advance ``cmd_to_m``."""
    move = cmd_to_m[:3, :3] @ goal_in_m + cmd_to_m[:3, 3]
    turn = Rotation.from_matrix(cmd_to_m[:3, :3]).as_rotvec()
    far = float(np.linalg.norm(move))
    angle = float(np.linalg.norm(turn))
    if far > speed_m_s * dt:
        move = move * (speed_m_s * dt / far)
    if angle > turn_rad_s * dt:
        turn = turn * (turn_rad_s * dt / angle)
    delta = np.r_[move, turn]
    next_cmd_to_m = np.linalg.inv(_pose_from_delta(delta)) @ cmd_to_m
    return delta, next_cmd_to_m


class Servo(Policy):
    """Privileged local-frame stand-in: aligns over the anchor in the outward docking frame, then descends and locks."""
    name = "servo"
    SPEED_M_S = .024
    SLOW_M_S = .008
    TURN_RAD_S = np.deg2rad(10)
    HOVER_M = .095
    SLOW_M = .05
    ON_AXIS_M = .0012
    FACING_RAD = np.deg2rad(.9)
    THERE_M = .0009
    THERE_RAD = np.deg2rad(.45)
    SETTLED_M = .0025
    SETTLED_RAD = np.deg2rad(1.5)
    LEAD_M = .0045
    CHUNK = 5

    def act(self, shown):
        told = shown.get("privileged")
        if told is None or "target_in_command_local" not in told:
            raise ValueError("servo 需要观测包里带目标局部相对位姿（privileged）")
        seen = shown["observation"]
        free = seen["free_end"]
        is_socket = shown.get("task", {}).get("id") == "insert_into_socket"
        # Backface workparts (plug) point along -Z of the outward docking frame, so standoff short of a socket has +Z in M.
        z_sign = 1. if is_socket else -1.
        hover_m = .032 if is_socket else self.HOVER_M
        cmd_to_m = _pose_from_delta(told["target_in_command_local"])
        act_to_m = _pose_from_delta(told["target_in_actual_local"])
        m_to_act = np.linalg.inv(act_to_m)
        reached = z_sign * float(m_to_act[2, 3])
        astray = float(np.linalg.norm(m_to_act[:2, 3]))
        askew = float(np.linalg.norm(told["target_in_actual_local"][3:]))
        actual_dist = float(np.linalg.norm(m_to_act[:3, 3]))
        dt = 1. / ACTION_HZ
        actions = []

        for step in range(self.CHUNK):
            m_to_cmd = np.linalg.inv(cmd_to_m)
            p_cmd = m_to_cmd[:3, 3]
            height = z_sign * float(p_cmd[2])
            turn_left = float(np.linalg.norm(Rotation.from_matrix(cmd_to_m[:3, :3]).as_rotvec()))
            if np.linalg.norm(p_cmd) <= self.THERE_M and turn_left <= self.THERE_RAD and actual_dist <= self.SETTLED_M and askew <= self.SETTLED_RAD:
                actions.append({"ee_delta_local": None, "clamp_wanted": {free: True}, "comply_scale": 1.3})
                break
            lined = astray <= self.ON_AXIS_M and askew <= self.FACING_RAD
            aim = 0. if lined else max(hover_m, min(height, hover_m * 1.8))
            speed = self.SLOW_M_S if height < self.SLOW_M and lined else self.SPEED_M_S
            if lined:
                # No further ahead of the end than LEAD_M, where the end is taken to have followed at the speed asked since it was seen: a chunk goes on
                # at an even pace, and an end held back by contact is not pushed more than a chunk's travel further.
                aim = max(aim, reached - self.LEAD_M - speed * dt * step)
            goal_in_m = np.array([0., 0., z_sign * aim])
            delta, cmd_to_m = _step_towards(cmd_to_m, goal_in_m, speed, self.TURN_RAD_S, dt)
            comply = 1.5 if is_socket or height < .04 else 1.
            actions.append({"ee_delta_local": delta, "clamp_wanted": {}, "comply_scale": comply})
        return actions


class FunnelTeacher(Servo):
    """Privileged corrective funnel teacher: converges diagonally through the funnel so demonstrations cover off-axis recovery down to the entry gate."""
    name = "teacher"
    ENTRY_GATE_M = .058
    SPEED_M_S = .026
    SLOW_M_S = .008
    #: No faster than the arm turns the end while it moves it at SPEED_M_S: a turn asked for faster is not done within the step, and the next chunk
    #: asks for it at once again, so that the end goes in fits.
    TURN_RAD_S = np.deg2rad(3)
    CHUNK = 4

    def act(self, shown):
        told = shown.get("privileged")
        if told is None or "target_in_command_local" not in told:
            raise ValueError("teacher 需要观测包里带目标局部相对位姿（privileged）")
        seen = shown["observation"]
        free = seen["free_end"]
        cmd_to_m = _pose_from_delta(told["target_in_command_local"])
        act_to_m = _pose_from_delta(told["target_in_actual_local"])
        m_to_act = np.linalg.inv(act_to_m)
        reached = -float(m_to_act[2, 3])
        astray = float(np.linalg.norm(m_to_act[:2, 3]))
        askew = float(np.linalg.norm(told["target_in_actual_local"][3:]))
        actual_dist = float(np.linalg.norm(m_to_act[:3, 3]))
        dt = 1. / ACTION_HZ
        actions = []

        for step in range(self.CHUNK):
            m_to_cmd = np.linalg.inv(cmd_to_m)
            p_cmd = m_to_cmd[:3, 3]
            height = -float(p_cmd[2])
            across = p_cmd[:2]
            turn_left = float(np.linalg.norm(Rotation.from_matrix(cmd_to_m[:3, :3]).as_rotvec()))
            if np.linalg.norm(p_cmd) <= self.THERE_M and turn_left <= self.THERE_RAD and actual_dist <= self.SETTLED_M and askew <= self.SETTLED_RAD:
                actions.append({"ee_delta_local": None, "clamp_wanted": {free: True}, "comply_scale": 1.3})
                break
            lined = astray <= self.ON_AXIS_M and askew <= self.FACING_RAD
            if height > self.ENTRY_GATE_M + .004 and not lined:
                # Smooth curved funnel: descend towards the entry gate while contracting lateral offset faster than height.
                next_h = max(self.ENTRY_GATE_M, height - .0022)
                shrink = max(0., (next_h - self.ENTRY_GATE_M) / max(height - self.ENTRY_GATE_M, 1e-4)) ** 1.6
                goal_in_m = np.array([across[0] * shrink, across[1] * shrink, -next_h])
                speed = self.SPEED_M_S
            elif not lined:
                goal_in_m = np.array([0., 0., -max(self.ENTRY_GATE_M, height)])
                speed = self.SPEED_M_S * .75
            else:
                speed = self.SLOW_M_S if height < self.SLOW_M else self.SPEED_M_S * .8
                # As the servo: the lead over the end grows by what the end has had time to follow within the chunk.
                aim = max(0., reached - self.LEAD_M - speed * dt * step)
                goal_in_m = np.array([0., 0., -aim])
            delta, cmd_to_m = _step_towards(cmd_to_m, goal_in_m, speed, self.TURN_RAD_S, dt)
            comply = 1.4 if height < .04 else 1.
            actions.append({"ee_delta_local": delta, "clamp_wanted": {}, "comply_scale": comply})
        return actions


class Replay(Policy):
    """Answers with the recorded local actions of an episode, one stretch after another."""
    name = "replay"
    CHUNK = 10
    from_asking = False

    def __init__(self, episode):
        rows = [json.loads(line) for line in (Path(episode) / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
        self.recorded = []
        for row in rows:
            act = row.get("action")
            if act is None:
                continue
            local_step = act["ee_delta_local"] if "ee_delta_local" in act else _fallback_local_delta(row)
            self.recorded.append({"ee_delta_local": local_step, "clamp_wanted": act["clamp_wanted"]})
        self.at = 0

    def reset(self, task):
        self.at = 0

    def suspend(self):
        at, self.at = self.at, 0
        return at

    def resume(self, state):
        self.at = state or 0

    def act(self, shown):
        free = shown["observation"]["free_end"]
        actions = []
        for taken in self.recorded[self.at:self.at + self.CHUNK]:
            actions.append({"ee_delta_local": taken["ee_delta_local"], "clamp_wanted": {free: True} if taken["clamp_wanted"][free] else {}})
        self.at += len(actions)
        return actions or [{"ee_delta_local": [0.] * 6, "clamp_wanted": {}}]


class Wary(FunnelTeacher):
    """The teacher, made to say when it cannot see what it should: every action it gives while the tag of its target goes unread, from where the tag could be read, asks to hold.

    Close in, the tag cannot be read by any detector, and that is no reason to stop; it knows where that is because it is told, as it is told
    where its target stands. It does not count how long it has been blind: whoever carries its actions out does, and holds once it has gone on
    asking. It answers one action at a time, so that what it asks always goes with the one observation it was shown. It has learnt nothing either.
    It stands in for a policy that knows when to stop, for drills and for demonstrations of stopping.
    """
    name = "wary"
    CHUNK = 1

    def act(self, shown):
        actions = super().act(shown)
        tag = shown["observation"].get("fiducial_local")
        if shown["privileged"].get("tag_in_view") and not (tag is not None and tag[6]):
            actions = [{**action, "retract_or_hold": .5} for action in actions]
        return actions


local("servo")(Servo)
local("teacher")(FunnelTeacher)
local("wary")(Wary)
