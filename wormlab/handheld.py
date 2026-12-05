"""What a device held in the hand asks of the robot, the same whichever device it is.

A gamepad and a six-axis mouse are read differently and laid out differently,
and what each stick, axis and button means is a table of data of its own. But
what they can mean is one list, and what follows from it is one piece of code:
the free end led at a velocity, the dock, the hold, the docking assist, the
take-over from a policy, the pace and the frame the hand drives in. A device
says which of these are held and how far it is pushed along and about each
axis; everything it asks for from there on is an intent submitted to the
controller, like any other source.

The frame the hand drives in is the scene's, the free end's own, or, for a
device used at a picture of the scene, that of whoever looks at the picture:
across it, into it and up it.
"""
from __future__ import annotations

import numpy as np

from .intent import EndTwist, Refused, Resume, Stop, Transfer

#: What an axis or a stick can drive: the free end along or about an axis. A leading "-" turns the direction round.
MOTIONS = ("move_x", "move_y", "move_z", "turn_x", "turn_y", "turn_z")
#: What a button can mean.
FUNCTIONS = {"dock": "对接辅助所对准的锚点；无对准目标时对接距活动端最近的锚点", "hold": "停止并保持", "resume": "解除保持", "assist": "切换对接辅助",
             "turn": "按住时左摇杆用于旋转活动端", "fine": "按住时微调", "takeover": "按住时接管策略，松开交还", "faster": "加速", "slower": "减速", "frame": "切换操控坐标系"}
#: How far from an anchor's mating pose the end may be when asked to dock to the nearest one, m.
DOCK_RANGE_M = .05
PACES = (.25, .5, 1., 1.5, 2.)
#: The frames a hand can drive in. The last only where whoever looks on says which way they look.
FRAMES = {"scene": "场景坐标", "end": "末端坐标", "view": "视角坐标"}


#: A motion in words, by whether it is reversed and whether it moves (rather than turns); each whole, so that it can be shown in another language.
MOTION_TEXTS = {(False, True): "平移 {axis}", (False, False): "转动 {axis}", (True, True): "反向 平移 {axis}", (True, False): "反向 转动 {axis}"}


def motion_text(motion):
    """A motion in words, for whoever shows a table."""
    return MOTION_TEXTS[(motion.startswith("-"), "move" in motion)].format(axis=motion[-1].upper())


def check_numbers(table, keys, what):
    for key in keys:
        value = table.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise Refused(f"{what}的 {key} 须为正数")
    if table["deadzone"] >= .95 or table["fine"] > 1:
        raise Refused(f"{what}的死区须小于 0.95，微调倍率不大于 1")


def looking(view):
    """The frame of whoever looks at a picture of the scene, as columns in the world frame: across the picture to the right, into it, and up it.

    ``view`` gives the first and the last, ``{"right": [3], "up": [3]}``; None where nobody says.
    """
    if view is None:
        return None
    try:
        right, up = (np.asarray(view[key], dtype=float) for key in ("right", "up"))
        if right.shape != (3,) or up.shape != (3,) or not np.isfinite(np.r_[right, up]).all():
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise Refused("视角须给出画面向右和向上两个三维方向")
    if np.linalg.norm(right) < 1e-6:
        raise Refused("视角的两个方向不能为零或共线")
    right = right / np.linalg.norm(right)
    up = up - (up @ right) * right
    if np.linalg.norm(up) < 1e-6:
        raise Refused("视角的两个方向不能为零或共线")
    up /= np.linalg.norm(up)
    return np.column_stack((right, np.cross(up, right), up))


class Handheld:
    """What is common to devices held in the hand: how fast, in which frame, and what the things they can mean ask of the controller."""

    #: Who asks, as the intents say it, and what the device is called where a person reads it.
    source, name = "handheld", "手持设备"

    def __init__(self, table):
        self.table = table
        # How fast, of the paces on offer; which frame the hand drives the end in.
        self.pace, self.frame = PACES.index(1.), "scene"
        self._held = set()

    @property
    def speed_m_s(self):
        """How fast the device pushed home moves the end, at the pace set."""
        return self.table["speed_m_s"] * PACES[self.pace]

    def frames(self, view=None):
        """The frames there are to drive in now."""
        return [name for name in FRAMES if name != "view" or view is not None]

    def let_go(self, c):
        """Nothing is held any more, as when the device is gone: a robot taken over with it is given back."""
        self._held = set()
        if c.takeover and c.takeover_source == self.source:
            c.set_takeover(False, self.source)

    def ask(self, c, held, linear, angular, dt, view=None):
        """Submit what one reading of the device asks for: the functions held, and how far it is pushed along and about each axis, each within -1 to 1.

        Returns the intents with their verdicts.
        """
        done = []

        def submit(intent):
            verdict = c.submit(intent)
            done.append((intent, verdict))
            return verdict

        pressed, self._held = set(held) - self._held, set(held)
        # Held, a person drives instead of the policy; let go, the policy has the robot back. It means nothing while no policy drives.
        if "takeover" in held and not c.takeover and str(c.intent_source or "").startswith("policy:"):
            c.set_takeover(True, self.source)
        elif "takeover" not in held and c.takeover and c.takeover_source == self.source:
            c.set_takeover(False, self.source)
        for function in sorted(pressed):
            if function == "hold":
                submit(Stop(self.source, self.name + "停止"))
            elif function == "resume":
                submit(Resume(self.source))
            elif function == "assist":
                c.set_assist(not c.assist_on)
            elif function == "faster":
                self.pace = min(self.pace + 1, len(PACES) - 1)
            elif function == "slower":
                self.pace = max(self.pace - 1, 0)
            elif function == "frame":
                frames = self.frames(view)
                self.frame = frames[(frames.index(self.frame) + 1) % len(frames)] if self.frame in frames else frames[0]
            elif function == "dock":
                anchor = self.dock_target(c)
                if anchor is None:
                    c.message = self.name + "对接：活动端附近没有空闲锚点"
                else:
                    submit(Transfer(self.source, anchor))
        linear, angular = np.asarray(linear, dtype=float), np.asarray(angular, dtype=float)
        if (linear.any() or angular.any()) and c.phase in ("IDLE", "JOGGING"):
            pace = PACES[self.pace] * (self.table["fine"] if "fine" in held else 1.)
            linear, angular = linear * self.table["speed_m_s"] * pace, angular * np.deg2rad(self.table["turn_deg_s"]) * pace
            turn = self.axes(c, view)
            if turn is not None:
                linear, angular = turn @ linear, turn @ angular
            submit(EndTwist(self.source, linear, angular, float(np.clip(dt, .02, .2))))
        return done

    def axes(self, c, view=None):
        """The frame the hand drives in, as columns in the scene frame; None for the scene frame itself."""
        if self.frame == "end":
            return c.target[:3, :3]
        seen = looking(view) if self.frame == "view" else None
        # A picture of the scene is drawn in the world frame, in which the scene stands where its host does.
        return None if seen is None else c.physics.host_pose()[:3, :3].T @ seen

    @staticmethod
    def dock_target(c):
        """The anchor the dock button means: the one the assist has the target on, else the nearest free one within reach of the button."""
        if c.assist_anchor is not None:
            return c.assist_anchor
        end, here = c.free_end, c.target[:3, 3]
        taken = {c.anchor_ids[e] for e, active in c.attached.items() if active}
        near = [(float(np.linalg.norm(station.mate(end)[:3, 3] - here)), station.id) for station in c.scene.anchors if station.id not in taken]
        return min(near)[1] if near and min(near)[0] <= DOCK_RANGE_M else None
