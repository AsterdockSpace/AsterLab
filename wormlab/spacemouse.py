"""A six-axis mouse as a source of intents.

The cap of a 3Dconnexion SpaceMouse is pushed along and turned about three
axes at once, so one hand leads the free end in all six at a time. What reads
the device is not here: a browser at the operator's desk, or a host program,
hands over what it read as it read it, six numbers and the buttons held. What
each axis and button means is a table of data, ``config/spacemouse.json``, so
that every reader of the device drives the robot the same way and none of them
keeps a mapping of its own. Everything the mouse asks for is an intent
submitted to the controller, like any other source (``wormlab.handheld``).

The mouse has no button that always stops the robot: the smallest has two
buttons in all. Whatever shows the robot to the operator gives the stop.
"""
from __future__ import annotations

import json

import numpy as np

from .config import ROOT
from .handheld import FRAMES, FUNCTIONS, MOTIONS, PACES, Handheld, check_numbers, motion_text
from .intent import Refused

FORMAT = "wormlab.spacemouse/1"
TABLE = ROOT / "config" / "spacemouse.json"
#: The six axes in the order the device reports them, and what the hand does for each.
AXES = {"tx": "控制帽向右平推", "ty": "控制帽朝操作者平拉", "tz": "控制帽下压", "rx": "控制帽绕右向轴转动", "ry": "控制帽绕朝操作者的轴转动", "rz": "控制帽绕下向轴转动"}
#: What a button of the mouse can mean: all that a hand-held device can but the one that tells a pad's stick to turn, which six axes have no use for.
MEANINGS = {name: text for name, text in FUNCTIONS.items() if name != "turn"}
STOP = "设备没有固定的停止键，停止由操控界面提供"


def check_table(table):
    """A table of meanings, checked. Refused with the reason if it is not one."""
    if not isinstance(table, dict) or table.get("format") != FORMAT:
        raise Refused("空间鼠标映射表的格式须为 " + FORMAT)
    axes, buttons = table.get("axes"), table.get("buttons", {})
    if not isinstance(axes, dict) or set(axes) != set(AXES):
        raise Refused("空间鼠标映射表的 axes 须给出 " + "、".join(AXES) + " 六个轴")
    for axis, motion in axes.items():
        if not isinstance(motion, str) or motion.lstrip("-") not in MOTIONS:
            raise Refused(f"空间鼠标映射表里的 {axis}: {motion} 无效")
    if sorted(motion.lstrip("-") for motion in axes.values()) != sorted(MOTIONS):
        raise Refused("空间鼠标映射表的六个轴须各带动一个不同的平移或转动")
    for button, function in buttons.items():
        if not str(button).isdecimal() or function not in MEANINGS:
            raise Refused(f"空间鼠标映射表里的按键 {button}: {function} 无效")
    check_numbers(table, ("speed_m_s", "turn_deg_s", "fine", "deadzone", "curve"), "空间鼠标映射表")
    if not 1 <= table["curve"] <= 4:
        raise Refused("空间鼠标映射表的 curve 须在 1 到 4 之间")
    return {"status": table.get("status"), "axes": {axis: axes[axis] for axis in AXES}, "buttons": {int(button): function for button, function in buttons.items()},
            **{key: float(table[key]) for key in ("speed_m_s", "turn_deg_s", "fine", "deadzone", "curve")}}


def load_table(path=TABLE):
    try:
        return check_table(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as failure:
        raise Refused("空间鼠标映射表读取失败：" + str(failure))


def describe(table):
    """The table as data for whoever shows it: what each axis and button means now, the paces and the frames there are."""
    return {"kind": "spacemouse", "format": FORMAT, "status": table["status"],
            "axes": [{"axis": axis, "drives": motion, "text": f"{AXES[axis]}：{motion_text(motion)}"} for axis, motion in table["axes"].items()],
            "buttons": [{"button": button, "function": function, "text": MEANINGS[function]} for button, function in sorted(table["buttons"].items())],
            "functions": MEANINGS, "paces": list(PACES), "frames": FRAMES, "stop": STOP,
            # What a control drawn on the screen hands over instead, where no mouse is plugged in: the six motions in this order, and the things held by these names.
            "screen": {"axes": [{"axis": motion, "text": motion_text(motion)} for motion in MOTIONS], "held": list(MEANINGS)},
            **{key: table[key] for key in ("speed_m_s", "turn_deg_s", "fine", "deadzone", "curve")}}


def reading(axes, buttons=()):
    """What a reader of the device handed over, checked: six numbers, held within -1 to 1, and the buttons held, by number."""
    try:
        pushed = np.asarray(axes, dtype=float)
    except (TypeError, ValueError):
        pushed = None
    if pushed is None or pushed.shape != (len(AXES),) or not np.isfinite(pushed).all():
        raise Refused("空间鼠标的读数须为六个有限的轴量")
    if not isinstance(buttons, (list, tuple)) or not all(isinstance(held, (bool, int)) for held in buttons):
        raise Refused("空间鼠标的按键须为按键号排列的布尔列表")
    return np.clip(pushed, -1., 1.), frozenset(number for number, held in enumerate(buttons) if held)


class SpaceMouse(Handheld):
    """Turns what the mouse shows, reading by reading, into intents."""
    source, name = "spacemouse", "空间鼠标"

    def __init__(self, table=None):
        super().__init__(load_table() if table is None else check_table(table))

    def feed(self, c, axes, buttons, dt, view=None):
        """Submit what one reading of the mouse asks for, over the ``dt`` seconds it stands for. ``axes`` None says the mouse is not heard from: nothing is held and nothing moves. Returns the intents with their verdicts."""
        if axes is None:
            self.let_go(c)
            return []
        table, linear, angular = self.table, np.zeros(3), np.zeros(3)
        for value, motion in zip(axes, table["axes"].values()):
            size = abs(float(value))
            if size <= table["deadzone"]:
                continue
            # Past the dead zone the cap answers gently near its rest and fully only pushed home.
            amount = np.sign(value) * ((size - table["deadzone"]) / (1 - table["deadzone"])) ** table["curve"] * (-1 if motion.startswith("-") else 1)
            (linear if "move" in motion else angular)["xyz".index(motion[-1])] += amount
        return self.ask(c, {table["buttons"][number] for number in buttons if number in table["buttons"]}, linear, angular, dt, view)


def on_screen(axes, held=()):
    """What a control drawn on the operator's screen handed over, checked: how far it is pushed along and about the three axes of the frame driven in, each within -1 to 1, and the things held, by what they mean."""
    try:
        pushed = np.asarray(axes, dtype=float)
    except (TypeError, ValueError):
        pushed = None
    if pushed is None or pushed.shape != (len(MOTIONS),) or not np.isfinite(pushed).all():
        raise Refused("界面操控的读数须为六个有限的量：沿三个轴的平移与绕三个轴的转动")
    if not isinstance(held, (list, tuple)) or not all(isinstance(function, str) and function in MEANINGS for function in held):
        raise Refused("界面操控按住的功能须取自：" + "、".join(MEANINGS))
    return np.clip(pushed, -1., 1.), frozenset(held)


class OnScreen(SpaceMouse):
    """A control drawn on the operator's screen, standing in for the mouse where none is plugged in: a pad dragged with the pointer, or keys.

    It is exact where a hand on a cap is not, so it has no dead zone and no curve, and what it hands over is already the motion wanted and the
    things held by what they mean: the table of the mouse has nothing to say about it but how fast the end goes. What it asks for says it came from the screen.
    """
    source, name = "screen", "界面操控"

    def feed(self, c, axes, held, dt, view=None):
        if axes is None:
            self.let_go(c)
            return []
        return self.ask(c, set(held), np.asarray(axes[:3], dtype=float), np.asarray(axes[3:], dtype=float), dt, view)
