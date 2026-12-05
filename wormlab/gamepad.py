"""A gamepad as a source of intents.

The pad is read by the layer the real robot's host uses, ``wormcontrol/input``:
the same frames, the same backends, XInput on Windows and SDL elsewhere, and
a scripted pad for tests. What a stick or a button means here is a table of
data, ``config/gamepad.json``. Everything the pad asks for is an intent
submitted to the controller, like any other source.

One thing is not in the table and cannot be given another meaning: Back held
down is the emergency stop. It brakes and holds, and while Back is down the
pad asks for nothing else.
"""
from __future__ import annotations

import json

import numpy as np
from wormcontrol.input.xinput import BUTTON_NAMES,PadState

from .config import ROOT
from .handheld import FUNCTIONS,MOTIONS,PACES,Handheld,check_numbers,motion_text
from .intent import Refused,Stop

FORMAT="wormlab.gamepad/1"
TABLE=ROOT/"config"/"gamepad.json"
#: How long Back is held for the emergency stop, s. As on the real robot's host.
ESTOP_HOLD_S=.8
STICKS=("left_x","left_y","right_x","right_y")
#: What can be given a meaning: every button but Back, and the two triggers.
INPUTS=tuple(name for name in BUTTON_NAMES if name!="back")+("lt","rt")


def check_table(table):
    """A table of meanings, checked. Refused with the reason if it is not one."""
    if not isinstance(table,dict) or table.get("format")!=FORMAT:raise Refused("手柄改键表的格式须为 "+FORMAT)
    for name in ("sticks","sticks_turning"):
        for stick,motion in table.get(name,{}).items():
            if stick not in STICKS or not isinstance(motion,str) or motion.lstrip("-") not in MOTIONS:raise Refused(f"手柄改键表 {name} 里的 {stick}: {motion} 无效")
    for name,function in table.get("buttons",{}).items():
        if name=="back":raise Refused("Back 固定为长按急停，不能改键")
        if name not in INPUTS or function not in FUNCTIONS:raise Refused(f"手柄改键表里的 {name}: {function} 无效")
    check_numbers(table,("speed_m_s","turn_deg_s","fine","deadzone"),"手柄改键表")
    return {"sticks":dict(table.get("sticks",{})),"sticks_turning":dict(table.get("sticks_turning",{})),"buttons":dict(table.get("buttons",{})),
            **{key:float(table[key]) for key in ("speed_m_s","turn_deg_s","fine","deadzone")}}


def load_table(path=TABLE):
    try:return check_table(json.loads(path.read_text(encoding="utf-8")))
    except (OSError,ValueError) as failure:raise Refused("手柄改键表读取失败："+str(failure))


def describe(table):
    """The table in words, for the window."""
    names={"left_x":"左摇杆左右","left_y":"左摇杆上下","right_x":"右摇杆左右","right_y":"右摇杆上下"}
    lines=[f"{names[stick]}：{motion_text(text)}" for stick,text in table["sticks"].items()]
    lines+=[f"{name.upper()}：{FUNCTIONS[function]}" for name,function in table["buttons"].items()]
    return "\n".join(lines+[f"Back 长按 {ESTOP_HOLD_S:g} s：急停（固定，不可改键）"])


class Gamepad(Handheld):
    """Turns what the pad shows, frame by frame, into intents."""
    source,name="gamepad","手柄"

    def __init__(self,table=None,backend=None):
        super().__init__(load_table() if table is None else check_table(table))
        self.backend=backend
        self._back_since=None;self._stopped=False

    def open(self):
        """Find the pad. Whether there is a way to read one on this machine."""
        if self.backend is None:
            from wormcontrol.input.pad import pad_backend
            self.backend=pad_backend()
        return bool(self.backend.available())

    def poll(self,controller,now,dt):
        """Read the pad once and submit what it asks for."""
        return self.feed(controller,self.backend.poll(),now,dt)

    def feed(self,c,state,now,dt):
        """Submit what one frame of the pad asks for. Returns what was done: whether a pad is there, whether it stopped the robot, and the intents with their verdicts."""
        done={"connected":state is not None,"stopped":False,"submitted":[]}
        if state is None:
            self.let_go(c);self._back_since=None;self._stopped=False
            return done
        if state.pressed("back"):
            # Back held is the emergency stop, whatever else is held; nothing else is asked for until it is let go.
            if self._back_since is None:self._back_since=now
            if now-self._back_since>=ESTOP_HOLD_S-1e-9 and not self._stopped:
                self._stopped=True;done["stopped"]=True
                stop=Stop("gamepad","手柄急停");done["submitted"].append((stop,c.submit(stop)))
            self._held=set()
            return done
        self._back_since=None;self._stopped=False
        table=self.table
        held={table["buttons"][name] for name in INPUTS if name in table["buttons"] and (state.trigger(name)>=.5 if name in ("lt","rt") else state.pressed(name))}
        linear=np.zeros(3);angular=np.zeros(3)
        for stick,motion in table["sticks_turning" if "turn" in held else "sticks"].items():
            value=float(getattr(state,stick));size=abs(value)
            if size<=table["deadzone"]:continue
            amount=np.sign(value)*(size-table["deadzone"])/(1-table["deadzone"])*(-1 if motion.startswith("-") else 1)
            (linear if "move" in motion else angular)["xyz".index(motion[-1])]+=amount
        done["submitted"]+=self.ask(c,held,linear,angular,dt)
        return done

    def taking_over(self,state):
        """Whether the hold that takes over from a policy is down in this frame."""
        if state is None:return False
        return any(function=="takeover" and (state.trigger(name)>=.5 if name in ("lt","rt") else state.pressed(name)) for name,function in self.table["buttons"].items())


__all__=["Gamepad","PadState","check_table","describe","load_table"]
