"""手柄映射：**动作 → 输入**，落盘 ``gamepad.json``。

为什么单独一层
--------------

"J1 到底该用左摇杆还是 A/B"是**现场手感问题**，不可能写死在路由层里。所以映射是一份
可编辑的数据（:class:`Mapping`），路由层只认它给的表。默认值见
:data:`XINPUT_PRESET`；界面是"动作 × 页面"的表格，点格子再动手柄来学习输入。

两张表
------

``axis_bindings``
    **按电机轴**（J1/J2/…）存点动绑定，见 :class:`AxisActionBinding`：

    - ``positive`` 是摇杆轴（``left_x`` 等）→ 模拟量，``negative`` 自动等于它，
      右/上为正，``invert`` 可翻；
    - ``positive``/``negative`` 是按键/扳机 → 固定速度，两个方向各一个输入；
    - ``speed_deg_s`` 是模拟量满杆 / 按键固定的速度。

``buttons``
    **按页面**（record/jog/teach/idle/playback）存"输入 → 功能"，例如
    ``jog.a = hold_all``、``record.a = record_point``。某个功能在哪些页面可用，
    由 :data:`ACTIONS_BY_MODE` 决定；页面表格里不可用的格子置灰。

默认值（:data:`XINPUT_PRESET`）与旧版**逐条对应**：

=============  ========  ==================================================
输入           轴        说明
=============  ========  ==================================================
左摇杆 左右    J1        模拟量，满杆 8 °/s
左摇杆 上下    J2        模拟量（往上推 = 正向）
右摇杆 左右    J3        模拟量
右摇杆 上下    J4        模拟量
方向键 上      J5        按住给固定速度（单向；反方向可再学一个键）
方向键 下      J6        同上
方向键 左      J7        同上
方向键 右      L0        同上（锚点 L0）
LB             L8        反向 = 松开（``anchor_release``），2.5 °/s
RB             L8        正向 = 夹紧（``anchor_clamp``），2.5 °/s
LT            速度倍率   每次重复 -0.1（降速）
RT            速度倍率   每次重复 +0.1（提速）
=============  ========  ==================================================

几条刻意为之的约定：

- **方向只由 ``invert`` 决定**，``speed_deg_s`` 只表示速度大小。
- **LB 给反向、RB 给正向**：RB 对应"夹紧"这个安全态，LB 对应"松开"。
- **锚点速度故意很低（2.5 °/s）**：锚点一动就是几毫米的位移。
- 速度最终还会被 ``config.json`` 的软限位与 ``AxisRuntime`` 限速夹住，这里不是最后关。

``gamepad.json`` 的核心形状（``Mapping.to_json()`` 的原样输出）::

    {
      "format": "wormcontrol/gamepad-1",
      "axis_bindings": {
        "J1": {"positive": "left_x", "negative": "left_x",
               "invert": false, "speed_deg_s": 8.0},
        "J4": {"positive": "a", "negative": "b",
               "invert": false, "speed_deg_s": 5.0}
      },
      "buttons": {
        "record": {"a": "record_point", "x": "delete_point", ...},
        "jog":    {"a": "hold_all", ...},
        ...
      },
      "sticks": {...}, "dpad": {...}, "anchors": {...}
    }

旧文件没有 ``axis_bindings`` 时，从 ``sticks`` / ``dpad`` 自动推导；旧文件没有
``buttons`` 时整份用出厂按键表，所以升级后手感不变。

文件读写**绝不抛异常给界面**：读不到/读坏了就退回默认映射（现场宁可"映射回到出厂"
也不能因为一个逗号打不开程序）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

from wormcontrol import paths
from wormcontrol.config import write_json_atomic

if TYPE_CHECKING:  # 只在类型检查时用；运行时不让纯数据层依赖 Windows 手柄后端
    from wormcontrol.input.xinput import PadState

FORMAT = "wormcontrol/gamepad-1"
"""``gamepad.json`` 的格式标记；将来字段大改时靠它识别旧文件。"""

STICK_SLOTS: tuple[str, ...] = ("left_x", "left_y", "right_x", "right_y")
"""双摇杆的四个模拟轴槽位（顺序 = 遍历顺序，测试与大扫除都按它）。"""

DPAD_SLOTS: tuple[str, ...] = ("dpad_up", "dpad_down", "dpad_left", "dpad_right")
"""方向键四个槽位（按住给固定速度）。"""

ANCHOR_SLOTS: tuple[str, ...] = ("lb", "rb")
"""锚点槽位：``lb`` = 松开侧，``rb`` = 夹紧侧（见模块 docstring）。"""

MODE_NAMES: tuple[str, ...] = ("record", "jog", "teach", "idle", "playback")
"""按键功能表按**页面/模式**分开：同一个 A 键在录制页和点动页可以做不同的事。

值与 :class:`wormcontrol.input.router.Mode` 的 ``value`` 一致；映射层不 import 路由层，
所以这里用字符串而不是枚举（避免循环依赖）。
"""

BUTTON_INPUTS: tuple[str, ...] = (
    "a",
    "b",
    "x",
    "y",
    "lb",
    "rb",
    "start",
    "dpad_up",
    "dpad_down",
    "dpad_left",
    "dpad_right",
    "lt",
    "rt",
)
"""除 Back 外的全部按键 / 扳机输入。

摇杆不在里面：摇杆是模拟量，只能绑给电机轴（见 :class:`AxisActionBinding`）。
``back`` 永远固定为长按急停，不在表里。
"""

MODE_INPUTS: dict[str, tuple[str, ...]] = {
    mode: BUTTON_INPUTS for mode in MODE_NAMES
}
"""每个页面都允许用这些按键；**功能**在哪个页面可用由 :data:`ACTIONS_BY_MODE` 决定。

旧版这里按页面限制输入（例如录制页不许用 RB）。新页面是一张"动作 × 页面"的表，
用户明确要求"所有功能都列出来，别的页面不可用就置灰"，所以输入限制统一放到
功能可用性上，不再按页面砍键。
"""

ACTIONS_BY_MODE: dict[str, tuple[str, ...]] = {
    "record": (
        "record_point",
        "delete_point",
        "play",
        "stop_playback",
        "hold_all",
        "step_prev",
        "step_next",
        "switch_page",
        "teach_all",
    ),
    "jog": (
        "hold_all",
        "clear_fault",
        "switch_page",
        "anchor_clamp",
        "anchor_release",
        "speed_down",
        "speed_up",
        "jog_stop",
    ),
    "teach": (
        "record_point",
        "teach_release",
        "hold_all",
        "switch_page",
        "teach_all",
    ),
    "idle": ("stop_playback", "hold_all", "switch_page"),
    "playback": ("stop_playback", "hold_all", "switch_page"),
}
"""每个模式可选的功能（界面下拉框照这个顺序排）。"""

ANCHOR_ACTION_PREFIXES: tuple[str, ...] = ("anchor_clamp:", "anchor_release:")
"""参数化锚点动作：``anchor_clamp:L0`` 表示"夹紧 L0"。

旧版只有一个 ``anchor_clamp``（固定 L8）；带后缀的写法让 L0 / L8 都能各自绑键。
"""


def action_allowed(mode: str, action: str) -> bool:
    """某个功能是否允许出现在某个页面（参数化锚点只允许在点动页）。"""
    key = str(mode).strip().lower()
    name = _normalize_action(action)
    if name in ACTIONS_BY_MODE.get(key, ()):
        return True
    if key == "jog" and any(name.startswith(prefix) for prefix in ANCHOR_ACTION_PREFIXES):
        return bool(name.split(":", 1)[1])
    return False


EDGE_ACTIONS: frozenset[str] = frozenset(
    {
        "record_point",
        "delete_point",
        "play",
        "stop_playback",
        "hold_all",
        "step_prev",
        "step_next",
        "switch_page",
        "clear_fault",
        "anchor_clamp",
        "anchor_release",
    }
)
"""按下沿触发一次的功能。"""

HOLD_ACTIONS: frozenset[str] = frozenset({"teach_all", "teach_release"})
"""按住才生效、松开立刻收尾的功能（会松力矩，界面必须标红）。"""

REPEAT_ACTIONS: frozenset[str] = frozenset({"speed_down", "speed_up"})
"""按住重复触发的功能（速度倍率）。"""

BLOCKING_ACTIONS: frozenset[str] = frozenset({"jog_stop"})
"""按住期间阻止点动的功能（默认 B）。"""

_SLOT_ORDER: tuple[str, ...] = STICK_SLOTS + DPAD_SLOTS + ANCHOR_SLOTS

_NO_JOG_EPS = 0.01
"""``jog_deg_s`` 小于它就没意义（等于静音该轴），解析时退回默认值。"""


@dataclass(frozen=True)
class AxisBinding:
    """一条"输入槽位 → 轴"的绑定。

    ``invert`` 同时承担两件事：摇杆/方向键的**方向符号**，以及锚点槽位的**夹紧/松开**
    （``lb`` 默认反向 = 松开）。两者都是"这个输入往哪边去"，放同一个开关最不容易记错。
    """

    axis: str
    invert: bool = False
    jog_deg_s: float = 8.0

    def to_json(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "invert": bool(self.invert),
            "jog_deg_s": float(self.jog_deg_s),
        }

    @classmethod
    def from_json(cls, raw: object, default: "AxisBinding") -> "AxisBinding":
        """解析一项绑定；任何坏值都退回 ``default`` 的对应字段，**不抛**。

        允许"只写轴名"的简写（``"left_x": "J1"``），手改 JSON 时省事。
        """
        if isinstance(raw, str):
            name = raw.strip()
            return replace(default, axis=name) if name else default
        if not isinstance(raw, dict):
            return default

        axis = raw.get("axis", default.axis)
        if not isinstance(axis, str) or not axis.strip():
            axis = default.axis

        invert = raw.get("invert", default.invert)
        invert = bool(invert) if isinstance(invert, bool) else default.invert

        speed = raw.get("jog_deg_s", default.jog_deg_s)
        if isinstance(speed, bool) or not isinstance(speed, (int, float)):
            speed_value = default.jog_deg_s
        else:
            speed_value = abs(float(speed))
            if speed_value < _NO_JOG_EPS:
                speed_value = default.jog_deg_s
        return cls(axis=str(axis).strip(), invert=invert, jog_deg_s=speed_value)


@dataclass(frozen=True)
class AxisActionBinding:
    """一根电机轴的点动绑定（按动作存，**不再按输入槽位存**）。

    两个方向：

    - ``positive`` / ``negative`` 都是 **按键/扳机** → 按住给固定速度；
    - ``positive`` 是 **摇杆轴**（``left_x`` 等）→ 模拟量，``negative`` 自动等于
      ``positive``，推右/上为正，推左/下为负；
    - 只绑了正方向、反方向空着 → 只能单向点动（旧版 D-pad 映射就是这样）。

    ``invert`` 把整根轴的正负翻过来；``speed_deg_s`` 是模拟量满杆 / 按键固定的速度。
    """

    positive: str = ""
    negative: str = ""
    invert: bool = False
    speed_deg_s: float = 8.0

    @property
    def analog(self) -> bool:
        """是不是摇杆模拟量（摇杆轴的负方向自动取反）。"""
        return self.positive in STICK_SLOTS

    @property
    def bound(self) -> bool:
        return bool(self.positive)

    def inputs(self) -> set[str]:
        """这根轴占用的物理输入（摇杆只算一次）。"""
        out: set[str] = set()
        if self.positive:
            out.add(self.positive)
        if self.negative and self.negative != self.positive:
            out.add(self.negative)
        return out

    def to_json(self) -> dict[str, Any]:
        return {
            "positive": self.positive,
            "negative": self.negative,
            "invert": bool(self.invert),
            "speed_deg_s": float(self.speed_deg_s),
        }

    @classmethod
    def from_json(
        cls,
        raw: object,
        default: Optional["AxisActionBinding"] = None,
    ) -> "AxisActionBinding":
        fallback = default or cls()
        if isinstance(raw, str):
            name = _input_name(raw)
            return cls(name, name if name in STICK_SLOTS else "", fallback.invert, fallback.speed_deg_s)
        if not isinstance(raw, dict):
            return fallback

        positive = _input_name(raw.get("positive"), fallback.positive)
        negative = _input_name(raw.get("negative"), fallback.negative)
        if positive in STICK_SLOTS:
            # 摇杆是双向模拟量：反方向自动是同一根轴
            negative = positive
        elif negative == positive or negative in STICK_SLOTS:
            # 按键/扳机的反方向不能是摇杆（摇杆只做模拟量）
            negative = ""

        invert = raw.get("invert", fallback.invert)
        invert = bool(invert) if isinstance(invert, bool) else fallback.invert

        speed = raw.get("speed_deg_s", fallback.speed_deg_s)
        speed_value = fallback.speed_deg_s
        if isinstance(speed, (int, float)) and not isinstance(speed, bool):
            candidate = abs(float(speed))
            if 0.1 <= candidate <= 60.0:
                speed_value = candidate
        return cls(
            positive=positive,
            negative=negative,
            invert=invert,
            speed_deg_s=speed_value,
        )


def _normalize_action(action: object) -> str:
    """功能名规范化：普通功能小写；``anchor_clamp:L8`` 的轴名保留大小写。"""
    text = str(action or "").strip()
    if ":" in text:
        prefix, suffix = text.split(":", 1)
        return f"{prefix.strip().lower()}:{suffix.strip()}"
    return text.lower()


def _input_name(raw: object, default: str = "") -> str:
    """解析一个输入名：摇杆轴 / 按键 / 扳机；空串或 ``none`` = 未绑定。"""
    if not isinstance(raw, str):
        return default
    name = raw.strip().lower()
    if not name or name == "none":
        return ""
    if name in STICK_SLOTS or name in BUTTON_INPUTS:
        return name
    return default


def _default_axis_bindings() -> dict[str, AxisActionBinding]:
    """出厂的点动轴绑定：与旧版 ``sticks`` / ``dpad`` 的表逐条对应。"""
    return {
        "J1": AxisActionBinding("left_x", "left_x", False, 8.0),
        "J2": AxisActionBinding("left_y", "left_y", False, 8.0),
        "J3": AxisActionBinding("right_x", "right_x", False, 8.0),
        "J4": AxisActionBinding("right_y", "right_y", False, 8.0),
        # 旧版方向键只能单向点动；反方向留空，用户想双向就再学一个键
        "J5": AxisActionBinding("dpad_up", "", False, 8.0),
        "J6": AxisActionBinding("dpad_down", "", False, 8.0),
        "J7": AxisActionBinding("dpad_left", "", False, 8.0),
        "L0": AxisActionBinding("dpad_right", "", False, 2.5),
    }


def _axis_bindings_from_legacy(
    sticks: dict[str, AxisBinding],
    dpad: dict[str, AxisBinding],
) -> dict[str, AxisActionBinding]:
    """旧文件没有 ``axis_bindings`` 时，从 ``sticks`` / ``dpad`` 推出来。"""
    out: dict[str, AxisActionBinding] = {}
    # 先方向键、后摇杆：同一根轴同时出现在两边时，摇杆（模拟量）优先。
    for slot in DPAD_SLOTS:
        binding = dpad.get(slot)
        if binding is None or not binding.axis:
            continue
        out[binding.axis] = AxisActionBinding(
            positive=slot,
            negative="",
            invert=bool(binding.invert),
            speed_deg_s=abs(float(binding.jog_deg_s)),
        )
    for slot in STICK_SLOTS:
        binding = sticks.get(slot)
        if binding is None or not binding.axis:
            continue
        out[binding.axis] = AxisActionBinding(
            positive=slot,
            negative=slot,
            invert=bool(binding.invert),
            speed_deg_s=abs(float(binding.jog_deg_s)),
        )
    return out


def _parse_axis_bindings(raw: object) -> dict[str, AxisActionBinding]:
    """解析 ``axis_bindings``；只认对象里的轴，没写的轴就是没绑定。"""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, AxisActionBinding] = {}
    for name, item in raw.items():
        if not isinstance(name, str) or not name.strip():
            continue
        binding = AxisActionBinding.from_json(item)
        if binding.bound:
            out[name.strip()] = binding
    return out


def _default_sticks() -> dict[str, AxisBinding]:
    return {
        "left_x": AxisBinding("J1", jog_deg_s=8.0),
        "left_y": AxisBinding("J2", jog_deg_s=8.0),
        "right_x": AxisBinding("J3", jog_deg_s=8.0),
        "right_y": AxisBinding("J4", jog_deg_s=8.0),
    }


def _default_dpad() -> dict[str, AxisBinding]:
    return {
        "dpad_up": AxisBinding("J5", jog_deg_s=8.0),
        "dpad_down": AxisBinding("J6", jog_deg_s=8.0),
        "dpad_left": AxisBinding("J7", jog_deg_s=8.0),
        # 方向键右没有第 8 个关节可分，正好给锚点 L0（clamp 模式下由界面翻成两态）。
        "dpad_right": AxisBinding("L0", jog_deg_s=2.5),
    }


def _default_anchors() -> dict[str, AxisBinding]:
    return {
        "lb": AxisBinding("L8", invert=True, jog_deg_s=2.5),
        "rb": AxisBinding("L8", invert=False, jog_deg_s=2.5),
    }


_DEFAULT_BUTTONS: dict[str, dict[str, str]] = {
    "record": {
        "a": "record_point",
        "x": "delete_point",
        "y": "play",
        "b": "stop_playback",
        "lb": "hold_all",
        "dpad_up": "step_prev",
        "dpad_down": "step_next",
        "start": "switch_page",
        "lt": "teach_all",
    },
    "jog": {
        "a": "hold_all",
        "y": "clear_fault",
        "start": "switch_page",
        "lb": "anchor_release:L8",
        "rb": "anchor_clamp:L8",
        "lt": "speed_down",
        "rt": "speed_up",
        "b": "jog_stop",
    },
    "teach": {
        "a": "record_point",
        "rb": "teach_release",
        # 录制页里的 LT「全部松手」在示教模式下也保留：手忙脚乱时不用切页面。
        "lt": "teach_all",
    },
    "idle": {
        "b": "stop_playback",
    },
    "playback": {
        "b": "stop_playback",
    },
}
"""出厂按键表：与旧版路由里写死的语义**逐条对应**（所以升级后手感不变）。"""


def _default_buttons() -> dict[str, dict[str, str]]:
    return {mode: dict(table) for mode, table in _DEFAULT_BUTTONS.items()}


@dataclass(frozen=True)
class Mapping:
    """一整份手柄映射（不可变；改映射用 :func:`dataclasses.replace` 重建）。

    新代码看两张表：:attr:`axis_bindings`（按电机轴存点动绑定）和
    :attr:`buttons`（按页面存键位）。``sticks`` / ``dpad`` / ``anchors`` 是旧格式
    的槽位表，保留用于读旧文件与兼容外部工具；``from_json`` 会在没有
    ``axis_bindings`` 时自动从它们推导。
    """

    sticks: dict[str, AxisBinding] = field(default_factory=_default_sticks)
    dpad: dict[str, AxisBinding] = field(default_factory=_default_dpad)
    anchors: dict[str, AxisBinding] = field(default_factory=_default_anchors)
    lt_speed: float = -0.1
    """按住 LT 每次重复的倍率增量（默认 -0.1 = 降速，轻推时更稳）。"""

    rt_speed: float = 0.1
    """按住 RT 每次重复的倍率增量（默认 +0.1 = 提速）。"""

    buttons: dict[str, dict[str, str]] = field(default_factory=_default_buttons)
    """``模式 -> {物理输入: 功能}``；未绑定的输入不出现在内层表里。

    ``back`` 不在这里：长按 0.8 秒急停是安全链路，**刻意不允许改**。
    """

    axis_bindings: dict[str, AxisActionBinding] = field(
        default_factory=_default_axis_bindings
    )
    """``电机轴 -> 点动绑定``。**按动作存**：J1 绑左摇杆还是 A/B，只在这里看。

    旧文件没有这个字段时，从 ``sticks`` / ``dpad`` 自动推导，所以升级后手感不变。
    """

    # ---- 查询 ----
    def binding(self, slot: str) -> Optional[AxisBinding]:
        """按槽位名找绑定（``"left_x"`` / ``"dpad_up"`` / ``"lb"`` …）。"""
        for table in (self.sticks, self.dpad, self.anchors):
            found = table.get(slot)
            if found is not None:
                return found
        return None

    def action_for(self, mode: str, button: str) -> str:
        """``模式 + 物理输入`` → 功能名；没绑定/不认识返回空串。"""
        key = str(mode).strip().lower()
        table = self.buttons.get(key, {})
        name = table.get(str(button).strip().lower(), "")
        return name if action_allowed(key, name) else ""

    def button_for(self, mode: str, action: str) -> str:
        """``模式 + 功能`` → 物理输入；没绑定返回空串。

        同一模式里正常只有一根输入对应一个功能（:meth:`with_button` 会保证唯一）；
        手改坏了出现重复时取表里的第一个，行为仍然可预测。
        """
        key = str(mode).strip().lower()
        wanted = _normalize_action(action)
        for button, bound in self.buttons.get(key, {}).items():
            if bound == wanted:
                return button
        return ""

    def with_button(self, mode: str, button: str, action: str) -> "Mapping":
        """返回改了**一个按键**的新映射（不修改原对象）。

        规则（界面与测试都依赖）：

        - ``action`` 为空 / ``"none"`` → 解绑这个键；
        - 同一个功能在同一模式里只能绑一根输入：绑到新键上会自动把旧键解绑；
        - 不认识模式/输入/功能 → 原样返回（不抛，界面可以放心调）。
        """
        key = str(mode).strip().lower()
        input_name = str(button).strip().lower()
        action_name = _normalize_action(action)
        allowed_inputs = MODE_INPUTS.get(key, ())
        if input_name not in allowed_inputs:
            return self
        if action_name and action_name != "none" and not action_allowed(key, action_name):
            return self

        tables = {name: dict(table) for name, table in self.buttons.items()}
        table = tables.setdefault(key, {})
        if not action_name or action_name == "none":
            table.pop(input_name, None)
        else:
            for other in list(table):
                if table[other] == action_name:
                    table.pop(other, None)
            table[input_name] = action_name
        return replace(self, buttons=tables)

    # ---- 电机轴：按动作绑输入 ----
    def axis_binding(self, axis: str) -> Optional[AxisActionBinding]:
        """这根轴当前的点动绑定；没绑返回 ``None``。"""
        return self.axis_bindings.get(str(axis).strip())

    def with_axis_binding(
        self,
        axis: str,
        *,
        positive: str,
        negative: str = "",
        invert: bool = False,
        speed_deg_s: float = 8.0,
    ) -> "Mapping":
        """返回改了**一根电机轴**的新映射。

        摇杆轴（``left_x`` 等）会自动把反方向设成同一根轴；按键/扳机的两个方向
        必须由调用方给全（可以只给正方向，界面会提示“缺反向”）。
        """
        name = str(axis).strip()
        if not name:
            return self
        pos = _input_name(positive)
        if not pos:
            return self.clear_axis_binding(name)
        neg = _input_name(negative)
        if pos in STICK_SLOTS:
            neg = pos
        elif neg == pos or neg in STICK_SLOTS:
            neg = ""
        speed = abs(float(speed_deg_s))
        if not (0.1 <= speed <= 60.0):
            speed = 8.0
        bindings = dict(self.axis_bindings)
        bindings[name] = AxisActionBinding(
            positive=pos,
            negative=neg,
            invert=bool(invert),
            speed_deg_s=speed,
        )
        return replace(self, axis_bindings=bindings)

    def clear_axis_binding(self, axis: str) -> "Mapping":
        name = str(axis).strip()
        if not name or name not in self.axis_bindings:
            return self
        bindings = dict(self.axis_bindings)
        bindings.pop(name, None)
        return replace(self, axis_bindings=bindings)

    def axis_inputs(self) -> set[str]:
        """点动轴占用的全部物理输入（摇杆/按键/扳机）。"""
        out: set[str] = set()
        for binding in self.axis_bindings.values():
            out.update(binding.inputs())
        return out

    def clear_action(self, mode: str, action: str) -> "Mapping":
        """把某个功能在某个页面的绑定清掉（找不到就原样返回）。"""
        button = self.button_for(mode, action)
        if not button:
            return self
        return self.with_button(mode, button, "none")

    def axis_names(self) -> tuple[str, ...]:
        """映射涉及的所有轴（去重、保留首次出现顺序：轴表 → 旧槽位 → 锚点）。

        路由层用它在"停所有轴"时发 ``jog_stop``。新表里有 J1–J7/L0，旧表里还有
        L8（LB/RB 锚点），所以这里把两边的轴都并进来，去重后只出现一次。
        """
        names: list[str] = []
        for axis in self.axis_bindings:
            if axis and axis not in names:
                names.append(axis)
        for table in (self.sticks, self.dpad, self.anchors):
            for slot in _SLOT_ORDER:
                item = table.get(slot)
                if item is None or not item.axis or item.axis in names:
                    continue
                names.append(item.axis)
        return tuple(names)

    def first_joint(self) -> str:
        """第一个被映射到"关节"的轴（示教的默认选中轴）。

        跳过锚点轴（``anchors`` 里出现的名字）：示教是对关节松力矩，默认落在锚点上会
        让"按住 RB"变成松锚点，不是用户的预期。
        """
        anchors = {item.axis for item in self.anchors.values() if item.axis}
        for axis in self.axis_bindings:
            if axis and axis not in anchors:
                return axis
        for slot in STICK_SLOTS + DPAD_SLOTS:
            item = self.binding(slot)
            if item is not None and item.axis and item.axis not in anchors:
                return item.axis
        return "J1"

    # ---- 序列化 ----
    def to_json(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "sticks": {slot: item.to_json() for slot, item in self.sticks.items()},
            "dpad": {slot: item.to_json() for slot, item in self.dpad.items()},
            "anchors": {slot: item.to_json() for slot, item in self.anchors.items()},
            "lt_speed": float(self.lt_speed),
            "rt_speed": float(self.rt_speed),
            # 每个已知输入都显式写出（没绑写的 "none"）：不写的话重新读取时会被
            # 出厂默认值补回来，用户"解绑"就存不住。
            "buttons": {
                mode: {
                    button: self.buttons.get(mode, {}).get(button, "none")
                    for button in MODE_INPUTS[mode]
                }
                for mode in MODE_NAMES
            },
            # 按动作存：没绑的轴直接不写；写了空字段的旧格式也兼容。
            "axis_bindings": {
                axis: binding.to_json()
                for axis, binding in self.axis_bindings.items()
                if binding.bound
            },
        }

    @classmethod
    def from_json(cls, raw: object) -> "Mapping":
        """解析一份映射；任何问题都退回默认值，**不抛**。

        容错口径（界面会直接拿它读用户手改过的文件）：

        - 整份不是对象 → 全默认；
        - 缺某个槽位 → 那个槽位用默认；
        - 槽位里 ``axis`` 不是字符串 / 空 → 用默认轴名；
        - ``invert`` 不是 bool（例如 ``"true"`` 字符串）→ 用默认；
        - ``jog_deg_s`` 非数 / 负数（取绝对值）/ 接近 0 → 用默认；
        - 不认识的槽位名与多余字段 → 直接忽略；
        - 没有 ``axis_bindings`` 的旧文件 → 从 ``sticks`` / ``dpad`` 推导。
        """
        if isinstance(raw, Mapping):
            return raw
        default = cls()
        if not isinstance(raw, dict):
            return default
        sticks = _parse_slots(raw.get("sticks"), STICK_SLOTS, default.sticks)
        dpad = _parse_slots(raw.get("dpad"), DPAD_SLOTS, default.dpad)
        axis_raw = raw.get("axis_bindings")
        if isinstance(axis_raw, dict):
            axis_bindings = _parse_axis_bindings(axis_raw)
        else:
            # 旧文件：从**实际写出来的** sticks / dpad 反推。只补缺失的整段，
            # 不拿默认值去覆盖用户手写的那几个槽位。
            axis_bindings = _axis_bindings_from_legacy(
                _provided_slots(raw.get("sticks"), STICK_SLOTS, default.sticks),
                _provided_slots(raw.get("dpad"), DPAD_SLOTS, default.dpad),
            )
        return cls(
            sticks=sticks,
            dpad=dpad,
            anchors=_parse_slots(raw.get("anchors"), ANCHOR_SLOTS, default.anchors),
            lt_speed=_parse_delta(raw.get("lt_speed"), default.lt_speed),
            rt_speed=_parse_delta(raw.get("rt_speed"), default.rt_speed),
            buttons=_parse_buttons(raw.get("buttons")),
            axis_bindings=axis_bindings,
        )


XINPUT_PRESET = Mapping()
"""出厂映射（:class:`Mapping` 的默认值就是它；单独导出是为了"恢复默认"按钮一行搞定）。"""


def _parse_buttons(raw: object) -> dict[str, dict[str, str]]:
    """解析 ``buttons`` 表；**没有这个字段的旧文件**整份退回出厂按键表。

    有这个字段时按"逐模式覆盖"处理：

    - 某个模式整个缺失 / 不是对象 → 该模式用出厂值（兼容手写的半截文件）；
    - 模式存在 → 只认这个模式允许的输入与功能，没写的输入就是"未绑定"
      （``to_json`` 会把每个输入都写出来，所以解绑能存住）；
    - ``"none"`` / 空串 → 解绑；
    - 同一模式里重复的功能 → 保留先出现的那个，后面的忽略。
    """
    if not isinstance(raw, dict):
        return _default_buttons()

    out: dict[str, dict[str, str]] = {}
    for mode in MODE_NAMES:
        mode_raw = raw.get(mode)
        if not isinstance(mode_raw, dict):
            out[mode] = dict(_DEFAULT_BUTTONS[mode])
            continue
        allowed_inputs = MODE_INPUTS[mode]
        table: dict[str, str] = {}
        for button in allowed_inputs:
            value = mode_raw.get(button)
            if not isinstance(value, str):
                continue
            action = _normalize_action(value)
            if not action or action == "none":
                continue
            if not action_allowed(mode, action):
                continue
            if action in table.values():
                continue
            table[button] = action
        out[mode] = table
    return out


def _provided_slots(
    raw: object,
    slots: Sequence[str],
    defaults: dict[str, AxisBinding],
) -> dict[str, AxisBinding]:
    """迁移旧文件时只取**真正写出来的**槽位。

    老文件通常把整张表写全；但手写的半截文件里，缺失槽位的默认值可能和新写
    的槽位冲突（例如只改 left_x=J6，却又被默认 dpad_down=J6 覆盖）。这里缺哪
    个字段就补整张默认表，字段存在时只认它写出来的项。
    """
    if not isinstance(raw, dict):
        return dict(defaults)
    out: dict[str, AxisBinding] = {}
    for slot in slots:
        item = raw.get(slot)
        if item is not None:
            out[slot] = AxisBinding.from_json(item, defaults[slot])
    return out


def _parse_slots(
    raw: object,
    slots: Sequence[str],
    defaults: dict[str, AxisBinding],
) -> dict[str, AxisBinding]:
    """解析一张槽位表：只保留已知槽位，未知键与坏值都不影响其它项。"""
    table = raw if isinstance(raw, dict) else {}
    out: dict[str, AxisBinding] = {}
    for slot in slots:
        fallback = defaults[slot]
        item = table.get(slot)
        out[slot] = fallback if item is None else AxisBinding.from_json(item, fallback)
    return out


def _parse_delta(raw: object, default: float) -> float:
    """解析速度倍率增量：必须是 ±1.0 以内的非零数，否则退回默认。"""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    delta = float(raw)
    if delta == 0.0 or abs(delta) > 1.0:
        return default
    return delta


# --------------------------------------------------------------------------
# 文件读写
# --------------------------------------------------------------------------


def load_mapping(path: Optional[Path] = None) -> Mapping:
    """读 ``gamepad.json``；文件不存在或读坏了 → 返回默认映射且**不写盘**。

    不写盘是刻意的：只是打开程序看一眼，不该悄悄生成一个文件；用户点"保存"才落盘。
    """
    target = Path(path) if path is not None else paths.gamepad_path()
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return Mapping()
    try:
        raw = json.loads(text)
    except (ValueError, TypeError):
        return Mapping()
    return Mapping.from_json(raw)


def save_mapping(mapping: Mapping, path: Optional[Path] = None) -> Path:
    """原子写回映射；返回实际写入的路径（UTF-8 + ``indent=2`` + 结尾换行）。

    复用 :func:`wormcontrol.config.write_json_atomic`：同目录 ``.tmp`` + ``os.replace``
    的做法只留一份实现，掉电/并发时"文件里只有半截 JSON"的风险也就只有一处要盯。
    """
    target = Path(path) if path is not None else paths.gamepad_path()
    write_json_atomic(target, mapping.to_json())
    return target


# --------------------------------------------------------------------------
# 学习模式
# --------------------------------------------------------------------------


def learn_binding(
    state: Optional["PadState"],
    previous: Optional["PadState"] = None,
    *,
    deadzone: float = 0.5,
    buttons: Optional[Sequence[str]] = None,
) -> Optional[tuple[str, str]]:
    """找出"刚按下的键 / 刚推过的轴"，用于"按一下绑定"的学习模式。

    参数
    ----
    ``state``
        当前帧（``None`` = 手柄掉线 → 返回 ``None``）。
    ``previous``
        上一帧。给了它就**只认新动作**（这帧按下、上帧没按下），适合 30~100 Hz 轮询；
        不给就按"现在就是按着的"判定，适合"点一下开始学习，然后等用户按键"的对话框。
    ``deadzone``
        摇杆判定阈值。学绑定比驱动点动用得大（默认 0.5）：用户是**故意推到底**来表达
        "我要绑这根轴"，中途虚推不该抢占。
    ``buttons``
        按键名候选顺序（默认问 :mod:`wormcontrol.input.xinput` 的 ``BUTTON_NAMES``）。

    返回
    ----
    ``("button", "a")`` / ``("axis", "left_x")`` / ``None``（什么都没动）。

    按键优先于摇杆：按一下键本来就是更精确的意图。
    """
    if state is None:
        return None

    for name in _button_order(buttons):
        if not state.pressed(name):
            continue
        if previous is not None and previous.pressed(name):
            continue
        return ("button", name)

    best_slot = ""
    best_magnitude = float(deadzone)
    for slot in STICK_SLOTS:
        magnitude = abs(_stick_value(state, slot))
        if magnitude <= best_magnitude:
            continue
        if previous is not None and abs(_stick_value(previous, slot)) > float(deadzone):
            continue
        best_slot = slot
        best_magnitude = magnitude
    if best_slot:
        return ("axis", best_slot)
    return None


def _button_order(buttons: Optional[Sequence[str]]) -> tuple[str, ...]:
    """按键候选顺序：调用方指定优先，否则用 xinput 的键名表。

    这里**延迟 import**（模块顶层不 import xinput）：映射层是纯数据，不该把"调 Windows
    DLL 的后端"拖进每个 import 它的模块；真正要学绑定的时候 import 一次就够了。
    """
    if buttons is not None:
        return tuple(str(name) for name in buttons)
    from wormcontrol.input.xinput import BUTTON_NAMES

    return tuple(BUTTON_NAMES)


def _stick_value(state: object, slot: str) -> float:
    """读某个摇杆槽位的值（缺字段/非数 → 0.0，别让坏数据打断学习）。"""
    if slot not in STICK_SLOTS:
        return 0.0
    try:
        return float(getattr(state, slot, 0.0))
    except (TypeError, ValueError):
        return 0.0


__all__ = [
    "ACTIONS_BY_MODE",
    "ANCHOR_ACTION_PREFIXES",
    "ANCHOR_SLOTS",
    "BLOCKING_ACTIONS",
    "BUTTON_INPUTS",
    "DPAD_SLOTS",
    "EDGE_ACTIONS",
    "FORMAT",
    "HOLD_ACTIONS",
    "MODE_INPUTS",
    "MODE_NAMES",
    "REPEAT_ACTIONS",
    "STICK_SLOTS",
    "XINPUT_PRESET",
    "AxisActionBinding",
    "AxisBinding",
    "Mapping",
    "action_allowed",
    "learn_binding",
    "load_mapping",
    "save_mapping",
]
