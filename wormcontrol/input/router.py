"""手柄动作路由：``PadState`` → 一串**与界面/会话无关**的 :class:`Action`。

为什么单独一层
--------------

XInput 只回答"手柄现在什么状态"，它不知道"按 A 是记录点还是保持"；界面知道语义，却
不该自己算死区、边沿、长按、限频——两处各写一遍必然走样：掉一个边沿就是**一次点击记
两个点**，漏一个 ``jog_stop`` 就是**松手了机械臂还在动**。

所以这里把"状态 → 动作"独立成纯逻辑：

- **不 import ctypes / Qt / pygame**（``PadState`` 只在类型标注里用到，走
  ``TYPE_CHECKING``），因此本模块在任何机器上都能 import 与单测；
- **不读时钟**：时间由调用方用 ``now``（秒，建议 ``time.monotonic()``）传进来，
  长按与限频于是完全可测；
- 只吐 :class:`Action`，具体怎么落到 ``RigSession`` 由界面决定（本层不依赖 ``hub``，
  也不和 ``hub.session.Phase`` 耦合——那两者各自演进，混在一起改一处动全身）。

``feed`` 的契约
---------------

::

    actions = router.feed(backend.poll(), now)   # 每 20~50 ms 调一次
    for action in actions:
        ...                                   # 按 action.kind 分发

- ``state is None`` = **手柄掉线**：返回一次 ``pad_disconnected`` 并清空内部状态，
  之后一直返回空列表（"全轴保持"是会话层的 failsafe，路由层不越权下运动指令）；
- 同一拍里**急停优先**：``estop`` 触发的那一拍只返回 ``estop``，其它动作全部丢弃，
  避免"先急停、再点动"这种顺序事故；
- ``back`` 整段长按期间只认急停，松手后才恢复其它动作（防止急停时手还压着摇杆）。

按键是**边沿**触发（未按 → 按下才算一次），摇杆与方向键是**电平**触发（按住就持续
给速度），``jog`` 按 ``repeat_hz`` 限频（默认 15 Hz，够跟手又不会把总线刷爆）；
任何一个轴从"在动"变"不动"，一定补且只补一次 ``jog_stop``。

**按键不再写死**：当前模式用哪根键触发哪个功能，来自
:attr:`wormcontrol.input.mapping.Mapping.buttons`（按页面分开，旧文件没有这个字段时用
出厂表，手感与旧版一致）。改键不需要动本模块，只需要换一份映射；本模块只负责把
"功能名"翻译成 :class:`Action`。``Back`` 长按急停仍然写死在这里，不走映射表。

动作词汇（``Action.kind``，界面照着接线即可）
---------------------------------------------

===========================  ==========================================================
``jog``                      ``axis`` 轴名，``value`` 逻辑角速度 °/s（带符号）
``jog_stop``                 ``axis`` 轴名；松手/松杆/模式切换/掉线各情形都靠它
``hold_all``                 全部轴刹停并保持（安全态）
``estop``                    Back 长按 0.8 s（任何模式）
``clear_fault``              清故障/复位
``record_point``             记录当前姿态为一个录制点
``delete_point``             删除选中的录制点
``play``                     开始回放
``stop_playback``            停止回放
``step_prev`` / ``step_next`` 选中并移动到上/下一个录制点
``anchor_clamp``             ``axis`` 锚点轴 → 夹紧
``anchor_release``           ``axis`` 锚点轴 → 松开
``teach_release_start``      ``axis`` 该轴松力矩（按住才松）
``teach_release_end``        ``axis`` 该轴回锁
``teach_all_start``          全部轴松力矩（会掉臂，界面必须自己再加倒计时/确认）
``teach_all_end``            全部轴回锁
``speed_scale_delta``        ``value`` = ±0.1，速度倍率增减
``switch_page``              切换页面
``pad_disconnected``         手柄掉线（每次掉线只报一次）
===========================  ==========================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Optional, Sequence

from wormcontrol.input.mapping import (
    ACTIONS_BY_MODE,
    BLOCKING_ACTIONS,
    DPAD_SLOTS,
    EDGE_ACTIONS,
    HOLD_ACTIONS,
    REPEAT_ACTIONS,
    STICK_SLOTS,
    AxisActionBinding,
    Mapping,
    action_allowed,
)

if TYPE_CHECKING:  # 只为类型标注：运行时绝不把 Windows 手柄后端拖进来
    from wormcontrol.input.xinput import PadState

_TRACKED_BUTTONS: tuple[str, ...] = (
    "a",
    "b",
    "x",
    "y",
    "lb",
    "rb",
    "start",
    "back",
    "dpad_up",
    "dpad_down",
    "dpad_left",
    "dpad_right",
)
"""路由层关心的键（``left_thumb`` / ``right_thumb`` 目前没有语义，不读）。"""

_MIN_JOG_DPS = 0.05
"""小于这个角速度不下发：省得总线被"摇杆抖 0.01°"刷满。"""


class Mode(str, Enum):
    """当前页面决定的手柄语义。

    和 :class:`wormcontrol.hub.session.Phase` **刻意分开**：``Phase`` 是整机的物理相位
    （含 DISCONNECTED / ESTOP），``Mode`` 只表示"这一屏的按键怎么解释"。两者由界面
    各自更新，谁也不去改对方。
    """

    IDLE = "idle"
    """没有页面接管手柄：只留急停与停止回放。"""

    RECORD = "record"
    """录制页：记点/删点/播放/逐步/全松示教。"""

    JOG = "jog"
    """点动页：摇杆与方向键点动、锚点、清故障、速度倍率。"""

    TEACH = "teach"
    """示教：按住 RB 松当前轴，A 记点。"""

    PLAYBACK = "playback"
    """回放中：只留急停与停止回放。"""


@dataclass(frozen=True)
class Action:
    """一条手柄动作（不可变、可比较，方便界面写 ``if``，也方便测试断言序列）。"""

    kind: str
    axis: str = ""
    value: float = 0.0


def _clamp(value: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return low
    if number < low:
        return low
    if number > high:
        return high
    return number


def _apply_deadzone(value: float, deadzone: float) -> float:
    """过死区并**重新拉伸**到 0~1。

    只做"小于死区归零"会让摇杆刚过死区时突变到 0.15 附近的角速度，手感是一顿；重映射
    成 ``(mag - dz) / (1 - dz)`` 之后，杆子从零开始连续加力。
    """
    magnitude = abs(float(value))
    if magnitude <= deadzone:
        return 0.0
    scaled = (magnitude - deadzone) / (1.0 - deadzone)
    return math.copysign(min(1.0, scaled), float(value))


def _put_axis(desired: dict[str, float], axis: str, value: float) -> None:
    """同一根轴可能被两个输入同时驱动（例如摇杆 + 方向键），取绝对值大的那个。"""
    if not axis:
        return
    current = desired.get(axis)
    if current is None or abs(value) > abs(current):
        desired[axis] = value


class GamepadRouter:
    """把 :class:`PadState` 序列翻译成 :class:`Action` 列表（纯逻辑，可单测）。"""

    def __init__(
        self,
        mapping: Mapping,
        *,
        deadzone: float = 0.15,
        long_press_s: float = 0.8,
        repeat_hz: float = 15.0,
        trigger_threshold: float = 0.5,
    ) -> None:
        self._mapping = mapping if isinstance(mapping, Mapping) else Mapping.from_json(mapping)
        self._deadzone = _clamp(deadzone, 0.0, 0.95)
        self._long_press_s = max(0.05, float(long_press_s))
        self._repeat_hz = max(0.0, float(repeat_hz))
        self._trigger_threshold = _clamp(trigger_threshold, 0.0, 1.0)

        self._mode = Mode.IDLE
        self._selected_axis = self._mapping.first_joint()

        self._prev_buttons: set[str] = set()
        # 扳机不是按键，但有"按下/松开"的语义（超过阈值算按下）。单独记一份，
        # 这样"按住 LT 松全部"和"松开 LT 回锁"不依赖任何界面状态。
        self._prev_triggers: set[str] = set()
        self._back_down_since: Optional[float] = None
        self._estop_fired = False

        # 第一拍只建基线：启动瞬间正按着某个键，不该被当成"新按下"。
        self._resync = True

        # 切模式/换映射时，上一种语义里的"按住松力矩"必须先收尾，
        # 否则切走之后轴还松着。标志在 :meth:`feed` 开头消费。
        self._force_end_holds = False

        # 收尾过的"按住"功能必须等用户**先松开**才能再次触发。
        # 否则从录制页按着 LT 切到示教页时，同一根 LT 会立刻重新开始"全部松手"。
        self._blocked_holds: set[str] = set()

        self._disconnected = False

        # 正在点动的轴 → (上次下发的 °/s, 上次下发时刻)；差分出 jog_stop。
        self._jog_last: dict[str, tuple[float, float]] = {}

        # lt / rt 上次发 speed_scale_delta 的时刻（按住重复用）。
        self._speed_last: dict[str, float] = {}

        # 已松力矩、等着回锁的轴（teach_release_start 与 end 必须成对）。
        self._teach_axis: Optional[str] = None

        # 是否已发过 teach_all_start（同理，必须成对收尾）。
        self._teach_all = False

    # ------------------------------------------------------------------
    # 由界面读写的东西
    # ------------------------------------------------------------------
    @property
    def mapping(self) -> Mapping:
        return self._mapping

    @mapping.setter
    def mapping(self, value: Mapping) -> None:
        """运行期换映射（设置页"保存并生效"）。已点动的轴留给下一拍补 ``jog_stop``。"""
        self._mapping = value if isinstance(value, Mapping) else Mapping.from_json(value)
        self._resync = True
        self._force_end_holds = True
        self._speed_last.clear()

    @property
    def mode(self) -> Mode:
        return self._mode

    @mode.setter
    def mode(self, value: Mode | str) -> None:
        """切模式。

        切模式时：

        - 把"当前按住的键"当成新基线（下一拍重新采样，不重放边沿）——这样在录制页按着
          A 切到点动页，不会凭空来一次 ``hold_all``；
        - 复位长按与重复计时器（上一模式的长按进度不能带到新模式）；
        - **故意不清** ``_jog_last`` / ``_teach_axis`` / ``_teach_all``：它们对应的清理
          动作（``jog_stop`` / ``teach_release_end`` / ``teach_all_end``）必须真的发出去，
          否则切走之后轴还在转、还在松力矩。
        """
        new_mode = value if isinstance(value, Mode) else _coerce_mode(value)
        if new_mode is self._mode:
            return
        self._mode = new_mode
        self._prev_buttons = set()
        self._prev_triggers = set()
        self._back_down_since = None
        self._estop_fired = False
        self._speed_last.clear()
        self._resync = True
        self._force_end_holds = True

    @property
    def selected_axis(self) -> str:
        """示教时"按住 RB 松哪一根"（界面在录制页用 D-pad 改它）。"""
        return self._selected_axis

    @selected_axis.setter
    def selected_axis(self, name: str) -> None:
        text = str(name or "").strip()
        if text:
            self._selected_axis = text

    @property
    def active_jog_axes(self) -> tuple[str, ...]:
        """当前正在下发 ``jog`` 的轴（界面可以据此显示"正在动：J1、J3"）。"""
        return tuple(self._jog_last)

    def resync(self) -> None:
        """把"现在按着的键"当成新基线，不产生任何边沿动作。

        用于：设置页暂停完手柄控制后恢复、外部重新接管输入。它不会清 ``jog_last``
        ——还在动的轴应该由调用方先停，或者由下一拍的空状态补 ``jog_stop``。
        """
        self._resync = True
        self._prev_buttons = set()
        self._prev_triggers = set()
        self._back_down_since = None
        self._estop_fired = False
        self._speed_last.clear()

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def feed(self, state: Optional["PadState"], now: float) -> list[Action]:
        """喂一帧手柄状态，返回这一拍要执行的动作（可能为空列表）。"""
        now = float(now)

        if state is None:
            return self._feed_disconnected()

        if self._disconnected:
            self._disconnected = False
            self._resync = True

        actions: list[Action] = []
        buttons = {name for name in _TRACKED_BUTTONS if state.pressed(name)}
        triggers = {
            name
            for name in ("lt", "rt")
            if state.trigger(name) >= self._trigger_threshold
        }

        if self._resync:
            # 只建基线：当前按着的键算"已按下"，这一拍不产生任何边沿动作。
            self._resync = False
            self._prev_buttons = set(buttons)
            self._prev_triggers = set(triggers)
            self._back_down_since = now if "back" in buttons else None
            self._speed_last.clear()
            pressed: set[str] = set()
            trigger_pressed: set[str] = set()
        else:
            pressed = buttons - self._prev_buttons
            trigger_pressed = triggers - self._prev_triggers

        # ---- Back 长按 = 急停（任何模式都生效，且不可重绑）----
        if "back" in buttons:
            if self._back_down_since is None:
                self._back_down_since = now
            elif (
                not self._estop_fired
                and (now - self._back_down_since) >= self._long_press_s - 1e-9
            ):
                self._estop_fired = True
                self._jog_last.clear()
                if self._teach_axis is not None:
                    self._blocked_holds.add("teach_release")
                if self._teach_all:
                    self._blocked_holds.add("teach_all")
                self._teach_axis = None
                self._teach_all = False
                self._prev_buttons = buttons
                self._prev_triggers = triggers
                # 这一拍只返回急停：同拍的其它动作全部丢弃。
                return [Action("estop")]
        else:
            self._back_down_since = None
            self._estop_fired = False

        if self._estop_fired:
            # Back 还按着：整段长按期间只认急停，手抖也不产生任何运动指令。
            self._prev_buttons = buttons
            self._prev_triggers = triggers
            return []

        # ---- 切模式 / 换映射：上一种语义里"按住的松力矩"必须先收尾 ----
        if self._force_end_holds:
            self._force_end_holds = False
            if self._teach_axis is not None:
                actions.append(Action("teach_release_end", axis=self._teach_axis))
                self._teach_axis = None
                self._blocked_holds.add("teach_release")
            if self._teach_all:
                actions.append(Action("teach_all_end"))
                self._teach_all = False
                self._blocked_holds.add("teach_all")
            self._speed_last.clear()

        mode_key = self._mode.value
        blocked = self._action_down(
            mode_key, "jog_stop", buttons, triggers
        )
        desired: dict[str, float] = {}
        if self._mode is Mode.JOG and not blocked:
            self._collect_jog(state, buttons, triggers, desired)

        # 差分必须每个模式都跑：上一模式里还在动的轴，在这一拍补 jog_stop。
        stop_all = (
            self._mapping.axis_names()
            if (
                self._mode is Mode.JOG
                and self._action_pressed(
                    mode_key, "jog_stop", pressed, trigger_pressed
                )
            )
            else ()
        )
        self._apply_jog(desired, now, actions, stop_all)

        self._apply_actions(
            mode_key,
            buttons,
            triggers,
            pressed,
            trigger_pressed,
            now,
            actions,
        )

        self._prev_buttons = buttons
        self._prev_triggers = triggers
        return actions

    # ------------------------------------------------------------------
    # 映射解析：模式 + 功能 → 这一拍该不该触发
    # ------------------------------------------------------------------
    def _input_pressed(
        self,
        name: str,
        pressed: set[str],
        trigger_pressed: set[str],
    ) -> bool:
        """某根输入这一拍是不是"刚按下"（扳机按阈值换算成按下）。"""
        if not name:
            return False
        if name in ("lt", "rt"):
            return name in trigger_pressed
        return name in pressed

    def _input_down(
        self,
        name: str,
        buttons: set[str],
        triggers: set[str],
    ) -> bool:
        """某根输入现在是不是按着（电平）。"""
        if not name:
            return False
        if name in ("lt", "rt"):
            return name in triggers
        return name in buttons

    def _action_pressed(
        self,
        mode_key: str,
        action: str,
        pressed: set[str],
        trigger_pressed: set[str],
    ) -> bool:
        return self._input_pressed(
            self._mapping.button_for(mode_key, action), pressed, trigger_pressed
        )

    def _action_down(
        self,
        mode_key: str,
        action: str,
        buttons: set[str],
        triggers: set[str],
    ) -> bool:
        return self._input_down(
            self._mapping.button_for(mode_key, action), buttons, triggers
        )

    def _apply_actions(
        self,
        mode_key: str,
        buttons: set[str],
        triggers: set[str],
        pressed: set[str],
        trigger_pressed: set[str],
        now: float,
        actions: list[Action],
    ) -> None:
        """按当前模式的按键表发动作。

        动作顺序由 :data:`wormcontrol.input.mapping.ACTIONS_BY_MODE` 决定；同一拍按多个
        键时顺序稳定，方便测试与"先急停后运动"的接线。
        """
        actions_for_mode = list(ACTIONS_BY_MODE.get(mode_key, ()))
        # 参数化锚点（anchor_clamp:L0）不在静态表里，但用户绑了就要处理
        for bound in self._mapping.buttons.get(mode_key, {}).values():
            if (
                bound not in actions_for_mode
                and action_allowed(mode_key, bound)
            ):
                actions_for_mode.append(bound)

        for action in actions_for_mode:
            input_name = self._mapping.button_for(mode_key, action)
            # anchor_clamp:L0 这类参数化动作按前缀归类；其余动作本身就是类名。
            base_action = action.split(":", 1)[0]
            if not input_name:
                # 功能没绑：仍然要让"按住松力矩"收尾（例如运行期换映射）。
                if base_action in HOLD_ACTIONS:
                    self._finish_hold(base_action, actions)
                elif base_action in REPEAT_ACTIONS:
                    self._speed_last.pop(base_action, None)
                continue

            if base_action in EDGE_ACTIONS:
                if self._input_pressed(input_name, pressed, trigger_pressed):
                    actions.append(self._make_action(action))
            elif base_action in HOLD_ACTIONS:
                down = self._input_down(input_name, buttons, triggers)
                if base_action in self._blocked_holds:
                    if down:
                        # 还按着：绝不重新开始，等用户松开。
                        continue
                    self._blocked_holds.discard(base_action)
                if down:
                    self._start_hold(base_action, actions)
                else:
                    self._finish_hold(base_action, actions)
            elif base_action in REPEAT_ACTIONS:
                self._repeat_action(
                    base_action, input_name, buttons, triggers, now, actions
                )
            elif base_action in BLOCKING_ACTIONS:
                # jog_stop 已在上面的点动差分里处理；这里不做边沿动作，
                # 但它在当前模式下"按住"的事实已经通过 _action_down 阻止点动。
                continue

    def _start_hold(self, action: str, actions: list[Action]) -> None:
        if action == "teach_release":
            if self._teach_axis is None:
                self._teach_axis = self._selected_axis
                actions.append(Action("teach_release_start", axis=self._teach_axis))
        elif action == "teach_all":
            if not self._teach_all:
                self._teach_all = True
                actions.append(Action("teach_all_start"))

    def _finish_hold(self, action: str, actions: list[Action]) -> None:
        if action == "teach_release":
            if self._teach_axis is not None:
                actions.append(Action("teach_release_end", axis=self._teach_axis))
                self._teach_axis = None
        elif action == "teach_all":
            if self._teach_all:
                self._teach_all = False
                actions.append(Action("teach_all_end"))

    def _repeat_action(
        self,
        action: str,
        input_name: str,
        buttons: set[str],
        triggers: set[str],
        now: float,
        actions: list[Action],
    ) -> None:
        if not self._input_down(input_name, buttons, triggers):
            self._speed_last.pop(action, None)
            return
        delta = float(
            self._mapping.lt_speed if action == "speed_down" else self._mapping.rt_speed
        )
        if delta == 0.0:
            self._speed_last.pop(action, None)
            return
        interval = (1.0 / self._repeat_hz) if self._repeat_hz > 0 else 0.0
        last = self._speed_last.get(action)
        if last is None or (now - last) >= interval - 1e-9:
            actions.append(Action("speed_scale_delta", value=round(delta, 3)))
            self._speed_last[action] = now

    def _make_action(self, action: str) -> Action:
        """把映射里的功能名翻成 :class:`Action`（锚点要带上轴名）。

        ``anchor_clamp:L0`` 这种带后缀的写法直接取后缀；旧版的 ``anchor_clamp``
        （固定 L8）仍然按 ``anchors["rb"]`` 解析，保证老文件可用。
        """
        if action.startswith("anchor_clamp:"):
            return Action("anchor_clamp", axis=action.split(":", 1)[1])
        if action.startswith("anchor_release:"):
            return Action("anchor_release", axis=action.split(":", 1)[1])
        if action == "anchor_clamp":
            return Action(action, axis=self._anchor_axis("rb"))
        if action == "anchor_release":
            return Action(action, axis=self._anchor_axis("lb"))
        return Action(action)

    def _anchor_axis(self, slot: str) -> str:
        binding = self._mapping.anchors.get(slot)
        return binding.axis if binding is not None else ""

    # ------------------------------------------------------------------
    # 掉线
    # ------------------------------------------------------------------
    def _feed_disconnected(self) -> list[Action]:
        """``feed(None)``：第一次返回 ``pad_disconnected``，之后返回空列表。"""
        if self._disconnected:
            return []
        self._disconnected = True
        self._prev_buttons = set()
        self._prev_triggers = set()
        self._back_down_since = None
        self._estop_fired = False
        self._speed_last.clear()
        # 掉线时不再补 jog_stop：会话层的 failsafe 会直接全轴保持，这里补发只会和它抢。
        self._jog_last.clear()
        self._teach_axis = None
        self._teach_all = False
        self._resync = True
        return [Action("pad_disconnected")]

    # ------------------------------------------------------------------
    # 点动
    # ------------------------------------------------------------------
    def _collect_jog(
        self,
        state: "PadState",
        buttons: set[str],
        triggers: set[str],
        desired: dict[str, float],
    ) -> None:
        """把**动作绑定**翻译成"想要的角速度"（°/s，带符号）。

        新表（``axis_bindings``）按动作存：J1 绑左摇杆就是模拟量，绑 A/B 就是两个
        按键。旧表（``sticks`` / ``dpad``）只在手写的老 ``Mapping`` 对象里还会走到，
        用于兜底。

        "按住停"由 :meth:`feed` 里的 ``jog_stop`` 功能统一判断，不在这里写死 B——
        否则用户把 B 改成别的功能后，它还会莫名其妙地继续挡点动。
        """
        if self._mapping.axis_bindings:
            for axis, binding in self._mapping.axis_bindings.items():
                value = self._axis_binding_speed(
                    state, binding, buttons, triggers
                )
                if value:
                    _put_axis(desired, axis, value)
            return

        # ---- 旧文件兜底（正常 from_json 会先迁移成 axis_bindings）----
        for slot in STICK_SLOTS:
            binding = self._mapping.sticks.get(slot)
            if binding is None:
                continue
            value = _apply_deadzone(_stick_value(state, slot), self._deadzone)
            if value == 0.0:
                continue
            speed = value * abs(float(binding.jog_deg_s))
            _put_axis(desired, binding.axis, -speed if binding.invert else speed)

        for slot in DPAD_SLOTS:
            binding = self._mapping.dpad.get(slot)
            if binding is None or slot not in buttons:
                continue
            # 方向键是"按住给固定速度"，不是模拟量，所以不参与死区与比例。
            speed = abs(float(binding.jog_deg_s))
            _put_axis(desired, binding.axis, -speed if binding.invert else speed)

    def _axis_binding_speed(
        self,
        state: "PadState",
        binding: AxisActionBinding,
        buttons: set[str],
        triggers: set[str],
    ) -> float:
        """一根轴这一拍应该给多少 °/s（正负号已算好）。

        输入类型决定手感：

        - 摇杆轴：模拟量，过死区后按行程比例；反方向自动取反；
        - 按键 / 扳机：固定速度，扳机按阈值算"按下"（用户选的语义）。
        """
        positive = str(getattr(binding, "positive", "") or "")
        negative = str(getattr(binding, "negative", "") or "")
        speed = abs(float(getattr(binding, "speed_deg_s", 8.0)))
        invert = bool(getattr(binding, "invert", False))
        if not positive:
            return 0.0

        if positive in STICK_SLOTS:
            value = _apply_deadzone(_stick_value(state, positive), self._deadzone)
            if value == 0.0:
                return 0.0
            value *= speed
            return -value if invert else value

        pos_down = self._input_down(positive, buttons, triggers)
        neg_down = bool(negative) and self._input_down(negative, buttons, triggers)
        if pos_down and neg_down:
            # 两个方向一起按：当成"不想动"，交给差分补 jog_stop。
            return 0.0
        if pos_down:
            return -speed if invert else speed
        if neg_down:
            return speed if invert else -speed
        return 0.0

    def _apply_jog(
        self,
        desired: dict[str, float],
        now: float,
        actions: list[Action],
        stop_all_axes: Sequence[str] = (),
    ) -> None:
        """差分下发：限频发 ``jog``，任何"不再在动"的轴补一次 ``jog_stop``。"""
        for axis in stop_all_axes:
            actions.append(Action("jog_stop", axis=axis))
            self._jog_last.pop(axis, None)

        interval = (1.0 / self._repeat_hz) if self._repeat_hz > 0 else 0.0
        for axis, value in desired.items():
            speed = round(float(value), 2)
            if abs(speed) < _MIN_JOG_DPS:
                continue
            last = self._jog_last.get(axis)
            if last is None or (now - last[1]) >= interval - 1e-9:
                actions.append(Action("jog", axis=axis, value=speed))
                self._jog_last[axis] = (speed, now)

        for axis in list(self._jog_last):
            if axis in desired and abs(desired[axis]) >= _MIN_JOG_DPS:
                continue
            actions.append(Action("jog_stop", axis=axis))
            self._jog_last.pop(axis, None)

def _coerce_mode(value: object) -> Mode:
    """把 ``"jog"`` / ``"JOG"`` 这类字符串转成 :class:`Mode`（坏值报中文错误）。"""
    text = str(value).strip().lower()
    for item in Mode:
        if item.value == text or item.name.lower() == text:
            return item
    known = "、".join(item.value for item in Mode)
    raise ValueError(f"未知手柄模式 {value!r}（只支持 {known}）")


def _stick_value(state: object, slot: str) -> float:
    """读某个摇杆槽位的值（缺字段/非数 → 0.0）。"""
    try:
        return float(getattr(state, slot, 0.0))
    except (TypeError, ValueError):
        return 0.0


__all__ = [
    "Action",
    "GamepadRouter",
    "Mode",
]
