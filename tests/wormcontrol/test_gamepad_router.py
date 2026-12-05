"""手柄路由：死区、边沿、长按急停、点动限频、模式过滤、掉线与重连。

这些用例全在假手柄上跑（:class:`wormcontrol.input.fake.FakeBackend` + 手工造帧），
不需要插手柄、不需要 Windows DLL、也不碰 Qt，因此任何机器上都能跑。
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.input.fake import FakeBackend  # noqa: E402
from wormcontrol.input.mapping import (  # noqa: E402
    XINPUT_PRESET,
    AxisActionBinding,
    Mapping,
)
from wormcontrol.input.router import Action, GamepadRouter, Mode  # noqa: E402
from wormcontrol.input.xinput import BUTTON_NAMES, PadState  # noqa: E402

_IDLE = PadState()
"""什么都不按、摇杆回中。"""


def pad(
    *names: str,
    lt: float = 0.0,
    rt: float = 0.0,
    lx: float = 0.0,
    ly: float = 0.0,
    rx: float = 0.0,
    ry: float = 0.0,
) -> PadState:
    """按名字造一帧（按键名 → 位掩码；扳机给 0~1 浮点，内部换成 0~255）。"""
    mask = 0
    for name in names:
        mask |= BUTTON_NAMES[name]
    return PadState(
        buttons=mask,
        left_trigger=int(round(max(0.0, min(1.0, lt)) * 255)),
        right_trigger=int(round(max(0.0, min(1.0, rt)) * 255)),
        left_x=lx,
        left_y=ly,
        right_x=rx,
        right_y=ry,
    )


class Clock:
    """测试时钟：显式推进，用例里不出现 ``time.time()``。"""

    def __init__(self, step: float = 0.05) -> None:
        self.t = 0.0
        self.step = float(step)

    def tick(self, dt: float | None = None) -> float:
        self.t += self.step if dt is None else float(dt)
        return self.t


def make_router(
    mode: Mode = Mode.RECORD,
    mapping: Mapping | None = None,
    **kwargs: object,
) -> GamepadRouter:
    """造一个已进入 ``mode``、并且"空喂了一拍"的路由器。

    为什么要先喂一拍空状态：路由器（以及每次切模式之后）的第一拍**只建基线**，不产生
    边沿。真实界面里这一拍就是定时器的下一次触发。用例里补上它，后续断言才只跟被测
    行为有关。
    """
    chosen: Mapping = XINPUT_PRESET if mapping is None else mapping
    router = GamepadRouter(chosen, **kwargs)  # type: ignore[arg-type]
    router.mode = mode
    router.feed(_IDLE, 0.0)
    return router


def mapping_with_axis(axis: str, binding: AxisActionBinding) -> Mapping:
    """在出厂映射上改一根轴的点动绑定。"""
    return replace(
        XINPUT_PRESET,
        axis_bindings={**XINPUT_PRESET.axis_bindings, axis: binding},
    )


class TestDeadzone(unittest.TestCase):
    def test_small_deflection_is_ignored(self) -> None:
        router = make_router(Mode.JOG)
        self.assertEqual(router.feed(pad(lx=0.1), 0.05), [])
        self.assertEqual(router.feed(pad(lx=0.1, ly=-0.12), 0.10), [])

    def test_deadzone_rescales_instead_of_jumping(self) -> None:
        router = make_router(Mode.JOG)
        actions = router.feed(pad(lx=0.5), 0.05)
        expected = (0.5 - 0.15) / (1.0 - 0.15) * 8.0
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].kind, "jog")
        self.assertEqual(actions[0].axis, "J1")
        self.assertAlmostEqual(actions[0].value, expected, places=2)

    def test_releasing_into_deadzone_emits_stop(self) -> None:
        clock = Clock()
        router = make_router(Mode.JOG)
        self.assertEqual(
            router.feed(pad(lx=1.0), clock.tick()), [Action("jog", axis="J1", value=8.0)]
        )
        self.assertEqual(
            router.feed(pad(lx=0.1), clock.tick()), [Action("jog_stop", axis="J1")]
        )

    def test_dpad_is_fixed_speed_without_deadzone(self) -> None:
        router = make_router(Mode.JOG)
        self.assertEqual(
            router.feed(pad("dpad_up"), 0.05), [Action("jog", axis="J5", value=8.0)]
        )


class TestEdges(unittest.TestCase):
    def test_anchor_edge_fires_once(self) -> None:
        clock = Clock()
        router = make_router(Mode.JOG)
        self.assertEqual(
            router.feed(pad("lb"), clock.tick()),
            [Action("anchor_release", axis="L8")],
        )
        self.assertEqual(router.feed(pad("lb"), clock.tick()), [])
        self.assertEqual(router.feed(pad("lb"), clock.tick()), [])

    def test_button_must_be_released_before_it_fires_again(self) -> None:
        clock = Clock()
        router = make_router(Mode.RECORD)
        self.assertEqual(router.feed(pad("a"), clock.tick()), [Action("record_point")])
        self.assertEqual(router.feed(_IDLE, clock.tick()), [])
        self.assertEqual(router.feed(pad("a"), clock.tick()), [Action("record_point")])

    def test_two_buttons_in_one_tick_fire_in_documented_order(self) -> None:
        router = make_router(Mode.RECORD)
        self.assertEqual(
            router.feed(pad("a", "x"), 0.05),
            [Action("record_point"), Action("delete_point")],
        )


class TestEstop(unittest.TestCase):
    def test_long_press_fires_exactly_once(self) -> None:
        router = make_router(Mode.RECORD)
        self.assertEqual(router.feed(pad("back"), 0.05), [])
        self.assertEqual(router.feed(pad("back"), 0.60), [])
        self.assertEqual(router.feed(pad("back"), 0.90), [Action("estop")])
        self.assertEqual(router.feed(pad("back"), 1.20), [])

    def test_short_press_does_nothing(self) -> None:
        router = make_router(Mode.RECORD)
        self.assertEqual(router.feed(pad("back"), 0.05), [])
        self.assertEqual(router.feed(_IDLE, 0.30), [])
        self.assertEqual(router.feed(pad("a"), 0.35), [Action("record_point")])

    def test_works_in_every_mode(self) -> None:
        for mode in Mode:
            router = make_router(mode)
            self.assertEqual(router.feed(pad("back"), 0.05), [])
            self.assertEqual(
                router.feed(pad("back"), 0.90),
                [Action("estop")],
                f"{mode.value} 模式下长按 Back 必须急停",
            )

    def test_suppresses_other_actions_in_the_same_tick(self) -> None:
        router = make_router(Mode.RECORD)
        self.assertEqual(router.feed(pad("back"), 0.05), [])
        # 同一拍：A 第一次按下（本来要 record_point）+ 长按到点（要 estop）
        self.assertEqual(router.feed(pad("back", "a"), 0.95), [Action("estop")])

    def test_stops_the_jog_stream(self) -> None:
        router = make_router(Mode.JOG)
        self.assertEqual(
            router.feed(pad(lx=1.0), 0.05), [Action("jog", axis="J1", value=8.0)]
        )
        self.assertEqual(router.feed(pad("back", lx=1.0), 0.10), [])
        self.assertEqual(router.feed(pad("back", lx=1.0), 1.00), [Action("estop")])
        # 手还压着 Back（也还压着摇杆）：整段长按期间不再出任何动作
        self.assertEqual(router.feed(pad("back", lx=1.0), 1.10), [])


class TestJogStream(unittest.TestCase):
    def test_rate_limited_and_repeats(self) -> None:
        clock = Clock()
        router = make_router(Mode.JOG, repeat_hz=15.0)  # 间隔 66.7 ms
        self.assertEqual(
            router.feed(pad(lx=1.0), clock.tick(0.05)),
            [Action("jog", axis="J1", value=8.0)],
        )
        self.assertEqual(router.feed(pad(lx=1.0), clock.tick(0.02)), [])
        self.assertEqual(
            router.feed(pad(lx=1.0), clock.tick(0.05)),
            [Action("jog", axis="J1", value=8.0)],
        )

    def test_release_emits_one_stop_then_silence(self) -> None:
        clock = Clock()
        router = make_router(Mode.JOG)
        router.feed(pad(lx=1.0), clock.tick())
        self.assertEqual(
            router.feed(_IDLE, clock.tick()), [Action("jog_stop", axis="J1")]
        )
        self.assertEqual(router.feed(_IDLE, clock.tick()), [])

    def test_two_sticks_drive_two_axes_in_order(self) -> None:
        router = make_router(Mode.JOG)
        self.assertEqual(
            router.feed(pad(lx=1.0, rx=-1.0), 0.05),
            [
                Action("jog", axis="J1", value=8.0),
                Action("jog", axis="J3", value=-8.0),
            ],
        )

    def test_axis_and_sign_come_from_mapping(self) -> None:
        mapping = mapping_with_axis(
            "J1", AxisActionBinding("left_x", "left_x", invert=True, speed_deg_s=3.0)
        )
        router = make_router(Mode.JOG, mapping)
        self.assertEqual(
            router.feed(pad(lx=1.0), 0.05), [Action("jog", axis="J1", value=-3.0)]
        )

    def test_b_stops_every_mapped_axis(self) -> None:
        clock = Clock()
        router = make_router(Mode.JOG)
        router.feed(pad(lx=1.0), clock.tick())
        actions = router.feed(pad("b", lx=1.0), clock.tick())
        expected_axes = set(XINPUT_PRESET.axis_names())
        self.assertTrue(all(item.kind == "jog_stop" for item in actions))
        self.assertEqual({item.axis for item in actions}, expected_axes)
        self.assertEqual(len(actions), len(expected_axes), "每个轴只停一次")

    def test_b_held_blocks_jog(self) -> None:
        clock = Clock()
        router = make_router(Mode.JOG)
        router.feed(pad("b"), clock.tick())
        self.assertEqual(router.feed(pad("b", lx=1.0), clock.tick()), [])


class TestJogMode(unittest.TestCase):
    def test_single_shot_buttons(self) -> None:
        router = make_router(Mode.JOG)
        self.assertEqual(router.feed(pad("a"), 0.05), [Action("hold_all")])
        self.assertEqual(router.feed(_IDLE, 0.06), [])
        self.assertEqual(router.feed(pad("y"), 0.07), [Action("clear_fault")])
        self.assertEqual(router.feed(_IDLE, 0.08), [])
        self.assertEqual(router.feed(pad("start"), 0.09), [Action("switch_page")])
        self.assertEqual(router.feed(_IDLE, 0.10), [])
        self.assertEqual(router.feed(pad("x"), 0.11), [])

    def test_anchor_buttons_map_to_clamp_and_release(self) -> None:
        clock = Clock()
        router = make_router(Mode.JOG)
        self.assertEqual(
            router.feed(pad("rb"), clock.tick()),
            [Action("anchor_clamp", axis="L8")],
        )
        self.assertEqual(router.feed(_IDLE, clock.tick()), [])
        self.assertEqual(
            router.feed(pad("lb"), clock.tick()),
            [Action("anchor_release", axis="L8")],
        )

    def test_speed_scale_repeats_while_held(self) -> None:
        clock = Clock()
        router = make_router(Mode.JOG)
        self.assertEqual(
            router.feed(pad(rt=1.0), clock.tick(0.05)),
            [Action("speed_scale_delta", value=0.1)],
        )
        self.assertEqual(router.feed(pad(rt=1.0), clock.tick(0.02)), [])
        self.assertEqual(
            router.feed(pad(rt=1.0), clock.tick(0.05)),
            [Action("speed_scale_delta", value=0.1)],
        )
        self.assertEqual(router.feed(_IDLE, clock.tick(0.02)), [])
        self.assertEqual(
            router.feed(pad(rt=1.0), clock.tick(0.02)),
            [Action("speed_scale_delta", value=0.1)],
            "松开再按应当立刻生效，不必等限频窗口",
        )

    def test_lt_slows_down(self) -> None:
        router = make_router(Mode.JOG)
        self.assertEqual(
            router.feed(pad(lt=1.0), 0.05),
            [Action("speed_scale_delta", value=-0.1)],
        )


class TestRecordMode(unittest.TestCase):
    def test_bindings(self) -> None:
        router = make_router(Mode.RECORD)
        steps = [
            (pad("a"), [Action("record_point")]),
            (_IDLE, []),
            (pad("x"), [Action("delete_point")]),
            (_IDLE, []),
            (pad("y"), [Action("play")]),
            (_IDLE, []),
            (pad("b"), [Action("stop_playback")]),
            (_IDLE, []),
            (pad("lb"), [Action("hold_all")]),
            (_IDLE, []),
            (pad("dpad_up"), [Action("step_prev")]),
            (_IDLE, []),
            (pad("dpad_down"), [Action("step_next")]),
            (_IDLE, []),
            (pad("start"), [Action("switch_page")]),
        ]
        for index, (state, expected) in enumerate(steps):
            self.assertEqual(
                router.feed(state, 0.05 * (index + 1)), expected, f"第 {index} 步"
            )

    def test_rb_is_unbound_and_sticks_are_ignored(self) -> None:
        router = make_router(Mode.RECORD)
        self.assertEqual(router.feed(pad("rb"), 0.05), [])
        self.assertEqual(router.feed(pad(lx=1.0, rx=1.0), 0.10), [])

    def test_lt_holds_and_releases_all_teach(self) -> None:
        clock = Clock()
        router = make_router(Mode.RECORD)
        self.assertEqual(
            router.feed(pad(lt=1.0), clock.tick()), [Action("teach_all_start")]
        )
        self.assertEqual(router.feed(pad(lt=1.0), clock.tick()), [])
        self.assertEqual(router.feed(_IDLE, clock.tick()), [Action("teach_all_end")])
        self.assertEqual(router.feed(_IDLE, clock.tick()), [])


class TestTeachMode(unittest.TestCase):
    def test_hold_rb_releases_selected_axis(self) -> None:
        clock = Clock()
        router = make_router(Mode.TEACH)
        self.assertEqual(router.selected_axis, "J1")
        self.assertEqual(
            router.feed(pad("rb"), clock.tick()),
            [Action("teach_release_start", axis="J1")],
        )
        self.assertEqual(router.feed(pad("rb"), clock.tick()), [])
        self.assertEqual(
            router.feed(_IDLE, clock.tick()), [Action("teach_release_end", axis="J1")]
        )

    def test_selected_axis_is_honoured(self) -> None:
        router = make_router(Mode.TEACH)
        router.selected_axis = "J3"
        self.assertEqual(
            router.feed(pad("rb"), 0.05), [Action("teach_release_start", axis="J3")]
        )

    def test_a_records_a_point(self) -> None:
        router = make_router(Mode.TEACH)
        self.assertEqual(router.feed(pad("a"), 0.05), [Action("record_point")])

    def test_leaving_mode_ends_the_release(self) -> None:
        clock = Clock()
        router = make_router(Mode.TEACH)
        router.feed(pad("rb"), clock.tick())
        router.mode = Mode.JOG
        self.assertEqual(
            router.feed(pad("rb"), clock.tick()),
            [Action("teach_release_end", axis="J1")],
        )


class TestIdleAndPlayback(unittest.TestCase):
    def test_only_stop_playback_and_estop(self) -> None:
        for mode in (Mode.IDLE, Mode.PLAYBACK):
            router = make_router(mode)
            for index, name in enumerate(("a", "lb", "y", "start")):
                self.assertEqual(
                    router.feed(pad(name), 0.05 * (index + 1)),
                    [],
                    f"{mode.value} 模式下 {name} 不该有动作",
                )
                router.feed(_IDLE, 0.05 * (index + 1) + 0.01)
            self.assertEqual(router.feed(pad("b"), 1.00), [Action("stop_playback")])


class TestModeSwitch(unittest.TestCase):
    def test_held_button_is_not_replayed_in_new_mode(self) -> None:
        clock = Clock()
        router = make_router(Mode.RECORD)
        self.assertEqual(router.feed(pad("a"), clock.tick()), [Action("record_point")])
        router.mode = Mode.JOG
        self.assertEqual(router.feed(pad("a"), clock.tick()), [])
        self.assertEqual(router.feed(_IDLE, clock.tick()), [])
        self.assertEqual(router.feed(pad("a"), clock.tick()), [Action("hold_all")])

    def test_residual_jog_is_stopped(self) -> None:
        clock = Clock()
        router = make_router(Mode.JOG)
        router.feed(pad(lx=1.0), clock.tick())
        router.mode = Mode.RECORD
        self.assertEqual(
            router.feed(_IDLE, clock.tick()), [Action("jog_stop", axis="J1")]
        )

    def test_leaving_record_ends_teach_all(self) -> None:
        clock = Clock()
        router = make_router(Mode.RECORD)
        router.feed(pad(lt=1.0), clock.tick())
        router.mode = Mode.IDLE
        self.assertEqual(router.feed(_IDLE, clock.tick()), [Action("teach_all_end")])

    def test_mode_accepts_strings_and_rejects_junk(self) -> None:
        router = make_router(Mode.RECORD)
        router.mode = "jog"
        self.assertIs(router.mode, Mode.JOG)
        with self.assertRaises(ValueError):
            router.mode = "no-such-mode"


class TestDisconnect(unittest.TestCase):
    def test_reports_once(self) -> None:
        router = make_router(Mode.RECORD)
        self.assertEqual(router.feed(None, 0.05), [Action("pad_disconnected")])
        self.assertEqual(router.feed(None, 0.10), [])

    def test_reconnect_resumes_normally(self) -> None:
        clock = Clock()
        router = make_router(Mode.RECORD)
        self.assertEqual(router.feed(None, clock.tick()), [Action("pad_disconnected")])
        self.assertEqual(router.feed(_IDLE, clock.tick()), [])
        self.assertEqual(router.feed(pad("a"), clock.tick()), [Action("record_point")])

    def test_held_button_at_reconnect_needs_a_fresh_press(self) -> None:
        clock = Clock()
        router = make_router(Mode.RECORD)
        self.assertEqual(router.feed(None, clock.tick()), [Action("pad_disconnected")])
        self.assertEqual(router.feed(pad("a"), clock.tick()), [], "重连第一拍只建基线")
        self.assertEqual(router.feed(pad("a"), clock.tick()), [])
        self.assertEqual(router.feed(_IDLE, clock.tick()), [])
        self.assertEqual(router.feed(pad("a"), clock.tick()), [Action("record_point")])

    def test_disconnect_clears_jog_state(self) -> None:
        clock = Clock()
        router = make_router(Mode.JOG)
        router.feed(pad(lx=1.0), clock.tick())
        self.assertEqual(router.feed(None, clock.tick()), [Action("pad_disconnected")])
        self.assertEqual(
            router.feed(pad(lx=1.0), clock.tick()),
            [Action("jog", axis="J1", value=8.0)],
            "重连后重新起手（jog 状态已在掉线时清空）",
        )


class TestFakeBackend(unittest.TestCase):
    def test_scripted_states_stop_at_the_last_one(self) -> None:
        backend = FakeBackend.scripted([pad("a"), pad("b"), pad("x")])
        self.assertEqual(backend.poll(), pad("a"))
        self.assertEqual(backend.poll(), pad("b"))
        self.assertEqual(backend.poll(), pad("x"))
        self.assertEqual(backend.poll(), pad("x"))
        backend.push(pad("y"))
        self.assertEqual(backend.poll(), pad("y"))
        self.assertEqual(backend.poll(), pad("y"))

    def test_empty_script_means_no_gamepad(self) -> None:
        backend = FakeBackend()
        self.assertTrue(backend.available())
        self.assertIsNone(backend.poll())
        self.assertIsNone(backend.poll())

    def test_vibrate_is_recorded(self) -> None:
        backend = FakeBackend()
        backend.vibrate(0.6, 0.0)
        backend.vibrate(1.0, 1.0)
        self.assertEqual(backend.vibrations, [(0.6, 0.0), (1.0, 1.0)])

    def test_clear_simulates_unplug(self) -> None:
        backend = FakeBackend.scripted([pad("a")])
        self.assertIsNotNone(backend.poll())
        backend.clear()
        self.assertIsNone(backend.poll())


class TestEndToEnd(unittest.TestCase):
    def test_scripted_tape_yields_one_record_point(self) -> None:
        """假手柄跑一整段脚本：摇杆抖动与长按都不该变成多余的动作。"""
        backend = FakeBackend.scripted(
            [
                _IDLE,
                pad("a"),
                pad("a"),
                pad("a"),
                _IDLE,
                _IDLE,
            ]
        )
        router = GamepadRouter(XINPUT_PRESET)
        router.mode = Mode.RECORD
        clock = Clock(step=0.03)
        kinds: list[str] = []
        for _ in range(6):
            frame = backend.poll()
            kinds.extend(action.kind for action in router.feed(frame, clock.tick()))
        self.assertEqual(kinds, ["record_point"])


if __name__ == "__main__":
    unittest.main()
