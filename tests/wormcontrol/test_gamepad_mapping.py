"""手柄映射：出厂表、JSON 往返、坏文件容错、按一下学习绑定。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.input.mapping import (  # noqa: E402
    STICK_SLOTS,
    XINPUT_PRESET,
    AxisActionBinding,
    AxisBinding,
    Mapping,
    learn_binding,
    load_mapping,
    save_mapping,
)
from wormcontrol.input.xinput import BUTTON_NAMES, PadState  # noqa: E402


def pad(
    *names: str,
    lx: float = 0.0,
    ly: float = 0.0,
    rx: float = 0.0,
    ry: float = 0.0,
) -> PadState:
    """按名字造一帧 ``PadState``（学习绑定只关心键与摇杆）。"""
    mask = 0
    for name in names:
        mask |= BUTTON_NAMES[name]
    return PadState(buttons=mask, left_x=lx, left_y=ly, right_x=rx, right_y=ry)


class TestPadState(unittest.TestCase):
    """``PadState`` 的按键查询与归一化（归一化错了，后面全错）。"""

    def test_pressed_is_case_insensitive_and_tolerates_junk(self) -> None:
        state = pad("a", "dpad_left")
        self.assertTrue(state.pressed("a"))
        self.assertTrue(state.pressed("DPAD_LEFT"))
        self.assertFalse(state.pressed("b"))
        self.assertFalse(state.pressed("no-such-button"))

    def test_pressed_names_follow_table_order(self) -> None:
        self.assertEqual(pad("a", "start").pressed_names, ("a", "start"))

    def test_trigger_scale(self) -> None:
        state = PadState(left_trigger=255, right_trigger=128)
        self.assertAlmostEqual(state.trigger("lt"), 1.0)
        self.assertAlmostEqual(state.trigger("rt"), 128 / 255, places=6)
        self.assertEqual(state.trigger("nope"), 0.0)

    def test_from_raw_keeps_xinput_up_is_positive(self) -> None:
        state = PadState.from_raw(0x1000, 255, 0, 32767, -32768, 0, 16384)
        self.assertTrue(state.pressed("a"))
        self.assertEqual(state.left_trigger, 255)
        self.assertAlmostEqual(state.left_x, 1.0)
        self.assertAlmostEqual(state.left_y, -1.0)
        self.assertAlmostEqual(state.right_x, 0.0)
        self.assertAlmostEqual(state.right_y, 0.5, places=3)


class TestPreset(unittest.TestCase):
    """出厂映射表就是界面上要展示的那张表，字段名/轴名不能随手改。"""

    def test_sticks_drive_j1_to_j4(self) -> None:
        preset = XINPUT_PRESET
        self.assertEqual(preset.sticks["left_x"].axis, "J1")
        self.assertEqual(preset.sticks["left_y"].axis, "J2")
        self.assertEqual(preset.sticks["right_x"].axis, "J3")
        self.assertEqual(preset.sticks["right_y"].axis, "J4")
        self.assertEqual(preset.sticks["left_x"].jog_deg_s, 8.0)
        self.assertFalse(preset.sticks["left_x"].invert)

    def test_dpad_drives_j5_to_j7_and_l0(self) -> None:
        preset = XINPUT_PRESET
        self.assertEqual(preset.dpad["dpad_up"].axis, "J5")
        self.assertEqual(preset.dpad["dpad_down"].axis, "J6")
        self.assertEqual(preset.dpad["dpad_left"].axis, "J7")
        self.assertEqual(preset.dpad["dpad_right"].axis, "L0")
        self.assertLess(preset.dpad["dpad_right"].jog_deg_s, 8.0, "锚点要慢一些")

    def test_rb_is_clamp_and_lb_is_release(self) -> None:
        preset = XINPUT_PRESET
        self.assertEqual(preset.anchors["rb"].axis, "L8")
        self.assertEqual(preset.anchors["lb"].axis, "L8")
        self.assertFalse(preset.anchors["rb"].invert, "RB = 正向 = 夹紧")
        self.assertTrue(preset.anchors["lb"].invert, "LB = 反向 = 松开")

    def test_speed_deltas(self) -> None:
        self.assertAlmostEqual(XINPUT_PRESET.lt_speed, -0.1)
        self.assertAlmostEqual(XINPUT_PRESET.rt_speed, 0.1)

    def test_axis_names_are_deduplicated_and_ordered(self) -> None:
        self.assertEqual(
            XINPUT_PRESET.axis_names(),
            ("J1", "J2", "J3", "J4", "J5", "J6", "J7", "L0", "L8"),
        )

    def test_first_joint_skips_anchor_axes(self) -> None:
        self.assertEqual(XINPUT_PRESET.first_joint(), "J1")
        moved = replace(
            XINPUT_PRESET,
            axis_bindings={
                "L8": AxisActionBinding("left_x", "left_x"),
                "J2": XINPUT_PRESET.axis_bindings["J2"],
            },
        )
        self.assertEqual(moved.first_joint(), "J2")

    def test_binding_lookup(self) -> None:
        self.assertIsNotNone(XINPUT_PRESET.binding("lb"))
        self.assertIsNotNone(XINPUT_PRESET.binding("dpad_up"))
        self.assertIsNotNone(XINPUT_PRESET.binding("left_y"))
        self.assertIsNone(XINPUT_PRESET.binding("nope"))


class TestJsonRoundTrip(unittest.TestCase):
    def test_dict_round_trip_is_lossless(self) -> None:
        again = Mapping.from_json(XINPUT_PRESET.to_json())
        self.assertEqual(again, XINPUT_PRESET)

    def test_custom_mapping_round_trip(self) -> None:
        custom = replace(
            XINPUT_PRESET,
            sticks={
                **XINPUT_PRESET.sticks,
                "left_x": AxisBinding("J6", invert=True, jog_deg_s=3.5),
            },
            lt_speed=-0.2,
            rt_speed=0.05,
        )
        again = Mapping.from_json(json.loads(json.dumps(custom.to_json())))
        self.assertEqual(again.sticks["left_x"].axis, "J6")
        self.assertTrue(again.sticks["left_x"].invert)
        self.assertAlmostEqual(again.sticks["left_x"].jog_deg_s, 3.5)
        self.assertAlmostEqual(again.lt_speed, -0.2)
        self.assertAlmostEqual(again.rt_speed, 0.05)

    def test_file_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "gamepad.json"
            save_mapping(XINPUT_PRESET, path)
            again = load_mapping(path)
        self.assertEqual(again, XINPUT_PRESET)

    def test_saved_file_is_pretty_utf8_with_newline(self) -> None:
        mapping = replace(
            XINPUT_PRESET,
            dpad={**XINPUT_PRESET.dpad, "dpad_up": AxisBinding("J5 肘", jog_deg_s=6.0)},
        )
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "gamepad.json"
            save_mapping(mapping, path)
            text = path.read_text(encoding="utf-8")
            leftovers = list(Path(raw).glob("*.tmp"))
        self.assertTrue(text.endswith("\n"), "文件要以换行结尾")
        self.assertIn('\n  "format": "wormcontrol/gamepad-1"', text, "要 indent=2")
        self.assertIn("J5 肘", text, "中文不能转义成 \\uXXXX")
        self.assertNotIn("\\u", text)
        self.assertEqual(leftovers, [], "原子写不能留下 .tmp")

    def test_axis_name_shorthand_is_accepted(self) -> None:
        mapping = Mapping.from_json({"sticks": {"left_x": "J7"}})
        self.assertEqual(mapping.sticks["left_x"].axis, "J7")
        self.assertFalse(mapping.sticks["left_x"].invert)
        self.assertEqual(mapping.sticks["left_y"], XINPUT_PRESET.sticks["left_y"])


class TestBadInput(unittest.TestCase):
    """坏文件一律退回默认值：现场宁可映射回出厂，也不能因为一个逗号打不开程序。"""

    def test_non_object_root(self) -> None:
        for raw in (None, "nonsense", 42, [], [1, 2]):
            self.assertEqual(Mapping.from_json(raw), XINPUT_PRESET, repr(raw))

    def test_mapping_instance_passes_through(self) -> None:
        self.assertEqual(Mapping.from_json(XINPUT_PRESET), XINPUT_PRESET)

    def test_missing_and_unknown_slots(self) -> None:
        mapping = Mapping.from_json(
            {
                "sticks": {"left_x": {"axis": "J6"}},
                "dpad": "not-a-dict",
                "anchors": {"pinky": {"axis": "J9"}},
            }
        )
        self.assertEqual(mapping.sticks["left_x"].axis, "J6")
        self.assertEqual(mapping.sticks["left_y"], XINPUT_PRESET.sticks["left_y"])
        self.assertEqual(mapping.dpad, XINPUT_PRESET.dpad)
        self.assertEqual(mapping.anchors, XINPUT_PRESET.anchors)

    def test_bad_field_values_fall_back_per_field(self) -> None:
        mapping = Mapping.from_json(
            {
                "sticks": {
                    "left_x": {"axis": 42, "invert": "yes", "jog_deg_s": "fast"},
                    "left_y": {"axis": "", "invert": True, "jog_deg_s": -3.0},
                    "right_x": {"axis": "  J6  ", "jog_deg_s": 0.0},
                },
                "lt_speed": "faster",
                "rt_speed": 0.0,
            }
        )
        self.assertEqual(mapping.sticks["left_x"], XINPUT_PRESET.sticks["left_x"])
        self.assertEqual(mapping.sticks["left_y"].axis, "J2", "空轴名用默认轴名")
        self.assertTrue(mapping.sticks["left_y"].invert)
        self.assertAlmostEqual(mapping.sticks["left_y"].jog_deg_s, 3.0, msg="负数取绝对值")
        self.assertEqual(mapping.sticks["right_x"].axis, "J6", "轴名两端空白要裁掉")
        self.assertAlmostEqual(
            mapping.sticks["right_x"].jog_deg_s,
            XINPUT_PRESET.sticks["right_x"].jog_deg_s,
            msg="0 速度等于静音该轴，用默认值",
        )
        self.assertAlmostEqual(mapping.lt_speed, XINPUT_PRESET.lt_speed)
        self.assertAlmostEqual(mapping.rt_speed, XINPUT_PRESET.rt_speed)

    def test_out_of_range_speed_delta_falls_back(self) -> None:
        mapping = Mapping.from_json({"lt_speed": -5.0, "rt_speed": 5.0})
        self.assertAlmostEqual(mapping.lt_speed, XINPUT_PRESET.lt_speed)
        self.assertAlmostEqual(mapping.rt_speed, XINPUT_PRESET.rt_speed)

    def test_missing_file_returns_default_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "no-such-gamepad.json"
            mapping = load_mapping(path)
            self.assertEqual(mapping, XINPUT_PRESET)
            self.assertFalse(path.exists(), "只读一眼不该生成文件")

    def test_broken_json_file_returns_default(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "gamepad.json"
            path.write_text("{not json", encoding="utf-8")
            self.assertEqual(load_mapping(path), XINPUT_PRESET)

    def test_partially_wrong_file_keeps_the_good_parts(self) -> None:
        payload = {
            "format": "wormcontrol/gamepad-1",
            "sticks": {"left_x": {"axis": "J6", "jog_deg_s": 4.0}},
            "anchors": {"rb": {"axis": 0}},
        }
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "gamepad.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            mapping = load_mapping(path)
        self.assertEqual(mapping.sticks["left_x"].axis, "J6")
        self.assertAlmostEqual(mapping.sticks["left_x"].jog_deg_s, 4.0)
        self.assertEqual(mapping.anchors["rb"], XINPUT_PRESET.anchors["rb"])


class TestLearnBinding(unittest.TestCase):
    def test_button_press(self) -> None:
        self.assertEqual(learn_binding(pad("a")), ("button", "a"))

    def test_button_only_counts_as_new_press(self) -> None:
        self.assertIsNone(learn_binding(pad("a"), pad("a")))
        self.assertEqual(learn_binding(pad("a", "b"), pad("a")), ("button", "b"))

    def test_button_wins_over_stick(self) -> None:
        self.assertEqual(learn_binding(pad("y", lx=0.9)), ("button", "y"))

    def test_stick_beyond_deadzone(self) -> None:
        self.assertEqual(learn_binding(pad(lx=0.9)), ("axis", "left_x"))
        self.assertEqual(learn_binding(pad(ry=-0.9)), ("axis", "right_y"))

    def test_stick_inside_deadzone_is_ignored(self) -> None:
        self.assertIsNone(learn_binding(pad(lx=0.2)))
        self.assertIsNone(learn_binding(pad(lx=0.2), pad(lx=0.0)))

    def test_stick_already_pushed_does_not_relearn(self) -> None:
        self.assertIsNone(learn_binding(pad(lx=0.9), pad(lx=0.8)))

    def test_biggest_deflection_wins(self) -> None:
        self.assertEqual(learn_binding(pad(lx=0.7, ly=-0.95)), ("axis", "left_y"))

    def test_no_state_means_nothing_to_learn(self) -> None:
        self.assertIsNone(learn_binding(None))

    def test_custom_deadzone_and_button_order(self) -> None:
        self.assertIsNone(learn_binding(pad(lx=0.4), deadzone=0.8))
        self.assertEqual(learn_binding(pad(lx=0.9), deadzone=0.8), ("axis", "left_x"))
        self.assertEqual(
            learn_binding(pad("a", "b"), buttons=("b", "a")), ("button", "b")
        )

    def test_default_button_order_matches_xinput_table(self) -> None:
        first = next(iter(BUTTON_NAMES))
        self.assertEqual(learn_binding(pad("a")), ("button", "a"))
        self.assertIn(first, BUTTON_NAMES)

    def test_learned_slots_are_real_stick_slots(self) -> None:
        result = learn_binding(pad(rx=0.9))
        self.assertIsNotNone(result)
        assert result is not None
        self.assertIn(result[1], STICK_SLOTS)


if __name__ == "__main__":
    unittest.main()
