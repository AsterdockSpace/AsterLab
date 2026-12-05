"""手柄按键重绑：数据层、路由层、设置页三层各测一点。

这些用例全部离线：假手柄帧 + 假桥 + 离屏 Qt，不需要插手柄。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.input.mapping import (  # noqa: E402
    MODE_INPUTS,
    XINPUT_PRESET,
    Mapping,
    load_mapping,
    save_mapping,
)
from wormcontrol.input.router import Action, GamepadRouter, Mode  # noqa: E402
from wormcontrol.input.xinput import BUTTON_NAMES, PadState  # noqa: E402
from wormcontrol.ui.gamepad_bridge import GamepadBridge  # noqa: E402
from wormcontrol.ui.page_gamepad import BindingCell, GamepadPage  # noqa: E402
from wormcontrol.ui.widgets.xbox_pad import XboxPadWidget  # noqa: E402


def pad(
    *names: str,
    lt: float = 0.0,
    rt: float = 0.0,
    lx: float = 0.0,
) -> PadState:
    mask = 0
    for name in names:
        mask |= BUTTON_NAMES[name]
    return PadState(
        buttons=mask,
        left_trigger=int(round(max(0.0, min(1.0, lt)) * 255)),
        right_trigger=int(round(max(0.0, min(1.0, rt)) * 255)),
        left_x=lx,
    )


def make_router(mode: Mode, mapping: Mapping | None = None) -> GamepadRouter:
    router = GamepadRouter(mapping or XINPUT_PRESET)
    router.mode = mode
    router.feed(PadState(), 0.0)
    return router


class TestButtonMappingData(unittest.TestCase):
    def test_preset_matches_old_hardcoded_semantics(self) -> None:
        preset = XINPUT_PRESET
        self.assertEqual(preset.action_for("record", "a"), "record_point")
        self.assertEqual(preset.action_for("record", "lb"), "hold_all")
        self.assertEqual(preset.action_for("jog", "b"), "jog_stop")
        self.assertEqual(preset.action_for("jog", "lb"), "anchor_release:L8")
        self.assertEqual(preset.action_for("teach", "rb"), "teach_release")
        self.assertEqual(preset.action_for("idle", "b"), "stop_playback")
        self.assertEqual(preset.action_for("record", "rb"), "")

    def test_with_button_replaces_and_unbinds(self) -> None:
        changed = XINPUT_PRESET.with_button("jog", "a", "clear_fault")
        self.assertEqual(changed.action_for("jog", "a"), "clear_fault")
        self.assertEqual(changed.action_for("jog", "y"), "")
        unbound = changed.with_button("jog", "a", "none")
        self.assertEqual(unbound.action_for("jog", "a"), "")

    def test_one_action_can_only_have_one_button(self) -> None:
        changed = XINPUT_PRESET.with_button("jog", "y", "hold_all")
        self.assertEqual(changed.action_for("jog", "y"), "hold_all")
        self.assertEqual(changed.action_for("jog", "a"), "")

    def test_unknown_mode_or_input_is_ignored(self) -> None:
        self.assertEqual(XINPUT_PRESET.with_button("nope", "a", "play"), XINPUT_PRESET)
        self.assertEqual(XINPUT_PRESET.with_button("record", "pinky", "play"), XINPUT_PRESET)
        self.assertEqual(XINPUT_PRESET.with_button("record", "a", "nope"), XINPUT_PRESET)
        # 新表所有页面都允许所有按键，功能可用性才按页面限制
        changed = XINPUT_PRESET.with_button("record", "rb", "play")
        self.assertEqual(changed.action_for("record", "rb"), "play")
        # Back 不在任何模式的输入表里：长按急停固定不可改
        for mode_inputs in MODE_INPUTS.values():
            self.assertNotIn("back", mode_inputs)

    def test_json_round_trip_keeps_unbound_buttons(self) -> None:
        changed = XINPUT_PRESET.with_button("record", "a", "none")
        payload = changed.to_json()
        self.assertEqual(payload["buttons"]["record"]["a"], "none")
        again = Mapping.from_json(json.loads(json.dumps(payload)))
        self.assertEqual(again.action_for("record", "a"), "")
        self.assertEqual(again, changed)

    def test_old_file_without_buttons_uses_preset(self) -> None:
        payload = {
            "format": "wormcontrol/gamepad-1",
            "sticks": {"left_x": {"axis": "J6"}},
        }
        mapping = Mapping.from_json(payload)
        self.assertEqual(mapping.action_for("record", "a"), "record_point")
        self.assertEqual(mapping.action_for("jog", "b"), "jog_stop")

    def test_present_mode_table_can_unbind_everything(self) -> None:
        mapping = Mapping.from_json(
            {
                "buttons": {
                    "record": {
                        "a": "none",
                        "x": "none",
                    }
                }
            }
        )
        self.assertEqual(mapping.action_for("record", "a"), "")
        self.assertEqual(mapping.action_for("record", "x"), "")
        # 没写到的模式仍然用出厂值，手写半截文件不会突然失去所有按键
        self.assertEqual(mapping.action_for("jog", "b"), "jog_stop")

    def test_save_load_keeps_unbound(self) -> None:
        changed = XINPUT_PRESET.with_button("record", "a", "none")
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "gamepad.json"
            save_mapping(changed, path)
            again = load_mapping(path)
        self.assertEqual(again.action_for("record", "a"), "")


class TestAxisActionBindings(unittest.TestCase):
    """电机轴按“动作”存：摇杆模拟量 / 按键双方向 / 扳机当按键。"""

    def test_round_trip_keeps_directions(self) -> None:
        changed = XINPUT_PRESET.with_axis_binding(
            "J4", positive="a", negative="b", invert=True, speed_deg_s=4.0
        )
        again = Mapping.from_json(json.loads(json.dumps(changed.to_json())))
        binding = again.axis_binding("J4")
        self.assertIsNotNone(binding)
        assert binding is not None
        self.assertEqual(binding.positive, "a")
        self.assertEqual(binding.negative, "b")
        self.assertTrue(binding.invert)
        self.assertAlmostEqual(binding.speed_deg_s, 4.0)

    def test_stick_binding_forces_negative_to_same_axis(self) -> None:
        changed = XINPUT_PRESET.with_axis_binding(
            "J1", positive="right_x", negative="a", speed_deg_s=6.0
        )
        binding = changed.axis_binding("J1")
        assert binding is not None
        self.assertEqual(binding.negative, "right_x")
        self.assertTrue(binding.analog)

    def test_button_reverse_cannot_be_a_stick(self) -> None:
        changed = XINPUT_PRESET.with_axis_binding(
            "J1", positive="a", negative="right_x", speed_deg_s=4.0
        )
        binding = changed.axis_binding("J1")
        assert binding is not None
        self.assertEqual(binding.positive, "a")
        self.assertEqual(binding.negative, "")

    def test_old_file_without_axis_bindings_is_migrated(self) -> None:
        payload = {
            "sticks": {
                "left_x": {"axis": "J6", "invert": True, "jog_deg_s": 3.0}
            },
            "dpad": {"dpad_up": {"axis": "J7", "jog_deg_s": 2.0}},
        }
        mapping = Mapping.from_json(payload)
        j6 = mapping.axis_binding("J6")
        self.assertIsNotNone(j6)
        assert j6 is not None
        self.assertEqual(j6.positive, "left_x")
        self.assertEqual(j6.negative, "left_x")
        self.assertTrue(j6.invert)
        self.assertAlmostEqual(j6.speed_deg_s, 3.0)
        j7 = mapping.axis_binding("J7")
        assert j7 is not None
        self.assertEqual(j7.positive, "dpad_up")
        self.assertEqual(j7.negative, "")
        self.assertFalse(j7.analog)

    def test_save_load_keeps_axis_bindings(self) -> None:
        changed = XINPUT_PRESET.with_axis_binding(
            "J2", positive="a", negative="b", speed_deg_s=5.0
        )
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "gamepad.json"
            save_mapping(changed, path)
            again = load_mapping(path)
        binding = again.axis_binding("J2")
        assert binding is not None
        self.assertEqual((binding.positive, binding.negative), ("a", "b"))

    def test_button_pair_router(self) -> None:
        base = XINPUT_PRESET.with_button("jog", "a", "none").with_button(
            "jog", "b", "none"
        )
        mapping = base.with_axis_binding(
            "J1", positive="a", negative="b", speed_deg_s=4.0
        )
        router = make_router(Mode.JOG, mapping)
        self.assertEqual(
            router.feed(pad("a"), 0.05), [Action("jog", axis="J1", value=4.0)]
        )
        router.feed(PadState(), 0.10)  # 松开，补 jog_stop
        self.assertEqual(
            router.feed(pad("b"), 0.15), [Action("jog", axis="J1", value=-4.0)]
        )

    def test_stick_analog_and_invert_router(self) -> None:
        mapping = XINPUT_PRESET.with_axis_binding(
            "J1", positive="left_x", invert=True, speed_deg_s=3.0
        )
        router = make_router(Mode.JOG, mapping)
        actions = router.feed(PadState(left_x=1.0), 0.05)
        self.assertEqual(actions, [Action("jog", axis="J1", value=-3.0)])

    def test_trigger_is_button_with_threshold(self) -> None:
        base = XINPUT_PRESET.with_button("jog", "rt", "none").with_button(
            "jog", "lt", "none"
        )
        mapping = base.with_axis_binding(
            "J1", positive="rt", negative="lt", speed_deg_s=2.0
        )
        router = make_router(Mode.JOG, mapping)
        self.assertEqual(
            router.feed(pad(rt=1.0), 0.05), [Action("jog", axis="J1", value=2.0)]
        )
        router.feed(PadState(), 0.10)
        self.assertEqual(
            router.feed(pad(lt=1.0), 0.15), [Action("jog", axis="J1", value=-2.0)]
        )

    def test_missing_reverse_is_one_way(self) -> None:
        base = XINPUT_PRESET.with_button("jog", "a", "none")
        mapping = base.with_axis_binding(
            "J1", positive="a", negative="", speed_deg_s=4.0
        )
        router = make_router(Mode.JOG, mapping)
        self.assertEqual(
            router.feed(pad("a"), 0.05), [Action("jog", axis="J1", value=4.0)]
        )


class TestButtonMappingRouter(unittest.TestCase):
    def test_remapped_a_in_jog_fires_new_action(self) -> None:
        mapping = XINPUT_PRESET.with_button("jog", "a", "clear_fault")
        router = make_router(Mode.JOG, mapping)
        self.assertEqual(router.feed(pad("a"), 0.05), [Action("clear_fault")])

    def test_unbound_a_in_record_does_nothing(self) -> None:
        mapping = XINPUT_PRESET.with_button("record", "a", "none")
        router = make_router(Mode.RECORD, mapping)
        self.assertEqual(router.feed(pad("a"), 0.05), [])

    def test_teach_release_can_move_to_lb(self) -> None:
        mapping = XINPUT_PRESET.with_button("teach", "rb", "none").with_button(
            "teach", "lb", "teach_release"
        )
        router = make_router(Mode.TEACH, mapping)
        self.assertEqual(
            router.feed(pad("lb"), 0.05),
            [Action("teach_release_start", axis="J1")],
        )
        self.assertEqual(
            router.feed(PadState(), 0.10),
            [Action("teach_release_end", axis="J1")],
        )

    def test_lt_drops_all_in_teach_mode_too(self) -> None:
        router = make_router(Mode.TEACH)
        self.assertEqual(router.feed(pad(lt=1.0), 0.05), [Action("teach_all_start")])
        self.assertEqual(router.feed(PadState(), 0.10), [Action("teach_all_end")])

    def test_teach_all_can_move_from_lt_to_rt(self) -> None:
        mapping = XINPUT_PRESET.with_button("record", "lt", "none").with_button(
            "record", "rt", "teach_all"
        )
        router = make_router(Mode.RECORD, mapping)
        self.assertEqual(router.feed(pad(rt=1.0), 0.05), [Action("teach_all_start")])
        self.assertEqual(router.feed(PadState(), 0.10), [Action("teach_all_end")])

    def test_jog_stop_can_move_away_from_b(self) -> None:
        mapping = XINPUT_PRESET.with_button("jog", "b", "none").with_button(
            "jog", "y", "jog_stop"
        )
        router = make_router(Mode.JOG, mapping)
        # B 已经不再"停"，所以按住 B 时摇杆仍然能点动
        actions = router.feed(pad("b", lx=1.0), 0.05)
        self.assertTrue(any(item.kind == "jog" and item.axis == "J1" for item in actions))
        # Y 才是新的"停"：按住 Y 时不再给 jog，只给 jog_stop
        actions = router.feed(pad("y", lx=1.0), 0.10)
        self.assertTrue(actions)
        self.assertTrue(all(item.kind == "jog_stop" for item in actions))

    def test_mode_switch_does_not_restart_hold_on_same_button(self) -> None:
        """按着 LT 从录制切到示教：先收尾，且不能因为 LT 还按着就重新松全部。"""
        mapping = XINPUT_PRESET.with_button("teach", "lt", "teach_all")
        router = make_router(Mode.RECORD, mapping)
        self.assertEqual(router.feed(pad(lt=1.0), 0.05), [Action("teach_all_start")])
        router.mode = Mode.TEACH
        self.assertEqual(router.feed(pad(lt=1.0), 0.10), [Action("teach_all_end")])
        self.assertEqual(router.feed(pad(lt=1.0), 0.15), [])
        self.assertEqual(router.feed(PadState(), 0.20), [])
        self.assertEqual(router.feed(pad(lt=1.0), 0.25), [Action("teach_all_start")])


class FakeBridge:
    def __init__(self) -> None:
        self.last_state = None
        self.connected = True
        self.error_text = ""
        self.applied: list[object] = []

    def apply_mapping(self, mapping: object) -> None:
        self.applied.append(mapping)


class _FakeXInputBackend:
    """最简单的假后端：只回放当前帧，不碰 DLL。"""

    def __init__(self, index: int = 0) -> None:
        self.index = index
        self.state: PadState | None = None
        self.vibrations: list[tuple[float, float]] = []
        self.dll_name = "fake"

    def available(self) -> bool:
        return True

    def poll(self) -> PadState | None:
        return self.state

    def vibrate(self, left: float, right: float) -> None:
        self.vibrations.append((left, right))


class TestGamepadBridgeSuspend(unittest.TestCase):
    """设置页暂停的是"动作"，不是轮询：图要动，但按键不能落到别的页面。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)
        # 这一组测的是**真手柄那一路**的接线，必须显式钉住 real：
        # tests/wormcontrol/conftest.py 默认把 WORMCONTROL_GAMEPAD 设成 fake（免得自动化把开发机上
        # 插着的手柄震起来），不钉住这里就会走到假后端上。
        cls._env = patch.dict(os.environ, {"WORMCONTROL_GAMEPAD": "real"})
        cls._env.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._env.stop()

    def test_suspend_blocks_actions_but_keeps_last_state(self) -> None:
        with patch("wormcontrol.input.mapping.load_mapping", return_value=XINPUT_PRESET):
            with patch("wormcontrol.input.pad.pad_backend", _FakeXInputBackend):
                bridge = GamepadBridge()
                try:
                    self.assertTrue(bridge.start())
                    bridge._timer.stop()  # noqa: SLF001 - 手工驱动，避免定时器抢拍
                    bridge.set_mode("RECORD")
                    actions: list[object] = []
                    bridge.action.connect(actions.append)
                    backend = bridge._backend
                    self.assertIsInstance(backend, _FakeXInputBackend)
                    backend.state = pad("a")  # type: ignore[union-attr]

                    bridge.set_suspended(True)
                    bridge._tick()  # noqa: SLF001
                    self.assertEqual(actions, [], "暂停时按 A 不能记点")
                    self.assertIsNotNone(bridge.last_state, "暂停不影响实时画面")

                    bridge.set_suspended(False)
                    bridge._tick()  # noqa: SLF001 - 恢复第一拍只建基线
                    self.assertEqual(actions, [])
                    backend.state = PadState()  # type: ignore[union-attr]
                    bridge._tick()  # noqa: SLF001
                    backend.state = pad("a")  # type: ignore[union-attr]
                    bridge._tick()  # noqa: SLF001
                    self.assertEqual([a.kind for a in actions], ["record_point"])
                finally:
                    bridge.stop()

    def test_suspended_page_still_lets_back_estop_through(self) -> None:
        """设置页暂停的是功能键，不能把 Back 长按急停一起停掉。"""
        clock = [0.0]
        with patch("wormcontrol.input.mapping.load_mapping", return_value=XINPUT_PRESET):
            with patch("wormcontrol.input.pad.pad_backend", _FakeXInputBackend):
                with patch(
                    "wormcontrol.ui.gamepad_bridge._now", side_effect=lambda: clock[0]
                ):
                    bridge = GamepadBridge()
                    try:
                        self.assertTrue(bridge.start())
                        bridge._timer.stop()  # noqa: SLF001
                        bridge.set_suspended(True)
                        actions: list[object] = []
                        bridge.action.connect(actions.append)
                        backend = bridge._backend
                        self.assertIsInstance(backend, _FakeXInputBackend)
                        backend.state = pad("back")  # type: ignore[union-attr]

                        bridge._tick()  # noqa: SLF001 - 第一拍建基线
                        clock[0] = 0.5
                        bridge._tick()  # noqa: SLF001
                        clock[0] = 0.9
                        bridge._tick()  # noqa: SLF001
                        self.assertEqual(
                            [a.kind for a in actions],
                            ["estop"],
                            "设置页里 Back 长按必须仍然急停",
                        )
                    finally:
                        bridge.stop()


class TestGamepadPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "gamepad.json"
        self.config = config_module.load_app_config_or_default()
        self.bridge = FakeBridge()
        self.bridge.last_state = PadState()
        self.page = GamepadPage(self.config, mapping_path=self.path)
        self.page.bind_gamepad(self.bridge)
        self.statuses: list[str] = []
        self.page.status.connect(self.statuses.append)
        self.page.show()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.page.close()
        self.page.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    def test_table_has_axis_and_action_rows(self) -> None:
        self.assertGreater(self.page.binding_table.rowCount(), 20)
        self.assertIn("J1", self.page._axis_rows)  # noqa: SLF001
        self.assertIn("L8", self.page._axis_rows)  # noqa: SLF001
        self.assertIn("hold_all", self.page._action_rows)  # noqa: SLF001
        self.assertIn("record_point", self.page._action_rows)  # noqa: SLF001
        self.assertEqual(self.page.binding_table.columnCount(), 7)

    def test_stick_learning_fills_both_directions(self) -> None:
        self.page._start_learn_axis("J1", "positive")  # noqa: SLF001
        self.page._poll_learning(PadState())  # noqa: SLF001
        self.page._poll_learning(PadState(left_x=0.9))  # noqa: SLF001
        binding = self.page.mapping.axis_binding("J1")
        self.assertIsNotNone(binding)
        assert binding is not None
        self.assertEqual(binding.positive, "left_x")
        self.assertEqual(binding.negative, "left_x")
        self.assertTrue(binding.analog)
        self.assertIsNone(self.page._learning)  # noqa: SLF001

    def test_button_learning_asks_for_second_direction(self) -> None:
        self.page._start_learn_axis("J4", "positive")  # noqa: SLF001
        self.page._poll_learning(PadState())  # noqa: SLF001
        self.page._poll_learning(pad("a"))  # noqa: SLF001
        binding = self.page.mapping.axis_binding("J4")
        self.assertIsNotNone(binding)
        assert binding is not None
        self.assertEqual(binding.positive, "a")
        self.assertEqual(binding.negative, "")
        self.assertIsNotNone(self.page._learning)  # noqa: SLF001
        self.assertEqual(self.page._learning["direction"], "negative")  # noqa: SLF001

        self.page._poll_learning(PadState())  # noqa: SLF001
        self.page._poll_learning(pad("b"))  # noqa: SLF001
        binding = self.page.mapping.axis_binding("J4")
        assert binding is not None
        self.assertEqual(binding.positive, "a")
        self.assertEqual(binding.negative, "b")
        self.assertIsNone(self.page._learning)  # noqa: SLF001

    def test_action_learning_replaces_old_binding_and_saves(self) -> None:
        self.assertEqual(self.page.mapping.action_for("jog", "a"), "hold_all")
        self.page._start_learn_action("jog", "clear_fault")  # noqa: SLF001
        self.page._poll_learning(PadState())  # noqa: SLF001
        self.page._poll_learning(pad("a"))  # noqa: SLF001
        self.assertEqual(self.page.mapping.action_for("jog", "a"), "clear_fault")
        self.assertEqual(self.page.mapping.action_for("jog", "y"), "")

        self.page._on_save()  # noqa: SLF001
        self.app.processEvents()
        again = load_mapping(self.path)
        self.assertEqual(again.action_for("jog", "a"), "clear_fault")
        self.assertEqual(again.action_for("jog", "y"), "")
        self.assertFalse(self.page.dirty)
        self.assertTrue(self.bridge.applied, "保存后要立刻把新映射推给运行中的路由")
        self.assertEqual(
            self.bridge.applied[-1].action_for("jog", "a"),
            "clear_fault",
        )

    def test_axis_takes_over_a_button_used_by_an_action(self) -> None:
        # 点动页里 A 默认是「全轴保持」；轴学 A 时让 A 改绑给轴
        self.page._start_learn_axis("J1", "positive")  # noqa: SLF001
        self.page._poll_learning(PadState())  # noqa: SLF001
        self.page._poll_learning(pad("a"))  # noqa: SLF001
        self.assertEqual(self.page.mapping.action_for("jog", "a"), "")
        binding = self.page.mapping.axis_binding("J1")
        self.assertIsNotNone(binding)
        assert binding is not None
        self.assertEqual(binding.positive, "a")
        self.assertEqual(binding.negative, "")
        self.page._poll_learning(PadState())  # noqa: SLF001
        self.page._poll_learning(pad("b"))  # noqa: SLF001
        binding = self.page.mapping.axis_binding("J1")
        assert binding is not None
        self.assertEqual(binding.negative, "b")
        self.assertTrue(any("全轴保持" in text for text in self.statuses))

    def test_invert_and_speed_update_the_binding(self) -> None:
        self.page._on_axis_invert("J1", True)  # noqa: SLF001
        self.page._on_axis_speed("J1", 3.5)  # noqa: SLF001
        binding = self.page.mapping.axis_binding("J1")
        self.assertIsNotNone(binding)
        assert binding is not None
        self.assertTrue(binding.invert)
        self.assertAlmostEqual(binding.speed_deg_s, 3.5)
        self.assertTrue(self.page.dirty)

    def test_clicking_a_cell_starts_learning(self) -> None:
        row = self.page._axis_rows["J1"]  # noqa: SLF001
        host = self.page.binding_table.cellWidget(row, 1)  # noqa: SLF001
        self.assertIsNotNone(host)
        cell = host.findChild(BindingCell)  # type: ignore[union-attr]
        self.assertIsNotNone(cell)
        QTest.mouseClick(cell.main, Qt.MouseButton.LeftButton)  # type: ignore[union-attr]
        self.app.processEvents()
        self.assertIsNotNone(self.page._learning)  # noqa: SLF001
        self.assertIn("J1", self.page.learn_title.text())

    def test_controller_widget_hit_regions(self) -> None:
        widget = XboxPadWidget()
        widget.resize(520, 360)
        widget.show()
        self.app.processEvents()
        widget.grab()  # 触发 paintEvent，算出缩放/偏移
        self.assertEqual(widget._hit_at(widget.rect().center()), "")  # noqa: SLF001
        self.assertTrue(widget._hits)  # noqa: SLF001
        names = {name for name, _path in widget._hits}  # noqa: SLF001
        self.assertTrue({"a", "b", "x", "y", "lb", "rb", "lt", "rt"} <= names)
        widget.close()
        widget.deleteLater()


if __name__ == "__main__":
    unittest.main()
