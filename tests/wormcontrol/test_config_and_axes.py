"""配置读写与逻辑角：``config`` / ``models`` / ``hub.axes`` 的关键行为。

这些用例不碰硬件、不碰 Qt，跑得很快，是"改坏了立刻知道"的那一层。
"""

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

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.config import AppConfig, ConfigError  # noqa: E402
from wormcontrol.hub.axes import (  # noqa: E402
    AxisRuntime,
    deg_to_native,
    dps_to_native_speed,
    native_to_deg,
)
from wormcontrol.models import AnchorConfig, AxisConfig, MotorState  # noqa: E402

_MINIMAL_CONFIG = {
    "bitrate": 1000000,
    "bus": {"tick_hz": 25, "max_tx_per_tick": 9, "tx_min_interval_s": 0.003},
    "motion": {"jog_deg_s": 4.0, "hold_strategy": "position"},
    "teaching": {"damiao_release": "disable"},
    "axes": [
        {"name": "L0", "role": "anchor", "vendor": "damiao", "motor_id": 8,
         "mst_id": 24, "p_max": 12.5, "v_max": 30.0, "t_max": 10.0},
        {"name": "J1", "vendor": "xinxieji", "motor_id": 1,
         "limit_deg": [-90, 90], "jog_deg_s": 3.0, "dir": -1, "zero_deg": 10.0},
    ],
}


def _write_config(directory: Path) -> Path:
    path = directory / "config.json"
    path.write_text(json.dumps(_MINIMAL_CONFIG, ensure_ascii=False), encoding="utf-8")
    return path


class TestConfigLoad(unittest.TestCase):
    def test_sections_and_roles(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = _write_config(Path(raw))
            config = config_module.load_app_config(path)
        self.assertEqual(len(config.axes), 2)
        self.assertEqual(config.joints[0].name, "J1")
        self.assertEqual(config.anchors[0].name, "L0")
        self.assertAlmostEqual(config.bus.tick_hz, 25.0)
        self.assertEqual(config.bus.max_tx_per_tick, 9)
        self.assertAlmostEqual(config.motion.jog_deg_s, 4.0)
        self.assertEqual(config.teaching.damiao_release, "disable")

    def test_anchor_defaults_are_clamp(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = _write_config(Path(raw))
            config = config_module.load_app_config(path)
        anchor = config.anchors[0]
        self.assertIsNotNone(anchor.anchor)
        assert anchor.anchor is not None
        self.assertEqual(anchor.anchor.mode, "clamp")
        self.assertFalse(anchor.anchor.learned())

    def test_missing_file_raises_chinese_error(self) -> None:
        with self.assertRaises(ConfigError) as ctx:
            config_module.load_app_config(Path("definitely-not-here.json"))
        self.assertIn("找不到配置文件", str(ctx.exception))

    def test_broken_json_raises_chinese_error(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "config.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ConfigError) as ctx:
                config_module.load_app_config(path)
        self.assertIn("JSON", str(ctx.exception))

    def test_or_default_never_raises(self) -> None:
        config = config_module.load_app_config_or_default(Path("nope.json"))
        self.assertEqual(config.axes, ())

    def test_ui_and_release_timeout_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = _write_config(Path(raw))
            config = config_module.load_app_config(path)
        self.assertEqual(config.ui.touch, "auto")
        self.assertAlmostEqual(config.ui.scale, 1.0)
        self.assertFalse(config.ui.fullscreen)
        self.assertAlmostEqual(config.motion.max_release_s, 120.0)

    def test_ui_and_release_timeout_round_trip(self) -> None:
        data = dict(_MINIMAL_CONFIG)
        data["ui"] = {"touch": "on", "scale": 1.25, "fullscreen": True}
        data["motion"] = {"jog_deg_s": 4.0, "max_release_s": 0}
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            config = config_module.load_app_config(path)
            self.assertEqual(config.ui.touch, "on")
            self.assertAlmostEqual(config.ui.scale, 1.25)
            self.assertTrue(config.ui.fullscreen)
            self.assertEqual(config.motion.max_release_s, 0.0)
            target = Path(raw) / "out.json"
            config_module.save_app_config(config, target)
            again = config_module.load_app_config(target)
        self.assertEqual(again.ui.touch, "on")
        self.assertAlmostEqual(again.ui.scale, 1.25)
        self.assertEqual(again.motion.max_release_s, 0.0)

    def test_invalid_ui_values_fall_back(self) -> None:
        data = dict(_MINIMAL_CONFIG)
        data["ui"] = {"touch": "nonsense", "scale": 99, "fullscreen": "yes"}
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            config = config_module.load_app_config(path)
        self.assertEqual(config.ui.touch, "auto")
        self.assertAlmostEqual(config.ui.scale, 1.5)
        self.assertFalse(config.ui.fullscreen)

    def test_stress_release_defaults_when_section_missing(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = _write_config(Path(raw))
            config = config_module.load_app_config(path)
        self.assertEqual(config.stress_release.rounds, 3)
        self.assertEqual(config.stress_release.order, ())
        self.assertAlmostEqual(config.stress_release.release_settle_s, 0.6)
        self.assertAlmostEqual(config.stress_release.lock_settle_s, 0.6)
        self.assertEqual(config.stress_release.order_error, "")

    def test_stress_release_round_trip(self) -> None:
        data = dict(_MINIMAL_CONFIG)
        data["stress_release"] = {
            "rounds": 5,
            "order": [["J1"]],
            "release_settle_s": 0.2,
            "lock_settle_s": 0.3,
        }
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            config = config_module.load_app_config(path)
            self.assertEqual(config.stress_release.rounds, 5)
            self.assertEqual(config.stress_release.order, (("J1",),))
            target = Path(raw) / "out.json"
            config_module.save_app_config(config, target)
            again = config_module.load_app_config(target)
        self.assertEqual(again.stress_release.order, (("J1",),))
        self.assertEqual(again.stress_release.rounds, 5)
        self.assertAlmostEqual(again.stress_release.release_settle_s, 0.2)
        self.assertAlmostEqual(again.stress_release.lock_settle_s, 0.3)

    def test_bad_stress_order_shape_is_reported_not_silently_defaulted(self) -> None:
        data = dict(_MINIMAL_CONFIG)
        data["stress_release"] = {"order": "123 4 567"}
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            config = config_module.load_app_config(path)
        self.assertEqual(config.stress_release.order, ())
        self.assertIn("二维数组", config.stress_release.order_error)


class TestConfigSave(unittest.TestCase):
    def test_round_trip_preserves_new_fields(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = _write_config(Path(raw))
            config = config_module.load_app_config(path)
            target = Path(raw) / "out.json"
            config_module.save_app_config(config, target)
            again = config_module.load_app_config(target)
        self.assertEqual(again.axes[1].limit_deg, (-90.0, 90.0))
        self.assertEqual(again.axes[1].dir, -1)
        self.assertAlmostEqual(again.axes[1].zero_deg, 10.0)
        self.assertAlmostEqual(again.axes[1].jog_deg_s or 0.0, 3.0)
        self.assertAlmostEqual(again.bus.tick_hz, 25.0)

    def test_save_is_atomic_and_leaves_no_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = _write_config(Path(raw))
            config = config_module.load_app_config(path)
            config_module.save_app_config(config)
            leftovers = list(Path(raw).glob("*.tmp"))
        self.assertEqual(leftovers, [])


class TestLogicalAngle(unittest.TestCase):
    def test_identity_when_default(self) -> None:
        axis = AxisConfig("J2", "xinxieji", 2)
        self.assertAlmostEqual(axis.to_logical(12.5), 12.5)
        self.assertAlmostEqual(axis.to_raw(12.5), 12.5)

    def test_dir_and_zero_round_trip(self) -> None:
        axis = AxisConfig("J1", "xinxieji", 1, dir=-1, zero_deg=10.0)
        logical = axis.to_logical(30.0)  # (30-10)*-1 = -20
        self.assertAlmostEqual(logical, -20.0)
        self.assertAlmostEqual(axis.to_raw(logical), 30.0)

    def test_limits_clamp(self) -> None:
        axis = AxisConfig("J1", "xinxieji", 1, limit_deg=(-10.0, 10.0))
        value, clamped = axis.clamp_logical(15.0)
        self.assertAlmostEqual(value, 10.0)
        self.assertTrue(clamped)
        value, clamped = axis.clamp_logical(5.0)
        self.assertAlmostEqual(value, 5.0)
        self.assertFalse(clamped)
        self.assertTrue(axis.within_limits(10.0))
        self.assertFalse(axis.within_limits(10.5))


class TestVendorConversion(unittest.TestCase):
    def test_damiao_is_radians(self) -> None:
        self.assertAlmostEqual(native_to_deg("damiao", 3.141592653589793), 180.0)
        self.assertAlmostEqual(deg_to_native("xinxieji", 180.0), 180.0)
        self.assertAlmostEqual(dps_to_native_speed("damiao", 180.0), 3.141592653589793)


class _FakeDriver:
    """最小驱动桩：只实现 AxisRuntime 用到的几个方法。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.state = MotorState(position=None, online=True, mode="lock")

    def get_state(self) -> MotorState:
        return self.state

    def set_speed(self, value: float) -> None:
        self.calls.append(("set_speed", value))

    def go_to_position(self, pos: float, speed: float) -> None:
        self.calls.append(("go", (pos, speed)))

    def enter_lock(self) -> None:
        self.calls.append(("lock", None))

    def hold(self) -> None:
        # 与 MotorDriver 基类默认实现一致：hold 就是 enter_lock
        self.enter_lock()

    def release(self) -> None:
        self.calls.append(("release", None))

    def clear_fault(self) -> None:
        self.calls.append(("clear", None))

    def enable(self) -> None:
        self.calls.append(("enable", None))


class TestAxisRuntime(unittest.TestCase):
    def test_zero_speed_means_hold(self) -> None:
        driver = _FakeDriver()
        runtime = AxisRuntime(AxisConfig("J1", "xinxieji", 1), driver)  # type: ignore[arg-type]
        result = runtime.jog(0.0)
        self.assertFalse(result.sent)
        self.assertEqual(driver.calls, [("lock", None)])

    def test_jog_at_limit_is_refused(self) -> None:
        driver = _FakeDriver()
        driver.state.position = 10.0
        runtime = AxisRuntime(
            AxisConfig("J1", "xinxieji", 1, limit_deg=(-10.0, 10.0)),  # type: ignore[arg-type]
            driver,
        )
        result = runtime.jog(5.0)
        self.assertFalse(result.sent)
        self.assertTrue(result.clamped)

    def test_jog_below_limit_scales_down(self) -> None:
        driver = _FakeDriver()
        driver.state.position = 9.5  # 距上限 0.5°，进入 2° 减速带
        runtime = AxisRuntime(
            AxisConfig("J1", "xinxieji", 1, limit_deg=(-10.0, 10.0)),  # type: ignore[arg-type]
            driver,
        )
        result = runtime.jog(10.0)
        self.assertTrue(result.sent)
        self.assertLess(result.speed_deg_s, 10.0)

    def test_damiao_jog_converts_to_rad(self) -> None:
        driver = _FakeDriver()
        driver.state.position = 1.0
        runtime = AxisRuntime(
            AxisConfig(
                "L0", "damiao", 8, mst_id=24, p_max=12.5, v_max=30.0, t_max=10.0
            ),  # type: ignore[arg-type]
            driver,
        )
        runtime.jog(90.0)
        # 90 °/s → π/2 rad/s（达妙原生单位是 rad/s）
        self.assertAlmostEqual(driver.calls[0][1], 1.5707963267948966, places=6)

    def test_jog_with_limits_but_no_feedback_is_halved(self) -> None:
        """配了软限位却没有反馈 → 判不了位置，速度减半给用户反应时间。"""
        driver = _FakeDriver()
        driver.state.position = None
        runtime = AxisRuntime(
            AxisConfig("J1", "xinxieji", 1, limit_deg=(-90.0, 90.0)),  # type: ignore[arg-type]
            driver,
        )
        result = runtime.jog(10.0)
        self.assertTrue(result.sent)
        self.assertAlmostEqual(result.speed_deg_s, 5.0)

    def test_limits_apply_on_move_to(self) -> None:
        driver = _FakeDriver()
        runtime = AxisRuntime(
            AxisConfig("J1", "xinxieji", 1, limit_deg=(-10.0, 10.0)),  # type: ignore[arg-type]
            driver,
        )
        ok, clamped = runtime.move_to(50.0, 5.0)
        self.assertTrue(ok)
        self.assertTrue(clamped)
        _name, payload = driver.calls[0]
        self.assertAlmostEqual(payload[0], 10.0)  # type: ignore[index]


class TestAnchorConfig(unittest.TestCase):
    def test_json_round_trip(self) -> None:
        anchor = AnchorConfig(mode="clamp", clamp_deg=15.0, release_deg=0.0, tol_deg=2.0)
        again = AnchorConfig.from_json(anchor.to_json())
        self.assertEqual(again, anchor)
        self.assertTrue(again.learned())

    def test_bad_mode_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AnchorConfig.from_json({"mode": "nope"})

    def test_clamp_style_round_trip(self) -> None:
        anchor = AnchorConfig(
            mode="clamp",
            clamp_style="torque",
            clamp_deg=15.0,
            release_deg=0.0,
            tol_deg=2.0,
        )
        again = AnchorConfig.from_json(anchor.to_json())
        self.assertEqual(again, anchor)
        self.assertEqual(again.clamp_style, "torque")

    def test_old_anchor_json_defaults_to_position_style(self) -> None:
        anchor = AnchorConfig.from_json({"mode": "clamp", "clamp_deg": 15.0})
        self.assertEqual(anchor.clamp_style, "position")

    def test_bad_clamp_style_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AnchorConfig.from_json({"clamp_style": "magnetic"})


class TestClampSettings(unittest.TestCase):
    def test_defaults_when_section_missing(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = _write_config(Path(raw))
            config = config_module.load_app_config(path)
        clamp = config.clamp
        self.assertAlmostEqual(clamp.torque_stop_nm, 3.0)
        self.assertAlmostEqual(clamp.torque_hold_hi_nm, 2.0)
        self.assertAlmostEqual(clamp.torque_hold_lo_nm, 1.0)
        self.assertAlmostEqual(clamp.torque_abort_nm, 5.0)
        self.assertAlmostEqual(clamp.fast_speed_deg_s, 10.0)
        self.assertAlmostEqual(clamp.slow_speed_deg_s, 1.0)
        self.assertAlmostEqual(clamp.free_travel_deg, 40.0)
        self.assertAlmostEqual(clamp.max_travel_deg, 120.0)
        self.assertAlmostEqual(clamp.timeout_s, 180.0)

    def test_round_trip(self) -> None:
        data = dict(_MINIMAL_CONFIG)
        data["clamp"] = {
            "torque_stop_nm": 4.0,
            "torque_hold_hi_nm": 2.5,
            "torque_hold_lo_nm": 1.5,
            "torque_abort_nm": 6.0,
            "fast_speed_deg_s": 8.0,
            "slow_speed_deg_s": 0.5,
            "free_travel_deg": 30.0,
            "max_travel_deg": 90.0,
            "timeout_s": 120.0,
        }
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            config = config_module.load_app_config(path)
            target = Path(raw) / "out.json"
            config_module.save_app_config(config, target)
            again = config_module.load_app_config(target)
        self.assertAlmostEqual(again.clamp.torque_stop_nm, 4.0)
        self.assertAlmostEqual(again.clamp.fast_speed_deg_s, 8.0)
        self.assertAlmostEqual(again.clamp.slow_speed_deg_s, 0.5)
        self.assertAlmostEqual(again.clamp.free_travel_deg, 30.0)
        self.assertAlmostEqual(again.clamp.max_travel_deg, 90.0)

    def test_bad_order_is_a_config_error(self) -> None:
        data = dict(_MINIMAL_CONFIG)
        data["clamp"] = {
            "torque_stop_nm": 3.0,
            "torque_hold_hi_nm": 2.0,
            "torque_hold_lo_nm": 2.5,
            "torque_abort_nm": 5.0,
        }
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ConfigError) as ctx:
                config_module.load_app_config(path)
        self.assertIn("clamp", str(ctx.exception))

    def test_bad_travel_order_is_a_config_error(self) -> None:
        data = dict(_MINIMAL_CONFIG)
        data["clamp"] = {
            "free_travel_deg": 120.0,
            "max_travel_deg": 40.0,
        }
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ConfigError) as ctx:
                config_module.load_app_config(path)
        self.assertIn("行程", str(ctx.exception))


class _ClampDriver:
    """记录 start_torque_clamp 参数的假驱动。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def start_torque_clamp(self, **kwargs: object) -> tuple[bool, str]:
        self.calls.append(dict(kwargs))
        return True, ""

    def get_state(self) -> object:  # pragma: no cover - 只是满足构造
        return None


class TestAxisRuntimeTorqueClamp(unittest.TestCase):
    def test_converts_logical_to_raw_and_direction(self) -> None:
        driver = _ClampDriver()
        runtime = AxisRuntime(
            AxisConfig(
                "L0",
                "damiao",
                8,
                mst_id=24,
                p_max=12.5,
                v_max=30.0,
                t_max=10.0,
                role="anchor",
                dir=-1,
                zero_deg=10.0,
                anchor=AnchorConfig(
                    mode="clamp",
                    clamp_style="torque",
                    clamp_deg=30.0,
                    release_deg=10.0,
                    tol_deg=2.0,
                ),
            ),
            driver,  # type: ignore[arg-type]
        )
        clamp = config_module.ClampSettings()
        ok, message = runtime.start_torque_clamp(clamp)
        self.assertTrue(ok, message)
        self.assertEqual(len(driver.calls), 1)
        call = driver.calls[0]
        # raw = logical * dir + zero：夹紧 30° → -20°，松开 10° → 0°
        self.assertAlmostEqual(float(call["clamp_deg"]), -20.0)  # type: ignore[arg-type]
        self.assertAlmostEqual(float(call["release_deg"]), 0.0)  # type: ignore[arg-type]
        self.assertEqual(call["direction"], -1)
        self.assertAlmostEqual(float(call["fast_deg_s"]), 10.0)  # type: ignore[arg-type]

    def test_rejects_xinxieji_anchor(self) -> None:
        runtime = AxisRuntime(
            AxisConfig(
                "L0",
                "xinxieji",
                8,
                role="anchor",
                anchor=AnchorConfig(
                    mode="clamp",
                    clamp_style="torque",
                    clamp_deg=30.0,
                    release_deg=10.0,
                ),
            ),
            _ClampDriver(),  # type: ignore[arg-type]
        )
        ok, message = runtime.start_torque_clamp(config_module.ClampSettings())
        self.assertFalse(ok)
        self.assertIn("t_max", message)

    def test_rejects_unlearned_positions(self) -> None:
        runtime = AxisRuntime(
            AxisConfig(
                "L0",
                "damiao",
                8,
                mst_id=24,
                p_max=12.5,
                v_max=30.0,
                t_max=10.0,
                role="anchor",
                anchor=AnchorConfig(mode="clamp", clamp_style="torque"),
            ),
            _ClampDriver(),  # type: ignore[arg-type]
        )
        ok, message = runtime.start_torque_clamp(config_module.ClampSettings())
        self.assertFalse(ok)
        self.assertIn("学习", message)


if __name__ == "__main__":
    unittest.main()
