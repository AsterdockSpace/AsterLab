"""Hub 控制环 + 驱动 failsafe 工况（假总线）。"""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from wormcontrol.drivers.damiao import DamiaoDriver
from wormcontrol.drivers.xinxieji import XinXieJiDriver
from wormcontrol.hub.hub import MotorHub

_NINE_AXIS_CFG = """
{
  "bitrate": 1000000,
  "lock_hz": 50,
  "axes": [
    {"name": "L0", "vendor": "damiao", "motor_id": 8, "mst_id": 24,
     "p_max": 12.5, "v_max": 30.0, "t_max": 10.0},
    {"name": "J1", "vendor": "xinxieji", "motor_id": 1},
    {"name": "J2", "vendor": "xinxieji", "motor_id": 2},
    {"name": "J3", "vendor": "xinxieji", "motor_id": 3},
    {"name": "J4", "vendor": "xinxieji", "motor_id": 4},
    {"name": "J5", "vendor": "xinxieji", "motor_id": 5},
    {"name": "J6", "vendor": "xinxieji", "motor_id": 6},
    {"name": "J7", "vendor": "xinxieji", "motor_id": 7},
    {"name": "L8", "vendor": "damiao", "motor_id": 9, "mst_id": 25,
     "p_max": 12.5, "v_max": 30.0, "t_max": 10.0}
  ]
}
""".strip()

_SEVEN_XXJ_CFG = """
{
  "bitrate": 1000000,
  "lock_hz": 50,
  "axes": [
    {"name": "J1", "vendor": "xinxieji", "motor_id": 1},
    {"name": "J2", "vendor": "xinxieji", "motor_id": 2},
    {"name": "J3", "vendor": "xinxieji", "motor_id": 3},
    {"name": "J4", "vendor": "xinxieji", "motor_id": 4},
    {"name": "J5", "vendor": "xinxieji", "motor_id": 5},
    {"name": "J6", "vendor": "xinxieji", "motor_id": 6},
    {"name": "J7", "vendor": "xinxieji", "motor_id": 7}
  ]
}
""".strip()


class FakeBus:
    def __init__(self) -> None:
        self.sent: list[tuple[int, bytes]] = []
        self.halt_calls = 0

    def send(
        self,
        arbitration_id: int,
        data: bytes,
        is_extended: bool = False,
        *,
        priority: str = "control",
    ) -> None:
        _ = is_extended
        _ = priority
        self.sent.append((int(arbitration_id), bytes(data)))


class TestHubScheduler(unittest.TestCase):
    def test_hub_tick_sends_at_most_one_and_covers_vendors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.json"
            cfg.write_text(_NINE_AXIS_CFG, encoding="utf-8")
            bus = FakeBus()
            hub = MotorHub(bus, cfg)
            bus.sent.clear()
            hub.tick_once()
            self.assertLessEqual(len(bus.sent), 1)
            self.assertGreaterEqual(len(bus.sent), 1)
            seen_arb: set[int] = set()
            for _ in range(90):
                hub.tick_once()
                for arb, _data in bus.sent:
                    seen_arb.add(arb)
                bus.sent.clear()
            self.assertTrue(any(0x141 <= a <= 0x147 for a in seen_arb))
            self.assertIn(0x7FF, seen_arb)

    def test_idle_keeps_cover_all_axes_over_time(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.json"
            cfg.write_text(_SEVEN_XXJ_CFG, encoding="utf-8")
            bus = FakeBus()
            hub = MotorHub(bus, cfg)
            bus.sent.clear()
            keep_by_axis: dict[str, int] = {f"J{i}": 0 for i in range(1, 8)}
            for _ in range(120):
                hub.tick_once()
                for arb, data in bus.sent:
                    if (
                        0x141 <= arb <= 0x147
                        and data
                        and data[0] in (0x92, 0x94, 0x9C, 0x9A)
                    ):
                        name = f"J{arb - 0x140}"
                        keep_by_axis[name] = keep_by_axis.get(name, 0) + 1
                bus.sent.clear()
            self.assertTrue(
                all(v >= 1 for v in keep_by_axis.values()),
                keep_by_axis,
            )

    def test_single_locked_axis_not_starved_by_absent_axes(self) -> None:
        """9 轴配置只接了 1 台电机：锁定后那台必须持续收到保持帧。

        真机症状就是「连上了但点什么都没反应，九个轴全灭灯」：每拍唯一的名额被
        "不在线的轴"的探活吃掉，真正在线的电机一帧都收不到。回归测试锁死这点。
        """
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.json"
            cfg.write_text(_NINE_AXIS_CFG, encoding="utf-8")
            bus = FakeBus()
            hub = MotorHub(bus, cfg)
            hub.get_driver("J1").enter_lock()
            bus.sent.clear()

            # 只有 J1 会回包 -> 其余 8 轴永远 offline
            j1_hold = 0
            for _ in range(90):
                hub.tick_once()
                for arb, data in bus.sent:
                    if arb == 0x141 and data and data[0] == 0x81:
                        j1_hold += 1
                bus.sent.clear()

            self.assertGreaterEqual(
                j1_hold, 20, f"锁定的在线轴只发出 {j1_hold} 帧保持帧（应≈36）"
            )

    def test_single_speed_axis_not_starved_by_absent_axes(self) -> None:
        """同上，但走"速度"这条路：在线轴的速度帧不能被离线探活顶掉。"""
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.json"
            cfg.write_text(_NINE_AXIS_CFG, encoding="utf-8")
            bus = FakeBus()
            hub = MotorHub(bus, cfg)
            hub.get_driver("J2").set_speed(20.0)
            bus.sent.clear()

            speed_frames = 0
            for _ in range(60):
                hub.tick_once()
                for arb, data in bus.sent:
                    if arb == 0x142 and data and data[0] == 0xA2:
                        speed_frames += 1
                bus.sent.clear()

            self.assertGreaterEqual(
                speed_frames, 10, f"在线轴的速度帧只发出 {speed_frames} 帧"
            )

    def test_hub_silence_does_not_recover_or_halt(self) -> None:
        """整线 RX 静默：不 recover、不 halt，周期探活仍发。"""

        class StallBus(FakeBus):
            def __init__(self) -> None:
                super().__init__()
                self.recover_calls = 0
                self.pause_calls = 0
                self.e_calls = 0
                self._silence = 2.0

            def seconds_since_rx(self) -> float:
                return self._silence

            def recover(self) -> bool:
                self.recover_calls += 1
                return True

            def pause_periodic(self) -> None:
                self.pause_calls += 1

            def request_error_dump(self) -> None:
                self.e_calls += 1

            def snapshot_stats(self) -> dict:
                return {"silence_s": self._silence, "tx": 10, "rx": 0}

        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.json"
            cfg.write_text(_SEVEN_XXJ_CFG, encoding="utf-8")
            bus = StallBus()
            hub = MotorHub(bus, cfg)
            for name in ("J1", "J2", "J3", "J4", "J5", "J6", "J7"):
                d = hub.get_driver(name)
                orig = d.halt_motion

                def _wrap(orig_fn=orig, b=bus):
                    def _inner() -> None:
                        b.halt_calls += 1
                        orig_fn()

                    return _inner

                d.halt_motion = _wrap()  # type: ignore[method-assign]
            bus.sent.clear()
            hub.tick_once()
            self.assertEqual(bus.recover_calls, 0)
            self.assertEqual(bus.halt_calls, 0)
            self.assertEqual(bus.pause_calls, 0)
            self.assertEqual(bus.e_calls, 1)
            self.assertEqual(len(bus.sent), 1)
            self.assertEqual(hub.bus_hint, "适配器报错/总线上没应答")
            hub.tick_once()
            self.assertEqual(bus.recover_calls, 0)
            self.assertEqual(bus.halt_calls, 0)
            self.assertEqual(bus.pause_calls, 0)
            self.assertEqual(len(bus.sent), 2)

    def test_link_dead_hint_even_when_never_received(self) -> None:
        """适配器掉线时必须提示，即使一次 RX 都没收到过（silence_s = None）。

        真机症状：CANable 的 USB 掉了以后 is_open 仍是 True、rx 永远是 0，
        旧逻辑因为 "silence is None" 直接 return，于是界面上什么都不说。
        """

        class DeadLinkBus(FakeBus):
            def __init__(self) -> None:
                super().__init__()
                self.link_dead = True

            def seconds_since_rx(self):
                return None  # 从没收到过包

            def snapshot_stats(self) -> dict:
                return {"link_dead": True, "rx": 0, "tx": 0}

        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.json"
            cfg.write_text(_SEVEN_XXJ_CFG, encoding="utf-8")
            hub = MotorHub(DeadLinkBus(), cfg)
            hub.tick_once()
            self.assertIsNotNone(hub.bus_hint)
            assert hub.bus_hint is not None
            self.assertIn("掉线", hub.bus_hint)
            self.assertIn("刷新", hub.bus_hint, "提示要能直接照做")

    def test_stall_hint_includes_adapter_error_register(self) -> None:
        """整线静默时，底栏提示要带上适配器自己报的总线错（真机排障的关键）。"""

        class StallBusWithErr(FakeBus):
            def __init__(self) -> None:
                super().__init__()
                self._err = None

            def seconds_since_rx(self) -> float:
                return 2.0

            def request_error_dump(self) -> None:
                # gs_usb 没有 E 查询，线索来自错误帧；这里用真实会出现的文案
                self._err = "发送未被应答：总线上没有上电的节点（强电没上？ID 对不上？）"

            def last_error_register(self):
                return self._err

            def snapshot_stats(self) -> dict:
                return {"silence_s": 2.0}

        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.json"
            cfg.write_text(_SEVEN_XXJ_CFG, encoding="utf-8")
            bus = StallBusWithErr()
            hub = MotorHub(bus, cfg)
            hub.tick_once()
            self.assertIsNotNone(hub.bus_hint)
            assert hub.bus_hint is not None
            self.assertIn("适配器报错", hub.bus_hint)
            self.assertIn("未被应答", hub.bus_hint)


class TestFailsafe(unittest.TestCase):
    def test_xxj_idle_timeout_only_offline(self) -> None:
        bus = FakeBus()
        d = XinXieJiDriver(bus, 1)
        d._last_rx_mono = time.monotonic() - 9.0  # noqa: SLF001
        d._state.online = True  # noqa: SLF001
        d.on_tick_begin()
        self.assertFalse(d.get_state().online)
        self.assertEqual(bus.sent, [])

    def test_xxj_idle_brief_silence_stays_online(self) -> None:
        """空闲 4s 无包仍应在线（空闲超时 8s）；避免控速时闪灭。"""
        bus = FakeBus()
        d = XinXieJiDriver(bus, 1)
        d._last_rx_mono = time.monotonic() - 4.0  # noqa: SLF001
        d._state.online = True  # noqa: SLF001
        d.on_tick_begin()
        self.assertTrue(d.get_state().online)
        self.assertEqual(bus.sent, [])

    def test_xxj_moving_timeout_holds_no_off(self) -> None:
        """运动丢 RX：0x81 保持，禁止自动 0x80。"""
        bus = FakeBus()
        d = XinXieJiDriver(bus, 2)
        d._last_rx_mono = time.monotonic() - 4.0  # noqa: SLF001
        d._speed_active = True  # noqa: SLF001
        d._cmd_speed_dps = 20.0  # noqa: SLF001
        d._state.mode = "velocity"  # noqa: SLF001
        d.on_tick_begin()
        self.assertFalse(d.get_state().online)
        self.assertEqual(d.get_state().mode, "lock")
        self.assertTrue(any(data and data[0] == 0x81 for _, data in bus.sent))
        self.assertFalse(any(data and data[0] == 0x80 for _, data in bus.sent))

    def test_damiao_register_reply_does_not_corrupt_position(self) -> None:
        """寄存器回包不得改成假角度。"""
        bus = FakeBus()
        d = DamiaoDriver(bus, 8, 24, 12.5, 30.0, 10.0)
        d._state.position = 1.23  # noqa: SLF001
        # ESC_ID 读回：与 can_diag 同类
        d.on_frame(24, bytes.fromhex("0800330808000000"))
        self.assertTrue(d.get_state().online)
        self.assertAlmostEqual(d.get_state().position or 0.0, 1.23, places=5)

    def test_damiao_lock_timeout_holds_no_disable(self) -> None:
        from wormcontrol.drivers.damiao import build_disable

        bus = FakeBus()
        d = DamiaoDriver(bus, 8, 24, 12.5, 30.0, 10.0)
        d._last_rx_mono = time.monotonic() - 4.0  # noqa: SLF001
        d._lock_pos = 0.1  # noqa: SLF001
        d._state.mode = "lock"  # noqa: SLF001
        d._state.position = 0.1  # noqa: SLF001
        d.on_tick_begin()
        self.assertFalse(d.get_state().online)
        self.assertEqual(d.get_state().mode, "lock")
        self.assertTrue(bus.sent)
        self.assertFalse(any(data == build_disable() for _, data in bus.sent))


if __name__ == "__main__":
    unittest.main()
