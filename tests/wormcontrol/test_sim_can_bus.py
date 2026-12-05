"""仿真总线自测：开闭、鑫械技/达妙回包与状态更新（无硬件）。"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.bus.can_bus import CanBusNotOpenError
from wormcontrol.drivers.damiao import DamiaoDriver, build_enable, build_pos_vel, build_velocity
from wormcontrol.drivers.xinxieji import XinXieJiDriver, build_speed, rx_id, tx_id
from wormcontrol.models import AxisConfig
from wormcontrol.sim.bus import SimCanBus


def _default_axes() -> list[AxisConfig]:
    return [
        AxisConfig(name="J1", vendor="xinxieji", motor_id=1),
        AxisConfig(
            name="L0",
            vendor="damiao",
            motor_id=8,
            mst_id=24,
            p_max=12.5,
            v_max=30.0,
            t_max=10.0,
        ),
    ]


class TestSimCanBusOpenClose(unittest.TestCase):
    def test_send_before_open_raises(self) -> None:
        bus = SimCanBus()
        bus.set_axes(_default_axes())
        with self.assertRaises(CanBusNotOpenError):
            bus.send(0x141, build_speed(10.0))

    def test_close_then_send_raises(self) -> None:
        bus = SimCanBus()
        bus.set_axes(_default_axes())
        bus.open("sim")
        bus.close()
        with self.assertRaises(CanBusNotOpenError):
            bus.send(0x141, build_speed(10.0))

    def test_open_without_axes_raises(self) -> None:
        bus = SimCanBus()
        with self.assertRaises(ValueError):
            bus.open("sim")


class TestSimXinXieJi(unittest.TestCase):
    def test_speed_command_updates_driver_online_and_velocity(self) -> None:
        bus = SimCanBus()
        axes = _default_axes()
        bus.set_axes(axes)
        bus.open("sim")
        driver = XinXieJiDriver(bus, 1)
        bus.add_listener(driver.on_frame)

        driver.set_speed(30.0)
        # 等一拍查询/回包（驱动 set_speed 已发 A2，仿真应立即回）
        st = driver.get_state()
        self.assertTrue(st.online)
        self.assertIsNotNone(st.velocity)
        assert st.velocity is not None
        self.assertGreater(abs(st.velocity), 1.0)

        # 物理积分后位置应变化
        pos0 = st.position
        time.sleep(0.08)
        driver.tick_control()
        st2 = driver.get_state()
        self.assertTrue(st2.online)
        if pos0 is not None and st2.position is not None:
            # 有速度时细角应前进（允许一圈回绕，只断言不全相等太久不动）
            self.assertNotEqual(pos0, st2.position)

        bus.close()

    def test_a2_reply_arb_id(self) -> None:
        bus = SimCanBus()
        bus.set_axes(_default_axes())
        bus.open("sim")
        seen: list[tuple[int, bytes]] = []

        def on_frame(arb: int, data: bytes) -> None:
            # 过滤 TX 回灌：只记 RX 侧 0x241
            if arb == rx_id(1) and data and data[0] == 0xA2:
                seen.append((arb, data))

        bus.add_listener(on_frame)
        bus.send(tx_id(1), build_speed(12.5))
        self.assertTrue(seen, "应收到 0x241 / 0xA2 回包")
        bus.close()


class TestSimDamiao(unittest.TestCase):
    def test_vel_moves_position(self) -> None:
        bus = SimCanBus()
        bus.set_axes(_default_axes())
        bus.open("sim")
        driver = DamiaoDriver(bus, 8, 24, 12.5, 30.0, 10.0)
        bus.add_listener(driver.on_frame)

        # 等周期 MST 反馈 → online
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline and not driver.get_state().online:
            time.sleep(0.02)
        self.assertTrue(driver.get_state().online, "达妙应被周期反馈标为在线")

        bus.send(8, build_enable())
        bus.send(0x208, build_velocity(1.0))
        pos0 = driver.get_state().position
        time.sleep(0.12)
        pos1 = driver.get_state().position
        self.assertIsNotNone(pos0)
        self.assertIsNotNone(pos1)
        assert pos0 is not None and pos1 is not None
        self.assertGreater(pos1, pos0)

        bus.close()

    def test_pos_vel_approaches_target(self) -> None:
        bus = SimCanBus()
        bus.set_axes(_default_axes())
        bus.open("sim")
        driver = DamiaoDriver(bus, 8, 24, 12.5, 30.0, 10.0)
        bus.add_listener(driver.on_frame)

        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline and not driver.get_state().online:
            time.sleep(0.02)

        bus.send(8, build_enable())
        target = 0.5
        bus.send(0x108, build_pos_vel(target, 2.0))
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            pos = driver.get_state().position
            if pos is not None and abs(pos - target) < 0.05:
                break
            time.sleep(0.02)
        pos = driver.get_state().position
        self.assertIsNotNone(pos)
        assert pos is not None
        self.assertAlmostEqual(pos, target, delta=0.08)
        bus.close()


if __name__ == "__main__":
    unittest.main()
