"""九轴同控时每个轴多久回一次话、其中多久回一次位置（仿真总线）。

模型闭环按 10 Hz 取状态，规划要求真机位置反馈不低于 20 Hz。这里把现状量出来并守住下限：

- 调度预算是配置（``bus.tick_hz``、``bus.max_tx_per_tick``），默认 30 Hz × 9 帧，九轴全部保持时每个轴
  每秒回包 20 次以上。把预算改回每拍 1 帧时九轴分摊下来每轴只有约 1 Hz，本测试立刻红。
- **回包不等于位置反馈。** 鑫械技关节保持时按拍轮流发 0x81 保持、0x92 读多圈角、0x9A 读状态
  （``drivers/xinxieji.py`` 的 ``plan_tick``），所以多圈位置每秒只刷新约 12 次，达不到 20 Hz。
  这是发帧配比决定的，一帧不丢时也如此；要到 20 Hz 得改配比，不是调频率。

这里量的是调度与配比：会话、轴调度器和驱动都是真的，总线是仿真的，不经过 ``CanBus`` 的发送
线程和 USB。真机上帧被同槽顶掉、写不出去的问题不在这里，要在真机上用
``tools/wormcontrol/bandwidth.py`` 量。
"""

from __future__ import annotations

import collections
import sys
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.hub.session import RigSession  # noqa: E402

REPLY_HZ = 20.0
#: 保持时多圈位置的刷新下限。现状约 12 Hz；规划要的 20 Hz 没有达到，见本文件开头。
POSITION_HZ = 9.0
READ_MULTI_TURN_ANGLE = 0x92


class FeedbackRateTest(unittest.TestCase):
    def test_every_axis_answers_at_twenty_hertz_and_reports_its_position_at_the_rate_the_frame_mix_allows(self) -> None:
        config = config_module.load_app_config()
        self.assertGreaterEqual(config.bus.tick_hz * config.bus.max_tx_per_tick, REPLY_HZ * len(config.axes))
        joints = {0x240 + axis.motor_id for axis in config.axes if axis.vendor == "xinxieji"}
        session = RigSession(config)
        heard: dict[int, list[float]] = collections.defaultdict(list)
        angles: dict[int, int] = collections.Counter()

        def on_frame(direction: str, arb_id: int, data: bytes) -> None:
            if direction == "RX":
                heard[arb_id].append(time.perf_counter())
                if arb_id in joints and data and data[0] == READ_MULTI_TURN_ANGLE:
                    angles[arb_id] += 1

        def settle(seconds: float) -> None:
            until = time.perf_counter() + seconds
            while time.perf_counter() < until:
                session.poll()
                time.sleep(0.005)

        session.add_log_listener(on_frame)
        session.connect(sim=True)
        try:
            settle(0.8)
            session.hold_all("测反馈率")
            settle(0.4)
            heard.clear()
            angles.clear()
            began = time.perf_counter()
            settle(2.5)
            took = time.perf_counter() - began
        finally:
            session.remove_log_listener(on_frame)
            session.disconnect()
        # 每个轴一个回包标识：七个鑫械技关节、两个达妙锁紧轴。
        self.assertEqual(len(heard), len(config.axes))
        self.assertEqual(len(joints), 7)
        for arb_id, stamps in sorted(heard.items()):
            rate = len(stamps) / took
            longest = max(later - earlier for earlier, later in zip(stamps, stamps[1:]))
            self.assertGreaterEqual(rate, REPLY_HZ, f"回包 {arb_id:#x} 只有 {rate:.1f} Hz")
            self.assertLess(longest, 0.15, f"回包 {arb_id:#x} 最长间隔 {longest * 1000:.0f} ms")
        for arb_id in sorted(joints):
            rate = angles[arb_id] / took
            self.assertGreaterEqual(rate, POSITION_HZ, f"关节 {arb_id:#x} 的多圈位置只有 {rate:.1f} Hz")
            # 现状达不到规划要的 20 Hz；哪天达到了，把上面的下限提上去并改掉文档里的说法。
            self.assertLess(rate, REPLY_HZ, f"关节 {arb_id:#x} 的多圈位置已到 {rate:.1f} Hz，请更新下限与文档")


class StatsKeysTest(unittest.TestCase):
    def test_what_the_session_and_the_bandwidth_tool_read_is_what_the_bus_reports(self) -> None:
        from wormcontrol.bus.can_bus import CanBus

        stats = CanBus().snapshot_stats()
        for key in ("tx", "tx_q_drops", "tx_q_replaced"):
            self.assertIn(key, stats)
        root = Path(__file__).resolve().parents[2]
        session = (root / "wormcontrol" / "hub" / "session.py").read_text(encoding="utf-8")
        tool = (root / "tools" / "wormcontrol" / "bandwidth.py").read_text(encoding="utf-8")
        # 两处都曾按不存在的键名读统计，读到的永远是 0：丢帧提示从不出现，压测永远报 0 帧每秒。
        for text in (session, tool):
            self.assertNotIn('"tx_queue_drops"', text)
            self.assertNotIn('"tx_count"', text)


if __name__ == "__main__":
    unittest.main()
