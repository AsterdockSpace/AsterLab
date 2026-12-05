"""回放执行器（``record.player``）：不依赖规划器的真实实现，用"假路径"测调度。

规划器负责"第 t 秒该在哪"（数学），执行器负责"按帧发出去 + 起停/循环/中止"。
本文件只测后者 —— 用一个手写的假路径，所以即使规划器改算法，这些用例也不受影响。
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from typing import Mapping

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.hub.session import Phase, RigSession  # noqa: E402
from wormcontrol.record.player import (  # noqa: E402
    PathPlayer,
    PlaybackMode,
    PlaybackOptions,
    PlaybackProgress,
)


class StubPath:
    """一条从 0° 匀速走到 100° 的假路径（1 秒）。"""

    duration_s = 1.0
    axes = ("J1",)

    def sample(self, t: float) -> dict[str, float]:
        t = max(0.0, min(1.0, float(t)))
        return {"J1": 100.0 * t}

    def velocity(self, t: float) -> dict[str, float]:
        return {"J1": 100.0}


class ShortPath(StubPath):
    duration_s = 0.15


class TestPathPlayer(unittest.TestCase):
    def setUp(self) -> None:
        self.session = RigSession(config_module.load_app_config())
        self.session.connect(sim=True)
        time.sleep(0.4)
        self.finished: list[str] = []
        self.progress: list[PlaybackProgress] = []
        self.player: PathPlayer | None = None

    def tearDown(self) -> None:
        if self.player is not None:
            try:
                self.player.stop("测试结束")
            except Exception:
                pass
        self.session.disconnect()

    def _make(self, path: StubPath, **options) -> PathPlayer:
        opts = PlaybackOptions(stream_hz=30.0, **options)
        self.player = PathPlayer(
            self.session,
            path,  # type: ignore[arg-type]
            options=opts,
            on_progress=self.progress.append,
            on_finished=self.finished.append,
        )
        return self.player

    def _wait(self, condition, timeout: float = 6.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if condition():
                return True
            time.sleep(0.02)
        return False

    # ------------------------------------------------------------------
    def test_runs_to_completion_and_holds(self) -> None:
        session = self.session
        session.begin_playback()
        player = self._make(ShortPath())
        player.start()
        self.assertTrue(self._wait(lambda: bool(self.finished)), "回放应在超时前结束")
        self.assertIn("回放完成", self.finished[0])
        self.assertTrue(self.progress, "应该有进度回调")
        self.assertFalse(player.running)

    def test_progress_fraction_is_sane(self) -> None:
        session = self.session
        session.begin_playback()
        player = self._make(ShortPath())
        player.start()
        self.assertTrue(self._wait(lambda: bool(self.finished)))
        fractions = [item.fraction for item in self.progress]
        self.assertTrue(all(0.0 <= value <= 1.0 for value in fractions))
        self.assertGreaterEqual(max(fractions), 0.5)

    def test_stop_aborts_and_returns_to_ready(self) -> None:
        session = self.session
        session.begin_playback()
        player = self._make(StubPath())
        player.start()
        time.sleep(0.1)
        player.stop("用户停止")
        self.assertFalse(player.running)
        self.assertIs(session.phase, Phase.READY)

    def test_estop_aborts_playback(self) -> None:
        session = self.session
        session.begin_playback()
        player = self._make(StubPath())
        player.start()
        time.sleep(0.08)
        session.estop("测试急停")
        self.assertTrue(self._wait(lambda: bool(self.finished), timeout=3.0))
        self.assertIn("急停", self.finished[0])
        self.assertIs(session.phase, Phase.ESTOP)

    def test_disconnect_aborts_playback(self) -> None:
        session = self.session
        session.begin_playback()
        player = self._make(StubPath())
        player.start()
        time.sleep(0.08)
        session.disconnect()
        self.assertTrue(self._wait(lambda: bool(self.finished), timeout=3.0))
        self.assertIn("断开", self.finished[0])

    def test_cannot_start_when_disconnected(self) -> None:
        session = RigSession(config_module.load_app_config())
        player = PathPlayer(session, StubPath())  # type: ignore[arg-type]
        with self.assertRaises(Exception):
            player.start()

    def test_loop_mode_runs_multiple_laps(self) -> None:
        session = self.session
        session.begin_playback()
        player = self._make(
            ShortPath(), mode=PlaybackMode.LOOP, loops=2, speed_scale=2.0
        )
        player.start()
        self.assertTrue(self._wait(lambda: bool(self.finished), timeout=6.0))
        laps = max((item.lap for item in self.progress), default=0)
        self.assertGreaterEqual(laps, 1, "循环模式应该跑不止一圈")

    def test_pause_holds_position(self) -> None:
        session = self.session
        session.begin_playback()
        player = self._make(StubPath())
        player.start()
        time.sleep(0.05)
        player.pause()
        time.sleep(0.05)
        self.assertTrue(player.paused)
        player.resume()
        player.stop("结束")
        self.assertFalse(player.paused)

    def test_zero_duration_path_finishes_immediately(self) -> None:
        class ZeroPath(StubPath):
            duration_s = 0.0

        session = self.session
        session.begin_playback()
        player = self._make(ZeroPath())
        player.start()
        self.assertTrue(self._wait(lambda: bool(self.finished), timeout=3.0))


if __name__ == "__main__":
    unittest.main()
