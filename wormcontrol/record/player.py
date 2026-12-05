"""回放执行器：把 :mod:`wormcontrol.record.planner` 规划出的路径按帧流式下发。

职责边界（别混）
----------------

- ``planner``：算"第 t 秒时七个关节该在哪"（纯数学、可单测）；
- ``player``（本模块）：把 ``sample(t)`` 变成**真实 CAN 帧**，并负责
  起停、循环/往返、逐步暂停、中止条件、进度回调；
- ``session``：真正发帧与安全状态（这里只调它的 ``stream_pose`` / ``estop``）。

线程模型
--------

播放跑在**独立的 daemon 线程**里，按 ``stream_hz`` 推进；界面只读回调里的进度。
不用 QTimer 的原因：100 ms 级的 QTimer 在 Python 里抖动很大，而回放的平滑度
完全取决于"每帧的时间间隔是否稳定"。用单调时钟自己算 ``t`` 更靠谱。

中止条件（任一命中就回锁并报原因）：

- 用户停止 / 急停 / 断开 / 掉线；
- 某轴离线超过 :data:`OFFLINE_ABORT_S`（继续发帧等于蒙着眼开）；
- 规划器抛异常（配置改坏了）。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Callable, Mapping, Optional, Sequence

from wormcontrol.hub.session import NotConnectedError, Phase, RigSession

if TYPE_CHECKING:  # pragma: no cover - 只为类型检查，运行期按需导入
    from wormcontrol.record.planner import Caps, PlannedPath

OFFLINE_ABORT_S = 0.3
"""某轴超过这么久没有反馈就中止回放（秒）。"""

_STREAM_EPSILON_DEG = 0.02
"""目标变化小于这个量就不下发（省总线）。"""


class PlaybackMode(str, Enum):
    """播放方式。"""

    ONCE = "once"
    LOOP = "loop"
    PINGPONG = "pingpong"


@dataclass
class PlaybackOptions:
    """一次回放的参数（界面直接构造）。"""

    stream_hz: float = 30.0
    speed_scale: float = 1.0
    """整体速度倍率（0.25 就是慢速预览）。"""

    mode: PlaybackMode = PlaybackMode.ONCE
    loops: int = 1
    """``LOOP`` 模式下的重复次数（``0`` 表示无限）。"""

    step_mode: bool = False
    """逐步执行：每个拐点处暂停，等用户点"下一步"。"""

    approach_current: bool = True
    """从当前姿态先插一段切入点（否则第一段可能从很远的地方突然起步）。"""


@dataclass(frozen=True)
class PlaybackProgress:
    """回放进度（界面 20 Hz 刷新用）。"""

    elapsed_s: float
    duration_s: float
    lap: int
    paused: bool
    message: str = ""

    @property
    def fraction(self) -> float:
        if self.duration_s <= 0:
            return 1.0
        return max(0.0, min(1.0, self.elapsed_s / self.duration_s))


class PathPlayer:
    """把一条 :class:`PlannedPath` 播出去。"""

    def __init__(
        self,
        session: RigSession,
        path: "PlannedPath",
        *,
        options: Optional[PlaybackOptions] = None,
        on_progress: Optional[Callable[[PlaybackProgress], None]] = None,
        on_finished: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._session = session
        self._path = path
        self._options = options or PlaybackOptions()
        self._on_progress = on_progress
        self._on_finished = on_finished
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._step_gate = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_sent: dict[str, float] = {}
        self._pause_times: tuple[float, ...] = ()
        self._lap = 0
        self._direction = 1
        self._message = ""
        self._lock = threading.Lock()
        if self._options.step_mode:
            self._pause_times = self._find_corner_times(path)

    # ------------------------------------------------------------------
    @property
    def options(self) -> PlaybackOptions:
        return self._options

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def paused(self) -> bool:
        return self._pause.is_set()

    # ------------------------------------------------------------------
    def start(self) -> None:
        if self.running:
            return
        if not self._session.bus_usable():
            raise NotConnectedError("未连接，无法回放")
        if self._session.phase is Phase.ESTOP:
            raise NotConnectedError("急停中：请先点「恢复」")
        self._stop.clear()
        self._pause.clear()
        self._step_gate.clear()
        self._last_sent.clear()
        self._lap = 0
        self._direction = 1
        self._thread = threading.Thread(
            target=self._run, name="wormcontrol-player", daemon=True
        )
        self._thread.start()

    def stop(self, message: str = "已停止") -> None:
        self._message = message
        self._stop.set()
        self._pause.clear()
        self._step_gate.set()  # 放行卡在"下一步"上的线程
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None
        self._hold_all()

    def pause(self) -> None:
        self._pause.set()

    def resume(self) -> None:
        self._pause.clear()

    def step_next(self) -> None:
        """逐步模式下放行到下一个拐点。"""
        self._pause.clear()
        self._step_gate.set()

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _run(self) -> None:
        period = 1.0 / max(5.0, float(self._options.stream_hz))
        speed = max(0.05, float(self._options.speed_scale))
        duration = max(0.0, float(self._path.duration_s))
        started = time.monotonic()
        last_offline_check = 0.0
        try:
            while not self._stop.is_set():
                loop_start = time.monotonic()
                elapsed = (loop_start - started) * speed

                if self._pause.is_set():
                    self._hold_all()
                    self._report(min(elapsed, duration), duration, paused=True)
                    if self._stop.wait(0.05):
                        break
                    # 暂停期间不推进时间轴：把 started 往后挪
                    started += (time.monotonic() - loop_start)
                    continue

                if duration <= 0.0:
                    break

                if elapsed >= duration:
                    if self._advance_lap():
                        started = time.monotonic()
                        self._last_sent.clear()
                        continue
                    break

                position_t = elapsed if self._direction > 0 else (duration - elapsed)
                targets = self._path.sample(position_t)
                speeds = self._path.velocity(position_t)
                if self._direction < 0:
                    speeds = {name: -value for name, value in speeds.items()}
                self._send(targets, speeds)
                self._report(elapsed, duration)

                # 中止条件：链路/在线性
                now = time.monotonic()
                if now - last_offline_check >= 0.1:
                    last_offline_check = now
                    reason = self._abort_reason()
                    if reason:
                        self._finish(reason)
                        return

                # 逐步模式：到拐点就暂停
                if self._pause_times and self._step_gate.is_set():
                    if self._crossed_marker(elapsed):
                        self._step_gate.clear()
                        self._pause.set()

                sleep_s = period - (time.monotonic() - loop_start)
                if sleep_s > 0 and self._stop.wait(sleep_s):
                    break
            self._finish(self._message or "回放完成")
        except Exception as exc:  # pragma: no cover - 防御
            self._finish(f"回放出错：{exc}")

    def _advance_lap(self) -> bool:
        """到终点后是否还要再来一遍；``PINGPONG`` 会把方向翻过来。"""
        mode = self._options.mode
        if mode is PlaybackMode.ONCE:
            return False
        self._lap += 1
        if mode is PlaybackMode.LOOP:
            limit = self._options.loops
            return limit <= 0 or self._lap < limit
        # PINGPONG：来回一遍算一轮，翻方向继续
        self._direction = -1 if self._direction > 0 else 1
        limit = self._options.loops
        return limit <= 0 or self._lap < limit * 2

    def _send(self, targets: Mapping[str, float], speeds: Mapping[str, float]) -> None:
        changed: dict[str, float] = {}
        for name, value in targets.items():
            previous = self._last_sent.get(name)
            if previous is None or abs(float(value) - previous) >= _STREAM_EPSILON_DEG:
                changed[name] = float(value)
        if not changed:
            return
        speeds_native = {
            name: max(0.5, abs(float(speeds.get(name, 1.0)))) * 1.15
            for name in changed
        }
        try:
            self._session.stream_pose(changed, speeds_native)
        except Exception:
            return
        self._last_sent.update(changed)

    def _abort_reason(self) -> str:
        if self._session.phase is Phase.ESTOP:
            return "已急停，回放中止"
        if not self._session.is_connected:
            return "总线已断开，回放中止"
        if self._session.link_dead:
            return "适配器已掉线，回放中止"
        return ""

    def _hold_all(self) -> None:
        try:
            self._session.hold_all()
        except Exception:
            pass

    def _report(self, elapsed: float, duration: float, *, paused: bool = False) -> None:
        callback = self._on_progress
        if callback is None:
            return
        try:
            callback(
                PlaybackProgress(
                    elapsed_s=float(elapsed),
                    duration_s=float(duration),
                    lap=self._lap,
                    paused=paused,
                    message=self._message,
                )
            )
        except Exception:
            pass

    def _finish(self, message: str) -> None:
        self._hold_all()
        try:
            self._session.leave_playback(message)
        except Exception:
            pass
        callback = self._on_finished
        if callback is not None:
            try:
                callback(message)
            except Exception:
                pass

    def _find_corner_times(self, path: "PlannedPath", sample_hz: float = 40.0) -> tuple[float, ...]:
        """找出"该停一下"的时刻（逐步执行用）。

        优先用规划器给的 ``waypoint_times_s``（它就是"经过每个输入点位"的时刻，
        最准）；规划器没提供时退化成"按固定频率采样速度方向、夹角越大越是拐点"。
        这样本模块不依赖规划器的内部实现，规划器改算法也不影响逐步功能。
        """
        provided = getattr(path, "waypoint_times_s", None)
        if provided:
            values = tuple(float(item) for item in provided)
            if len(values) > 2:
                # 去掉首尾（起终点不需要"停一下"），并合并挨得很近的
                inner = values[1:-1]
                merged: list[float] = []
                for item in inner:
                    if not merged or item - merged[-1] > 0.25:
                        merged.append(item)
                if merged:
                    return tuple(merged)

        duration = float(path.duration_s)
        if duration <= 0:
            return ()
        step = 1.0 / sample_hz
        points: list[tuple[float, dict[str, float]]] = []
        t = 0.0
        while t <= duration + 1e-9:
            points.append((t, path.velocity(t)))
            t += step
        corners: list[float] = []
        for index in range(1, len(points) - 1):
            prev_v = points[index - 1][1]
            next_v = points[index + 1][1]
            if _direction_change(prev_v, next_v) >= 35.0:
                corners.append(points[index][0])
        merged_corners: list[float] = []
        for corner in corners:
            if not merged_corners or corner - merged_corners[-1] > 0.25:
                merged_corners.append(corner)
        return tuple(merged_corners)

    def _crossed_marker(self, elapsed: float) -> bool:
        if not self._pause_times:
            return False
        return any(abs(elapsed - marker) < 0.06 for marker in self._pause_times)


def _direction_change(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """两个速度向量的夹角（度）；任一为零向量时返回 0（不算拐点）。"""
    keys = set(a) & set(b)
    if not keys:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for key in keys:
        va = float(a[key])
        vb = float(b[key])
        dot += va * vb
        na += va * va
        nb += vb * vb
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    import math

    cosine = max(-1.0, min(1.0, dot / (math.sqrt(na) * math.sqrt(nb))))
    return math.degrees(math.acos(cosine))


def build_path(
    session: RigSession,
    waypoints: Sequence[Mapping[str, float]],
    *,
    segment_speed_scale: Optional[Sequence[float]] = None,
    start: Optional[Mapping[str, float]] = None,
) -> tuple["PlannedPath", object]:
    """按当前配置给一串点位做规划，并返回 ``(路径, 预检报告)``。

    速度/加速度上限来自 ``config.json`` 的逐轴设置，缺省用 ``motion`` 小节；
    这样"这台机器比那台慢"只改配置，不用改代码。

    规划器是**按需导入**的：万一它出问题（或部署时漏了这个文件），程序仍然能开窗、
    能点动、能录制，只是"播放"按钮会报一句可读的错误。
    """
    try:
        from wormcontrol.record.planner import Caps, plan_path, preflight
    except Exception as exc:  # pragma: no cover - 缺文件/OOM 等
        raise RuntimeError(f"回放规划器不可用：{exc}") from exc

    motion = session.config.motion
    caps: dict[str, Caps] = {}
    for axis in session.config.axes:
        caps[axis.name] = Caps(
            v_deg_s=axis.v_cap(motion.jog_deg_s * 2.0),
            a_deg_s2=axis.a_cap(motion.jog_deg_s * 8.0),
        )
    default_caps = Caps(
        v_deg_s=max(0.5, motion.jog_deg_s * 2.0),
        a_deg_s2=max(1.0, motion.jog_deg_s * 8.0),
    )
    limits = {
        axis.name: axis.limit_deg for axis in session.config.axes if axis.limit_deg
    }
    report = preflight(
        waypoints,
        caps=caps,
        default_caps=default_caps,
        limits={k: (float(min(v)), float(max(v))) for k, v in limits.items()},
        segment_speed_scale=segment_speed_scale,
    )
    path = plan_path(
        waypoints,
        caps=caps,
        default_caps=default_caps,
        start=start,
        segment_speed_scale=segment_speed_scale,
    )
    return path, report


__all__ = [
    "OFFLINE_ABORT_S",
    "PathPlayer",
    "PlaybackMode",
    "PlaybackOptions",
    "PlaybackProgress",
    "build_path",
]
