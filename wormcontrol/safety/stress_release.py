"""下电前放松：数字顺序、计划与执行器。

这个功能只做一件事：**按组短暂松开鑫械技关节的力矩，再锁回当前位置**，
重复若干轮，最后读一次转矩电流 iq。它不是拖动示教，也不是回放。

为什么单独一个模块
------------------
- 顺序解析 / 校验 / 执行步骤是纯逻辑，应该能脱离 Qt 单测；
- 执行过程要等 0.6 秒、读 0x9C、处理急停/掉线，放在界面 ``update_snapshot``
  里会把 GUI 卡住；
- 后台线程只通过回调报告进度，不碰任何控件（PySide6 只在 ``ui/page_stress.py``）。

安全边界（与 docs/拖动示教与安全.md 一致）
------------------------------------------
- 只对 ``vendor=xinxieji`` 且 ``role=joint`` 的轴松手；达妙锚点一帧都不松；
- 松手用 ``0x80``，回锁用 ``0x81``（现场验证过的刹停保持）；
- 每组的松手时间很短，并额外设置组级截止时间（``release_settle_s + 3s``）；
- 急停 / 掉线 / 断开 / 相位被切走 / 用户停止 → 立刻全轴回锁。

转矩读数的诚实说明
------------------
协议只回 ``iq``（转矩电流，0.01 A/LSB），没有 N·m，也没有每轴 Kt。本模块
只按 ``abs(iq)`` 比较并明确标成“转矩电流”。读不到就记 ``None``，绝不拿 0
冒充“没有扭矩”。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Sequence

from wormcontrol.config import AppConfig
from wormcontrol.core.diag import diag_log
from wormcontrol.hub.session import Phase, RigSession
from wormcontrol.models import AxisConfig

TORQUE_READ_TIMEOUT_S = 0.4
"""单轴 0x9C 读 iq 的超时（秒）；失败会再试一次。"""

ABORT_POLL_S = 0.05
"""执行器检查“要不要中止”的间隔；也是等待释放/锁定的切片。"""

GROUP_RELEASE_GRACE_S = 3.0
"""组级松手截止时间 = 释放停留 + 这个余量，防止执行器卡死时一直松着。"""

STATUS_WAITING = "waiting"
STATUS_RELEASED = "released"
STATUS_LOCKED = "locked"
STATUS_UNKNOWN = "unknown"

PHASE_RELEASE = "release"
PHASE_SETTLE = "settle"
PHASE_LOCK = "lock"
PHASE_MEASURE = "measure"
PHASE_ROUND_DONE = "round_done"
PHASE_DONE = "done"
PHASE_ABORTED = "aborted"


class StressReleaseError(RuntimeError):
    """计划/预检失败（消息可直接给用户看）。"""


class _Aborted(Exception):
    """内部中止信号；不对外暴露。"""


def target_axes(config: AppConfig) -> list[AxisConfig]:
    """参与放松的轴：鑫械技**关节**；锚点（含达妙）一律不碰。"""
    return [axis for axis in config.axes if axis.is_xinxieji and axis.is_joint]


def target_names(config: AppConfig) -> list[str]:
    return [axis.name for axis in target_axes(config)]


def default_groups(axes: Sequence[AxisConfig]) -> tuple[tuple[str, ...], ...]:
    """默认顺序：前 3 个 / 第 4 个 / 剩余。

    7 轴就是 ``123 / 4 / 567``；少于 4 轴时后面的组自然为空并被丢掉。
    """
    names = [axis.name for axis in axes if axis.is_xinxieji and axis.is_joint]
    if not names:
        return ()
    raw = [names[:3], names[3:4], names[4:]]
    return tuple(tuple(group) for group in raw if group)


def parse_digit_order(
    text: str,
    axis_names: Sequence[str],
) -> tuple[tuple[str, ...], ...]:
    """把 ``123 4 567`` 解析成轴名分组。

    - 只接受数字和空格；逗号、分号、括号等一律拒绝；
    - 数字 1..N 按 ``axis_names`` 的顺序映射到轴名；
    - 每个数字必须出现且只出现一次。
    """
    names = [str(name) for name in axis_names]
    if not names:
        raise StressReleaseError("配置里没有鑫械技关节，无法使用放松")
    if len(names) > 9:
        raise StressReleaseError(
            f"当前有 {len(names)} 个鑫械技关节；数字顺序只支持最多 9 个"
        )
    raw = str(text or "").strip()
    if not raw:
        raise StressReleaseError("顺序不能为空；例如：123 4 567")
    groups: list[tuple[str, ...]] = []
    seen: list[int] = []
    for token in raw.split():
        group: list[str] = []
        for char in token:
            if char not in "0123456789":
                raise StressReleaseError(
                    f"顺序里只能有数字和空格，看到了 {char!r}；例如：123 4 567"
                )
            number = int(char)
            if not (1 <= number <= len(names)):
                raise StressReleaseError(
                    f"没有 {char} 号关节；当前只有 1–{len(names)}"
                )
            if number in seen:
                raise StressReleaseError(f"{char} 出现了两次")
            seen.append(number)
            group.append(names[number - 1])
        if group:
            groups.append(tuple(group))
    if not groups:
        raise StressReleaseError("顺序不能为空；例如：123 4 567")
    missing = [str(index) for index in range(1, len(names) + 1) if index not in seen]
    if missing:
        raise StressReleaseError("漏了 " + "、".join(missing) + "；每个数字都要出现一次")
    return tuple(groups)


def format_digit_order(
    groups: Iterable[Iterable[str]],
    axis_names: Sequence[str],
) -> str:
    """轴名分组 → ``123 4 567``（用于把 config 里的名字顺序显示成数字）。"""
    index = {str(name): position + 1 for position, name in enumerate(axis_names)}
    tokens: list[str] = []
    for group in groups:
        digits = ""
        for name in group:
            try:
                digits += str(index[str(name)])
            except KeyError:
                raise StressReleaseError(
                    f"顺序里的 {name!r} 不是当前配置的鑫械技关节"
                ) from None
        if digits:
            tokens.append(digits)
    return " ".join(tokens)


def validate_order(
    config: AppConfig,
    groups: Iterable[Iterable[str]],
) -> str:
    """校验轴名顺序；返回中文错误，空串表示合法。"""
    names = target_names(config)
    allowed = set(names)
    if not names:
        return "配置里没有鑫械技关节，无法使用放松"
    seen: list[str] = []
    normalized = [tuple(group) for group in groups]
    if not normalized:
        return "顺序不能为空；例如：123 4 567"
    for group_index, group in enumerate(normalized, 1):
        if not group:
            return f"第 {group_index} 组是空的"
        for name in group:
            if name not in allowed:
                return f"{name} 不是鑫械技关节（锚点/达妙/未知轴不参与）"
            if name in seen:
                return f"{name} 出现了两次"
            seen.append(name)
    missing = [name for name in names if name not in seen]
    if missing:
        return "顺序里漏了：" + "、".join(missing)
    return ""


def resolve_groups(config: AppConfig) -> tuple[tuple[str, ...], ...]:
    """取配置里的顺序；空则用默认分组。不做完整语义校验。"""
    settings = config.stress_release
    if settings.order:
        return tuple(tuple(group) for group in settings.order)
    return default_groups(target_axes(config))


@dataclass(frozen=True)
class StressPlan:
    """一次放松的完整计划（不可变，执行器只读）。"""

    rounds: int
    groups: tuple[tuple[str, ...], ...]
    release_settle_s: float
    lock_settle_s: float
    axis_names: tuple[str, ...]

    @property
    def total_steps(self) -> int:
        return max(0, int(self.rounds)) * len(self.groups)

    @property
    def estimated_duration_s(self) -> float:
        per_group = max(0.0, self.release_settle_s) + max(0.0, self.lock_settle_s)
        # 末尾读 iq 的时间也算一点，给用户一个保守估计
        return (
            self.total_steps * per_group
            + 0.4 * len(self.axis_names)
            + 0.6
        )


def build_plan(config: AppConfig) -> StressPlan:
    """从配置生成计划；任何顺序/目标问题抛 :class:`StressReleaseError`。"""
    settings = config.stress_release
    if settings.order_error:
        raise StressReleaseError(settings.order_error)
    axes = target_axes(config)
    names = [axis.name for axis in axes]
    if not names:
        raise StressReleaseError("配置里没有鑫械技关节，无法使用放松")
    groups = resolve_groups(config)
    problem = validate_order(config, groups)
    if problem:
        raise StressReleaseError(problem)
    return StressPlan(
        rounds=min(20, max(1, int(settings.rounds))),
        groups=tuple(tuple(group) for group in groups),
        release_settle_s=min(10.0, max(0.1, float(settings.release_settle_s))),
        lock_settle_s=min(10.0, max(0.1, float(settings.lock_settle_s))),
        axis_names=tuple(names),
    )


@dataclass
class StressProgress:
    """执行器发给界面的进度（纯数据，不碰 Qt）。"""

    phase: str
    message: str
    step: int = 0
    total_steps: int = 0
    round_index: int = 0
    rounds: int = 0
    group_index: int = 0
    group_count: int = 0
    group: tuple[str, ...] = ()
    axis_status: dict[str, str] = field(default_factory=dict)
    positions: dict[str, Optional[float]] = field(default_factory=dict)
    iq: dict[str, Optional[float]] = field(default_factory=dict)
    deltas: dict[str, Optional[float]] = field(default_factory=dict)
    round_max_axis: Optional[str] = None
    round_max_iq: Optional[float] = None


@dataclass
class StressResult:
    """一次放松的最终结果。"""

    ok: bool
    message: str
    max_axis: Optional[str] = None
    max_iq: Optional[float] = None
    iq_by_axis: dict[str, Optional[float]] = field(default_factory=dict)
    round_maxima: tuple[tuple[int, Optional[str], Optional[float]], ...] = ()
    elapsed_s: float = 0.0


def _max_iq(
    iq: Mapping[str, Optional[float]],
) -> tuple[Optional[str], Optional[float]]:
    best_axis: Optional[str] = None
    best_value: Optional[float] = None
    for name, value in iq.items():
        if value is None:
            continue
        magnitude = abs(float(value))
        if best_value is None or magnitude > best_value:
            best_axis = str(name)
            best_value = magnitude
    return best_axis, best_value


def _result_message(
    plan: StressPlan,
    iq: Mapping[str, Optional[float]],
    *,
    ok: bool,
    reason: str,
) -> str:
    max_axis, max_iq = _max_iq(iq)
    if ok:
        if max_axis is None:
            head = "三轮完成，但没有读到任何转矩电流（0x9C 无回包）"
        else:
            head = (
                f"{plan.rounds} 轮完成：最大转矩电流 {max_axis} "
                f"{max_iq:.2f} A（按 |iq| 比较）"
            )
    else:
        head = f"已中止：{reason}"
        if max_axis is not None:
            head += f"；中止前读到最大 {max_axis} {max_iq:.2f} A"
    unknown = [name for name, value in iq.items() if value is None]
    if unknown:
        head += "；无回包，未计入：" + "、".join(unknown)
    return head


class StressReleaseRunner:
    """在后台线程里执行 :class:`StressPlan`。

    调用方（界面）只需要 ``start`` / ``request_stop`` / ``join`` 和两个回调。
    回调都在**后台线程**里触发；Qt 界面必须用 Signal 把它们转回 GUI 线程。
    """

    def __init__(
        self,
        session: RigSession,
        plan: StressPlan,
        *,
        on_progress: Optional[Callable[[StressProgress], None]] = None,
        on_finished: Optional[Callable[[StressResult], None]] = None,
    ) -> None:
        self._session = session
        self._plan = plan
        self._on_progress = on_progress
        self._on_finished = on_finished
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._stop_reason = ""

    @property
    def plan(self) -> StressPlan:
        return self._plan

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    # ------------------------------------------------------------------
    def start(self) -> None:
        """预检 → 进入相位 → 起线程；预检失败抛 :class:`StressReleaseError`。"""
        if self.running:
            return
        problems = self._preflight_problems()
        if problems:
            raise StressReleaseError("；".join(problems))
        self._session.begin_stress_release()
        self._stop.clear()
        self._stop_reason = ""
        thread = threading.Thread(
            target=self._run, name="wormcontrol-stress-release", daemon=True
        )
        self._thread = thread
        try:
            thread.start()
        except Exception:
            self._thread = None
            self._session.abort_stress_release("执行线程启动失败")
            raise

    def request_stop(self, reason: str = "用户停止") -> None:
        """请求中止（不阻塞）；执行器会在 ABORT_POLL_S 内回锁。"""
        if not self._stop_reason:
            self._stop_reason = str(reason or "用户停止")
        self._stop.set()

    def join(self, timeout: Optional[float] = None) -> None:
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    # ------------------------------------------------------------------
    # 预检
    # ------------------------------------------------------------------
    def _preflight_problems(self) -> list[str]:
        session = self._session
        problems: list[str] = []
        try:
            usable = session.bus_usable()
        except Exception:
            usable = session.is_connected
        if not usable:
            problems.append("总线未连接或已掉线")
        if session.phase is Phase.ESTOP:
            problems.append("急停中：先点「恢复」")
        elif session.phase not in (Phase.READY, Phase.JOG):
            problems.append("当前相位不能开始放松：先结束示教/回放")
        runtimes = session.runtimes
        for name in self._plan.axis_names:
            runtime = runtimes.get(name)
            if runtime is None:
                problems.append(f"{name} 不在运行中的轴表里")
                continue
            try:
                state = runtime.state()
            except Exception:
                problems.append(f"{name} 状态读取失败")
                continue
            if not getattr(state, "online", False):
                problems.append(f"{name} 离线（没有反馈）")
            try:
                position = runtime.logical_position_of(state)
            except Exception:
                position = getattr(state, "position", None)
            if position is None:
                problems.append(f"{name} 没有位置反馈")
            errors = tuple(getattr(state, "errors", ()) or ())
            if errors:
                problems.append(f"{name} 报错：" + "、".join(errors))
        # 锚点必须没松（达妙锚点松着时再去松关节，等于没上锚）
        for axis in session.config.anchors:
            runtime = runtimes.get(axis.name)
            if runtime is None:
                continue
            try:
                state = runtime.state()
            except Exception:
                continue
            mode = str(getattr(state, "mode", ""))
            if mode in ("released", "disabled"):
                problems.append(f"锚点 {axis.name} 处于松手/失能，先夹紧")
        return problems

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------
    def _run(self) -> None:
        start = time.monotonic()
        iq: dict[str, Optional[float]] = {
            name: None for name in self._plan.axis_names
        }
        round_maxima: list[tuple[int, Optional[str], Optional[float]]] = []
        ok = False
        message = ""
        _diag(
            "STRESS start rounds=%d groups=%s release=%.2fs lock=%.2fs",
            self._plan.rounds,
            "|".join(",".join(group) for group in self._plan.groups),
            self._plan.release_settle_s,
            self._plan.lock_settle_s,
        )
        try:
            total = self._plan.total_steps
            step = 0
            for round_index in range(1, self._plan.rounds + 1):
                for group_index, group in enumerate(self._plan.groups, 1):
                    self._check_abort()
                    step += 1
                    self._emit(
                        StressProgress(
                            phase=PHASE_RELEASE,
                            message=(
                                f"第 {round_index}/{self._plan.rounds} 轮 · "
                                f"第 {group_index}/{len(self._plan.groups)} 组："
                                f"{'、'.join(group)} 松开中"
                            ),
                            step=step,
                            total_steps=total,
                            round_index=round_index,
                            rounds=self._plan.rounds,
                            group_index=group_index,
                            group_count=len(self._plan.groups),
                            group=tuple(group),
                            axis_status={name: STATUS_RELEASED for name in group},
                            iq=dict(iq),
                        )
                    )
                    _diag("STRESS release round=%d group=%s", round_index, group)
                    try:
                        self._session.release_group(
                            group,
                            timeout_s=self._plan.release_settle_s
                            + GROUP_RELEASE_GRACE_S,
                        )
                    except Exception as exc:
                        raise StressReleaseError(str(exc)) from exc
                    self._wait(self._plan.release_settle_s)
                    before = self._positions(group)
                    self._emit(
                        StressProgress(
                            phase=PHASE_LOCK,
                            message=f"{'、'.join(group)} 锁回当前位置",
                            step=step,
                            total_steps=total,
                            round_index=round_index,
                            rounds=self._plan.rounds,
                            group_index=group_index,
                            group_count=len(self._plan.groups),
                            group=tuple(group),
                            axis_status={name: STATUS_RELEASED for name in group},
                            positions=before,
                            iq=dict(iq),
                        )
                    )
                    failed = self._session.lock_group_at_current(group)
                    if failed:
                        raise StressReleaseError(
                            "回锁失败：" + "、".join(str(name) for name in failed)
                        )
                    _diag("STRESS lock round=%d group=%s", round_index, group)
                    self._wait(self._plan.lock_settle_s)
                    group_iq = self._session.measure_iq(
                        group, timeout_s=TORQUE_READ_TIMEOUT_S
                    )
                    iq.update(group_iq)
                    after = self._positions(group)
                    deltas: dict[str, Optional[float]] = {}
                    for name in group:
                        start_pos = before.get(name)
                        end_pos = after.get(name)
                        deltas[name] = (
                            None
                            if start_pos is None or end_pos is None
                            else float(end_pos) - float(start_pos)
                        )
                    self._emit(
                        StressProgress(
                            phase=PHASE_MEASURE,
                            message=f"{'、'.join(group)} 已锁定并读到转矩电流",
                            step=step,
                            total_steps=total,
                            round_index=round_index,
                            rounds=self._plan.rounds,
                            group_index=group_index,
                            group_count=len(self._plan.groups),
                            group=tuple(group),
                            axis_status={name: STATUS_LOCKED for name in group},
                            positions=after,
                            iq=dict(iq),
                            deltas=deltas,
                        )
                    )
                round_axis, round_value = _max_iq(iq)
                round_maxima.append((round_index, round_axis, round_value))
                self._emit(
                    StressProgress(
                        phase=PHASE_ROUND_DONE,
                        message=(
                            f"第 {round_index}/{self._plan.rounds} 轮完成"
                            + (
                                f"：当前最大 {round_axis} {round_value:.2f} A"
                                if round_axis is not None and round_value is not None
                                else "：还没有读到转矩电流"
                            )
                        ),
                        step=step,
                        total_steps=total,
                        round_index=round_index,
                        rounds=self._plan.rounds,
                        group_count=len(self._plan.groups),
                        axis_status={name: STATUS_LOCKED for name in self._plan.axis_names},
                        iq=dict(iq),
                        round_max_axis=round_axis,
                        round_max_iq=round_value,
                    )
                )
            self._check_abort()
            self._emit(
                StressProgress(
                    phase=PHASE_MEASURE,
                    message="最终读取所有鑫械技关节的转矩电流…",
                    step=total,
                    total_steps=total,
                    round_index=self._plan.rounds,
                    rounds=self._plan.rounds,
                    group_count=len(self._plan.groups),
                    axis_status={name: STATUS_LOCKED for name in self._plan.axis_names},
                    iq=dict(iq),
                )
            )
            final_iq = self._session.measure_iq(
                self._plan.axis_names, timeout_s=TORQUE_READ_TIMEOUT_S
            )
            iq.update(final_iq)
            self._check_abort()
            max_axis, max_iq = _max_iq(iq)
            message = _result_message(self._plan, iq, ok=True, reason="")
            self._session.end_stress_release(message)
            ok = True
            _diag(
                "STRESS done max=%s iq=%s",
                max_axis,
                None if max_iq is None else f"{max_iq:.2f}A",
            )
        except _Aborted as exc:
            message = _result_message(
                self._plan, iq, ok=False, reason=str(exc) or "已中止"
            )
            _diag("STRESS abort %s", message)
        except Exception as exc:  # 驱动/总线异常也要回锁并报出来
            message = _result_message(
                self._plan, iq, ok=False, reason=str(exc) or type(exc).__name__
            )
            _diag("STRESS failed %s", message)
        finally:
            if not ok:
                try:
                    self._session.abort_stress_release(message or "放松中止")
                except Exception:
                    pass
            max_axis, max_iq = _max_iq(iq)
            result = StressResult(
                ok=ok,
                message=message or ("完成" if ok else "已中止"),
                max_axis=max_axis,
                max_iq=max_iq,
                iq_by_axis=dict(iq),
                round_maxima=tuple(round_maxima),
                elapsed_s=max(0.0, time.monotonic() - start),
            )
            self._emit_finished(result)

    # ------------------------------------------------------------------
    def _check_abort(self) -> None:
        if self._stop.is_set():
            raise _Aborted(self._stop_reason or "用户停止")
        session = self._session
        if not session.is_connected:
            raise _Aborted("总线已断开")
        if getattr(session, "link_dead", False):
            raise _Aborted("适配器掉线")
        if session.phase is Phase.ESTOP:
            raise _Aborted("已急停")
        if session.phase is not Phase.STRESS_RELEASE:
            raise _Aborted("相位被切走")

    def _wait(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, float(seconds))
        while True:
            self._check_abort()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._stop.wait(min(ABORT_POLL_S, remaining))

    def _positions(self, names: Sequence[str]) -> dict[str, Optional[float]]:
        try:
            pose = self._session.capture_pose()
        except Exception:
            pose = {}
        return {name: pose.get(name) for name in names}

    # ------------------------------------------------------------------
    def _emit(self, progress: StressProgress) -> None:
        callback = self._on_progress
        if callback is None:
            return
        try:
            callback(progress)
        except Exception:
            pass

    def _emit_finished(self, result: StressResult) -> None:
        callback = self._on_finished
        if callback is None:
            return
        try:
            callback(result)
        except Exception:
            pass


def _diag(message: str, *args: object) -> None:
    try:
        diag_log(message, *args)
    except Exception:
        pass


__all__ = [
    "ABORT_POLL_S",
    "GROUP_RELEASE_GRACE_S",
    "PHASE_ABORTED",
    "PHASE_DONE",
    "PHASE_LOCK",
    "PHASE_MEASURE",
    "PHASE_RELEASE",
    "PHASE_ROUND_DONE",
    "PHASE_SETTLE",
    "STATUS_LOCKED",
    "STATUS_RELEASED",
    "STATUS_UNKNOWN",
    "STATUS_WAITING",
    "StressPlan",
    "StressProgress",
    "StressReleaseError",
    "StressReleaseRunner",
    "StressResult",
    "TORQUE_READ_TIMEOUT_S",
    "build_plan",
    "default_groups",
    "format_digit_order",
    "parse_digit_order",
    "resolve_groups",
    "target_axes",
    "target_names",
    "validate_order",
]
