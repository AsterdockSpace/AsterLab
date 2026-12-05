"""关节空间平滑回放规划器：一串点位进，一条连续轨迹出。

为什么要有这个模块
------------------
录制文档（:mod:`wormcontrol.record.document`）里只有**角度**、没有时间——用户的原话是
"我不要求回放和手掰一样，我甚至想让你回放的时候直接顺滑移动，示教只示教位置"。
所以"什么时候走到哪"必须在回放前现算，而且算出来的必须是一条**连续**的曲线：
七个关节同时起步、同时到点，拐弯前先减速，起停不能一顿一顿，段间不许"走一点停一下"。

本模块是**纯函数**：不 import Qt、不 import 驱动/总线、不读写文件、不 sleep，
只用标准库。播放线程每帧调 :meth:`PlannedPath.sample`，界面上的预检文案调
:func:`preflight`。角度一律是**逻辑角（°）**，速度/加速度是 °/s、°/s²（换算在
:mod:`wormcontrol.models` / :mod:`wormcontrol.hub.axes`，不在这里）。

四步流水线（顺序不能换）
------------------------

1. **同步归一化**：段 i 的基线时长 ``base = max_轴(|Δθ| / v_cap)``，也就是让跑得
   最快的那根轴刚好压在其速度上限上；同一段里所有轴按同一比例缩放，于是七个关节
   **同时起步、同时到点**。这个 ``base`` 同时充当"弧长"：沿折线的累计值记作 ``s``，
   单位是秒。用时间（而不是几何长度）当弧长，是因为"每轴速度上限"在 s 上是常数
   比例（乘一下就是 °/s），后面扫描只需比较标量，七轴不用各算一遍。
2. **细重采样**：每段切成 ``ceil(max_轴|Δθ| / 0.25°)`` 步，保证**任一轴单步位移
   ≤0.25°**。这一步是为了后面的扫描有足够的分辨率：拐点减速、起步加速都发生在
   几个步长之内，步太长会把减速"跳"过去。
3. **前向/后向限速扫描（TOPP-lite）+ 转角限速**：见 :func:`_scan_speeds` 的说明。
4. **S 形时间参数化**：把速度曲线积分成 ``t(s)``，再用单调三次 Hermite（PCHIP）
   把 ``(t_k, s_k)`` 连成 C¹ 曲线——速度连续、没有阶跃，起止斜率为 0。最后
   :meth:`PlannedPath.sample` 反查 ``s(t)`` 得到各轴角度。见 :meth:`_smooth_envelope`。

和 ``docs/PLAN.md`` §3.2 的一处有意偏差
---------------------------------------
计划书写的段时长是 ``T_i = max_轴(|Δθ|/v_cap) / speed_scale_i``（把倍率乘进斜率）。
本实现把 **倍率当成该段的参数速度上限**（``base_i`` 不含倍率，``ṡ ≤ speed_scale_i``），
两者在匀速段的**实际时长完全相同**（都等于 ``base_i / scale``）。改的理由只有一条：
倍率乘进斜率的话，两段倍率不同（比如 0.6 接 0.3）时关节速度会在拐点**突跳**；当成
速度上限后，前向/后向扫描会提前平滑减速过去，不会"到点忽然变慢"。

已知取舍：折角处的那一下加速度尖峰
----------------------------------
要求同时成立的有两条：**必须精确经过每个点位**、**不许走一点停一下**。两条一起
就推出"过拐点时速度不为 0，但速度方向必须瞬间转过去"——位置连续、速度不连续，
于是拐点处的加速度在数学上是个冲量。这是折线路径的固有性质，不是实现漏洞：
用很小的采样间隔去做二阶差分，会在拐点看到一个巨大的尖峰。
本模块的对策是 :data:`CORNER_MIN_FACTOR` 把拐点速度压到额定的 15%，让那一下尽量小；
:func:`preflight` 报的峰值加速度只统计段内（s 域）加速度，不含这个冲量。

公开 API
--------
- :class:`Caps` / :class:`PreflightReport` / :class:`PlannedPath`
- :func:`plan_path` / :func:`preflight`
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

__all__ = [
    "CORNER_MIN_FACTOR",
    "CORNER_REF_DEG",
    "Caps",
    "MIN_CAP",
    "PlannedPath",
    "PreflightReport",
    "RESAMPLE_STEP_DEG",
    "SMOOTH_RAMP_K",
    "plan_path",
    "preflight",
]

RESAMPLE_STEP_DEG = 0.25
"""重采样步长：任一路点之间每轴位移不超过这个角度（°）。"""

CORNER_REF_DEG = 90.0
"""转角限速的参考角：夹角到这个角度时速度系数刚好降到 0。"""

CORNER_MIN_FACTOR = 0.15
"""转角限速的最小系数：再尖的折角也只降到额定速度的 15%，不会原地停住。"""

SMOOTH_RAMP_K = 0.68
"""S 形包络的加速距离系数：从静止加到速度 V 需要 ``K·V²/A`` 的弧长。

这个系数是"平滑"与"快"的折中，推导见 :func:`_ease`：包络函数 ``f`` 的
``max(f·f') ≈ 0.630``，所以峰值加速度 = ``0.630·V²/D = 0.926·A``，留约 7% 余量；
再大就更平缓但更慢（K=1.0 时峰值只有 0.63A），再小就会顶到 a_cap。
"""

MIN_CAP = 1e-6
"""速度/加速度上限的下限。比这还小就没有物理意义了，直接判为非法输入。"""

_POSE_EPS_DEG = 1e-12
"""小于这个角度差就当成"没动"（相邻重复点），跳过该段但不破坏时间轴。"""

_MAX_KNOTS = 200_000
"""重采样点数的硬上限：防止一个手改坏的文件（比如单点跳 1e9°）把内存吃光。"""

_EASE_POWER = 2.0 / 3.0
"""包络函数 ``f(u) = (1 - (1-u)^1.5)^(2/3)`` 的指数（见 :func:`_ease`）。"""


# --------------------------------------------------------------------------
# 数据结构
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Caps:
    """一根轴的回放上限（逻辑角单位）。

    ``v_deg_s``：速度上限（°/s）；``a_deg_s2``：加速度上限（°/s²）。

    构造时就校验：必须是**有限正数**。这一条看着啰嗦，但它是"整条轨迹不会算出
    NaN/Inf"的第一道闸——上限为 0 或负数时，任何规划都会除出无穷大。
    """

    v_deg_s: float
    a_deg_s2: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "v_deg_s", _positive_float(self.v_deg_s, "速度上限 v_deg_s")
        )
        object.__setattr__(
            self, "a_deg_s2", _positive_float(self.a_deg_s2, "加速度上限 a_deg_s2")
        )


@dataclass(frozen=True)
class PreflightReport:
    """播放前的预检结果（界面直接拿 ``violations`` 与 ``summary`` 显示）。

    ``ok`` 为假时播放键应该置灰；``violations`` 是给人看的中文句子，按"越界点 →
    超限轴"的顺序排，第一条通常就是用户最该先修的那个。
    """

    ok: bool
    duration_s: float
    max_speed_deg_s: dict[str, float]
    max_accel_deg_s2: dict[str, float]
    violations: tuple[str, ...]
    summary: str


@dataclass(frozen=True)
class PlannedPath:
    """规划好的轨迹。``duration_s`` 秒内用 :meth:`sample` 取各轴逻辑角。

    除 ``duration_s`` / ``axes`` / ``waypoint_times_s`` 外，其余字段都是内部
    查表数据（重采样点、速度、折线段），构造 :func:`plan_path` 之外不要手填。
    """

    duration_s: float
    axes: tuple[str, ...]
    waypoint_times_s: tuple[float, ...] = field(default=(), repr=False)
    """每个输入点位**正好被经过**的时刻（与 ``waypoints`` 等长的秒数）。

    重复点/零位移点的时刻等于它前一个点（因为时间轴上它们重合）。播放线程用它
    显示"正在走到 #3：抓取位"，测试用它验证"确实精确经过每个点位"。
    """

    _kt: tuple[float, ...] = field(default=(), repr=False, compare=False)
    _ks: tuple[float, ...] = field(default=(), repr=False, compare=False)
    _kv: tuple[float, ...] = field(default=(), repr=False, compare=False)
    _knot_seg: tuple[int, ...] = field(default=(), repr=False, compare=False)
    _seg_s0: tuple[float, ...] = field(default=(), repr=False, compare=False)
    _seg_slope: tuple[tuple[float, ...], ...] = field(
        default=(), repr=False, compare=False
    )
    _seg_theta: tuple[tuple[float, ...], ...] = field(
        default=(), repr=False, compare=False
    )
    _first: tuple[float, ...] = field(default=(), repr=False, compare=False)
    _last: tuple[float, ...] = field(default=(), repr=False, compare=False)

    # ---- 采样 ----
    def sample(self, t: float) -> dict[str, float]:
        """``t`` 秒时各轴的逻辑角（°）。``t`` 会被夹到 ``[0, duration_s]``。

        - ``t <= 0``：第一个点位（给过 ``start`` 就是 ``start``）；
        - ``t >= duration_s``：**正好**最后一个点位（浮点误差 < 1e-6）；
        - 空路径返回 ``{}``；单点路径在任何 ``t`` 都返回那个点。

        NaN 当作 0 处理（播放线程算出的 ``t`` 万一坏了，宁可从起点开始也不要
        往电机下发 NaN）。
        """
        return self._evaluate(t, want_velocity=False)

    def velocity(self, t: float) -> dict[str, float]:
        """``t`` 秒时各轴的逻辑角速度（°/s）。采样点的**解析导数**，不是差分。

        在折角处取进入该拐点的那一段的方向（单侧值）；起点与终点恒为 0。
        """
        return self._evaluate(t, want_velocity=True)

    # ---- 内部 ----
    def _evaluate(self, t: object, *, want_velocity: bool) -> dict[str, float]:
        if not self.axes:
            return {}
        try:
            value = float(t)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raise ValueError(f"采样时刻必须是数字，收到 {t!r}") from None
        if value != value:  # NaN
            value = 0.0
        duration = self.duration_s
        if duration <= 0.0 or value >= duration:
            if want_velocity:
                return dict.fromkeys(self.axes, 0.0)
            return dict(zip(self.axes, self._last))
        if value <= 0.0:
            if want_velocity:
                return dict.fromkeys(self.axes, 0.0)
            return dict(zip(self.axes, self._first))
        s, sdot, seg = self._state(value)
        slope = self._seg_slope[seg]
        if want_velocity:
            return {name: slope[i] * sdot for i, name in enumerate(self.axes)}
        theta = self._seg_theta[seg]
        local = s - self._seg_s0[seg]
        return {name: theta[i] + slope[i] * local for i, name in enumerate(self.axes)}

    def _state(self, t: float) -> tuple[float, float, int]:
        """``t`` → (弧长 s, 弧长速度 ṡ, 所在折线段下标)。``0 < t < duration``。

        段下标取 ``_knot_seg[k + 1]``：``_knot_seg[i]`` 记的是"结束于第 i 个重采样点
        的那一段"，而区间 ``[k, k+1]`` 属于结束于 ``k+1`` 的那一段。取错一个下标
        会在段边界上沿上一段的方向多走一点，位置就不连续了。
        """
        kt = self._kt
        last = len(kt) - 1
        k = bisect_right(kt, t) - 1
        if k < 0:
            k = 0
        elif k > last - 1:
            k = last - 1
        dt = kt[k + 1] - kt[k]
        seg = self._knot_seg[k + 1]
        if dt <= 0.0:
            return self._ks[k], 0.0, seg
        u = (t - kt[k]) / dt
        u2 = u * u
        u3 = u2 * u
        s0 = self._ks[k]
        s1 = self._ks[k + 1]
        m0 = self._kv[k]
        m1 = self._kv[k + 1]
        # 三次 Hermite：两端位置与斜率都取自速度曲线，所以速度连续、无阶跃。
        s = (
            (2.0 * u3 - 3.0 * u2 + 1.0) * s0
            + (u3 - 2.0 * u2 + u) * dt * m0
            + (-2.0 * u3 + 3.0 * u2) * s1
            + (u3 - u2) * dt * m1
        )
        sdot = (
            ((6.0 * u2 - 6.0 * u) * s0 + (-6.0 * u2 + 6.0 * u) * s1) / dt
            + (3.0 * u2 - 4.0 * u + 1.0) * m0
            + (3.0 * u2 - 2.0 * u) * m1
        )
        return s, sdot, seg


# --------------------------------------------------------------------------
# 输入校验（全部抛中文 ValueError）
# --------------------------------------------------------------------------


def _finite_float(value: object, what: str) -> float:
    """转成有限浮点数；布尔、非数、NaN/Inf 一律拒绝。"""
    if isinstance(value, bool):
        raise ValueError(f"{what}不能是布尔值，收到 {value!r}")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"{what}不是数字，收到 {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{what}必须是有限数，收到 {value!r}")
    return number


def _positive_float(value: object, what: str) -> float:
    number = _finite_float(value, what)
    if number < MIN_CAP:
        raise ValueError(f"{what}必须不小于 {MIN_CAP:g}，收到 {value!r}")
    return number


def _read_waypoints(waypoints: object) -> list[dict[str, float]]:
    """点位序列 → ``[{轴名: 角度°}]``（同时校验数值合法性）。"""
    if waypoints is None:
        return []
    if isinstance(waypoints, (str, bytes)):
        raise ValueError("waypoints 须为点位序列（每点一个「轴名→角度」对象），不能是字符串")
    try:
        items = list(waypoints)  # type: ignore[arg-type]
    except TypeError:
        raise ValueError(
            f"waypoints 须为可迭代的点位序列，收到 {type(waypoints).__name__}"
        ) from None
    return [_read_pose(item, f"第 {index} 个点位") for index, item in enumerate(items, 1)]


def _read_pose(raw: object, what: str) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{what}须为「轴名 → 逻辑角」的对象，收到 {type(raw).__name__}"
        )
    pose: dict[str, float] = {}
    for name, value in raw.items():  # type: ignore[union-attr]
        axis = str(name)
        if not axis:
            raise ValueError(f"{what}里有空轴名")
        pose[axis] = _finite_float(value, f"{what}的 {axis} 角度")
    return pose


def _read_caps(caps: object, default_caps: object) -> tuple[dict[str, Caps], Caps]:
    """逐轴上限 + 全局兜底上限（顺带把 ``{"v_deg_s":..,"a_deg_s2":..}`` 收成 Caps）。"""
    fallback = _read_one_cap(default_caps, "default_caps")
    table: dict[str, Caps] = {}
    if caps is None:
        return table, fallback
    if not isinstance(caps, Mapping):
        raise ValueError(f"caps 须为「轴名 → Caps」的映射，收到 {type(caps).__name__}")
    for name, raw in caps.items():  # type: ignore[union-attr]
        axis = str(name)
        if not axis:
            raise ValueError("caps 里有空轴名")
        table[axis] = _read_one_cap(raw, f"轴 {axis} 的上限")
    return table, fallback


def _read_one_cap(raw: object, what: str) -> Caps:
    if isinstance(raw, Caps):
        return raw
    if isinstance(raw, Mapping):
        # 也能直接吃文档里的 {"v_deg_s": .., "a_deg_s2": ..}
        missing = [key for key in ("v_deg_s", "a_deg_s2") if key not in raw]
        if missing:
            raise ValueError(f"{what}缺少字段 {', '.join(missing)}")
        return Caps(raw["v_deg_s"], raw["a_deg_s2"])  # type: ignore[index]
    raise ValueError(f"{what}须为 Caps（或含 v_deg_s/a_deg_s2 的对象），收到 {raw!r}")


def _read_scales(scales: object, count: int) -> tuple[float, ...]:
    """段限速倍率：与点位等长，必须为正；超过 1.0 会被夹到 1.0。"""
    if scales is None:
        return (1.0,) * count
    if isinstance(scales, (str, bytes)):
        raise ValueError("segment_speed_scale 须为数值序列，不能是字符串")
    try:
        items = list(scales)  # type: ignore[arg-type]
    except TypeError:
        raise ValueError(
            f"segment_speed_scale 须为序列，收到 {type(scales).__name__}"
        ) from None
    if len(items) != count:
        raise ValueError(
            f"segment_speed_scale 长度须与点位数一致：{count} 个点位，收到 {len(items)} 个倍率"
        )
    out: list[float] = []
    for index, raw in enumerate(items, 1):
        value = _finite_float(raw, f"第 {index} 个段限速倍率")
        if value <= 0.0:
            raise ValueError(f"第 {index} 个段限速倍率必须为正数，收到 {raw!r}")
        # 倍率只是"减速"手段：再大也不能越过物理上限。
        out.append(value if value < 1.0 else 1.0)
    return tuple(out)


def _read_limits(limits: object) -> dict[str, tuple[float, float]]:
    if limits is None:
        return {}
    if not isinstance(limits, Mapping):
        raise ValueError(f"limits 须为「轴名 → (下限, 上限)」的映射，收到 {type(limits).__name__}")
    table: dict[str, tuple[float, float]] = {}
    for name, raw in limits.items():  # type: ignore[union-attr]
        axis = str(name)
        if not axis:
            raise ValueError("limits 里有空轴名")
        try:
            low, high = raw  # type: ignore[misc]
        except (TypeError, ValueError):
            raise ValueError(f"轴 {axis} 的限位须为 (下限, 上限)，收到 {raw!r}") from None
        low_value = _finite_float(low, f"轴 {axis} 的限位下限")
        high_value = _finite_float(high, f"轴 {axis} 的限位上限")
        if low_value > high_value:
            low_value, high_value = high_value, low_value
        table[axis] = (low_value, high_value)
    return table


# --------------------------------------------------------------------------
# 公开入口
# --------------------------------------------------------------------------


def plan_path(
    waypoints: Sequence[Mapping[str, float]],
    *,
    caps: Mapping[str, Caps],
    default_caps: Caps,
    start: Optional[Mapping[str, float]] = None,
    segment_speed_scale: Optional[Sequence[float]] = None,
) -> PlannedPath:
    """把一串点位规划成一条连续、限速、限加速度、缓起缓停的轨迹。

    参数
    ----
    waypoints
        每个点是 ``{轴名: 逻辑角°}``，**不带时间**。允许某些轴在某些点里缺席：
        缺席期间该轴**保持上一个已知值**（不会跳到 0）；开头就缺席的轴用它第一次
        出现的值回填（因为"此前没有值"，不能凭空跳变）。
    caps / default_caps
        逐轴上限 / 没单独配置的轴用的兜底上限。非法（负数、0、NaN）抛 ``ValueError``。
    start
        可选：当前姿态。给的话会在最前面插一段"从当前姿态走到第 1 点"的切入段，
        整条路径就从 ``start`` 起算（``sample(0)`` 返回 ``start``）。
    segment_speed_scale
        可选：与 ``waypoints`` 等长的段限速倍率。``[i]`` 管"走到第 i 个点"的那
        一段（与 :attr:`wormcontrol.record.document.Waypoint.speed_scale` 同义）。
        倍率只降不升（>1 会被夹到 1.0）。

    返回
    ----
    :class:`PlannedPath`。``duration_s`` 可能很长（点位跨度大、倍率小），但一定是
    有限值；任何退化输入（0 个点、单点、相邻重复点）都不会抛异常，只给出
    ``duration_s = 0`` 或跳过零位移段。
    """
    points = _read_waypoints(waypoints)
    table, fallback = _read_caps(caps, default_caps)
    scales = _read_scales(segment_speed_scale, len(points))
    origin = _read_pose(start, "起始姿态") if start is not None else None
    if origin is not None and not origin:
        origin = None
    return _plan(points, table, fallback, origin, scales)


def preflight(
    waypoints: Sequence[Mapping[str, float]],
    *,
    caps: Mapping[str, Caps],
    default_caps: Caps,
    limits: Mapping[str, tuple[float, float]] | None = None,
    segment_speed_scale: Optional[Sequence[float]] = None,
) -> PreflightReport:
    """播放前预检：越界点、超限轴、预计时长与各轴峰值。

    只做"纯函数能知道"的检查（软限位、速度/加速度峰值、空点位）。锚点是否夹紧、
    各轴是否在线/报错这些要问 Hub，不在这里做——本模块不碰硬件。

    ``segment_speed_scale`` 是可选的补充参数（计划书里的签名没有它）：不传时按
    "不额外限速"预检，得到的是**最快**的时长；传了真实倍率就与回放一致。
    """
    points = _read_waypoints(waypoints)
    table, fallback = _read_caps(caps, default_caps)
    limits_table = _read_limits(limits)
    scales = _read_scales(segment_speed_scale, len(points))

    if not points:
        return PreflightReport(
            ok=False,
            duration_s=0.0,
            max_speed_deg_s={},
            max_accel_deg_s2={},
            violations=("没有任何点位，回放不会产生运动",),
            summary="没有点位，无法回放",
        )

    violations: list[str] = []
    for index, pose in enumerate(points, 1):
        if not pose:
            violations.append(f"第 {index} 点没有任何轴角度（可能是录制时没读到）")
            continue
        for axis in sorted(pose):
            bounds = limits_table.get(axis)
            if bounds is None:
                continue
            low, high = bounds
            value = pose[axis]
            if value < low - 1e-9:
                violations.append(
                    f"第 {index} 点 {axis} = {value:.2f}° 低于软限位 {low:.2f}°（差 {low - value:.2f}°）"
                )
            elif value > high + 1e-9:
                violations.append(
                    f"第 {index} 点 {axis} = {value:.2f}° 高于软限位 {high:.2f}°（超 {value - high:.2f}°）"
                )

    path = _plan(points, table, fallback, None, scales)
    speeds, accels = _measure(path)
    for axis in path.axes:
        cap = table.get(axis, fallback)
        if speeds[axis] > cap.v_deg_s * 1.02 + 1e-9:
            violations.append(
                f"{axis} 峰值速度 {speeds[axis]:.2f}°/s 超过上限 {cap.v_deg_s:.2f}°/s"
            )
        if accels[axis] > cap.a_deg_s2 * 1.05 + 1e-9:
            violations.append(
                f"{axis} 峰值加速度 {accels[axis]:.1f}°/s² 超过上限 {cap.a_deg_s2:.1f}°/s²"
            )

    fastest_axis = ""
    fastest = 0.0
    for axis in path.axes:
        if speeds[axis] > fastest:
            fastest = speeds[axis]
            fastest_axis = axis
    if path.duration_s <= 0.0:
        summary = "约 0.0 秒（不需要运动）"
    elif fastest_axis:
        summary = f"约 {path.duration_s:.1f} 秒，最快 {fastest_axis} {fastest:.1f}°/s"
    else:
        summary = f"约 {path.duration_s:.1f} 秒"
    if violations:
        summary += f"（{len(violations)} 个问题）"

    return PreflightReport(
        ok=not violations,
        duration_s=path.duration_s,
        max_speed_deg_s=speeds,
        max_accel_deg_s2=accels,
        violations=tuple(violations),
        summary=summary,
    )


# --------------------------------------------------------------------------
# 包络：S 形缓起缓停
# --------------------------------------------------------------------------


def _ease(u: float) -> float:
    """S 形包络 ``f(u) = (1 - (1-u)^1.5)^(2/3)``，把 0 平滑地映射到 1。

    为什么是这一族函数
    ------------------
    设速度 ``v(s) = V·f(s/D)``，则加速度 ``a = v·dv/ds = (V²/D)·f·f'``：

    - ``f(0)=0`` 保证起步速度为 0；``f'(0)=∞`` 但 ``f·f' ~ u^(1/3)``，所以
      ``a(0)=0`` —— 起步加速度为 0，且 ``a`` 随时间线性增长（jerk 为常数），
      这正是"经典 S 曲线"的起步段，位置曲线不会在 t=0 出现折点。
    - 指数取 2/3 是"能用有限时间离开静止"的临界值：``q=2/3`` 时 ``v ~ s^(2/3)``，
      ``∫ds/v`` 收敛；``q≥1`` 时 ``v ~ s^q``，起步要花无穷久。
    - ``f(1)=1``、``f'(1)=0``、``lim f·f' = 0``：到达巡航速度时加速度**恰好**归零，
      再并进匀速段，不会出现"加速到顶突然松油门"的加速度阶跃。
    - ``max(f·f') ≈ 0.630``（u≈0.37），所以峰值加速度 = ``0.630·V²/D``；
      取 :data:`SMOOTH_RAMP_K` = 0.68 即让峰值落在 0.926·A，留 7% 余量。
    - 加速度在整段上连续（``f`` 在 (0,1) 内光滑，两端 ``a`` 都趋于 0），所以
      速度曲线没有折点；代价是加速距离比"无 S 约束"的 ``V²/(2A)`` 长约 36%
      （``0.68`` 对 ``0.5``）——用户要的是顺，这点时间换得。
    """
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    rest = 1.0 - u
    growth = 1.0 - rest * math.sqrt(rest)
    if growth <= 0.0:  # 浮点兜底：u 极接近 1 时 growth 仍 > 0，这里只是保险
        return 1.0
    return growth**_EASE_POWER


def _smooth_envelope(
    s_values: Sequence[float],
    speeds: list[float],
    total: float,
    accel_limit: float,
    first_speed: float,
    last_speed: float,
) -> None:
    """把 TOPP 速度曲线按 S 形包络"削"一遍（原地改 ``speeds``）。

    为什么要单独一层：TOPP 扫描是**两段式**的（一直加速到顶、一直减速到停），
    加速度在起止处是从 0 阶跃到 A 的。直接用它回放，机械臂在起步瞬间会被"踹"
    一下。这里用一条从头到尾加速度都连续的包络去削：包络在两端为 0、中间平顶，
    取两者的逐点最小值，就得到"起停 S 形、中段仍是最快可行速度"的曲线。

    包络本身也是一条合法的时间参数化（速度连续、|a| ≤ A），所以"取 min"不会
    破坏可行性：减速只会让刹车更容易，而加速段取的还是包络自己的加速度。

    没有巡航余量时（路径太短），把两端的 S 形按同一比例压进路径长度里，同时把
    目标速度按 ``sqrt(比例)`` 缩小——这样峰值加速度不变，只是"顶"被削低，
    中途不会出现加速度突变。这时候两段 S 形正好在路径中点相遇，整条路径就是一条
    对称的鼓包，交点处也必须按包络封顶（否则会在中点留下一个尖峰）。

    加速度预算取**全程最紧**的那一段：宁可起停慢一点，也不要在某一小段上顶到上限。
    """
    if total <= 0.0 or accel_limit <= 0.0:
        return
    ramp_head = SMOOTH_RAMP_K * first_speed * first_speed / accel_limit
    ramp_tail = SMOOTH_RAMP_K * last_speed * last_speed / accel_limit
    span = ramp_head + ramp_tail
    no_cruise = span > total
    if no_cruise:
        shrink = total / span
        shrink_root = math.sqrt(shrink)
        ramp_head *= shrink
        ramp_tail *= shrink
        first_speed *= shrink_root
        last_speed *= shrink_root
    for index, s in enumerate(s_values):
        head = s / ramp_head if ramp_head > 0.0 else 1.0
        if head < 1.0 or no_cruise:
            value = first_speed * _ease(head)
            if value < speeds[index]:
                speeds[index] = value
        tail = (total - s) / ramp_tail if ramp_tail > 0.0 else 1.0
        if tail < 1.0 or no_cruise:
            value = last_speed * _ease(tail)
            if value < speeds[index]:
                speeds[index] = value
    speeds[0] = 0.0
    speeds[-1] = 0.0


# --------------------------------------------------------------------------
# 主体：折线 → 重采样 → 扫描 → 时间参数化
# --------------------------------------------------------------------------


def _plan(
    points: list[dict[str, float]],
    table: Mapping[str, Caps],
    fallback: Caps,
    origin: Optional[dict[str, float]],
    scales: Sequence[float],
) -> PlannedPath:
    rows: list[dict[str, float]] = ([origin] if origin is not None else []) + list(points)
    axes = _axis_order(rows)
    if not axes:
        # 一个角度都没有（比如全是空点位）：没什么可规划的。
        return PlannedPath(
            duration_s=0.0, axes=(), waypoint_times_s=(0.0,) * len(points)
        )
    dense = _densify(rows, axes)
    axis_count = len(axes)
    v_cap = tuple(float(table.get(name, fallback).v_deg_s) for name in axes)
    a_cap = tuple(float(table.get(name, fallback).a_deg_s2) for name in axes)
    offset = 1 if origin is not None else 0

    # ---- 第 1 步：同步归一化，得到折线段（跳过零位移段）----
    seg_vertex: list[int] = []
    seg_len: list[float] = []
    seg_slope: list[tuple[float, ...]] = []
    seg_accel: list[float] = []
    seg_speed: list[float] = []
    seg_steps: list[int] = []
    seg_theta: list[tuple[float, ...]] = []
    directions: list[tuple[float, ...]] = []
    s_cursor = 0.0
    previous = dense[0]
    for index in range(1, len(dense)):
        current = dense[index]
        delta = [current[axis] - previous[axis] for axis in range(axis_count)]
        biggest = max(abs(value) for value in delta)
        if biggest <= _POSE_EPS_DEG:
            # 相邻重复点：不产生新段，时间轴照样往下走（下一个点用上一个已知值）。
            previous = current
            continue
        base = max(abs(delta[axis]) / v_cap[axis] for axis in range(axis_count))
        scale_index = index - offset
        speed_cap = scales[scale_index] if 0 <= scale_index < len(scales) else 1.0
        slope = tuple(delta[axis] / base for axis in range(axis_count))
        accel_limit = min(
            a_cap[axis] / abs(slope[axis])
            for axis in range(axis_count)
            if slope[axis] != 0.0
        )
        steps = int(math.ceil(biggest / RESAMPLE_STEP_DEG))
        if steps < 1:
            steps = 1
        seg_vertex.append(index)
        seg_len.append(base)
        seg_slope.append(slope)
        seg_accel.append(accel_limit)
        seg_speed.append(speed_cap)
        seg_steps.append(steps)
        seg_theta.append(previous)
        # 转角按"速度上限归一化空间"里的方向算：那才是七个关节可以横向比较的空间。
        normal = math.sqrt(sum((slope[axis] / v_cap[axis]) ** 2 for axis in range(axis_count)))
        directions.append(
            tuple(slope[axis] / v_cap[axis] / normal for axis in range(axis_count))
        )
        s_cursor += base
        previous = current

    if not seg_slope:
        # 所有点都重合（或只有一个点）：不需要运动。
        return PlannedPath(
            duration_s=0.0,
            axes=axes,
            waypoint_times_s=(0.0,) * len(points),
            _first=dense[0],
            _last=dense[-1],
        )

    # ---- 第 2 步：细重采样（每轴单步 ≤ RESAMPLE_STEP_DEG）----
    expected = sum(seg_steps)
    if expected + 1 > _MAX_KNOTS:
        raise ValueError(
            f"点位跨度太大：重采样点会超过 {_MAX_KNOTS} 个，请检查是否有点位填错了角度"
        )
    knot_s: list[float] = [0.0]
    knot_limit: list[float] = [1.0]
    knot_accel: list[float] = []
    knot_seg: list[int] = [0]
    seg_start: list[float] = []
    vertex_knot: list[int] = [0] + [-1] * (len(dense) - 1)
    for seg_index in range(len(seg_slope)):
        steps = seg_steps[seg_index]
        step = seg_len[seg_index] / steps
        start = knot_s[-1]  # 该段起点的弧长（上一段最后一个点）
        seg_start.append(start)
        limit = seg_speed[seg_index]
        accel_limit = seg_accel[seg_index]
        for step_index in range(1, steps + 1):
            knot_s.append(start + step * step_index)
            knot_limit.append(limit)
            knot_accel.append(accel_limit)
            knot_seg.append(seg_index)
        vertex_knot[seg_vertex[seg_index]] = len(knot_s) - 1
    # 被跳过的重复点与它前一个点同一时刻。
    for index in range(1, len(vertex_knot)):
        if vertex_knot[index] < 0:
            vertex_knot[index] = vertex_knot[index - 1]
    vertex_knot[0] = 0

    # ---- 第 3 步之 a：转角限速 ----
    _apply_corner_limits(directions, seg_speed, seg_vertex, vertex_knot, knot_limit)

    # ---- 第 3 步之 b：TOPP-lite 前向/后向扫描 ----
    speeds = _scan_speeds(knot_s, knot_limit, knot_accel)

    # ---- 第 4 步：S 形缓起缓停 + 时间参数化 ----
    total = knot_s[-1]
    slowest_accel = min(knot_accel)
    _smooth_envelope(knot_s, speeds, total, slowest_accel, seg_speed[0], seg_speed[-1])
    times = _integrate_times(knot_s, speeds)
    tangents = _monotone_tangents(times, knot_s, speeds)

    first_waypoint = offset
    waypoint_times = tuple(
        times[vertex_knot[first_waypoint + index]] for index in range(len(points))
    )
    return PlannedPath(
        duration_s=times[-1],
        axes=axes,
        waypoint_times_s=waypoint_times,
        _kt=tuple(times),
        _ks=tuple(knot_s),
        _kv=tuple(tangents),
        _knot_seg=tuple(knot_seg),
        _seg_s0=tuple(seg_start),
        _seg_slope=tuple(seg_slope),
        _seg_theta=tuple(seg_theta),
        _first=dense[0],
        _last=dense[-1],
    )


def _corner_factor(phi_deg: float) -> float:
    """折角越大越慢：``factor = clamp(1 - φ/90°, 0.15, 1)``。

    为什么是这条线性式而不是查表：它只有两个旋钮（参考角 90°、下限 15%），少到能靠
    直觉调；φ=0 时系数正好是 1，方向一致的两段完全不受影响（这是"段间不停顿"的
    前提）；φ≥90° 一律压到下限，再尖的折角也不会把速度压成 0。

    为什么下限是 15% 而不是 0：折角处速度未必需要为 0；留一点速度，段间才不会
    一停一顿，而 15% 已经把方向突变产生的那一下冲量压得足够小。
    """
    factor = 1.0 - phi_deg / CORNER_REF_DEG
    if factor < CORNER_MIN_FACTOR:
        return CORNER_MIN_FACTOR
    if factor > 1.0:
        return 1.0
    return factor


def _apply_corner_limits(
    directions: Sequence[tuple[float, ...]],
    seg_speed: Sequence[float],
    seg_vertex: Sequence[int],
    vertex_knot: Sequence[int],
    knot_limit: list[float],
) -> None:
    """在折线顶点上按转角收紧速度上限（原地改 ``knot_limit``）。

    为什么夹角要在"归一化空间"里算：七个关节的 ``v_cap`` 差好几倍，直接看角度差
    判断"拐得急不急"没有可比性——J1 拐 5° 可能比 J6 拐 30° 更急。把每轴除以自己的
    速度上限之后，各段方向向量都落在同一个单位超球面上，两个方向的夹角才真正表示
    "速度矢量要转多少"，这也是计划书要求"在归一化空间里算方向"的原因。

    为什么用相邻两段里**更慢**的那个乘系数：拐点是两段共用的点，那里的速度上限必须
    同时满足两段；取 min 再乘一个 ≤1 的系数，结果不会高于任何一段自己的上限。
    剩下的减速/加速由前向/后向扫描分摊到拐点两侧，不会在拐点上"急刹"。
    """
    for index in range(len(directions) - 1):
        left = directions[index]
        right = directions[index + 1]
        cosine = 0.0
        for position in range(len(left)):
            cosine += left[position] * right[position]
        if cosine > 1.0:
            cosine = 1.0
        elif cosine < -1.0:
            cosine = -1.0
        phi = math.degrees(math.acos(cosine))
        slower = seg_speed[index]
        if seg_speed[index + 1] < slower:
            slower = seg_speed[index + 1]
        corner_limit = _corner_factor(phi) * slower
        knot = vertex_knot[seg_vertex[index]]
        if corner_limit < knot_limit[knot]:
            knot_limit[knot] = corner_limit


def _scan_speeds(
    knot_s: Sequence[float],
    knot_limit: Sequence[float],
    knot_accel: Sequence[float],
) -> list[float]:
    """TOPP-lite：在弧长上跑两遍扫描，求每点的可行速度。

    为什么是两遍
    ------------
    把速度平方记作 ``w = v²``。弧长上加速度约束 ``|dv/dt| ≤ A`` 等价于
    ``|dw/ds| ≤ 2A``，是**线性**的，所以可以一遍扫完：

    - **前向**：``w[k+1] = min(上限², w[k] + 2A·ds)``。初值 ``w[0] = 0``（从静止
      起步），得到"从起点一直踩油门最多能到多快"。
    - **后向**：``w[k] = min(w[k], 上限², w[k+1] + 2A·ds)``，末值 ``w[N-1] = 0``，
      得到"要能刹在终点/下一个拐点，此刻最多能有多快"。
    - 两者取小就是**既起得来、又刹得住**的最快曲线。单跑前向会在快到终点时还在
      加速然后凭空停住；单跑后向会在起点就超速。这是经典 TOPP 的"双向扫描"简化版
      （不迭代曲率、不算最优控制边界，够用且 O(N)）。

    这里没有逐轴循环：归一化后每轴的速度上限都是"乘个常数"，所以整条折线上只有
    一个标量速度上限曲线（含转角系数）和一条标量加速度上限曲线。
    """
    count = len(knot_s)
    squared = [0.0] * count
    for index in range(count - 1):
        reach = squared[index] + 2.0 * knot_accel[index] * (knot_s[index + 1] - knot_s[index])
        ceiling = knot_limit[index + 1]
        squared[index + 1] = ceiling * ceiling if ceiling * ceiling < reach else reach
    squared[count - 1] = 0.0
    for index in range(count - 2, -1, -1):
        reach = squared[index + 1] + 2.0 * knot_accel[index] * (
            knot_s[index + 1] - knot_s[index]
        )
        ceiling = knot_limit[index]
        value = squared[index]
        if reach < value:
            value = reach
        if ceiling * ceiling < value:
            value = ceiling * ceiling
        squared[index] = value
    return [math.sqrt(value) if value > 0.0 else 0.0 for value in squared]


def _integrate_times(knot_s: Sequence[float], speeds: Sequence[float]) -> list[float]:
    """速度曲线积分成时刻：``dt = 2·ds / (v_k + v_{k+1})``。

    用梯形公式而不是 ``ds/v``，是因为它假设区间内速度线性变化（与后面 Hermite
    的一阶行为一致），端点处 ``v=0`` 也不会除出无穷大；两个速度都为 0 的退化区间
    （理论上不会出现）用 1e-12 兜底，保证时刻仍是有限值。
    """
    times = [0.0]
    cursor = 0.0
    for index in range(len(knot_s) - 1):
        span = knot_s[index + 1] - knot_s[index]
        speed_sum = speeds[index] + speeds[index + 1]
        if speed_sum <= 0.0:
            speed_sum = 1e-12
        cursor += 2.0 * span / speed_sum
        times.append(cursor)
    return times


def _monotone_tangents(
    times: Sequence[float],
    knot_s: Sequence[float],
    speeds: Sequence[float],
) -> list[float]:
    """Hermite 端点斜率 = 速度曲线值，并按 Fritsch–Carlson 限制保证单调。

    直接用速度值当斜率，插值出来的 ``s(t)`` 导数就是物理速度，不会出现"采样点之间
    偷偷超速"。但在拐点减速那一小段速度变化剧烈，三次多项式可能冲过头（甚至让
    ``s`` 非单调），所以套一层单调限制：对每个区间要求
    ``α² + β² ≤ 9``（α、β 是两端斜率与区间平均斜率之比），超了就同比例缩小两端
    斜率。缩放只会让速度更小，不会破坏限速。
    """
    count = len(speeds)
    tangents = list(speeds)
    if count < 3:
        return tangents
    shrink = [1.0] * count
    for index in range(count - 1):
        dt = times[index + 1] - times[index]
        ds = knot_s[index + 1] - knot_s[index]
        if dt <= 0.0 or ds <= 0.0:
            continue
        secant = ds / dt
        alpha = tangents[index] / secant
        beta = tangents[index + 1] / secant
        norm2 = alpha * alpha + beta * beta
        if norm2 > 9.0:
            factor = 3.0 / math.sqrt(norm2)
            if factor < shrink[index]:
                shrink[index] = factor
            if factor < shrink[index + 1]:
                shrink[index + 1] = factor
    for index in range(count):
        if shrink[index] < 1.0:
            tangents[index] *= shrink[index]
    return tangents


def _measure(path: PlannedPath) -> tuple[dict[str, float], dict[str, float]]:
    """从规划结果里量出各轴峰值速度/加速度（预检用）。

    逐段算：段内每轴的速度就是 ``|斜率| × ṡ``，加速度是 ``|斜率| × |½·d(ṡ²)/ds|``，
    所以只要在 s 域里求出每段的 ``max ṡ`` 与 ``max |a_s|``，再乘一次斜率即可，
    不用逐点乘七轴。折角处方向突变带来的那一下"加速度尖峰"是折线路径的固有性质
    （转角限速已经在削它），不在这里统计。
    """
    speeds = dict.fromkeys(path.axes, 0.0)
    accels = dict.fromkeys(path.axes, 0.0)
    ks = path._ks
    kv = path._kv
    knot_seg = path._knot_seg
    if len(ks) < 2 or not path._seg_slope:
        return speeds, accels
    seg_count = len(path._seg_slope)
    peak_speed = [0.0] * seg_count
    peak_accel = [0.0] * seg_count
    for index in range(len(ks) - 1):
        # 速度：点 k 归"结束于 k 的那一段"；加速度：区间 [k, k+1] 归"结束于 k+1 的那一段"。
        seg = knot_seg[index]
        value = kv[index]
        if value > peak_speed[seg]:
            peak_speed[seg] = value
        span = ks[index + 1] - ks[index]
        if span > 0.0:
            seg_next = knot_seg[index + 1]
            accel = (kv[index + 1] * kv[index + 1] - value * value) / (2.0 * span)
            if accel < 0.0:
                accel = -accel
            if accel > peak_accel[seg_next]:
                peak_accel[seg_next] = accel
    seg = knot_seg[len(ks) - 1]
    if kv[len(ks) - 1] > peak_speed[seg]:
        peak_speed[seg] = kv[len(ks) - 1]
    for seg in range(seg_count):
        slope = path._seg_slope[seg]
        speed_scale = peak_speed[seg]
        accel_scale = peak_accel[seg]
        for position, axis in enumerate(path.axes):
            value = abs(slope[position]) * speed_scale
            if value > speeds[axis]:
                speeds[axis] = value
            value = abs(slope[position]) * accel_scale
            if value > accels[axis]:
                accels[axis] = value
    return speeds, accels


# --------------------------------------------------------------------------
# 点位整理
# --------------------------------------------------------------------------


def _axis_order(rows: Sequence[Mapping[str, float]]) -> tuple[str, ...]:
    """轴的出现顺序（起始姿态 → 各点位），去重保序。

    不用字典序：``J1, J10, J2`` 排出来很怪，而且用户配置里的顺序通常已经是对的。
    """
    seen: dict[str, None] = {}
    for row in rows:
        for name in row:
            if name not in seen:
                seen[name] = None
    return tuple(seen)


def _densify(
    rows: Sequence[Mapping[str, float]], axes: Sequence[str]
) -> list[tuple[float, ...]]:
    """把"某些点缺轴"的青黄不接补成每点都有全部轴的稠密矩阵。

    规则（用户要求：**不许跳变**）：

    - 中间缺席 → 保持上一个已知值（该轴在那些点"没动"）；
    - 开头就缺席 → 用它第一次出现的值回填。没有"上一个值"可用，回填是唯一不会
      凭空跳到 0° 的选择（0° 往往正是危险的机械零点）。
    """
    count = len(rows)
    columns: list[list[Optional[float]]] = []
    for axis in axes:
        column: list[Optional[float]] = [row.get(axis) for row in rows]
        last: Optional[float] = None
        for index in range(count):
            value = column[index]
            if value is None:
                column[index] = last
            else:
                last = value
        if count and column[0] is None:
            head: Optional[float] = None
            for value in column:
                if value is not None:
                    head = value
                    break
            if head is None:  # 整列都没值：只可能是 axes 里混进了空名字，忽略该列
                column = [0.0] * count
            else:
                for index in range(count):
                    if column[index] is not None:
                        break
                    column[index] = head
        columns.append(column)
    return [
        tuple(float(column[index]) for column in columns)  # type: ignore[arg-type]
        for index in range(count)
    ]
