"""就绪检查 + 锚点互锁：**"能不能动"这个问题只在一个地方回答**。

为什么要把它们放一起
--------------------

用户按下"播放"之前，程序必须回答："现在动安全吗？" 答案由几件互不相干的事拼成：
轴在不在线、有没有错误位、锚点夹紧了没有、点位有没有越界、是不是还在急停里。
如果每个按钮自己判断一遍，迟早出现"播放能按、走位不能按"这种自相矛盾。

所以：

- :func:`check_readiness` —— 返回一张**清单**（每项 ok/不 ok + 人话原因），
  界面照抄即可：有一条不 ok 就不许动，并把原因显示出来。
- :func:`anchor_interlocks` —— 锚点这一项的具体判据（学习过没有、是否已到位）。

本模块是纯函数：只吃"轴配置 + 当前姿态快照"，不碰总线、不碰 Qt，可单测。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

from wormcontrol.core.clamp import ClampStatus
from wormcontrol.models import AxisConfig


@dataclass(frozen=True)
class ReadinessItem:
    """清单里的一项。"""

    key: str
    title: str
    ok: bool
    detail: str = ""

    @property
    def icon(self) -> str:
        return "✓" if self.ok else "✗"

    def as_line(self) -> str:
        return f"{self.icon} {self.title}" + (f"：{self.detail}" if self.detail else "")


@dataclass(frozen=True)
class ReadinessReport:
    """一张就绪清单。"""

    items: tuple[ReadinessItem, ...] = ()
    pose: Mapping[str, float] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return all(item.ok for item in self.items)

    @property
    def blocking(self) -> tuple[ReadinessItem, ...]:
        return tuple(item for item in self.items if not item.ok)

    def summary(self) -> str:
        if not self.items:
            return "没有检查项"
        if self.ready:
            return f"就绪（{len(self.items)} 项全过）"
        return "不能动：" + "；".join(item.title for item in self.blocking)

    def as_text(self) -> str:
        lines = [item.as_line() for item in self.items]
        if not self.ready:
            lines.append("")
            lines.append("先把上面打叉的项解决（每项后面写了原因）")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# 锚点互锁
# --------------------------------------------------------------------------


def anchor_interlocks(
    anchors: Sequence[AxisConfig],
    pose: Mapping[str, float],
    *,
    require_clamp: bool = True,
    modes: Optional[Mapping[str, str]] = None,
    clamps: Optional[Mapping[str, ClampStatus]] = None,
) -> list[ReadinessItem]:
    """检查每个锚点：**是不是松着的**、学习过没有、现在是不是在夹紧位。

    ``modes``：各轴当前模式（``released`` / ``disabled`` / ``lock`` …）。锚点松着就
    **一定拦**——这是互锁的核心（带着松开的锚点去动关节，等于没上锚）。

    ``clamps``：扭矩夹紧的最近状态。``clamp_style="torque"`` 的锚点按它判定：
    进行中/失败/取消都拦；``done`` / ``done_loose`` 通过（扭矩变小不拦）。
    没有状态时退回原来的“位置 ± tol”判定，并在详情里说明。

    ``mode="jog"`` 的锚点不参与夹紧位判定（它是"能滑一段"的锚点，没有两态概念）。
    """
    items: list[ReadinessItem] = []
    mode_map = modes or {}
    clamp_map = clamps or {}
    for anchor in anchors:
        config = anchor.anchor
        if config is None or config.mode != "clamp":
            items.append(
                ReadinessItem(
                    key=f"anchor_{anchor.name}",
                    title=f"锚点 {anchor.name}",
                    ok=True,
                    detail="点动型锚点，不检查夹紧位",
                )
            )
            continue

        mode = str(mode_map.get(anchor.name, ""))
        if mode in ("released", "disabled"):
            items.append(
                ReadinessItem(
                    key=f"anchor_{anchor.name}_released",
                    title=f"锚点 {anchor.name} 已夹紧",
                    ok=False,
                    detail="现在是松开的（松力矩/失能）：先点「夹紧」再动",
                )
            )
            continue

        fallback_note = ""
        if config.clamp_style == "torque":
            status = clamp_map.get(anchor.name)
            if status is not None:
                if status.active:
                    items.append(
                        ReadinessItem(
                            key=f"anchor_{anchor.name}_clamping",
                            title=f"锚点 {anchor.name} 已夹紧",
                            ok=not require_clamp,
                            detail=f"正在夹紧/回缩：{status.describe()}",
                        )
                    )
                    continue
                if status.phase == "failed":
                    items.append(
                        ReadinessItem(
                            key=f"anchor_{anchor.name}_clamp_failed",
                            title=f"锚点 {anchor.name} 已夹紧",
                            ok=not require_clamp,
                            detail=(
                                f"本次夹紧失败：{status.reason or '未知原因'}"
                                "；先点「夹紧」重试"
                            ),
                        )
                    )
                    continue
                if status.phase == "cancelled":
                    items.append(
                        ReadinessItem(
                            key=f"anchor_{anchor.name}_clamp_cancelled",
                            title=f"锚点 {anchor.name} 已夹紧",
                            ok=not require_clamp,
                            detail=(
                                "本次夹紧已取消（手动保持/松开/急停）"
                                "：先点「夹紧」"
                            ),
                        )
                    )
                    continue
                if status.clamped:
                    detail = status.describe()
                    if status.final_torque_nm is not None:
                        detail += f"；最终 {status.final_torque_nm:.2f} N·m"
                    items.append(
                        ReadinessItem(
                            key=f"anchor_{anchor.name}_clamped",
                            title=f"锚点 {anchor.name} 已夹紧",
                            ok=True,
                            detail=detail + "（扭矩变小不拦；变大只报警）",
                        )
                    )
                    continue
            fallback_note = "本次还没用扭矩夹过，按位置核对（建议点一次「夹紧」）"

        if not config.learned():
            # 没学习过位置 ≠ 不安全：电机仍然锁在原地。这里只提醒，不拦，
            # 否则第一次用的人会被"必须先学锚点"卡在播放按钮前面进不去。
            items.append(
                ReadinessItem(
                    key=f"anchor_{anchor.name}_learned",
                    title=f"锚点 {anchor.name} 位置已学习",
                    ok=True,
                    detail=(
                        "还没学习夹紧位/松开位，无法核对是否到位"
                        "（去「设置」页记录一次）"
                    ),
                )
            )
            continue

        current = pose.get(anchor.name)
        if current is None:
            items.append(
                ReadinessItem(
                    key=f"anchor_{anchor.name}_at_clamp",
                    title=f"锚点 {anchor.name} 已夹紧",
                    ok=False,
                    detail="没有位置反馈，无法确认是否夹紧",
                )
            )
            continue
        assert config.clamp_deg is not None
        error = abs(float(current) - float(config.clamp_deg))
        items.append(
            ReadinessItem(
                key=f"anchor_{anchor.name}_at_clamp",
                title=f"锚点 {anchor.name} 已夹紧",
                ok=(not require_clamp) or error <= config.tol_deg,
                detail=(
                    f"当前 {float(current):.1f}°，夹紧位 {config.clamp_deg:.1f}°"
                    + ("" if error <= config.tol_deg else f"（差 {error:.1f}°）")
                    + (f"；{fallback_note}" if fallback_note else "")
                ),
            )
        )
    return items


# --------------------------------------------------------------------------
# 就绪检查
# --------------------------------------------------------------------------


def check_readiness(
    *,
    connected: bool,
    estop: bool,
    busy: bool = False,
    axes: Iterable[AxisConfig],
    online: Mapping[str, bool],
    errors: Mapping[str, Sequence[str]],
    pose: Mapping[str, float],
    modes: Optional[Mapping[str, str]] = None,
    limits: Optional[Mapping[str, tuple[float, float]]] = None,
    targets: Optional[Sequence[Mapping[str, float]]] = None,
    require_anchors: bool = True,
    clamps: Optional[Mapping[str, ClampStatus]] = None,
) -> ReadinessReport:
    """拼一张完整清单。

    参数都显式传进来（不依赖 session），这样测试里能构造任意"病态机器"。

    - ``targets``：要执行的姿态序列（播放/走位时传；空/None 表示"只是点动"，
      那就只查在线与错误位、不查点位越界）。
    """
    items: list[ReadinessItem] = []

    items.append(
        ReadinessItem(
            key="connected",
            title="总线已连接",
            ok=bool(connected),
            detail="" if connected else "先连接（真机选适配器，或勾仿真模式）",
        )
    )
    items.append(
        ReadinessItem(
            key="estop",
            title="不在急停状态",
            ok=not bool(estop),
            detail="" if not estop else "急停中：先点顶部「恢复」",
        )
    )
    if busy:
        # 只有调用方明确说“现在有放松在跑”时才加这一项：
        # 旧调用/测试的清单长度与结论不受影响。
        items.append(
            ReadinessItem(
                key="busy",
                title="没有正在进行的放松",
                ok=False,
                detail="放松进行中：先到「放松」页停止并全轴保持",
            )
        )

    axis_list = list(axes)
    offline = [axis.name for axis in axis_list if not online.get(axis.name, False)]
    items.append(
        ReadinessItem(
            key="online",
            title="全部轴在线",
            ok=not offline,
            detail="" if not offline else "离线：" + "、".join(offline),
        )
    )

    bad_errors: list[str] = []
    for axis in axis_list:
        for text in errors.get(axis.name, ()):  # type: ignore[union-attr]
            bad_errors.append(f"{axis.name}：{text}")
    items.append(
        ReadinessItem(
            key="errors",
            title="没有电机报错",
            ok=not bad_errors,
            detail="；".join(bad_errors[:4]) if bad_errors else "",
        )
    )

    items.extend(
        anchor_interlocks(
            [axis for axis in axis_list if axis.is_anchor],
            pose,
            require_clamp=require_anchors,
            modes=modes,
            clamps=clamps,
        )
    )

    if targets is not None and limits is not None:
        violations: list[str] = []
        for index, target in enumerate(targets, 1):
            for name, value in target.items():
                limit = limits.get(name)
                if limit is None:
                    continue
                lo, hi = min(limit), max(limit)
                if not lo <= float(value) <= hi:
                    violations.append(f"#{index} {name}={float(value):.1f}°（限位 {lo:.0f}~{hi:.0f}）")
        items.append(
            ReadinessItem(
                key="limits",
                title="点位都在软限位内",
                ok=not violations,
                detail="；".join(violations[:4]) if violations else "",
            )
        )

    return ReadinessReport(items=tuple(items), pose=dict(pose))


def limits_from_axes(axes: Iterable[AxisConfig]) -> dict[str, tuple[float, float]]:
    """从轴表抽 ``{轴名: (min, max)}``（只收有限位的轴）。"""
    out: dict[str, tuple[float, float]] = {}
    for axis in axes:
        if axis.limit_deg is not None:
            out[axis.name] = (float(min(axis.limit_deg)), float(max(axis.limit_deg)))
    return out


__all__ = [
    "ReadinessItem",
    "ReadinessReport",
    "anchor_interlocks",
    "check_readiness",
    "limits_from_axes",
]
