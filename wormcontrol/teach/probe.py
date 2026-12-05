""""这台机器到底能不能拖动示教"——用位置差分回答，而不是靠猜。

为什么值得单独做
----------------

用户的原话是"最好是能实现拖动示教，如果不能的话按照之前的锁定做"。而"能不能"
取决于三件在办公室看不出来的事：

1. 松力矩以后**电机还回不回包**（鑫械技 0x80 状态下的固件行为，见 PLAN §1.3/R1）；
2. 机械上**能不能用手掰动**（蜗轮蜗杆/丝杠可能自锁）；
3. 掰动幅度**够不够采样精度**（掰 1° 和掰 30° 是完全不同的手感）。

所以做法很简单也很诚实：**让用户掰一下，然后看角度有没有变**。

- 变了 → 可拖动示教；
- 没变 → 机械掰不动（或抱闸/自锁），退回"锁定摆点"；
- 没读数 → 该轴松手期间没有反馈：示教流程仍然可用（**回锁后再读角**，见 PLAN §1.4），
  但防坠守卫守不住，界面必须提醒"扶稳"。

本模块只做"记录—比较—出结论"，不做运动、不碰总线（读角度交给 session）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

MOVE_THRESHOLD_DEG = 2.0
"""掰动幅度超过这个值就算"能掰动"。1° 太小（噪声/回差），10° 太大（用户掰不动就不判）。"""


@dataclass(frozen=True)
class AxisProbe:
    """单轴探测结论。"""

    name: str
    before: Optional[float]
    after: Optional[float]

    @property
    def delta(self) -> Optional[float]:
        if self.before is None or self.after is None:
            return None
        return float(self.after) - float(self.before)

    @property
    def has_feedback(self) -> bool:
        return self.before is not None and self.after is not None

    @property
    def moved(self) -> bool:
        delta = self.delta
        return delta is not None and abs(delta) >= MOVE_THRESHOLD_DEG

    @property
    def verdict(self) -> str:
        """``backdrivable`` / ``stuck`` / ``no_feedback`` / ``unknown``。"""
        if not self.has_feedback:
            return "no_feedback"
        return "backdrivable" if self.moved else "stuck"

    def text(self) -> str:
        if not self.has_feedback:
            return f"{self.name}：掰动前后都没读到角度（无反馈）"
        delta = self.delta or 0.0
        if self.moved:
            return f"{self.name}：掰了 Δ={delta:+.1f}° → 可以手掰"
        return f"{self.name}：只动了 Δ={delta:+.1f}° → 像是掰不动（自锁/抱闸/负载太大）"


@dataclass(frozen=True)
class ProbeReport:
    """一次探测的完整结论。"""

    axes: tuple[AxisProbe, ...]

    @property
    def backdrivable(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.axes if a.verdict == "backdrivable")

    @property
    def stuck(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.axes if a.verdict == "stuck")

    @property
    def no_feedback(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.axes if a.verdict == "no_feedback")

    @property
    def can_teach(self) -> bool:
        """只要能掰动**至少一轴**，示教流程就有意义（剩下的可以锁定摆点）。"""
        return bool(self.backdrivable)

    def summary(self) -> str:
        if not self.axes:
            return "没有探测结果"
        parts = []
        if self.backdrivable:
            parts.append("可手掰：" + "、".join(self.backdrivable))
        if self.stuck:
            parts.append("掰不动：" + "、".join(self.stuck))
        if self.no_feedback:
            parts.append("无反馈：" + "、".join(self.no_feedback))
        head = "可以拖动示教" if self.can_teach else "不建议拖动示教（改用锁定摆点）"
        return head + "；" + "；".join(parts)

    def as_text(self) -> str:
        lines = [self.summary(), ""]
        lines.extend(axis.text() for axis in self.axes)
        if self.no_feedback:
            lines.append("")
            lines.append(
                "提示：无反馈的轴在松手期间无法被防坠守卫监测，请用手扶稳；"
                "示教读角在回锁后进行，所以流程本身仍然可用。"
            )
        return "\n".join(lines)

    def to_json(self) -> dict[str, object]:
        return {
            "threshold_deg": MOVE_THRESHOLD_DEG,
            "axes": [
                {
                    "name": axis.name,
                    "before": axis.before,
                    "after": axis.after,
                    "delta": axis.delta,
                    "verdict": axis.verdict,
                }
                for axis in self.axes
            ],
        }


def compare(
    before: Mapping[str, float],
    after: Mapping[str, float],
    *,
    names: Optional[Sequence[str]] = None,
) -> ProbeReport:
    """对比"松手前/掰完回锁后"两次姿态，得出逐轴结论。"""
    keys = list(names) if names is not None else sorted(set(before) | set(after))
    axes = tuple(
        AxisProbe(name=name, before=before.get(name), after=after.get(name))
        for name in keys
    )
    return ProbeReport(axes=axes)


def snapshot(session: object) -> dict[str, float]:
    """从 session 读一次姿态（容错：读不到就空字典）。"""
    capture = getattr(session, "capture_pose", None)
    if not callable(capture):
        return {}
    try:
        return dict(capture())
    except Exception:
        return {}


__all__ = [
    "MOVE_THRESHOLD_DEG",
    "AxisProbe",
    "ProbeReport",
    "compare",
    "snapshot",
]
