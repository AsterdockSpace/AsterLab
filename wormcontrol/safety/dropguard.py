"""防坠守卫（Drop Guard）：松力矩期间监视角速度，觉得"在掉"就立刻回锁。

为什么需要
----------

这台七轴臂是**重力负载**：一旦松力矩，关节会自己往下走。示教时我们必须让用户
松手去掰，但"电机彻底不管"意味着**没人拦得住它砸下来**。Drop Guard 就是那层
最后的机械保险：

- 松力矩期间每拍用位置差分估角速度（不用再发任何帧，纯本地计算）；
- 超过 :data:`DEFAULT_SPEED_LIMIT`（° /s，远高于正常手掰速度）或**单拍跳变**过大
  （编码器/指令异常）→ 报一次事件，调用方立刻全轴回锁。

边界（必须诚实）
----------------

鑫械技在 ``0x80`` 状态下**可能不回包**（固件行为，见 docs/PLAN.md §1.3/R1）。
那种情况下本模块拿不到位置，自然守不住 —— 所以 :meth:`DropGuard.update` 会把
"没有反馈的轴"记进 ``blind_axes``，界面必须显式告诉用户"这些轴松手期间无法监测，
请扶稳"。**不要**把"没数据"当成"没问题"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

DEFAULT_SPEED_LIMIT = 90.0
"""角速度阈值（°/s）。手掰一般 5–20°/s；90 已经明显是"在掉/被撞"。"""

DEFAULT_JUMP_LIMIT = 8.0
"""单拍跳变阈值（°）。编码器异常或指令错乱时会出现"瞬间几百度"。"""


@dataclass(frozen=True)
class DropEvent:
    """一次防坠触发。"""

    axis: str
    speed_deg_s: float
    delta_deg: float
    reason: str

    def text(self) -> str:
        return f"{self.axis} {self.reason}（Δ={self.delta_deg:+.1f}°，{self.speed_deg_s:+.0f}°/s）"


@dataclass
class DropGuard:
    """逐轴位置差分监视器（只在示教释放期间 armed）。

    用法::

        guard.arm()
        # 每拍（建议 20~50 Hz）
        events = guard.update(session.capture_pose(), now=time.monotonic())
        if events:
            session.estop("检测到下坠")

    设计取舍：**不用定长滑动窗口**，只用"上一拍位置 + 时间差"。原因有二：
    1. 位置本来就是按拍到达的，窗口只会增加延迟（砸下来时延迟最要命）；
    2. 少一层缓冲就少一份"窗口里混进陈旧样本"的可能。
    """

    speed_limit: float = DEFAULT_SPEED_LIMIT
    jump_limit: float = DEFAULT_JUMP_LIMIT
    min_dt: float = 0.005
    """两次采样的最小时间差（秒），避免除出天文数字。"""

    armed: bool = False
    _prev: dict[str, tuple[float, float]] = field(default_factory=dict)
    _armed_axes: set[str] = field(default_factory=set)
    """只监视这些轴（空 = 不过滤）。与 ``_blind`` 分开：前者是"谁松了手"，
    后者是"松了手但还没见到反馈"——混成一个集合会在第一次拿到反馈后把过滤条件丢掉。"""

    _blind: set[str] = field(default_factory=set)
    _events: list[DropEvent] = field(default_factory=list)

    # ------------------------------------------------------------------
    def arm(self) -> None:
        """开始监视（进入松力矩示教时调用）。清掉旧样本，避免用陈旧位置判"跳变"。"""
        self.armed = True
        self._prev.clear()
        self._blind.clear()
        self._armed_axes.clear()
        self._events.clear()

    def disarm(self) -> None:
        """停止监视（回锁/急停/退出示教时调用）。"""
        self.armed = False
        self._prev.clear()
        self._armed_axes.clear()

    def bind_axes(self, names: Mapping[str, Optional[float]] | set[str]) -> None:
        """告诉守卫"这些轴在示教中处于松手状态"。

        只有被绑定的轴才会被监视与计入 ``blind_axes``；锁着的轴位置本来就不动，
        算进来只会制造噪声。
        """
        names_iter = names.keys() if isinstance(names, Mapping) else names
        self._armed_axes = {str(name) for name in names_iter}
        self._blind = set(self._armed_axes)

    # ------------------------------------------------------------------
    def update(
        self, pose: Mapping[str, float]
        , now: float
    ) -> list[DropEvent]:
        """喂一拍位置，返回本拍触发的事件（通常是空列表）。"""
        if not self.armed:
            return []
        events: list[DropEvent] = []
        for axis, position in pose.items():
            if self._armed_axes and axis not in self._armed_axes:
                continue
            previous = self._prev.get(axis)
            self._prev[axis] = (float(position), float(now))
            self._blind.discard(axis)
            if previous is None:
                continue
            prev_pos, prev_time = previous
            dt = float(now) - prev_time
            if dt < self.min_dt:
                continue
            delta = float(position) - prev_pos
            speed = delta / dt
            jump_reason = ""
            if abs(delta) >= self.jump_limit:
                jump_reason = "位置跳变"
            elif abs(speed) >= self.speed_limit:
                jump_reason = "角速度超限（疑似下坠）"
            if jump_reason:
                event = DropEvent(
                    axis=axis,
                    speed_deg_s=speed,
                    delta_deg=delta,
                    reason=jump_reason,
                )
                events.append(event)
                self._events.append(event)
                # 触发后清掉该轴样本：回锁会改变位置，不该拿来做下一次差分。
                self._prev.pop(axis, None)
        return events

    # ------------------------------------------------------------------
    @property
    def blind_axes(self) -> tuple[str, ...]:
        """当前"绑定了但一直没反馈"的轴（界面要提示"无法监测"）。"""
        return tuple(sorted(self._blind))

    @property
    def history(self) -> tuple[DropEvent, ...]:
        return tuple(self._events)

    def note_feedback(self, axis: str) -> None:
        """标记某轴"这一拍有反馈"（由调用方在拿到位置时调用）。"""
        self._blind.discard(axis)


__all__ = [
    "DEFAULT_JUMP_LIMIT",
    "DEFAULT_SPEED_LIMIT",
    "DropEvent",
    "DropGuard",
]
