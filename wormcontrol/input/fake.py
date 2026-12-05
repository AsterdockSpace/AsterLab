"""``FakeBackend``：脚本化的假手柄（测试与界面调试用）。

为什么需要它
------------

- **测试**：路由层的边沿、长按、限频全靠"第几拍读到什么"来判定，用真手柄没法测；
- **界面调试**：开发机上不一定插着手柄，用假手柄能把点动页/录制页的动作全点一遍，
  还能复现"手柄掉线"这种真机上很难掐准时刻的场景。

接口与 :func:`wormcontrol.input.pad.pad_backend` 给出的真后端完全一致（``available`` / ``poll`` /
``vibrate``），所以界面里换后端只要换一行构造。

用法::

    backend = FakeBackend.scripted([pad_a_down, pad_a_up])
    backend.poll()            # 第一帧
    backend.poll()            # 第二帧
    backend.poll()            # 还停在最后一帧（不会回到开头，也不会变 None）
    backend.vibrations        # [(0.6, 0.0)]，便于断言"提醒震了一下"
"""

from __future__ import annotations

from typing import Optional, Sequence

from wormcontrol.input.xinput import PadState


class FakeBackend:
    """按脚本吐 ``PadState`` 的假后端；空脚本时 ``poll()`` 返回 ``None``（=没手柄）。"""

    def __init__(self, states: Sequence[PadState] = ()) -> None:
        self._states: list[PadState] = list(states)
        self._cursor = 0

        # 所有 vibrate() 调用（按顺序记 (left, right)），断言震动提示用
        self.vibrations: list[tuple[float, float]] = []

        # poll() 被调了几次（界面调试时看轮询频率）
        self.polls = 0

    @classmethod
    def scripted(cls, states: Sequence[PadState]) -> "FakeBackend":
        """用一串既定状态造后端，``poll()`` 依次吐出。"""
        return cls(states)

    def push(self, state: PadState) -> None:
        """末尾追加一帧。

        已经"停在最后一帧"时，追加的这帧**下一拍就会被读到**（不会先重复一次旧帧）：
        这是界面里"手动推一帧"最符合直觉的行为。
        """
        self._states.append(state)

    def clear(self) -> None:
        """清空脚本：之后 ``poll()`` 返回 ``None``，用于模拟拔线。"""
        self._states.clear()
        self._cursor = 0

    def available(self) -> bool:
        """假后端永远"可用"（它不需要任何 DLL）。"""
        return True

    def poll(self) -> Optional[PadState]:
        """吐下一帧；到末尾后**停在最后一帧**（真实手柄不动时也是这样）。"""
        self.polls += 1
        if not self._states:
            return None
        index = min(self._cursor, len(self._states) - 1)
        state = self._states[index]
        self._cursor = min(self._cursor + 1, len(self._states))
        return state

    def vibrate(self, left: float, right: float) -> None:
        """记录一次震动请求（不夹值，原样记下来方便断言边界）。"""
        self.vibrations.append((float(left), float(right)))


__all__ = ["FakeBackend"]
