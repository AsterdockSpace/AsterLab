"""本机的真手柄后端：Windows 用 XInput，其它平台用 SDL。

手柄的平台差异只在这一处。两个后端给出同样的 :class:`wormcontrol.input.xinput.PadState`，
映射、路由和界面都不区分平台。
"""

from __future__ import annotations

import sys


def pad_backend() -> object:
    """建一个真手柄后端（``available`` / ``poll`` / ``vibrate``）。"""
    if sys.platform.startswith("win"):
        from wormcontrol.input.xinput import XInputBackend

        return XInputBackend()
    from wormcontrol.input.sdl import SdlBackend

    return SdlBackend()


__all__ = ["pad_backend"]
