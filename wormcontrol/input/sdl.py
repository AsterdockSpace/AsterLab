"""SDL 手柄后端：macOS 和 Linux 上读手柄。

XInput 只在 Windows 上有。其它平台用 SDL2 的 GameController 接口，它把各家手柄统一成
Xbox 布局（A/B/X/Y、双摇杆、双扳机、十字键），正好对上 :class:`PadState` 的字段，所以
映射、路由和界面都不用区分平台。

SDL2 的动态库来自 PyPI 包 ``pysdl2-dll``，这里用 ``ctypes`` 直接调用，只声明用到的十几个
函数。只初始化手柄子系统，不建 SDL 窗口，也不碰 Qt 的事件循环。

与 XInput 的三处差别在本模块里抹平：

- **Y 轴方向**：SDL 往上推是负值，XInput 是正值。这里取反，保持“往上推 = ``+1.0``”。
- **扳机量程**：SDL 是 0~32767，折算成 XInput 的 0~255。
- **震动**：SDL 的震动带时长，到时自己停。这里给一个上限时长，停震时发强度 0。

接口与 :class:`wormcontrol.input.xinput.XInputBackend` 一致（``available`` / ``poll`` /
``vibrate``），所有方法都不抛异常。``poll`` 要在创建后端的那个线程里调用，也就是界面线程。
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Optional

from wormcontrol.input.xinput import BUTTON_NAMES, PadState

_SDL_INIT_GAMECONTROLLER = 0x00002000

_BUTTONS: tuple[tuple[int, str], ...] = (
    (0, "a"),
    (1, "b"),
    (2, "x"),
    (3, "y"),
    (4, "back"),
    (6, "start"),
    (7, "left_thumb"),
    (8, "right_thumb"),
    (9, "lb"),
    (10, "rb"),
    (11, "dpad_up"),
    (12, "dpad_down"),
    (13, "dpad_left"),
    (14, "dpad_right"),
)
"""``SDL_GameControllerButton`` 的序号 → :data:`BUTTON_NAMES` 里的键名。"""

_AXIS_LEFT_X, _AXIS_LEFT_Y, _AXIS_RIGHT_X, _AXIS_RIGHT_Y, _AXIS_LT, _AXIS_RT = range(6)

_RUMBLE_MAX_MS = 2000
"""单次震动的上限时长。界面最长的提示是 650 ms，到点会发强度 0；这个上限只兜住没发的情况。"""

_LIBRARY_FILES: tuple[str, ...] = (
    "SDL2.framework/Versions/A/SDL2",  # macOS
    "libSDL2-2.0.so.0",  # Linux
    "SDL2.dll",  # Windows（平时用 XInput，不走这里）
)


def library_path() -> Optional[Path]:
    """``pysdl2-dll`` 自带的 SDL2 动态库；包没装或文件不在时返回 ``None``。"""
    try:
        import sdl2dll

        folder = Path(sdl2dll.get_dllpath())
    except Exception:
        return None
    for name in _LIBRARY_FILES:
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


def _load() -> object:
    path = library_path()
    if path is None:
        raise OSError("没有找到 SDL2 动态库（PyPI 包 pysdl2-dll 未安装）")
    lib = ctypes.CDLL(str(path))
    pad, c_int = ctypes.c_void_p, ctypes.c_int
    for name, argtypes, restype in (
        ("SDL_SetHint", [ctypes.c_char_p, ctypes.c_char_p], c_int),
        ("SDL_Init", [ctypes.c_uint32], c_int),
        ("SDL_GetError", [], ctypes.c_char_p),
        ("SDL_NumJoysticks", [], c_int),
        ("SDL_IsGameController", [c_int], c_int),
        ("SDL_GameControllerOpen", [c_int], pad),
        ("SDL_GameControllerClose", [pad], None),
        ("SDL_GameControllerName", [pad], ctypes.c_char_p),
        ("SDL_GameControllerGetAttached", [pad], c_int),
        ("SDL_GameControllerUpdate", [], None),
        ("SDL_GameControllerGetButton", [pad, c_int], ctypes.c_uint8),
        ("SDL_GameControllerGetAxis", [pad, c_int], ctypes.c_int16),
        ("SDL_GameControllerRumble", [pad, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint32], c_int),
    ):
        function = getattr(lib, name)
        function.argtypes = argtypes
        function.restype = restype
    # 没有 SDL 窗口时，SDL 默认认为程序在后台并丢掉手柄输入。
    lib.SDL_SetHint(b"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", b"1")
    if lib.SDL_Init(_SDL_INIT_GAMECONTROLLER) != 0:
        raise OSError("SDL 初始化失败：" + (lib.SDL_GetError() or b"").decode("utf-8", "replace"))
    return lib


def _motor(value: float) -> int:
    try:
        level = float(value)
    except (TypeError, ValueError):
        return 0
    return int(round(min(1.0, max(0.0, level)) * 65535.0))


class SdlBackend:
    """SDL2 手柄后端：读第一只接入的手柄，拔掉后自动等下一只。"""

    def __init__(self) -> None:
        # 当前手柄的名字（空 = 没插；手柄页显示用）
        self.name = ""
        # 库加载或初始化失败的原因（空 = 正常）
        self.error = ""
        self._lib: object | None = None
        self._pad: Optional[int] = None
        try:
            self._lib = _load()
        except Exception as exc:
            self.error = str(exc)

    def available(self) -> bool:
        """SDL 是否加载成功（不代表手柄插着；插没插看 :meth:`poll`）。"""
        return self._lib is not None

    def _current_pad(self) -> Optional[int]:
        """当前手柄的句柄；已拔掉就关闭并找下一只，没有返回 ``None``。"""
        lib = self._lib
        lib.SDL_GameControllerUpdate()  # type: ignore[union-attr]
        if self._pad is not None and not lib.SDL_GameControllerGetAttached(self._pad):  # type: ignore[union-attr]
            lib.SDL_GameControllerClose(self._pad)  # type: ignore[union-attr]
            self._pad = None
            self.name = ""
        if self._pad is None:
            for index in range(lib.SDL_NumJoysticks()):  # type: ignore[union-attr]
                if not lib.SDL_IsGameController(index):  # type: ignore[union-attr]
                    continue
                pad = lib.SDL_GameControllerOpen(index)  # type: ignore[union-attr]
                if pad:
                    self._pad = pad
                    self.name = (lib.SDL_GameControllerName(pad) or b"").decode("utf-8", "replace")  # type: ignore[union-attr]
                    break
        return self._pad

    def poll(self) -> Optional[PadState]:
        """读一帧；``None`` = 没有手柄或 SDL 不可用。"""
        if self._lib is None:
            return None
        try:
            pad = self._current_pad()
            if pad is None:
                return None
            lib = self._lib
            buttons = 0
            for index, name in _BUTTONS:
                if lib.SDL_GameControllerGetButton(pad, index):  # type: ignore[attr-defined]
                    buttons |= BUTTON_NAMES[name]
            axis = lambda index: int(lib.SDL_GameControllerGetAxis(pad, index))  # type: ignore[attr-defined]  # noqa: E731
            return PadState.from_raw(
                buttons,
                axis(_AXIS_LT) * 255 // 32767,
                axis(_AXIS_RT) * 255 // 32767,
                axis(_AXIS_LEFT_X),
                -axis(_AXIS_LEFT_Y),
                axis(_AXIS_RIGHT_X),
                -axis(_AXIS_RIGHT_Y),
            )
        except Exception:
            # 调用方每拍都在轮询，不能崩。
            return None

    def vibrate(self, left: float, right: float) -> None:
        """震动：``0.0~1.0`` → 左右马达强度；不可用时静默失败。"""
        if self._lib is None or self._pad is None:
            return
        try:
            self._lib.SDL_GameControllerRumble(  # type: ignore[attr-defined]
                self._pad, _motor(left), _motor(right), _RUMBLE_MAX_MS
            )
        except Exception:
            # 震动只是提示，失败不影响任何安全语义。
            pass


__all__ = ["SdlBackend", "library_path"]
