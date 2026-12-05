"""XInput 手柄后端：用 ``ctypes`` 直接调系统 DLL，**零第三方依赖**。

为什么不用 pygame / 第三方摇杆库
--------------------------------

这个上位机要动的是一台"松力矩会砸下来"的七轴臂，手柄是**安全链路的一部分**
（长按 Back = 急停、松开摇杆 = 立刻停）。所以对"手柄一定读得到"的要求高于"跨平台"：

- 用户手上就是一只**有线 Xbox 手柄**，Windows 原生 XInput 已经能给到全部按键、双
  摇杆、双扳机与双震动马达，不需要 SDL 这一层；
- ``pygame`` 要额外装一个 SDL 二进制 wheel，在某些机器上（受限的 Python、公司策略、
  wheel 与系统位数不匹配、装上了但加载 DLL 失败）会翻车，而这台机器是**现场必须能用**
  的工控机，不能为了读手柄多一个失败点；
- ``ctypes`` 调 ``XInput1_4.dll`` 没有依赖、没有构建步骤；DLL 缺失时静默降级成
  "没有手柄"（:meth:`XInputBackend.poll` 返回 ``None``），界面照样能开。

DLL 依次尝试 ``XInput1_4.dll`` → ``XInput1_3.dll`` → ``XInput9_1_0.dll``：Win8 及以上
自带 1_4，Win7 有 1_3，更老的系统只有 9_1_0。三者对"读状态 + 设置震动"的接口一致。

非 Windows 平台本模块**照样能 import**（只是 :meth:`XInputBackend.available` 恒为
``False``、``poll()`` 恒为 ``None``），这样路由层/映射层可以在任何机器上跑单测。

字段与 XInput 原生结构的对应（:class:`PadState`）：

==============  =====================================================
``buttons``     ``XINPUT_GAMEPAD.wButtons`` 的位掩码，见 :data:`BUTTON_NAMES`
``*_trigger``   ``bLeftTrigger`` / ``bRightTrigger``（保留 0~255 原始值）
``left_x`` 等   ``sThumbLX/LY/RX/RY`` 归一化到 ``-1.0~1.0``
==============  =====================================================

**摇杆方向约定**：XInput 的 ``sThumbLY`` 是"往上推 = +32767"（与屏幕坐标相反），这里
**原样保留**（往上推 = ``+1.0``）。要翻方向请改映射里的 ``invert``——不要在归一化这里
偷偷翻，否则"手柄往上"到底对应"轴正向"还是"轴负向"会变成谁都说不清的事。
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from typing import Optional

BUTTON_NAMES: dict[str, int] = {
    "a": 0x1000,
    "b": 0x2000,
    "x": 0x4000,
    "y": 0x8000,
    "lb": 0x0100,
    "rb": 0x0200,
    "start": 0x0010,
    "back": 0x0020,
    "left_thumb": 0x0040,
    "right_thumb": 0x0080,
    "dpad_up": 0x0001,
    "dpad_down": 0x0002,
    "dpad_left": 0x0004,
    "dpad_right": 0x0008,
}
"""按键名 → XInput 位掩码。名字给路由层/界面用，掩码只在 :meth:`PadState.pressed` 里用。"""

ERROR_SUCCESS = 0
"""``XInputGetState`` 返回 0 = 手柄在位。"""

ERROR_DEVICE_NOT_CONNECTED = 1167
"""``XInputGetState`` 返回 1167 = 这个槽位没有手柄（最常见：根本没插）。"""

_DLL_CANDIDATES: tuple[str, ...] = (
    "XInput1_4.dll",
    "XInput1_3.dll",
    "XInput9_1_0.dll",
)
"""按"新 → 旧"尝试；第一个能拿到两个函数指针的胜出。"""

_AXIS_FULL_SCALE = 32767.0
"""``int16`` 摇杆的满量程（``-32768`` 会被夹到 ``-1.0``）。"""


class XINPUT_GAMEPAD(ctypes.Structure):
    """``XINPUT_GAMEPAD``（XInput 原生布局，字段顺序不能改）。"""

    _fields_ = [
        ("wButtons", ctypes.c_uint16),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_int16),
        ("sThumbLY", ctypes.c_int16),
        ("sThumbRX", ctypes.c_int16),
        ("sThumbRY", ctypes.c_int16),
    ]


class XINPUT_STATE(ctypes.Structure):
    """``XINPUT_STATE``：``dwPacketNumber`` + :class:`XINPUT_GAMEPAD`。"""

    _fields_ = [
        ("dwPacketNumber", ctypes.c_uint32),
        ("Gamepad", XINPUT_GAMEPAD),
    ]


class XINPUT_VIBRATION(ctypes.Structure):
    """``XINPUT_VIBRATION``：左右马达强度，0~65535。"""

    _fields_ = [
        ("wLeftMotorSpeed", ctypes.c_uint16),
        ("wRightMotorSpeed", ctypes.c_uint16),
    ]


def _clamp_byte(value: object) -> int:
    """扳机原始值夹到 0~255（DLL 正常不会越界，但坏驱动见过）。"""
    try:
        raw = int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    return 0 if raw < 0 else (255 if raw > 255 else raw)


def _normalize_axis(raw: object) -> float:
    """``int16`` 摇杆值 → ``-1.0~1.0``（``-32768`` 会得到 -1.00003，夹掉）。"""
    try:
        value = float(raw) / _AXIS_FULL_SCALE  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    if value < -1.0:
        return -1.0
    if value > 1.0:
        return 1.0
    return value


@dataclass(frozen=True)
class PadState:
    """一帧手柄状态（**纯数据**：不含 DLL、不含时间）。

    ``buttons`` 是位掩码，判断请用 :meth:`pressed`（名字 → 掩码的翻译只有一处）。
    摇杆已在 :meth:`from_raw` 里归一化，扳机保留 0~255 原始值，用 :meth:`trigger`
    取 0~1 的浮点。
    """

    buttons: int = 0
    left_trigger: int = 0
    right_trigger: int = 0
    left_x: float = 0.0
    left_y: float = 0.0
    right_x: float = 0.0
    right_y: float = 0.0

    def pressed(self, name: str) -> bool:
        """某个键是否按着；不认识的键名返回 ``False``（不抛，界面可以随便传）。"""
        mask = BUTTON_NAMES.get(str(name).lower())
        if mask is None:
            return False
        return bool(int(self.buttons) & mask)

    def trigger(self, name: str) -> float:
        """``"lt"`` / ``"rt"`` → ``0.0~1.0``；不认识的键名返回 ``0.0``。"""
        key = str(name).lower()
        if key == "lt":
            raw = self.left_trigger
        elif key == "rt":
            raw = self.right_trigger
        else:
            return 0.0
        return float(_clamp_byte(raw)) / 255.0

    @property
    def pressed_names(self) -> tuple[str, ...]:
        """当前按着的键名（界面调试用；顺序同 :data:`BUTTON_NAMES`）。"""
        return tuple(name for name, mask in BUTTON_NAMES.items() if self.pressed(name))

    @classmethod
    def from_raw(
        cls,
        buttons: object,
        left_trigger: object,
        right_trigger: object,
        left_x: object,
        left_y: object,
        right_x: object,
        right_y: object,
    ) -> "PadState":
        """从 ``XINPUT_GAMEPAD`` 的原始字段造一帧（``int16`` → 浮点只在这里做）。

        单独抽出来是为了能在不需要 Windows 的机器上测归一化：喂几个整数就能验证
        "往上推是 +1.0"这条约定。
        """
        try:
            mask = int(float(buttons)) & 0xFFFF  # type: ignore[arg-type]
        except (TypeError, ValueError):
            mask = 0
        return cls(
            buttons=mask,
            left_trigger=_clamp_byte(left_trigger),
            right_trigger=_clamp_byte(right_trigger),
            left_x=_normalize_axis(left_x),
            left_y=_normalize_axis(left_y),
            right_x=_normalize_axis(right_x),
            right_y=_normalize_axis(right_y),
        )


def _to_motor_speed(value: float) -> int:
    """``0.0~1.0`` → ``0~65535``（震动强度）；越界直接夹住。"""
    try:
        level = float(value)
    except (TypeError, ValueError):
        return 0
    if level <= 0.0:
        return 0
    if level >= 1.0:
        return 65535
    return int(round(level * 65535.0))


class XInputBackend:
    """真手柄后端：加载 XInput DLL 并每拍读一帧。

    线程模型：``poll`` / ``vibrate`` 都只做一次同步 DLL 调用，没有后台线程，可以在界面
    定时器里直接调。**所有方法都不抛异常**——轮询线程一旦被打断，后果是"手柄按了没反应"
    或"松手不停"，比多一个日志更重要。
    """

    def __init__(self, index: int = 0) -> None:
        # 玩家序号（0 = 第一个手柄槽位）
        self.index = int(index)

        # 实际加载到的 DLL 名（空 = 没找到；诊断页显示用）
        self.dll_name = ""

        # 最近一次 XInputGetState 的返回码（None = 还没读到 / 调用异常）。
        # 界面靠它区分"没插手柄（1167）"和"DLL 缺失（None）"。
        self.last_error_code: Optional[int] = None

        self._dll: object | None = None
        self._get_state: object | None = None
        self._set_state: object | None = None
        self._load()

    # ---- 加载 ----
    def _load(self) -> None:
        """按 1_4 → 1_3 → 9_1_0 找一个能用的 DLL；找不到就静默降级。"""
        loader = getattr(ctypes, "WinDLL", None)
        if loader is None or not sys.platform.startswith("win"):
            # 非 Windows：ctypes 里没有 WinDLL，也没有 XInput。这不是错误。
            return
        for name in _DLL_CANDIDATES:
            try:
                dll = loader(name)
                get_state = dll.XInputGetState
                get_state.argtypes = [ctypes.c_uint32, ctypes.POINTER(XINPUT_STATE)]
                get_state.restype = ctypes.c_uint32
                set_state = dll.XInputSetState
                set_state.argtypes = [ctypes.c_uint32, ctypes.POINTER(XINPUT_VIBRATION)]
                set_state.restype = ctypes.c_uint32
            except Exception:
                # 没有这个 DLL（OSError）或版本里缺符号（AttributeError）。两种都只是
                # "这一档不可用"，继续试下一档；全都不行就当成没有手柄。
                continue
            self._dll = dll
            self._get_state = get_state
            self._set_state = set_state
            self.dll_name = name
            return

    # ---- 接口（与 fake.FakeBackend 一致）----
    def available(self) -> bool:
        """DLL 是否加载成功（**不代表手柄插着**；插没插看 :meth:`poll`）。"""
        return self._get_state is not None

    def poll(self) -> Optional[PadState]:
        """读一帧；``None`` = 这个槽位没有手柄（含错误码 1167）或 DLL 不可用。"""
        get_state = self._get_state
        if get_state is None:
            return None
        state = XINPUT_STATE()
        try:
            code = int(get_state(self.index, ctypes.byref(state)))  # type: ignore[operator]
        except Exception:
            # 两步之间手柄被拔掉时 DLL 里偶发异常。调用方每拍都在轮询，不能崩。
            self.last_error_code = None
            return None
        self.last_error_code = code
        if code != ERROR_SUCCESS:
            return None
        pad = state.Gamepad
        return PadState.from_raw(
            pad.wButtons,
            pad.bLeftTrigger,
            pad.bRightTrigger,
            pad.sThumbLX,
            pad.sThumbLY,
            pad.sThumbRX,
            pad.sThumbRY,
        )

    def vibrate(self, left: float, right: float) -> None:
        """震动：``0.0~1.0`` → 左右马达强度；不可用时静默失败。"""
        set_state = self._set_state
        if set_state is None:
            return
        try:
            vibration = XINPUT_VIBRATION(
                _to_motor_speed(left), _to_motor_speed(right)
            )
            set_state(self.index, ctypes.byref(vibration))  # type: ignore[operator]
        except Exception:
            # 震动失败不影响任何安全语义（它只是提示），绝不往上抛。
            pass


__all__ = [
    "BUTTON_NAMES",
    "ERROR_DEVICE_NOT_CONNECTED",
    "ERROR_SUCCESS",
    "PadState",
    "XINPUT_GAMEPAD",
    "XINPUT_STATE",
    "XINPUT_VIBRATION",
    "XInputBackend",
]
