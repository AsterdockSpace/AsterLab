"""手柄桥：把 :mod:`wormcontrol.input` 的纯逻辑层接到 Qt 上。

为什么单独一层
--------------

``input/`` 里三层都是**纯逻辑**（backend 读手柄、router 算动作、mapping 存映射），
它们不知道 Qt 的存在，所以能脱离界面单测。本模块是唯一知道"Qt 定时器 + 信号"的
地方，只做三件事：

1. 每 10 ms 轮询一次手柄（比 60 Hz 更稳，且 Qt 定时器在这个粒度还行）；
2. 把状态喂给 router，拿到动作列表；
3. 把动作当信号发出去（主窗负责翻译成"点动/记录/急停"）。

**热插拔即停**：``pad_disconnected`` 会立刻让主窗把全部轴保持——手柄掉了而摇杆
还停在某个位置，是这套系统里最容易出事的场景之一。
"""

from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import QObject, QTimer, Signal

_POLL_MS = 10

_MODE_ENV = "WORMCONTROL_GAMEPAD"


def gamepad_mode() -> str:
    """读 ``WORMCONTROL_GAMEPAD``，返回 ``"real"`` / ``"fake"`` / ``"off"``。

    - ``real``（默认）：真手柄（Windows 走 XInput，其它平台走 SDL），日常用；
    - ``fake``：换 :class:`wormcontrol.input.fake.FakeBackend`，**完全不加载 DLL、不震**；
      跑界面测试/冒烟时必须用它；
    - ``off``：当作"没插手柄"。

    为什么需要这个开关：``MainWindow.__init__`` 就会把手柄拉起来，而急停、记点、
    掉线这几处都会 ``vibrate()``。``tests/test_ui_dispatch.py``、
    ``tests/test_touch_ui.py``、``tools/smoke_ui.py`` 都会建 MainWindow —— 用真手柄
    的话，开发机上插着的那支手柄会在没人按的情况下自己震，非常吓人。
    """
    raw = os.environ.get(_MODE_ENV, "").strip().lower()
    if raw in ("fake", "off"):
        return raw
    # 空值 / 大小写 / 拼错一律当真手柄：宁可多震一下，也不要"静悄悄没手柄"。
    return "real"


class GamepadBridge(QObject):
    """手柄 → 动作。"""

    action = Signal(object)
    """``wormcontrol.input.router.Action``（用 object 以免界面层强依赖动作类型）。"""

    connection_changed = Signal(bool, str)
    """``(已连接?, 描述文本)``。"""

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._backend = None
        self._router = None
        self._mapping = None
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._tick)
        self._connected = False
        self._last_error = ""
        self._last_state = None
        self._suspended = False
        self._vibration_left = 0
        self._vibration_ticks = 0

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def start(self) -> bool:
        """尝试加载手柄模块并开始轮询；返回"是否真的能用"。"""
        mode = gamepad_mode()
        if mode == "off":
            self._last_error = "手柄已关闭（WORMCONTROL_GAMEPAD=off）"
            self.connection_changed.emit(False, self._last_error)
            return False

        try:
            from wormcontrol.input import mapping as mapping_mod
            from wormcontrol.input.router import GamepadRouter
        except Exception as exc:  # 模块还没就绪
            self._last_error = f"手柄模块不可用：{exc}"
            self.connection_changed.emit(False, self._last_error)
            return False

        try:
            from wormcontrol import paths

            self._mapping = mapping_mod.load_mapping(paths.gamepad_path())
        except Exception:
            self._mapping = getattr(mapping_mod, "XINPUT_PRESET", None)

        if mode == "fake":
            # 假手柄：不加载任何手柄库，vibrate() 只是记一笔
            try:
                from wormcontrol.input.fake import FakeBackend

                self._backend = FakeBackend()
            except Exception as exc:
                self._last_error = f"假手柄初始化失败：{exc}"
                self.connection_changed.emit(False, self._last_error)
                return False
        else:
            try:
                from wormcontrol.input import pad

                self._backend = pad.pad_backend()
            except Exception as exc:
                self._last_error = f"手柄库不可用：{exc}"
                self.connection_changed.emit(False, self._last_error)
                return False

            if not getattr(self._backend, "available", lambda: False)():
                reason = getattr(self._backend, "error", "") or "没找到 XInput DLL"
                self._last_error = f"手柄库不可用：{reason}"
                self.connection_changed.emit(False, self._last_error)
                return False

        self._router = GamepadRouter(self._mapping)
        self._timer.start()
        return True

    def stop(self) -> None:
        self._timer.stop()
        self._backend = None
        self._router = None
        self._connected = False
        self._last_state = None
        self._suspended = False

    # ------------------------------------------------------------------
    # 状态注入
    # ------------------------------------------------------------------
    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def error_text(self) -> str:
        return self._last_error

    @property
    def last_state(self):
        """最近一帧 ``PadState``（没插/没读到是 ``None``）。

        手柄设置页用它画实时摇杆和按键灯；**不经过路由层**，所以就算页面把控制
        暂停了，图上的指示仍然会动。
        """
        return self._last_state

    def set_suspended(self, suspended: bool) -> None:
        """暂停/恢复"手柄 → 动作"。

        在手柄设置页里编辑绑定时必须暂停：用户按 A 是想学绑定，不是想记一个点。
        暂停只影响动作分发；轮询、连接状态、实时画面都照常。
        """
        was = self._suspended
        self._suspended = bool(suspended)
        if was and not self._suspended:
            # 恢复时把"当前按着"当基线：用户在设置页按住的键，不该在回到其它页面
            # 的瞬间变成一次新的点击。
            router = self._router
            if router is not None:
                try:
                    router.resync()
                except Exception:
                    pass

    def apply_mapping(self, mapping: object) -> None:
        """运行期换一份映射（设置页保存后立刻生效，不用重启）。

        不吞异常：设置页需要知道"写盘成功但运行期没换成功"，否则用户会以为
        已经生效。路由层自己的 setter 对坏数据是容错的，真抛出来就是程序错误。
        """
        router = self._router
        if router is None:
            self._mapping = mapping
            return
        router.mapping = mapping  # type: ignore[assignment]
        self._mapping = router.mapping

    def set_mode(self, mode_name: str) -> None:
        """把界面相位翻译成 router 的模式（``RECORD`` / ``JOG`` / ``PLAYBACK`` …）。

        直接交给路由层的 setter：它接受大小写不敏感的名字（``"RECORD"`` 也行），
        自己会做校验。**不要在这里写 ``Mode(mode_name)``**——枚举按 value 查是
        大小写敏感的，界面传的是大写名字，会静默失败、手柄永远停在 IDLE。
        """
        router = self._router
        if router is None:
            return
        try:
            router.mode = mode_name
        except Exception:
            pass

    def set_selected_axis(self, name: str) -> None:
        router = self._router
        if router is not None and name:
            try:
                router.selected_axis = name
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 震动
    # ------------------------------------------------------------------
    def vibrate(self, kind: str = "short") -> None:
        """``short``（到点）/ ``double``（倒计时）/ ``long``（急停、掉线）。

        ``WORMCONTROL_GAMEPAD=fake`` 时后端是假手柄，这里只是记一笔，**不会真震**。
        """
        backend = self._backend
        if backend is None:
            return
        pattern = {
            "short": (0.35, 90),
            "double": (0.6, 260),
            "long": (1.0, 650),
        }.get(kind, (0.35, 90))
        strength, milliseconds = pattern
        try:
            backend.vibrate(strength, strength)
        except Exception:
            return
        self._vibration_left = max(1, int(milliseconds / _POLL_MS))
        self._vibration_ticks = 0

    def _service_vibration(self) -> None:
        if self._vibration_left <= 0:
            return
        self._vibration_left -= 1
        self._vibration_ticks += 1
        if self._vibration_left <= 0:
            try:
                self._backend.vibrate(0.0, 0.0)  # type: ignore[union-attr]
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 轮询
    # ------------------------------------------------------------------
    def _tick(self) -> None:
        backend = self._backend
        router = self._router
        if backend is None or router is None:
            self._timer.stop()
            return
        try:
            state = backend.poll()
        except Exception:
            state = None
        self._last_state = state

        was_connected = self._connected
        self._connected = state is not None
        if self._connected != was_connected:
            text = "手柄已连接" if self._connected else "手柄已断开（已让全部轴保持）"
            self.connection_changed.emit(self._connected, text)

        self._service_vibration()

        if self._suspended:
            # 设置页正在编辑：只放行急停，其它动作一律不分发。
            # **Back 长按必须仍然有效**：这一页只是暂停"按键功能"，不能把安全链路
            # 一起停掉。路由喂真实状态，才能维持长按计时；过滤后只发 estop。
            try:
                frame = state if state is not None else _neutral_state()
                for item in router.feed(frame, _now()):
                    if item.kind in ("estop", "pad_disconnected"):
                        self.action.emit(item)
            except Exception:
                pass
            return

        try:
            actions = router.feed(state, _now())
        except Exception as exc:  # pragma: no cover - 路由异常不该打穿界面
            self._last_error = f"手柄路由异常：{exc}"
            return
        for item in actions:
            self.action.emit(item)


def _now() -> float:
    import time

    return time.monotonic()


def _neutral_state():
    """一帧"什么都没按、摇杆回中"的状态（只在暂停路由时用）。"""
    from wormcontrol.input.xinput import PadState

    return PadState()


__all__ = ["GamepadBridge", "gamepad_mode"]
