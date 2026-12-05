"""鑫械技单轴驱动：状态机 + 总线交互。

分层
----
字节编解码（``build_*`` / ``parse_*`` / 仲裁 ID / 数据类）在
:mod:`wormcontrol.protocol.xinxieji`；本模块**只保留状态机**（模式、相位、failsafe、
位置读取），并把协议层的名字原样 re-export，使第一代导入路径
``wormcontrol.drivers.xinxieji`` 继续可用。

单位
----
对外一律 **度（°）/ 度每秒（dps）**（与 :mod:`wormcontrol.models` 的约定一致）：
速度目标 ``dps``、``get_state().position`` 是 0x92 多圈 °、``read_abs_position``
是 0x94 单圈 °。协议内换算（0.01 dps/LSB 等）已在协议层完成，本模块**不做**
角度/弧度换算，因此也不会出现 ``57.29578`` 之类的魔数。

保留的历史坑（都是有真机事故背景的，注释里写明了原因）
----------------------------------------------------
1. **速度 0 绝不发 ``0xA2``**：``A2(0)`` 是「速度闭环顶住」，负载下电流巨大 →
   堵转/过载，轴却几乎不动。所以 ``set_speed(0)`` 发 ``0x80``，
   ``prepare_velocity_mode`` 也只发 ``0x80``。
2. **``exit_to_idle`` / ``disable`` 先改 mode 再发帧**：否则周期 tick 仍按 lock
   申报 ``0x81``，同仲裁 ID 在 CanBus TX 合并时会把队列里的 ``0x80`` 挤掉，
   表现为「解锁掰不动」。
3. **丢通讯只发 ``0x81``、绝不自动 ``0x80``**：``0x80`` 是退出闭环（松力矩），
   运动中的轴会掉臂。
4. **相位计数器只由 ``notify_tx`` 推进，且 ``_ctrl_phase`` / ``_keep_phase`` 分离**：
   ``plan_still_wants`` 返回 False 时 Hub 不发也不 notify，相位不得前进；
   两个态共用计数器会互相污染。
5. **``on_frame`` 只认本机 ``0x240+id``**，解析顺序固定为 0x92 → 0x94 →
   (0xA2/0x9C/0xA4) → 0x9A，命中即 return。
6. **写 CAN ID 只等电机那一帧 ACK**（协议层已注明）：真机 TX 不回灌 listener，
   探测层不能把本机回灌算作确认帧。
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Optional, Protocol

from wormcontrol.bus.contracts import TickWant
from wormcontrol.drivers.base import MotorDriver
from wormcontrol.models import MotorMode, MotorState
from wormcontrol.protocol.xinxieji import (
    CAN_ID_CFG_ARB,
    ControlReply,
    Status9A,
    build_abs_position,
    build_brake_release,
    build_off,
    build_query_92,
    build_query_94,
    build_query_9a,
    build_query_9c,
    build_query_runmode,
    build_read_can_id,
    build_speed,
    build_stop_lock,
    build_system_reset,
    build_write_accel,
    build_write_can_id,
    decode_error_flags,
    parse_92,
    parse_94,
    parse_9a,
    parse_control_reply,
    parse_read_can_id_reply,
    rx_id,
    tx_id,
)

# 无匹配 RX 超时：运动/锁定更紧（failsafe 要快）；空闲更松（控速时总线挤、回包会晚）
_ONLINE_TIMEOUT_MOVE_S = 3.0
_ONLINE_TIMEOUT_IDLE_S = 8.0
# 周期 control 申报间隔（Hub 拍数）。lock_hz=10 时每拍都报 ≈ 10Hz，已够用。
_CONTROL_PLAN_STRIDE = 1
# 空闲探活错开：九轴轮流申报，避免每拍九轴一起抢唯一的发送预算
_KEEP_STAGGER = 9
# 滑条点动直发限频，与总线 10 帧/s 封顶对齐
_MIN_CMD_TX_INTERVAL_S = 0.1
# 首次进速度环前写入的速度规划加/减速（dps/s，PDF §2.5 范围内）
_ACCEL_DPS_S = 10000
# 位置到位限速默认值（dps）；从未 go_to_position 时用它
_DEFAULT_GOTO_MAX_DPS = 50.0
# 视为「速度 0」的阈值：低于它改发 0x80 而不是 0xA2(0)
_SPEED_ZERO_DPS = 1e-6


class _CanSender(Protocol):
    """CanBus duck typing：只要有 ``send`` 即可（便于测试注入 FakeBus）。"""

    def send(
        self,
        arbitration_id: int,
        data: bytes,
        is_extended: bool = False,
        *,
        priority: str = "control",
    ) -> None: ...


class XinXieJiDriver(MotorDriver):
    """鑫械技单轴驱动：经 ``bus.send`` 发帧，缓存 ``MotorState`` 给界面读。

    - ``set_speed`` / ``go_to_position`` 是**即时命令**，直发（不走 BusScheduler）；
    - 周期维持（速度 0xA2 / 到位 0xA4 / 锁定 0x81 / 空闲探活）由 Hub 每拍调
      ``plan_tick`` 申报、``notify_tx`` 推进相位；
    - ``enable`` 是空操作（无独立使能帧，发 0xA2 即进环）；``disable`` = ``0x80``；
    - 急停：先 ``0x81`` 刹住，再 ``0x80`` 退出闭环（只发 0x81 会一直顶住）。
    """

    def __init__(self, bus: _CanSender, motor_id: int) -> None:
        self._bus = bus
        self._motor_id = motor_id
        self._tx = tx_id(motor_id)
        self._rx = rx_id(motor_id)
        self._state = MotorState(mode="idle", online=False)
        # 速度态目标 dps；仅 ``_speed_active`` 时周期发 0xA2（禁止 A2(0) 顶住堵转）
        self._cmd_speed_dps: float = 0.0
        self._speed_active: bool = False
        # 首次进速度环前写入速度规划加/减速（PDF §2.5 / §2.20 备注）
        self._accel_ready: bool = False
        # 位置到位：目标 ° + 限速 dps；mode=="position" 时 tick 重发 0xA4
        self._goto_deg: Optional[float] = None
        self._goto_max_dps: float = _DEFAULT_GOTO_MAX_DPS
        self._abs_multi_deg: Optional[float] = None  # 0x92 最近值；界面「位」/录制用
        self._abs_single_deg: Optional[float] = None  # 0x94 最近值；read_abs_position 用
        self._abs_event = threading.Event()
        # True 仅在 begin_abs_read 发完读角之后：避免迟到的旧回包装成「新读数」
        self._abs_pending: bool = False
        self._multi_event = threading.Event()
        self._multi_pending: bool = False
        # 转矩电流（0x9C）查询：只在“这次查询的回包”到了才唤醒，避免旧 A2/A4 回复
        # 被当成新读数（回锁后读 iq 用）。
        self._iq_event = threading.Event()
        self._iq_pending: bool = False
        self._last_iq: Optional[float] = None
        self._iq_value: Optional[float] = None
        # 周期相位：仅在 scheduler 真正发出对应 kind 后推进（两个态必须分离）
        self._ctrl_phase: int = 0
        self._keep_phase: int = 0
        # Hub 每拍 +1；用于 control 降频申报与探活错开
        self._hub_n: int = 0
        self._last_cmd_tx_mono: float = 0.0
        self._last_rx_mono: Optional[float] = None
        self._last_fine_pos_mono: Optional[float] = None

    # ---- 总线与状态小工具 ----
    def _send(self, data: bytes, *, priority: str = "control") -> None:
        """鑫械技所有帧的仲裁 ID 恒为 ``self._tx``（0x140+id）。"""
        self._bus.send(self._tx, data, False, priority=priority)

    def _set_mode(self, mode: MotorMode) -> None:
        """只改模式，不发帧。"""
        self._state.mode = mode

    def _clear_goto(self) -> None:
        self._goto_deg = None

    def _rx_lost(self, timeout_s: float) -> bool:
        """曾上线后，超过 ``timeout_s`` 仍无本机 RX（严格大于）。

        从未收过包时返回 False：**「从没上线」不算丢包**，否则开局就发 failsafe。
        """
        if self._last_rx_mono is None:
            return False
        return (time.monotonic() - self._last_rx_mono) > timeout_s

    def _is_moving(self) -> bool:
        return (
            self._speed_active
            or self._goto_deg is not None
            or self._state.mode == "lock"
        )

    def _refresh_online(self) -> None:
        """按上次本机 RX 刷新 online 灯（只灭灯，绝不置回 True）。

        置 True 只发生在 ``on_frame``（真收到本机帧）。
        """
        if self._last_rx_mono is None:
            self._state.online = False
            return
        timeout = (
            _ONLINE_TIMEOUT_MOVE_S if self._is_moving() else _ONLINE_TIMEOUT_IDLE_S
        )
        if self._rx_lost(timeout):
            self._state.online = False

    def _failsafe_hold_if_rx_lost(self) -> bool:
        """丢通讯且仍在运动：发 ``0x81`` 保持，**禁止自动 0x80**（会掉臂）。

        空闲超时只灭灯，不发帧。注意：返回前模式已被改成 ``lock``，而 lock 恒算
        「运动中」，所以只要还在丢包，每拍 ``on_tick_begin`` 都会再补一帧 0x81
        （这是刻意的通讯保持）。
        """
        self._refresh_online()
        if not self._rx_lost(_ONLINE_TIMEOUT_MOVE_S):
            return False
        if not self._is_moving():
            return False
        self._clear_goto()
        self._cmd_speed_dps = 0.0
        self._speed_active = False
        try:
            self._send(build_stop_lock(), priority="estop")
        except Exception:
            # failsafe 在 Hub 线程里跑；单帧发送失败（适配器拔了）不能把整拍打断
            pass
        self._set_mode("lock")
        return True

    # ---- RX ----
    def on_frame(self, arb_id: int, data: bytes) -> None:
        """只处理本机 RX：``0x240+id``；其它 ID 直接忽略。

        解析顺序固定（命中即 return）：0x92 → 0x94 → 0xA2/0x9C/0xA4 → 0x9A。
        ``online`` 与 ``_last_rx_mono`` 在最前面**无条件**更新：哪怕命令字节不认识，
        这帧也证明电机活着。非法/短帧由各 ``parse_*`` 返回 None 安全跳过。
        """
        if arb_id != self._rx:
            return
        now = time.monotonic()
        self._last_rx_mono = now
        self._state.online = True

        abs_deg = parse_92(data)
        if abs_deg is not None:
            self._abs_multi_deg = abs_deg
            self._state.position = abs_deg
            if self._multi_pending:
                self._multi_pending = False
                self._multi_event.set()
            return

        fine = parse_94(data)
        if fine is not None:
            self._abs_single_deg = fine
            if self._abs_pending:
                self._abs_pending = False
                self._abs_event.set()
            return

        ctrl = parse_control_reply(data)
        if ctrl is not None:
            self._state.temp = float(ctrl.temp)
            self._state.iq = ctrl.iq
            self._last_iq = ctrl.iq
            self._state.velocity = float(ctrl.speed)
            # 只认本次 0x9C 查询的回包：A2/A4 也会走同一个解析器，
            # 但它们不是“这一问”的答案。
            if self._iq_pending and ctrl.cmd == 0x9C:
                # 存“这一问的答案”；返回时不要读 _last_iq，否则 A2/A4 的迟到
                # 回复可能在唤醒与读取之间把值换掉。
                self._iq_value = ctrl.iq
                self._iq_pending = False
                self._iq_event.set()
            # 粗角度（1°/LSB）不进 position：界面位置只认 0x92 多圈角
            return

        st = parse_9a(data)
        if st is not None:
            self._state.temp = float(st.temp)
            self._state.errors = list(st.errors)

    # ---- 即时命令 ----
    def prepare_velocity_mode(self) -> None:
        """切到速度 UI 态但**不进速度环**：发 0x80 退出闭环，等「应用」再发 0xA2。

        硬教训：若一切换模式就 ``set_speed(0)``，PDF 的 0xA2 目标速度=0 仍是
        **速度闭环顶住**，负载下电流巨大 → 堵转/过载，轴却几乎不动。
        """
        self._clear_goto()
        self._cmd_speed_dps = 0.0
        self._speed_active = False
        self._send(build_off())
        self._set_mode("velocity")

    def set_speed(self, v: float) -> None:
        """速度闭环（0xA2）；``v`` 单位 **输出轴** dps。

        更新目标后限频入队一帧，其余靠周期 ``plan_tick`` 维持（经总线匀速管道）。
        被限频时目标仍然记录，所以周期帧会接手——不会丢命令。
        """
        self._clear_goto()
        self._cmd_speed_dps = float(v)
        if abs(self._cmd_speed_dps) < _SPEED_ZERO_DPS:
            # 0 速度必须用 0x80 退出闭环，不能发 A2(0)（顶住堵转）
            self._speed_active = False
            self._send(build_off())
            self._set_mode("velocity")
            return
        if not self._accel_ready:
            self._send(build_write_accel(0x02, _ACCEL_DPS_S))
            self._send(build_write_accel(0x03, _ACCEL_DPS_S))
            self._accel_ready = True
        self._speed_active = True
        self._set_mode("velocity")
        now = time.monotonic()
        if (now - self._last_cmd_tx_mono) < _MIN_CMD_TX_INTERVAL_S:
            return
        self._last_cmd_tx_mono = now
        self._send(build_speed(self._cmd_speed_dps), priority="control")

    def enter_lock(self) -> None:
        """刹停保持（0x81）；**连发两帧**（第一代行为，字节数会被日志/测试对比）。

        先清速度态再发，避免松手后周期 tick 仍申报过期 0xA2。
        """
        self._clear_goto()
        self._speed_active = False
        self._cmd_speed_dps = 0.0
        self._set_mode("lock")
        self._send(build_stop_lock(), priority="control")
        self._send(build_stop_lock(), priority="control")

    def halt_motion(self) -> None:
        """显式停运动（内部 API）；静默恢复路径不得调用（会 0x80 掉臂）。

        已有速度/位置/锁定态时才发帧；否则连 online 都不动，直接返回。
        """
        was_moving = self._is_moving()
        self._clear_goto()
        self._cmd_speed_dps = 0.0
        self._speed_active = False
        if not was_moving and self._state.mode not in ("velocity", "position", "lock"):
            return
        try:
            self._send(build_stop_lock(), priority="estop")
            self._send(build_off(), priority="estop")
        except Exception:
            pass
        self._set_mode("idle")
        self._state.online = False

    def plan_still_wants(self, kind: str) -> bool:
        """发送前复核：用户已松手/切模式 → 丢弃这条过期 control 帧。

        ``keep``（探活）永远放行。
        """
        if kind != "control":
            return True
        mode = self._state.mode
        if mode == "velocity":
            return bool(self._speed_active)
        if mode == "position":
            return self._goto_deg is not None
        if mode == "lock":
            return True
        return False

    def go_to_position(self, pos: float, max_speed: float) -> None:
        """绝对位置闭环（0xA4）；``pos`` 单位 °（**可多圈连续、可负，不取模**）。

        ``max_speed`` 单位 dps；下限 1.0（不是 0）：限速为 0 会让电机只能原地顶住。
        播放最短路时目标 = 当前多圈角 + 单圈最短差，可能为负或 >360。
        """
        self._speed_active = False
        self._cmd_speed_dps = 0.0
        self._goto_deg = float(pos)
        self._goto_max_dps = max(1.0, abs(float(max_speed)))
        self._set_mode("position")
        self._send(build_abs_position(self._goto_max_dps, self._goto_deg))

    def clear_position_tracking(self) -> None:
        """只清目标角，**不改 mode**（急停才把 mode 拉回 idle）。"""
        self._clear_goto()

    def exit_to_idle(self) -> None:
        """关闭输出、退出闭环（0x80）；**连发两帧**。

        必须先改 mode 再发帧：否则周期 tick 仍按 lock 申报 0x81，
        同仲裁 ID 合并时会把队列里的 0x80 挤掉，表现为「解锁掰不动」。
        """
        self._clear_goto()
        self._cmd_speed_dps = 0.0
        self._speed_active = False
        self._set_mode("idle")
        self._send(build_off(), priority="estop")
        self._send(build_off(), priority="estop")

    def emergency_stop(self) -> None:
        """急停：先 0x81 刹住，再 0x80 退出闭环（**各发一次**）。

        只发 0x81 会一直顶住；急停后 UI 又回到「速度」态，表现为电流巨大、
        轴不动、像速度模式堵转。必须再发 0x80 松掉力矩。
        本机无抱闸，**不发** 0x77（抱闸释放）。
        """
        self._clear_goto()
        self._cmd_speed_dps = 0.0
        self._speed_active = False
        self._set_mode("idle")
        self._send(build_stop_lock(), priority="estop")
        self._send(build_off(), priority="estop")

    def enable(self) -> None:
        """空操作。鑫械技无独立使能帧；发 0xA2 即进闭环（同官方 Assitant B 区）。"""

    def disable(self) -> None:
        """关闭输出（0x80），与 ``exit_to_idle`` 同帧，差别只在 mode=disabled。"""
        self._clear_goto()
        self._cmd_speed_dps = 0.0
        self._speed_active = False
        self._set_mode("disabled")
        self._send(build_off(), priority="estop")
        self._send(build_off(), priority="estop")

    def release(self) -> None:
        """松力矩（拖动示教）：与 :meth:`disable` 同帧（0x80 连发两次），mode=released。

        为什么两帧：``0x80`` 与周期锁定的 ``0x81`` 是**同一个仲裁 ID**，TX 队列会按
        槽位合并；发两帧能确保"旧模式的保持帧"被彻底顶掉（第一代实测：只发一帧时
        偶发解不开，表现是"解锁了但掰不动"）。

        注意：松手期间本驱动仍按 idle 分支轮询 ``0x92``（能否回包取决于固件状态），
        但**示教读角一律在回锁之后进行**，不依赖这里的回包。
        """
        self._clear_goto()
        self._cmd_speed_dps = 0.0
        self._speed_active = False
        self._set_mode("released")
        self._send(build_off(), priority="estop")
        self._send(build_off(), priority="estop")

    def clear_fault(self) -> None:
        """清除错误：清本地错误缓存 + 系统复位（0x76）。

        对照 PDF §3.5：一级错误需检查并**重启**后才可能继续；二级错误条件消失
        可自动恢复。本机无抱闸，**不发** 0x77。

        复位后电机会短暂无回包，随后 tick 的 0x9C/0x9A 会重新刷状态。
        复位同时清 ``_accel_ready``：下次进速度环要重写 0x43。
        """
        self._state.errors = []
        self._state.online = False
        self._last_rx_mono = None
        self._last_fine_pos_mono = None
        self._clear_goto()
        self._cmd_speed_dps = 0.0
        self._speed_active = False
        self._accel_ready = False
        self._set_mode("idle")
        self._send(build_system_reset())

    # ---- 位置读取（阻塞版 + 界面用异步版）----
    def read_abs_position(self, timeout_s: float = 0.4) -> Optional[float]:
        """读单圈角（°，0x94）；超时无新回包返回 None。

        会阻塞调用线程；GUI 请传 ``timeout_s=0.0``（不等待，只取缓存）或改用
        ``begin_abs_read`` + ``poll_abs_position``。
        """
        self.begin_abs_read()
        if not self._abs_event.wait(timeout_s):
            return None
        return self._abs_single_deg

    def begin_abs_read(self) -> None:
        """发一帧 0x94；回包后 ``poll_abs_position`` 可读到。

        先关 pending 再发，避免上一拍迟到的回包在 clear 之后、新回包之前
        把 event 置位，导致重录仍写入旧角度。
        """
        self._abs_pending = False
        self._abs_event.clear()
        self._send(build_query_94())
        self._abs_pending = True

    def poll_abs_position(self) -> Optional[float]:
        """若已收到本次 ``begin_abs_read`` 的回包则返回单圈 °，否则 None。"""
        if not self._abs_event.is_set():
            return None
        return self._abs_single_deg

    def begin_multi_read(self) -> None:
        """发一帧 0x92；回包后 ``poll_multi_position`` 可读到多圈 °。

        界面录制读姿走这条（多圈连续角）；达妙没有对应方法，界面用 getattr 探测。
        """
        self._multi_pending = False
        self._multi_event.clear()
        self._send(build_query_92())
        self._multi_pending = True

    def poll_multi_position(self) -> Optional[float]:
        """若已收到本次 ``begin_multi_read`` 的回包则返回多圈 °，否则 None。"""
        if not self._multi_event.is_set():
            return None
        return self._abs_multi_deg

    # ---- 转矩电流读取（0x9C，只读，不改模式） ----
    def begin_iq_read(self) -> None:
        """发一帧 0x9C（PDF §2.15 读取状态 2），回包后 ``poll_iq`` 可读到 iq。

        与 ``0x92/0x94`` 读取同一套“先清 pending 再发”的做法：迟到的旧回包
        不能冒充本次读数。0x9C 只查询，不改变锁定/速度模式。
        """
        # 先置 pending 再发：仿真总线/很快的真机回包可能在 send() 返回前就
        # 进 on_frame，晚置 pending 会把“本次回包”漏掉（然后等超时）。
        self._iq_event.clear()
        self._iq_value = None
        self._iq_pending = True
        try:
            self._send(build_query_9c())
        except Exception:
            self._iq_pending = False
            raise

    def poll_iq(self) -> Optional[float]:
        """若已收到本次 ``begin_iq_read`` 的 0x9C 回包则返回 iq（A），否则 None。"""
        if not self._iq_event.is_set():
            return None
        return self._iq_value

    def read_iq(self, timeout_s: float = 0.4) -> Optional[float]:
        """发 0x9C 并等回包，返回转矩电流 iq（A）；超时/发送失败返回 None。

        会阻塞调用线程（最长 ``timeout_s``）。界面线程不要直接调；释放应力流程
        在后台线程里逐轴读，GUI 只收结果。
        """
        try:
            self.begin_iq_read()
        except Exception:
            return None
        if not self._iq_event.wait(timeout_s):
            return None
        return self._iq_value

    # ---- Hub 每拍契约 ----
    def on_tick_begin(self) -> None:
        """刷新 online；运动中丢 RX 则通讯保持（0x81，不 0x80）。"""
        self._hub_n += 1
        self._failsafe_hold_if_rx_lost()

    def last_rx_monotonic(self) -> Optional[float]:
        return self._last_rx_mono

    def plan_tick(self) -> list[TickWant]:
        """向 Hub 申报本拍想发的周期帧（0～2 条）；是否发出由 BusScheduler 决定。

        决策树与序列（``_ctrl_phase`` 只由 ``notify_tx`` 推进）：
        - velocity：mod 10 == 9 → 0x92，否则 0xA2；
        - position：mod 4 == 3 → 0x92，否则 0xA4；
        - lock：mod 5 == 4 → 0x9A；奇数 → 0x92；偶数 → 0x81；
        - 空闲/离线：按 ``motor_id % 9`` 错开；离线固定 0x9C，在线按 ``_keep_phase``
          轮询 0x92 / 0x9C / 0x9A。
        """
        mode = self._state.mode
        out: list[TickWant] = []
        on_ctrl_slot = (self._hub_n % _CONTROL_PLAN_STRIDE) == 0

        if mode == "velocity" and self._speed_active:
            if not on_ctrl_slot:
                return out
            # 多数拍重发 A2；偶发 0x92 刷新多圈角
            if self._ctrl_phase % 10 == 9:
                out.append(TickWant("control", self._tx, build_query_92()))
            else:
                out.append(
                    TickWant("control", self._tx, build_speed(self._cmd_speed_dps))
                )
            return out

        if mode == "position" and self._goto_deg is not None:
            if not on_ctrl_slot:
                return out
            if self._ctrl_phase % 4 == 3:
                out.append(TickWant("control", self._tx, build_query_92()))
            else:
                out.append(
                    TickWant(
                        "control",
                        self._tx,
                        build_abs_position(self._goto_max_dps, self._goto_deg),
                    )
                )
            return out

        if mode == "lock":
            if not on_ctrl_slot:
                return out
            phase = self._ctrl_phase
            if phase % 5 == 4:
                out.append(TickWant("control", self._tx, build_query_9a()))
            elif phase % 2 == 1:
                out.append(TickWant("control", self._tx, build_query_92()))
            else:
                out.append(TickWant("control", self._tx, build_stop_lock()))
            return out

        # 空闲 / disabled / 其它：探活（错开申报，由调度每拍至多发 1 帧）
        if (self._hub_n % _KEEP_STAGGER) != (int(self._motor_id) % _KEEP_STAGGER):
            return out
        if not self._state.online:
            out.append(TickWant("keep", self._tx, build_query_9c()))
            return out
        phase = self._keep_phase
        if phase % 8 == 7:
            out.append(TickWant("keep", self._tx, build_query_9a()))
        elif phase % 4 == 3:
            out.append(TickWant("keep", self._tx, build_query_9c()))
        else:
            out.append(TickWant("keep", self._tx, build_query_92()))
        return out

    def notify_tx(self, kind: str) -> None:
        """只有真发出后 Hub 才回调这里推进相位（两个计数器必须分开）。"""
        if kind == "control":
            self._ctrl_phase += 1
        elif kind == "keep":
            self._keep_phase += 1

    def tick_control(self) -> None:
        """兼容旧测试/直发的自走一拍：本轴 plan 全部发出（不经全局调度）。"""
        self.on_tick_begin()
        for want in self.plan_tick():
            self._send(want.data)
            self.notify_tx(want.kind)

    def get_state(self) -> MotorState:
        """返回当前缓存状态的副本（含目标速度 / 是否闭环）。

        在线灯当场按 ``last_rx`` 刷新，避免通讯已死 UI 仍显示在线。
        ``cmd_velocity`` 即使 idle 也照报（可能非 0）。
        """
        self._refresh_online()
        s = self._state
        loop = bool(self._speed_active) or (
            self._state.mode == "position" and self._goto_deg is not None
        )
        return replace(
            s,
            errors=list(s.errors),
            cmd_velocity=float(self._cmd_speed_dps),
            loop_active=loop,
        )


__all__ = [
    "CAN_ID_CFG_ARB",
    "ControlReply",
    "Status9A",
    "XinXieJiDriver",
    "build_abs_position",
    "build_brake_release",
    "build_off",
    "build_query_92",
    "build_query_94",
    "build_query_9a",
    "build_query_9c",
    "build_query_runmode",
    "build_read_can_id",
    "build_speed",
    "build_stop_lock",
    "build_system_reset",
    "build_write_accel",
    "build_write_can_id",
    "decode_error_flags",
    "parse_92",
    "parse_94",
    "parse_9a",
    "parse_control_reply",
    "parse_read_can_id_reply",
    "rx_id",
    "tx_id",
]
