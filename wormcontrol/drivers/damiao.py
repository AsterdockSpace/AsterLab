"""达妙单轴驱动：状态机 + 总线交互。

分层
----
字节编解码（``build_*`` / ``parse_*`` / 仲裁 ID / ``Feedback``）在
:mod:`wormcontrol.protocol.damiao`；本模块**只保留状态机**（模式、相位、寄存器回包登记、
failsafe、锁定相位），并把协议层的名字原样 re-export，使第一代导入路径
``wormcontrol.drivers.damiao`` 继续可用。

单位
----
对外一律 **弧度（rad）/ 弧度每秒（rad/s）**：``set_speed`` 收 rad/s，
``go_to_position`` 收 rad + rad/s，``get_state().position/velocity`` 是 rad / rad/s。
协议帧本身就是 float32 rad / rad/s，所以本模块**不需要**角度换算，也就不会出现
``57.29578`` 这类魔数；界面要显示角度时由 UI 侧调 :mod:`wormcontrol.core.units`。

保留的历史坑（都有真机事故背景）
--------------------------------
1. **寄存器 ACK 会被 MST_ID 发回**：写寄存器（``D[2]=0x55``）与保存（``0xAA``）
   成功时电机也用 MST_ID 回一帧，布局却和 MIT 反馈完全不同。若让它掉进
   ``parse_feedback``，会解出 ≈±p_max 的**假角度/假力矩**写进 ``_state.position``；
   而 ``enter_lock`` / 丢包 failsafe 又拿这个位置当保持目标 → 电机被指到完全错误的
   角度。做法：自己发的每条寄存器请求先**登记**（单槽 + 0.5s 窗口），只有登记过的
   回包才当回包；``D[2]==0x33`` 另做静态兜底（回包可能晚到、或 keep 帧由 Hub 直发
   没经过登记）。
2. **``_send`` 才登记**：``plan_tick`` 的 keep（读寄存器）由 **Hub 直发**、不登记；
   ``tick_control()`` 走 ``_send``、会登记——这个差异必须保留。
3. **``set_speed`` 每次真下发前把 ``_hw_ctrl_mode`` 置 None**：``0x7FF`` 写模式帧
   可能被 TX 合并挤掉，缓存不可信。
4. **丢通讯只切 POS_VEL + 使能，绝不自动失能**（失能 = 松力矩掉臂），且只做一次。
5. **``exit_to_idle`` / ``disable`` 先改 mode 再发失能帧**，避免周期 POS_VEL 把
   队列里的 ``FD`` 挤掉。
6. **写 MST / 写 ESC / 保存三条帧要 flush_tx 排空再发**：三者仲裁 ID 都是
  ``0x7FF``、前两字节又同是当前 ESC，CanBus 会当成同一槽位的旧帧顶掉一条
   （实测：写 MST 被写 ESC 顶掉）。驱动自身的 ``_send`` 不做 flush（注册是单槽，
   连续请求本就只认最后一条）；探测层的写 ID 流程必须在每条之间 flush。
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Optional, Protocol

from wormcontrol.bus.contracts import TickWant
from wormcontrol.core.clamp import ClampController, ClampStatus, ClampStep, ClampTuning
from wormcontrol.core.units import deg_to_rad, rad_to_deg
from wormcontrol.drivers.base import MotorDriver
from wormcontrol.models import MotorMode, MotorState
from wormcontrol.protocol.damiao import (
    CTRL_MODE_MIT,
    CTRL_MODE_POS_VEL,
    CTRL_MODE_VEL,
    REG_CMD_ARB,
    RID_CTRL_MODE,
    RID_ESC_ID,
    RID_MST_ID,
    Feedback,
    build_clear_fault,
    build_disable,
    build_enable,
    build_pos_vel,
    build_read_register,
    build_store_params,
    build_velocity,
    build_write_register,
    mst_id_from_feedback_arb,
    parse_feedback,
    parse_register_reply,
    pos_vel_tx_id,
    uint_to_float,
    vel_tx_id,
)

# 无匹配 RX 超时：运动/锁定更紧（failsafe 要快）；空闲更松（与鑫械技对齐）
_ONLINE_TIMEOUT_MOVE_S = 3.0
_ONLINE_TIMEOUT_IDLE_S = 8.0
# 周期 control 申报间隔（Hub 拍数）
_CONTROL_PLAN_STRIDE = 1
# 空闲探活错开：与九轴调度每拍 1 帧对齐
_KEEP_STAGGER = 9
# 滑条点动直发限频，与总线 10 帧/s 封顶对齐
_MIN_CMD_TX_INTERVAL_S = 0.1
# 发出寄存器请求后，多久之内的 MST 帧按「寄存器回包」处理（写闪存约 30ms，留足）
_REG_REPLY_WINDOW_S = 0.5
# 「已到位」门限（rad）≈1.15°。刻意写成字面量而不是 deg_to_rad(1.15)：
# 第一代就是 0.02 rad，改算式会让到位置位点漂移。
_ARRIVE_EPS_RAD = 0.02
# 判定「有速度」的阈值（与 plan_still_wants / plan_tick / get_state 保持一致）
_SPEED_ACTIVE_RAD_S = 1e-9
# 扭矩夹紧时：多久没有本机反馈就判"看不见扭矩了"，立刻停（秒）。
# 比普通探活严格得多——夹紧过程中盲走等于失控。
_CLAMP_RX_TIMEOUT_S = 0.3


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


class DamiaoDriver(MotorDriver):
    """达妙单轴驱动：经 ``bus.send`` 发帧，缓存 ``MotorState`` 给界面读。

    - 速度：VEL（``0x200+ESC_ID``，float32 rad/s），周期由 ``plan_tick`` 维持；
    - 锁定/到位：POS_VEL（``0x100+ESC_ID``，目标 rad + 途中 v_des），**也走 mode=lock**
      （达妙从不使用 ``"position"`` 模式）；
    - 使能/失能/清故障：ESC_ID 与「当前模式 ID」**双发**（手册/参考实现不一致的兼容）；
    - 急停：零速帧（走 ``_vel_id``）→ 失能帧；
    - 丢通讯：切 POS_VEL + 使能 + 一帧锁定，**只一次**，绝不自动失能。
    """

    def __init__(
        self,
        bus: _CanSender,
        motor_id: int,
        mst_id: int,
        p_max: float,
        v_max: float,
        t_max: float,
    ) -> None:
        self._bus = bus
        self._motor_id = motor_id  # ESC_ID：命令口寻址
        self._mst_id = mst_id  # 反馈仲裁 ID（= 寄存器 RID7 的值）
        self._p_max = p_max
        self._v_max = v_max
        self._t_max = t_max
        self._vel_id = vel_tx_id(motor_id)
        self._pos_vel_id = pos_vel_tx_id(motor_id)
        # 锁定目标角（rad）；仅 mode==lock 时由 plan_tick / tick_lock 使用
        self._lock_pos: Optional[float] = None
        # 档位移动途中限速（rad/s）；0 表示已到位只顶住
        self._goto_vmax: float = 0.0
        # 速度态目标 rad/s；plan_tick 周期重发（避免 TIMEOUT 掉线后无反馈/无力矩）
        self._cmd_speed_rad_s: float = 0.0
        # 已下发的硬件 CTRL_MODE（RID10）；None=尚未写过（缓存不可信）
        self._hw_ctrl_mode: Optional[int] = None
        # 相位：仅 scheduler 真正发出后推进（兼容旧 tick_* 自测）
        self._tick_n: int = 0
        self._hub_n: int = 0
        self._last_cmd_tx_mono: float = 0.0
        self._last_rx_mono: Optional[float] = None
        # 已发出、还在等回包的寄存器请求（**单槽**）：(ESC_Lo, ESC_Hi, cmd, rid, deadline)
        self._reg_expect: Optional[tuple[int, int, int, int, float]] = None
        # 通讯保持只做一次，避免每拍 estop 灌队列、把速度帧挤死
        self._failsafe_held: bool = False
        # 扭矩夹紧：活动控制器 + 最近一次状态快照（给界面/就绪检查读）
        self._clamp: Optional[ClampController] = None
        self._clamp_status: Optional[ClampStatus] = None
        # 夹紧动作中即使目标已在 _ARRIVE_EPS_RAD 内也强制带 v_des，
        # 否则 1°/s 慢爬会被"到位清零"打成走走停停。
        self._clamp_force_v: bool = False
        self._state = MotorState(mode="idle", online=False)

    # ---- 总线与状态小工具 ----
    def _cmd_arb_id(self) -> int:
        """模式相关控制帧 ID：lock → POS_VEL（0x100+id），其它 → VEL（0x200+id）。

        使能/失能/清故障的「模式 ID」就是它。
        """
        if self._state.mode == "lock":
            return self._pos_vel_id
        return self._vel_id

    def _send(self, arb_id: int, data: bytes, *, priority: str = "control") -> None:
        """发一帧；若是寄存器请求（0x7FF + 0x33/0x55/0xAA）则登记待回包。

        登记的意义见模块头「历史坑 1」；``plan_tick`` 的 keep 帧由 Hub 直接
        ``bus.send``，**不经过这里**，所以不登记（靠 ``0x33`` 静态兜底挡住回包）。
        """
        self._bus.send(arb_id, data, False, priority=priority)
        if (
            int(arb_id) == REG_CMD_ARB
            and len(data) == 8
            and data[2] in (0x33, 0x55, 0xAA)
        ):
            self._arm_reg_reply(data)

    def _arm_reg_reply(self, request: bytes) -> None:
        """登记「刚发出的这条寄存器请求」，供 ``_is_expected_reg_reply`` 认领。

        单槽：只保留最后一条。连发两条写请求时，前一条的 ACK 会被后一条的登记
        覆盖，所以写 ID 流程必须在两条之间 ``flush_tx`` 排空（见模块头「历史坑 6」）。
        """
        self._reg_expect = (
            int(request[0]),
            int(request[1]),
            int(request[2]),
            int(request[3]),
            time.monotonic() + _REG_REPLY_WINDOW_S,
        )

    def _is_expected_reg_reply(self, data: bytes) -> bool:
        """这帧是不是刚发出去那条寄存器请求的回包（0x33/0x55/0xAA）。

        匹配键：D[0..1]（寻址回显 = 当前 ESC 低/高字节）+ D[2]（命令）+ D[3]（RID；
        ``0xAA`` 保存回包 D[3]=0x01 不是 RID，故跳过）。**不校验数据值**。
        过期（>0.5s）即失效；命中即消费（单槽）。
        """
        exp = self._reg_expect
        if exp is None:
            return False
        esc_lo, esc_hi, cmd, rid, deadline = exp
        if time.monotonic() > deadline:
            self._reg_expect = None
            return False
        if len(data) != 8:
            return False
        if int(data[0]) != esc_lo or int(data[1]) != esc_hi:
            return False
        if int(data[2]) != cmd:
            return False
        # 保存回包 D[3]=0x01 不是 RID，只认命令字节
        if cmd != 0xAA and int(data[3]) != rid:
            return False
        self._reg_expect = None
        return True

    def _set_mode(self, mode: MotorMode) -> None:
        self._state.mode = mode

    def _clear_lock(self) -> None:
        """停周期锁定：清目标角；再 plan_tick / tick_lock 会空操作。"""
        self._lock_pos = None
        self._goto_vmax = 0.0
        self._clamp_force_v = False

    # ---- 扭矩夹紧（达妙专用；不新增任何协议帧） ----
    def _clamp_online(self, now: float) -> bool:
        """夹紧期间"看得见反馈"的严格判定：0.3 s 内收到过本机帧。"""
        if self._last_rx_mono is None:
            return False
        return (float(now) - self._last_rx_mono) <= _CLAMP_RX_TIMEOUT_S

    def _cancel_clamp(self, reason: str, *, clear: bool = False) -> None:
        """取消活动夹紧。

        ``clear=False``：只把进行中的流程标成 cancelled（例如手动“保持”，
        已完成的 done 状态保留，就绪检查仍认）。
        ``clear=True``：连状态一起清掉（位置/速度/松开/失能，夹紧位置已经变了）。
        """
        controller = self._clamp
        if controller is not None and not controller.finished:
            controller.cancel(reason)
            self._clamp_status = controller.status()
        self._clamp_force_v = False
        if clear:
            self._clamp = None
            self._clamp_status = None

    def _apply_clamp_step(self, step: ClampStep) -> None:
        """把控制器输出写进锁定目标；保持时锁在**当前位置**。"""
        if step.hold:
            pos = self._state.position
            if pos is not None:
                self._lock_pos = float(pos)
            self._goto_vmax = 0.0
            self._clamp_force_v = False
            return
        if step.target_deg is not None:
            self._lock_pos = deg_to_rad(float(step.target_deg))
        self._goto_vmax = max(0.0, deg_to_rad(abs(float(step.speed_deg_s))))
        self._clamp_force_v = self._goto_vmax > 1e-9

    def _step_clamp(self, now: float) -> None:
        """控制线程每拍推进一次夹紧状态机。"""
        controller = self._clamp
        if controller is None or controller.finished:
            return
        pos = self._state.position
        position_deg = rad_to_deg(float(pos)) if pos is not None else 0.0
        step = controller.update(
            now,
            position_deg,
            self._state.torque,
            online=self._clamp_online(now) and pos is not None,
            errors=list(self._state.errors),
        )
        self._apply_clamp_step(step)
        self._clamp_status = controller.status()

    def start_torque_clamp(
        self,
        *,
        direction: int,
        fast_deg_s: float,
        slow_deg_s: float,
        stop_nm: float,
        hold_hi_nm: float,
        hold_lo_nm: float,
        abort_nm: float,
        free_travel_deg: float,
        max_travel_deg: float,
        timeout_s: float,
        release_deg: float,
        clamp_deg: float,
        tol_deg: float,
    ) -> tuple[bool, str]:
        """按扭矩夹紧：快走→慢爬→到 ``stop_nm`` 停→回缩到区间。

        参数里的角度都是**原始角（°）**，速度是 ``°/s``，扭矩是 N·m。
        返回 ``(是否真正开始, 说明)``；开始后由控制线程每拍推进。
        """
        pos = self._state.position
        if pos is None:
            return False, "没有位置反馈，无法按扭矩夹紧"
        if self._state.torque is None:
            return False, "没有扭矩反馈，无法按扭矩夹紧"
        if not self._state.online:
            return False, "轴离线，无法按扭矩夹紧"
        if int(direction) not in (1, -1):
            return False, f"夹紧方向非法：{direction}"
        if not (0.0 < hold_lo_nm < hold_hi_nm < stop_nm < abort_nm):
            return False, "扭矩阈值不合法（应满足 0 < 下限 < 上限 < 停止 < 安全上限）"
        if float(abort_nm) >= float(self._t_max):
            return False, (
                f"安全上限 {float(abort_nm):.1f} N·m 必须小于电机 t_max "
                f"{float(self._t_max):.1f} N·m（先核对 config 的 t_max）"
            )
        if float(free_travel_deg) <= 0.0 or float(max_travel_deg) <= float(free_travel_deg):
            return False, "自由/最大行程不合法"

        self._cancel_clamp("重新开始夹紧", clear=True)
        self._failsafe_held = False
        self._cmd_speed_rad_s = 0.0
        self._set_mode("lock")
        self._lock_pos = float(pos)
        self._goto_vmax = 0.0
        self._clamp_force_v = False
        self._write_ctrl_mode(CTRL_MODE_POS_VEL)
        self._send_enable_frames()

        controller = ClampController(
            ClampTuning(
                direction=int(direction),
                fast_speed_deg_s=float(fast_deg_s),
                slow_speed_deg_s=float(slow_deg_s),
                stop_nm=float(stop_nm),
                hold_hi_nm=float(hold_hi_nm),
                hold_lo_nm=float(hold_lo_nm),
                abort_nm=float(abort_nm),
                free_travel_deg=float(free_travel_deg),
                max_travel_deg=float(max_travel_deg),
                timeout_s=float(timeout_s),
                release_deg=float(release_deg),
                clamp_deg=float(clamp_deg),
                tol_deg=float(tol_deg),
            )
        )
        now = time.monotonic()
        step = controller.begin(
            now,
            rad_to_deg(float(pos)),
            self._state.torque,
            online=self._clamp_online(now),
            errors=list(self._state.errors),
        )
        self._clamp = controller
        self._apply_clamp_step(step)
        self._clamp_status = controller.status()
        self.tick_lock()
        if not controller.active:
            if self._clamp_status.clamped:
                # 起点就在区间内：直接算“已夹紧”，不重复顶
                return True, self._clamp_status.describe()
            return False, self._clamp_status.reason or "无法开始扭矩夹紧"
        return True, ""

    def clamp_status(self) -> Optional[ClampStatus]:
        """最近一次扭矩夹紧的状态（没夹过返回 None）。"""
        return self._clamp_status

    def _rx_lost(self, timeout_s: float) -> bool:
        """曾上线后超过 ``timeout_s`` 无本机 RX（严格大于）；从未收过 → False。"""
        if self._last_rx_mono is None:
            return False
        return (time.monotonic() - self._last_rx_mono) > timeout_s

    def _is_moving(self) -> bool:
        return self._state.mode == "lock" or (
            self._state.mode == "velocity"
            and abs(self._cmd_speed_rad_s) >= _SPEED_ACTIVE_RAD_S
        )

    def _refresh_online(self) -> None:
        """按上次本机 RX 刷新 online（只灭灯；置 True 只发生在 ``on_frame``）。"""
        if self._last_rx_mono is None:
            self._state.online = False
            return
        timeout = (
            _ONLINE_TIMEOUT_MOVE_S if self._is_moving() else _ONLINE_TIMEOUT_IDLE_S
        )
        if self._rx_lost(timeout):
            self._state.online = False

    def _failsafe_hold_if_rx_lost(self) -> bool:
        """丢通讯且仍在速度/锁定：切位置保持并**使能**，禁止自动失能（掉臂）。

        只触发一次（``_failsafe_held``）；RX 恢复或用户重新 set_speed/enter_lock
        后清标志。空闲超时只灭灯，不发停转。
        """
        self._refresh_online()
        if not self._rx_lost(_ONLINE_TIMEOUT_MOVE_S):
            self._failsafe_held = False
            return False
        if not self._is_moving():
            return False
        if self._failsafe_held:
            return True
        self._failsafe_held = True
        self._cmd_speed_rad_s = 0.0
        pos = self._state.position
        # 无反馈位置时以 0.0 rad 为目标（第一代行为；配合使能至少能顶住）
        self._lock_pos = 0.0 if pos is None else float(pos)
        self._goto_vmax = 0.0
        self._set_mode("lock")
        try:
            self._write_ctrl_mode(CTRL_MODE_POS_VEL)
            self._send_enable_frames()
            frame = self._lock_frame()
            if frame is not None:
                arb, data = frame
                self._send(arb, data, priority="control")
        except Exception:
            # Hub 线程里跑；单帧失败不能打断整拍
            pass
        return True

    def _write_ctrl_mode(self, mode: int) -> None:
        """写 CTRL_MODE（RID10）到 RAM，立即生效（notes §9.2）。

        对照 cmjang ``switchControlMode`` / jia-xie ``ensure_control_mode``：
        MIT=1，POS_VEL=2，VEL=3。出厂常为 MIT；不切到 VEL 则速度帧无效。
        ``_hw_ctrl_mode`` 只是缓存：``set_speed`` 会主动置 None 强制重写，
        因为 ``0x7FF`` 帧可能被 TX 合并挤掉。
        """
        if self._hw_ctrl_mode == int(mode):
            return
        arb, data = build_write_register(self._motor_id, RID_CTRL_MODE, int(mode))
        self._send(arb, data)
        self._hw_ctrl_mode = int(mode)

    def _send_enable_frames(self) -> None:
        """使能：先发 ESC_ID（参考驱动），再发当前模式 ID（手册跟模式）。

        硬教训：只发 ``0x200+id`` 时，若电机仍在 MIT，使能帧被丢掉 → 点使能无反应。
        """
        payload = build_enable()
        self._send(self._motor_id, payload)
        mode_id = self._cmd_arb_id()
        if mode_id != self._motor_id:
            self._send(mode_id, payload)

    def _send_disable_frames(self, *, priority: str = "estop") -> None:
        """失能：ESC_ID + 模式 ID 双发，与使能对称。仅显式路径（急停/关闭）调用。"""
        payload = build_disable()
        self._send(self._motor_id, payload, priority=priority)
        mode_id = self._cmd_arb_id()
        if mode_id != self._motor_id:
            self._send(mode_id, payload, priority=priority)

    # ---- RX ----
    def on_frame(self, arb_id: int, data: bytes) -> None:
        """只处理本机反馈：``mst_id``；其它 ID 直接忽略。

        **必须先认寄存器回包**：读回包（``0x33``）、写 ACK（``0x55``）、保存 ACK
        （``0xAA``）都用 MST_ID 发（notes §9.2/§9.3），字节布局与 MIT 反馈不同，
        被反馈解析器误读会得到 ≈±p_max 的假角度。

        识别顺序（短路 ``or`` 的副作用是刻意的）：
        1. ``_is_expected_reg_reply`` **总是先执行**（它负责消费/过期单槽登记）；
        2. 只有它为 False 才做 ``parse_register_reply`` 的 ``0x33`` 静态兜底。

        这两条分支都**只更新 online/last_rx**，绝不碰 position/velocity/torque。
        ``t_rotor`` 不写入 ``MotorState``（只留在 ``Feedback`` 里）。
        """
        if arb_id != self._mst_id:
            return
        if self._is_expected_reg_reply(data) or parse_register_reply(data) is not None:
            self._last_rx_mono = time.monotonic()
            self._state.online = True
            return
        fb = parse_feedback(data, self._p_max, self._v_max, self._t_max)
        if fb is not None:
            self._last_rx_mono = time.monotonic()
            self._state.online = True
            self._state.temp = float(fb.t_mos)
            self._state.velocity = fb.velocity
            self._state.position = fb.position
            self._state.torque = fb.torque
            self._state.errors = list(fb.errors)

    # ---- 即时命令 ----
    def prepare_velocity_mode(self) -> None:
        """切到速度 UI 态：离开锁定，**不发任何帧、不失能**。

        点「速度」模式不该把刚使能的电机关掉；等「使能」/滑条/应用再进环。
        """
        self._cancel_clamp("切到速度模式", clear=True)
        self._clear_lock()
        self._cmd_speed_rad_s = 0.0
        self._set_mode("velocity")

    def set_speed(self, v: float) -> None:
        """VEL 速度；``v`` 单位 rad/s。更新目标；限频入队，其余靠 ``plan_tick``。

        与鑫械技不同：``v == 0`` 也照样记录目标并进 velocity 态（不额外发 off）。
        每次真下发前都重写 CTRL_MODE + 使能：``0x7FF`` 可能被挤掉，缓存不可信。
        """
        self._failsafe_held = False
        self._cancel_clamp("切到速度模式", clear=True)
        self._clear_lock()
        self._cmd_speed_rad_s = float(v)
        self._set_mode("velocity")
        now = time.monotonic()
        if (now - self._last_cmd_tx_mono) < _MIN_CMD_TX_INTERVAL_S:
            return
        self._hw_ctrl_mode = None
        self._write_ctrl_mode(CTRL_MODE_VEL)
        self._send_enable_frames()
        self._last_cmd_tx_mono = now
        self._send(
            self._vel_id,
            build_velocity(self._cmd_speed_rad_s),
            priority="control",
        )

    def enter_lock(self) -> None:
        """进入锁定：切 POS_VEL，使能，立刻发一帧 POS_VEL；先清速度目标。

        无反馈位置时以 0.0 rad 为目标（注意：不是「不锁定」）。
        """
        self._failsafe_held = False
        # 手动“保持”会中止进行中的夹紧，但保留已经 done 的状态（就绪检查仍认）。
        self._cancel_clamp("手动保持", clear=False)
        self._cmd_speed_rad_s = 0.0
        self._goto_vmax = 0.0
        pos = self._state.position
        self._lock_pos = 0.0 if pos is None else float(pos)
        self._set_mode("lock")
        self._write_ctrl_mode(CTRL_MODE_POS_VEL)
        self._send_enable_frames()
        self.tick_lock()

    def halt_motion(self) -> None:
        """显式停运动并失能（内部 API）；静默路径不得调用（会掉臂）。

        已有速度/锁定态时才发帧；否则**不改 mode**，只把 online 置 False 返回。
        """
        moving = self._is_moving()
        self._cancel_clamp("停运动", clear=True)
        self._clear_lock()
        self._cmd_speed_rad_s = 0.0
        if not moving and self._state.mode not in ("velocity", "lock"):
            self._state.online = False
            return
        try:
            self._send(self._vel_id, build_velocity(0.0), priority="estop")
            self._send_disable_frames()
        except Exception:
            pass
        self._set_mode("idle")
        self._state.online = False

    def plan_still_wants(self, kind: str) -> bool:
        """发送前复核：用户已松手/切模式 → 丢弃这条过期 control 帧。"""
        if kind != "control":
            return True
        mode = self._state.mode
        if mode == "velocity":
            return abs(self._cmd_speed_rad_s) >= _SPEED_ACTIVE_RAD_S
        if mode == "lock":
            return self._lock_pos is not None
        return False

    def read_abs_position(self, timeout_s: float = 0.4) -> Optional[float]:
        """用当前反馈位置（rad）；无反馈返回 None。

        **不等待**：``timeout_s`` 只为接口一致（界面传 0.0，语义相同）。
        简控/录制依赖它立即返回。
        """
        _ = timeout_s
        pos = self._state.position
        if pos is None:
            return None
        return float(pos)

    def go_to_position(self, pos: float, max_speed: float) -> None:
        """POS_VEL 走到绝对角（rad）；``max_speed`` 为途中 v_des（rad/s）。

        限速下限是 0（与鑫械技的 ``max(1.0, ...)`` 不同）：允许纯顶住。
        """
        self._cancel_clamp("切到位置移动", clear=True)
        self._cmd_speed_rad_s = 0.0
        self._lock_pos = float(pos)
        self._goto_vmax = max(0.0, abs(float(max_speed)))
        self._set_mode("lock")
        self._write_ctrl_mode(CTRL_MODE_POS_VEL)
        self._send_enable_frames()
        self.tick_lock()

    def clear_position_tracking(self) -> None:
        """急停等：清档位跟踪限速；目标角**保留**给 emergency_stop/_clear_lock。"""
        self._goto_vmax = 0.0

    def _lock_frame(self) -> Optional[tuple[int, bytes]]:
        """构造当前锁定/到位 POS_VEL 帧；非锁定态返回 None。

        途中限速：离目标还远（>``_ARRIVE_EPS_RAD`` ≈1.15°）时用 ``_goto_vmax``，
        到位后自动清零，之后只发 ``v=0`` 顶住。无反馈时先按限速走。
        """
        if self._state.mode != "lock" or self._lock_pos is None:
            return None
        v = 0.0
        if self._clamp_force_v and self._goto_vmax > 1e-9:
            # 扭矩夹紧的慢爬阶段目标只在前方 2° 左右，不能被"到位门限"清零，
            # 否则 1°/s 会变成一顿一顿的。
            v = self._goto_vmax
        elif self._goto_vmax > 1e-9:
            cur = self._state.position
            if cur is None or abs(float(cur) - self._lock_pos) > _ARRIVE_EPS_RAD:
                v = self._goto_vmax
            else:
                self._goto_vmax = 0.0
        return self._pos_vel_id, build_pos_vel(self._lock_pos, v)

    def tick_lock(self) -> None:
        """即时发一帧 POS_VEL（enter_lock / go_to_position 用）；周期走 plan_tick。

        若本拍刚做过通讯保持（failsafe），则不再重复发锁定帧。
        """
        if self._failsafe_hold_if_rx_lost():
            return
        frame = self._lock_frame()
        if frame is None:
            return
        arb, data = frame
        self._send(arb, data)

    # ---- Hub 每拍契约 ----
    def on_tick_begin(self) -> None:
        """刷新 online；速度/锁定中丢 RX 则通讯保持（只做一次）。"""
        self._hub_n += 1
        self._failsafe_hold_if_rx_lost()

    def last_rx_monotonic(self) -> Optional[float]:
        return self._last_rx_mono

    def plan_tick(self) -> list[TickWant]:
        """向 Hub 申报周期帧；错开与限流由 BusScheduler 负责。

        决策树（**没有相位/交错逻辑**，与鑫械技不同）：
        - lock：每拍一帧 POS_VEL（目标 + 途中限速）；
        - velocity 且 |cmd| ≥ 1e-9：每拍一帧 VEL；
        - 其它（idle/disabled/速度零）：每 9 拍一次读 ESC_ID（RID8）探活，**绝不使能**。
        """
        # 先推进扭矩夹紧状态机（控制线程每拍一次），再按 lock 态申报 POS_VEL。
        if (
            self._clamp is not None
            and not self._clamp.finished
            and self._state.mode == "lock"
        ):
            self._step_clamp(time.monotonic())
        mode = self._state.mode
        on_ctrl_slot = (self._hub_n % _CONTROL_PLAN_STRIDE) == 0
        if mode == "lock":
            if not on_ctrl_slot:
                return []
            frame = self._lock_frame()
            if frame is None:
                return []
            arb, data = frame
            return [TickWant("control", arb, data)]
        if mode == "velocity" and abs(self._cmd_speed_rad_s) >= _SPEED_ACTIVE_RAD_S:
            if not on_ctrl_slot:
                return []
            return [
                TickWant(
                    "control",
                    self._vel_id,
                    build_velocity(self._cmd_speed_rad_s),
                )
            ]
        # idle / disabled / 速度零：读寄存器探活（错开申报，不使能）
        if (self._hub_n % _KEEP_STAGGER) != (int(self._motor_id) % _KEEP_STAGGER):
            return []
        arb, data = build_read_register(self._motor_id, RID_ESC_ID)
        return [TickWant("keep", arb, data)]

    def notify_tx(self, kind: str) -> None:
        """达妙两种 kind 共用一个计数器（``_tick_n`` 只是自增，不用来做相位）。"""
        _ = kind
        self._tick_n += 1

    def tick_control(self) -> None:
        """兼容旧测试：plan 全部直发（不经全局调度）。

        锁定态直接 return：锁定由 ``tick_lock`` / plan control 负责，避免双发。
        注意这里走 ``_send``，所以 0x7FF 探活帧**会登记**回包（与 Hub 直发不同）。
        """
        self.on_tick_begin()
        if self._state.mode == "lock":
            return
        for want in self.plan_tick():
            self._send(want.arb_id, want.data)
            self.notify_tx(want.kind)

    # ---- 关闭 / 急停 / 使能 / 清故障 ----
    def exit_to_idle(self) -> None:
        """关闭/松开：停 lock + 失能（会掉；**失能 ≠ 锁定**）。

        先改 mode 再发失能，避免周期 POS_VEL 把队列里的 FD 挤掉。
        """
        self._cancel_clamp("退出/关闭", clear=True)
        self._clear_lock()
        self._cmd_speed_rad_s = 0.0
        self._set_mode("idle")
        self._send_disable_frames(priority="estop")

    def hold(self) -> None:
        """原地保持（急停 / 松开手指后的安全态）。**没有反馈位置时不发锁定帧**。

        为什么不能直接调 :meth:`enter_lock`：它在没有反馈时会把目标设成 ``0.0`` rad
        （第二代的既有行为，本意是"总得有个目标"），但那意味着**把轴指到零位** ——
        对一台重力负载、行程几百度的臂，这是事故。所以这里：

        - 有反馈位置 → 正常锁在当前位置；
        - 从来没有反馈 → **一帧都不发**，把一条错误写进 ``MotorState.errors``，
          让界面红条告诉用户"该轴无反馈、无法保持，请扶住/断电"。
        """
        pos = self._state.position
        if pos is None:
            self._cancel_clamp("手动保持", clear=False)
            self._clear_lock()
            self._cmd_speed_rad_s = 0.0
            self._set_mode("idle")
            self._state.note_error("无位置反馈，无法保持（未下发锁定帧）")
            return
        self.enter_lock()

    def emergency_stop(self) -> None:
        """急停：停 lock → 零速 → 失能。

        零速帧走 ``_vel_id``（0x200+id，**不是** POS_VEL）；失能帧走 ESC_ID 与
        当前 ``_cmd_arb_id()``（此刻 mode 已置 disabled）。
        """
        self._cancel_clamp("急停", clear=True)
        self._clear_lock()
        self._cmd_speed_rad_s = 0.0
        self._set_mode("disabled")
        self._send(self._vel_id, build_velocity(0.0), priority="estop")
        self._send_disable_frames(priority="estop")

    def enable(self) -> None:
        """使能：切 VEL（或锁定态切 POS_VEL）+ ESC_ID/模式 ID 双发使能帧。

        对照 jia-xie ``enable()`` → 仲裁 ID = motor_id；cmjang ``__control_cmd`` 同。
        """
        if self._state.mode == "lock":
            self._write_ctrl_mode(CTRL_MODE_POS_VEL)
        else:
            self._write_ctrl_mode(CTRL_MODE_VEL)
            if self._state.mode not in ("velocity", "lock"):
                self._set_mode("velocity")
        self._send_enable_frames()

    def disable(self) -> None:
        """失能：停 lock + 双发 FD。先改 mode，避免周期锁定帧挤掉失能。"""
        self._cancel_clamp("失能", clear=True)
        self._clear_lock()
        self._cmd_speed_rad_s = 0.0
        self._set_mode("disabled")
        self._send_disable_frames(priority="estop")

    def release(self) -> None:
        """松力矩（拖动示教）：与 :meth:`disable` 同帧，但 mode 记成 ``released``。

        ``released`` 与 ``disabled`` 的差别只体现在**界面与调度**上：前者表示
        "这是示教中故意松开的"，后者表示"关掉了"。两者都松力矩、都会掉臂。
        """
        self._cancel_clamp("松力矩", clear=True)
        self._clear_lock()
        self._cmd_speed_rad_s = 0.0
        self._set_mode("released")
        self._send_disable_frames(priority="estop")

    def clear_fault(self) -> None:
        """清故障：ESC_ID + 模式 ID 双发 FB；清本地错误缓存。

        **不改 mode、不使能**（UI 文案：清完后请再点「使能」）。
        """
        self._state.errors = []
        payload = build_clear_fault()
        self._send(self._motor_id, payload)
        mode_id = self._cmd_arb_id()
        if mode_id != self._motor_id:
            self._send(mode_id, payload)

    def get_state(self) -> MotorState:
        """返回当前缓存状态的副本（含目标速度 / 是否在速度闭环）。

        在线灯当场按 ``last_rx`` 刷新，避免通讯已死 UI 仍显示在线。
        与鑫械技差异：``loop_active`` **不包含** lock 态（达妙锁定不是速度闭环）。
        """
        self._refresh_online()
        s = self._state
        active = (
            self._state.mode == "velocity"
            and abs(self._cmd_speed_rad_s) >= _SPEED_ACTIVE_RAD_S
        )
        return replace(
            s,
            errors=list(s.errors),
            cmd_velocity=float(self._cmd_speed_rad_s),
            loop_active=active,
        )


__all__ = [
    "CTRL_MODE_MIT",
    "CTRL_MODE_POS_VEL",
    "CTRL_MODE_VEL",
    "REG_CMD_ARB",
    "RID_CTRL_MODE",
    "RID_ESC_ID",
    "RID_MST_ID",
    "DamiaoDriver",
    "Feedback",
    "build_clear_fault",
    "build_disable",
    "build_enable",
    "build_pos_vel",
    "build_read_register",
    "build_store_params",
    "build_velocity",
    "build_write_register",
    "mst_id_from_feedback_arb",
    "parse_feedback",
    "parse_register_reply",
    "pos_vel_tx_id",
    "uint_to_float",
    "vel_tx_id",
]
