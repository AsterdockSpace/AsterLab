"""虚拟电机模型：收到真协议帧 → 更新内部状态 → 生成真协议回包。

模型故意极简（一阶速度积分 / 限速位置逼近），但**对协议帧的反应必须是真实的**：
驱动与界面在仿真模式下跑的是同一条 on_frame → MotorState 路径，如果这里
"假装成功"（比如收到什么帧都回一帧完美反馈），离线验收就失去了意义。

- 鑫械技：``0xA2`` 速度闭环、``0xA4`` 绝对位置、``0x81`` 停止保持、``0x80`` 关闭、
  ``0x92/0x94/0x9A/0x9C`` 查询。
- 达妙：``0x7FF`` 寄存器读写、``FF×7 + FC/FD/FB`` 使能/失能/清故障、
  ``0x200+esc`` 速度、``0x100+esc`` 位置速度、``ESC`` MIT 帧（忽略载荷只回反馈）。

行为基准：第一代 ``host/sim_can_bus.py`` 的 ``_XinXieJiSim`` / ``_DamiaoSim``
（见 ``host2/docs/refactor-notes/spec-bus.md`` §10.2 / §10.3），逐条等价。
"""

from __future__ import annotations

import math
import struct
from typing import Optional

from wormcontrol.drivers.damiao import (
    REG_CMD_ARB,
    RID_CTRL_MODE,
    RID_ESC_ID,
    RID_MST_ID,
    pos_vel_tx_id,
    vel_tx_id,
)
from wormcontrol.drivers.xinxieji import rx_id, tx_id

from .frames import (
    DM_CTRL_MODE_INITIAL,
    DM_TORQUE_MOVING_NM,
    XXJ_GOTO_FALLBACK_DPS,
    XXJ_IQ_MOVING_A,
    XXJ_TEMP,
    pack_damiao_feedback,
    pack_damiao_reg_reply,
    pack_xxj_92,
    pack_xxj_94,
    pack_xxj_9a,
    pack_xxj_control,
)

_XXJ_CTRL_QUERY = 0x9C
_XXJ_CTRL_SPEED = 0xA2
_XXJ_CTRL_ABS_POS = 0xA4
_XXJ_STOP_LOCK = 0x81
_XXJ_OFF = 0x80
_XXJ_QUERY_94 = 0x94
_XXJ_QUERY_92 = 0x92
_XXJ_QUERY_9A = 0x9A

_DM_ENABLE = 0xFC
_DM_DISABLE = 0xFD
_DM_CLEAR_FAULT = 0xFB
_DM_REG_READ = 0x33
_DM_REG_WRITE = 0x55
_DM_REG_STORE = 0xAA


class XinXieJiMotor:
    """一台虚拟鑫械技电机。

    动力学：速度态一阶积分（``position += velocity * dt``）；位置到位用限速直线
    逼近（每秒最多走 ``max_speed``，到点即停）。没有惯量/摩擦/电流环——
    仿真只服务于「界面看得懂、联控跑得通」，真要动力学就该上真实硬件。
    """

    def __init__(self, motor_id: int) -> None:
        self.motor_id = int(motor_id)
        self.tx = tx_id(self.motor_id)
        self.rx = rx_id(self.motor_id)
        self.position_deg = 0.0
        self.velocity_dps = 0.0
        self._cmd_speed_dps = 0.0
        self._goto_deg: Optional[float] = None
        self._goto_max_dps = XXJ_GOTO_FALLBACK_DPS
        self._active = False  # 速度/位置闭环中（0x80 关闭后为 False）

    def retarget(self, motor_id: int) -> None:
        """改电机 ID（0x300 写 ID 后调用）。

        tx/rx 必须跟着重算——否则"改名成功"了却再也收不到该电机的回包，
        表现为改名后电机立刻离线（第一代踩过的坑）。
        """
        self.motor_id = int(motor_id)
        self.tx = tx_id(self.motor_id)
        self.rx = rx_id(self.motor_id)

    def tick(self, dt: float) -> None:
        """推进 dt 秒的物理。位置模式优先于速度模式（``_goto_deg`` 非空即位置）。"""
        if self._goto_deg is not None:
            err = self._goto_deg - self.position_deg
            max_step = abs(self._goto_max_dps) * dt
            if abs(err) <= max_step:
                self.position_deg = self._goto_deg
                self.velocity_dps = 0.0
            else:
                self.position_deg += math.copysign(max_step, err)
                self.velocity_dps = math.copysign(abs(self._goto_max_dps), err)
            return
        if self._active:
            self.velocity_dps = self._cmd_speed_dps
            self.position_deg += self.velocity_dps * dt
        else:
            self.velocity_dps = 0.0

    def status_frame(self, cmd: int = _XXJ_CTRL_QUERY) -> tuple[int, bytes]:
        """当前状态回包 ``(rx_id, data)``，``cmd`` 决定 DATA[0]。

        ``0x81/0x80/0x9C`` 请求固定回 ``0x9C``；``0xA2/0xA4`` 回同命令字节
        （驱动三者同布局解析，spec-drivers §2.4.3）。
        """
        return (self.rx, self._control_reply(cmd))

    def single_turn_frame(self) -> tuple[int, bytes]:
        """0x94 单圈角度回包（开连种子帧用它，第一代行为）。"""
        return (self.rx, pack_xxj_94(self.position_deg))

    def handle(self, data: bytes) -> list[tuple[int, bytes]]:
        """处理一帧发往 ``tx_id`` 的指令，返回要注入总线的回包。"""
        if not data:
            return []
        cmd = data[0]
        out: list[tuple[int, bytes]] = []

        if cmd == _XXJ_CTRL_SPEED and len(data) >= 8:
            raw = struct.unpack_from("<i", data, 4)[0]
            self._cmd_speed_dps = raw / 100.0
            self._goto_deg = None
            self._active = abs(self._cmd_speed_dps) >= 1e-6
            # 回包立刻带目标速，不等物理 tick：驱动 set_speed 后同步 get_state
            # 就该看到速度（等价性测试 send 完立即断言，不 sleep）。
            self.velocity_dps = self._cmd_speed_dps if self._active else 0.0
            out.append(self.status_frame(_XXJ_CTRL_SPEED))
            return out

        if cmd == _XXJ_CTRL_ABS_POS and len(data) >= 8:
            max_speed = struct.unpack_from("<H", data, 2)[0]
            angle_raw = struct.unpack_from("<i", data, 4)[0]
            self._goto_deg = angle_raw / 100.0
            self._goto_max_dps = (
                float(max_speed) if max_speed > 0 else XXJ_GOTO_FALLBACK_DPS
            )
            self._cmd_speed_dps = 0.0
            self._active = True
            out.append(self.status_frame(_XXJ_CTRL_ABS_POS))
            return out

        if cmd in (_XXJ_STOP_LOCK, _XXJ_OFF):
            # 0x81 停止保持 / 0x80 关闭输出：都松掉闭环，区别在真机力矩（仿真不建模）
            self._active = False
            self._goto_deg = None
            self._cmd_speed_dps = 0.0
            self.velocity_dps = 0.0
            out.append(self.status_frame(_XXJ_CTRL_QUERY))
            return out

        if cmd == _XXJ_CTRL_QUERY:
            out.append(self.status_frame(_XXJ_CTRL_QUERY))
            return out

        if cmd == _XXJ_QUERY_94:
            out.append((self.rx, pack_xxj_94(self.position_deg)))
            return out

        if cmd == _XXJ_QUERY_92:
            out.append((self.rx, pack_xxj_92(self.position_deg)))
            return out

        if cmd == _XXJ_QUERY_9A:
            out.append((self.rx, pack_xxj_9a(temp=XXJ_TEMP)))
            return out

        # 0x43 写加减速度、0x76 系统复位等：真机没有专用回包，静默成功。
        return out

    def _control_reply(self, cmd: int) -> bytes:
        iq = XXJ_IQ_MOVING_A if self._active and abs(self.velocity_dps) > 1e-3 else 0.0
        return pack_xxj_control(
            cmd,
            temp=XXJ_TEMP,
            iq_a=iq,
            speed_dps=self.velocity_dps,
            angle_deg=self.position_deg,
        )


class DamiaoMotor:
    """一台虚拟达妙电机。

    动力学：未使能时**保持位置**（松力矩但位置不动——真机会自由下垂，仿真不建模
    重力，这样 UI 才能稳定被测）；使能后按速度积分，位置模式限速逼近目标，
    速度模式夹在 ±``p_max`` 软限位内。
    """

    def __init__(
        self,
        motor_id: int,
        mst_id: int,
        p_max: float,
        v_max: float,
        t_max: float,
    ) -> None:
        self.esc_id = int(motor_id)
        self.mst_id = int(mst_id)
        self.p_max = float(p_max)
        self.v_max = float(v_max)
        self.t_max = float(t_max)
        self.vel_id = vel_tx_id(self.esc_id)
        self.pos_vel_id = pos_vel_tx_id(self.esc_id)
        self.position = 0.0
        self.velocity = 0.0
        self.enabled = False
        self.ctrl_mode = DM_CTRL_MODE_INITIAL
        self._cmd_vel = 0.0
        self._lock_pos: Optional[float] = None
        self._goto_vmax = 0.0

    def tick(self, dt: float) -> None:
        if not self.enabled:
            self.velocity = 0.0
            return
        if self._lock_pos is not None:
            err = self._lock_pos - self.position
            vmax = abs(self._goto_vmax) if self._goto_vmax > 1e-9 else 0.0
            if vmax <= 1e-9:
                # 限速 0 = 已到位，只顶住目标角（真机 POS_VEL v=0 就是保持）
                self.position = self._lock_pos
                self.velocity = 0.0
                return
            max_step = vmax * dt
            if abs(err) <= max_step:
                self.position = self._lock_pos
                self.velocity = 0.0
            else:
                self.position += math.copysign(max_step, err)
                self.velocity = math.copysign(vmax, err)
            return
        self.velocity = self._cmd_vel
        self.position += self.velocity * dt
        # 软限位：越界即夹住并松掉速度目标，避免仿真跑出 p_max 后反馈被夹成假值
        if self.position > self.p_max:
            self.position = self.p_max
            self.velocity = 0.0
            self._cmd_vel = 0.0
        elif self.position < -self.p_max:
            self.position = -self.p_max
            self.velocity = 0.0
            self._cmd_vel = 0.0

    def feedback_frame(self) -> tuple[int, bytes]:
        """主动上报帧 ``(mst_id, data)``：仲裁 ID 用**当前** mst_id。"""
        status = 0x1 if self.enabled else 0x0
        torque = (
            DM_TORQUE_MOVING_NM if self.enabled and abs(self.velocity) > 1e-4 else 0.0
        )
        data = pack_damiao_feedback(
            esc_id=self.esc_id,
            status=status,
            position=self.position,
            velocity=self.velocity,
            torque=torque,
            p_max=self.p_max,
            v_max=self.v_max,
            t_max=self.t_max,
        )
        return (self.mst_id, data)

    def handle(self, arb_id: int, data: bytes) -> list[tuple[int, bytes]]:
        """处理一帧。**分派顺序敏感**（spec-bus §10.3）：寄存器 → 系统命令 →
        速度 → 位置速度 → MIT。"""
        out: list[tuple[int, bytes]] = []
        if arb_id == REG_CMD_ARB:
            reply = self._handle_register(data)
            if reply is not None:
                out.append(reply)
            return out

        # 使能 / 失能 / 清故障：驱动会把同一份 FC/FD/FB 双发到 ESC 与模式 ID，
        # 三个 arb 都要认，否则"点了使能没反应"。
        if len(data) == 8 and data[:7] == b"\xFF" * 7:
            cmd = data[7]
            if cmd == _DM_ENABLE:
                self.enabled = True
                out.append(self.feedback_frame())
                return out
            if cmd == _DM_DISABLE:
                self.enabled = False
                self._cmd_vel = 0.0
                self._lock_pos = None
                self._goto_vmax = 0.0
                self.velocity = 0.0
                out.append(self.feedback_frame())
                return out
            if cmd == _DM_CLEAR_FAULT:
                # 清故障不改使能/模式，只回一帧反馈（真机行为）
                out.append(self.feedback_frame())
                return out

        if arb_id == self.vel_id and len(data) >= 4:
            self._cmd_vel = struct.unpack_from("<f", data, 0)[0]
            self._lock_pos = None
            self._goto_vmax = 0.0
            self.ctrl_mode = 3  # VEL
            if self.enabled:
                self.velocity = self._cmd_vel
            out.append(self.feedback_frame())
            return out

        if arb_id == self.pos_vel_id and len(data) >= 8:
            p_des, v_des = struct.unpack_from("<ff", data, 0)
            self._lock_pos = float(p_des)
            self._goto_vmax = abs(float(v_des))
            self._cmd_vel = 0.0
            self.ctrl_mode = 2  # POS_VEL
            out.append(self.feedback_frame())
            return out

        # MIT 控制帧（仲裁 = ESC）：仿真不实现位域解码，只在反馈里回当前状态。
        # 真机 MIT 会按 pos/vel/kp/kd 闭环，这里"收到即回"足够让驱动判在线。
        if arb_id == self.esc_id and len(data) == 8:
            out.append(self.feedback_frame())
        return out

    def _handle_register(self, data: bytes) -> Optional[tuple[int, bytes]]:
        """0x7FF 寄存器读 / 写 / 保存。按**当前** esc_id 过滤寻址回显。"""
        if data is None or len(data) < 4:
            return None
        esc = data[0] | (data[1] << 8)
        if esc != self.esc_id:
            return None
        op = data[2]
        rid = data[3]
        if op == _DM_REG_READ:
            return (self.mst_id, pack_damiao_reg_reply(self.esc_id, rid, self._reg_value(rid)))
        if op == _DM_REG_WRITE and len(data) >= 8:
            value = struct.unpack_from("<I", data, 4)[0]
            self._write_reg(rid, value)
            return (self.mst_id, pack_damiao_reg_reply(self.esc_id, rid, value))
        if op == _DM_REG_STORE:
            # Save：真机回 0xAA ACK；仿真不回（第一代行为）。ID 向导不依赖该 ACK，
            # 它靠复位后再读回校验；少回一帧也避免了未登记 ACK 被当反馈解析。
            return None
        return None

    def _reg_value(self, rid: int) -> int:
        if rid == RID_MST_ID:
            return self.mst_id
        if rid == RID_ESC_ID:
            return self.esc_id
        if rid == RID_CTRL_MODE:
            return self.ctrl_mode
        return 0

    def _write_reg(self, rid: int, value: int) -> None:
        if rid == RID_MST_ID:
            self.mst_id = int(value) & 0x7FF
        elif rid == RID_ESC_ID:
            # 改 ESC 后命令口立刻生效（写 0x55 立即改 RAM），驱动/向导随后用新 ID
            self.esc_id = int(value) & 0x7FF
            self.vel_id = vel_tx_id(self.esc_id)
            self.pos_vel_id = pos_vel_tx_id(self.esc_id)
        elif rid == RID_CTRL_MODE:
            self.ctrl_mode = int(value)
