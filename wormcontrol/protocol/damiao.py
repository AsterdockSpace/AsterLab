"""达妙（Damiao DM-J4310 族）CAN 协议：**纯函数**组帧与解析。

权威来源
--------
``docs/protocol/damiao-notes.md``（摘自手册 A/B/C/D，下文 § 引用均指该文件），
含来源 URL 与全部字节表。**禁止臆造手册之外的字节**（notes §8）。

分层
----
本模块只做字节编解码：**不碰总线、不碰 GUI、不持有任何状态**。
「什么时候该发哪一帧」属于状态机，在 :mod:`wormcontrol.drivers.damiao`；
那里把本模块的名字原样 re-export，旧导入路径仍可用。

单位
----
对外一律 **弧度（rad）/ 弧度每秒（rad/s）**；协议里 VEL / POS_VEL 直接是 float32
小端，**不需要任何单位换算**（这也是本模块不 import units 的原因）。
MIT 反馈的定点映射只在 ``parse_feedback`` 里按 config 的 ``p_max/v_max/t_max`` 做。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional

# 标准 CAN 一帧 8 字节（notes §2：STD，DLC=8）
_DLC = 8

# 反馈状态码 D[0] 高 4 bit（notes §5.2）
_STATUS_NAMES: dict[int, str] = {
    0x0: "DISABLED",
    0x1: "ENABLED",
    0x8: "OVER_VOLTAGE",
    0x9: "UNDER_VOLTAGE",
    0xA: "OVER_CURRENT",
    0xB: "MOS_OVER_TEMP",
    0xC: "ROTOR_OVER_TEMP",
    0xD: "LOST_COMM",
    0xE: "OVERLOAD",
}


@dataclass(frozen=True)
class Feedback:
    """MST_ID 反馈帧解析结果（notes §5：状态、位置、速度、力矩、温度）。"""

    status: int  # D[0]>>4，见 §5.2
    status_name: str
    id_nibble: int  # D[0]&0x0F
    position: float  # rad，§6 线性反解，量程 ±p_max
    velocity: float  # rad/s，±v_max
    torque: float  # N·m，±t_max
    t_mos: int  # ℃，D[6]
    t_rotor: int  # ℃，D[7]
    errors: tuple[str, ...]  # 故障码时放 status_name；正常空元组


def vel_tx_id(esc_id: int) -> int:
    """VEL 模式发送仲裁 ID：``0x200 + ESC_ID``（notes §3 / §8）。例：J6 → 0x206。"""
    return 0x200 + esc_id


def pos_vel_tx_id(esc_id: int) -> int:
    """POS_VEL 模式发送仲裁 ID：``0x100 + ESC_ID``（notes §3 / §8）。例 J6 → 0x106。

    锁定与位置到位周期发此 ID。
    """
    return 0x100 + esc_id


def mst_id_from_feedback_arb(arb_id: int) -> int:
    """从反馈帧仲裁 ID 得到 MST_ID（即寄存器 RID7 的值）。

    对照 notes §5 / §8：反馈帧仲裁 ID **就是** ``MST_ID``。本函数是恒等映射，
    只做语义标注，方便探测层调用。

    探测层红线（M15）：必须先**实际听到**反馈帧，才把该帧的 ``arb_id`` 当 mst。
    超时/没听到 → 探测失败；**禁止**把「没收到」当成 ``mst=0``（手册默认值写 0，
    但 0 不是「读成功」的哨兵）。
    """
    return int(arb_id)


# 寄存器读/写/保存请求的仲裁 ID（手册 Read/Write parameters；notes §1 来源 B）
REG_CMD_ARB = 0x7FF
# 寄存器 RID：7=MST_ID，8=ESC_ID，10=CTRL_MODE（notes §9 / cmjang DM_variable）
RID_MST_ID = 7
RID_ESC_ID = 8
RID_CTRL_MODE = 10
# CTRL_MODE 取值（cmjang Control_Type / jia-xie ensure_control_mode）
CTRL_MODE_MIT = 1
CTRL_MODE_POS_VEL = 2
CTRL_MODE_VEL = 3


def build_read_register(esc_id: int, rid: int) -> tuple[int, bytes]:
    """组「读寄存器」帧：仲裁 ID ``0x7FF`` + 8 字节数据（纯函数，不发总线）。

    对照 notes §1 来源 B（Read parameters）与来源 C（Register Reply）。
    布局（STD，DLC=8）：
    - 仲裁 ID = ``0x7FF``（:data:`REG_CMD_ARB`）
    - D[0]=CANID_L = ``esc_id & 0xFF``，D[1]=CANID_H = ``(esc_id >> 8) & 0xFF``
    - D[2]=``0x33``（读参数命令），D[3]=RID（例：7=MST_ID，8=ESC_ID）
    - D[4..7]=0（读时不关心）

    返回 ``(0x7FF, data)`` 供上层 ``bus.send``；本函数**不猜读成功**。

    TX 合并警告：``0x7FF`` 的待发帧在 CanBus 里按**前两字节**（ESC 低/高）分槽，
    同一 ESC 的连续寄存器帧会互相顶掉。写 MST / 写 ESC / 保存之间必须先
    ``bus.flush_tx()`` 排空再发（见 :func:`build_write_register`）。
    """
    esc = int(esc_id)
    r = int(rid)
    if not 0 <= r <= 0xFF:
        raise ValueError(f"rid out of byte range: {rid!r}")
    data = bytes(
        [
            esc & 0xFF,
            (esc >> 8) & 0xFF,
            0x33,
            r,
            0x00,
            0x00,
            0x00,
            0x00,
        ]
    )
    return (REG_CMD_ARB, data)


def parse_register_reply(data: bytes) -> Optional[tuple[int, int]]:
    """解析「读寄存器」回复，得到 ``(rid, value_u32)``；非法/短帧返回 None。

    对照 notes §1 来源 B/C 与 jia-xie Register Reply。
    布局（STD，DLC=8；仲裁 ID 为 MST_ID，本函数只看数据域）：
    - D[0]=CANID_L，D[1]=CANID_H（回显被寻址的 ESC/CAN ID）
    - D[2]=``0x33``（读参数回复）；**非 0x33 → None**
    - D[3]=RID
    - D[4..7]=寄存器值，**uint32 小端**（LSB=D4，MSB=D7）

    长度判据是 ``!= 8``（精确相等），与鑫械技各 parser 的 ``< 8`` 不同。

    这个方法同时是驱动层的**静态兜底**：任何 ``len==8 且 D[2]==0x33`` 的帧都不可能
    是 MIT 反馈（见 :mod:`wormcontrol.drivers.damiao` 的寄存器登记机制），所以回包晚到、
    或没登记过时也不会被解析成 ≈±p_max 的假角度。

    写 ID / 保存后的读回校验：必须再发 :func:`build_read_register` 并用本函数解析，
    读回值与目标一致才算成功；禁止把写帧 ACK 或超时当成读成功（notes §9.4）。
    """
    if data is None or len(data) != _DLC:
        return None
    if data[2] != 0x33:
        return None
    rid = int(data[3])
    value = struct.unpack_from("<I", data, 4)[0]
    return (rid, value)


def build_write_register(esc_id: int, rid: int, value_u32: int) -> tuple[int, bytes]:
    """组「写寄存器」帧：仲裁 ID ``0x7FF`` + 8 字节（纯函数，不发总线）。

    对照 notes §9.2（写寄存器 ``D[2]=0x55``）与来源 B/C。
    布局（STD，DLC=8）：
    - 仲裁 ID = ``0x7FF``（:data:`REG_CMD_ARB`）
    - D[0]=CANID_L，D[1]=CANID_H（**当前** ESC_ID，用来寻址）
    - D[2]=``0x55``（写参数），D[3]=RID，D[4..7]=``value_u32`` 小端
    - 例：写 ESC=6（RID8）→ ``06 00 55 08 06 00 00 00``

    校验顺序与消息被文档/UI 依赖，不要改（都抛 ``ValueError``）：
    1. ``rid`` 不在 ``0..0xFF``；
    2. ``value_u32`` 不在 ``0..0xFFFFFFFF``；
    3. ``rid in (RID_MST_ID, RID_ESC_ID)`` 时值须在 ``0..0x7FF``（notes §9.1）。

    **TX 合并坑（真机事故）**：写 MST、写 ESC、保存三条帧的仲裁 ID 都是 ``0x7FF``、
    前两字节又都是同一个 ESC，连着发会被 CanBus 当成「同一槽位的旧帧」顶掉一条
    （实测：写 MST 被写 ESC 顶掉）。上层必须在每条之间 ``bus.flush_tx()`` 排空再发，
    否则读回不一致 → 向导误报「写后读回不一致」，而电机其实只改了一半。

    写后须 :func:`build_store_params` 落闪存，再 :func:`build_read_register` 读回校验。
    """
    esc = int(esc_id)
    r = int(rid)
    v = int(value_u32)
    if not 0 <= r <= 0xFF:
        raise ValueError(f"rid out of byte range: {rid!r}")
    if not 0 <= v <= 0xFFFFFFFF:
        raise ValueError(f"value_u32 out of uint32 range: {value_u32!r}")
    # RID7/8（MST/ESC）：手册范围 [0, 0x7FF]（notes §9.1）
    if r in (RID_MST_ID, RID_ESC_ID) and not 0 <= v <= 0x7FF:
        raise ValueError(f"RID{r} value must be in [0, 0x7FF], got: {value_u32!r}")
    data = bytes(
        [
            esc & 0xFF,
            (esc >> 8) & 0xFF,
            0x55,
            r,
        ]
    ) + struct.pack("<I", v)
    return (REG_CMD_ARB, data)


def build_store_params(esc_id: int) -> tuple[int, bytes]:
    """组「保存参数」帧：仲裁 ID ``0x7FF``，``D[2]=0xAA``（纯函数，不发总线）。

    对照 notes §9.3（保存 ``D[2]=0xAA``，``D[3]=0x01``）与来源 B/C/D。
    布局：``[CANID_L, CANID_H, 0xAA, 0x01, 0, 0, 0, 0]``；``esc_id=6`` →
    ``06 00 AA 01 00 00 00 00``。

    手册约束：仅**失能**态 Save 有效；一次保存写全部可保存参数；写闪存约 ≤30 ms
    （寿命约 10000 次，勿频繁 Save）；改 RID7/8 后必须 Save，否则断电丢。
    与写寄存器同理：Save 前后也要 ``flush_tx``，且 Save 后仍须读回校验。
    """
    esc = int(esc_id)
    data = bytes(
        [
            esc & 0xFF,
            (esc >> 8) & 0xFF,
            0xAA,
            0x01,
            0x00,
            0x00,
            0x00,
            0x00,
        ]
    )
    return (REG_CMD_ARB, data)


def build_enable() -> bytes:
    """使能载荷：7×0xFF + ``0xFC``（DLC=8）。对照 notes §4 / §8。

    仲裁 ID：新固件参考实现发到 **ESC_ID**（jia-xie / cmjang）；手册亦写「跟当前
    控制模式的帧 ID」。驱动层**双发**（ESC_ID + 模式 ID）以兼容。
    本函数只组数据字节。
    """
    return bytes([0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFC])


def build_disable() -> bytes:
    """失能载荷：7×0xFF + ``0xFD``（DLC=8）。对照 notes §4 / §7 / §8。

    失能会松力矩、重力可下落——**失能 ≠ 锁定**。
    """
    return bytes([0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFD])


def build_clear_fault() -> bytes:
    """清故障载荷：7×0xFF + ``0xFB``（DLC=8）。对照 notes §4 / §8（Clear Faults）。

    仲裁 ID 跟当前模式；清完后通常需再使能才能控。
    """
    return bytes([0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFB])


def build_velocity(rad_s: float) -> bytes:
    """VEL 速度载荷：float32 LE(v_des) + 4×0x00（notes §3 / §8）。

    单位 rad/s；发送时仲裁 ID 用 :func:`vel_tx_id`。例：1.0 → ``00 00 80 3F 00×4``。
    """
    return struct.pack("<f", rad_s) + b"\x00\x00\x00\x00"


def build_pos_vel(p_rad: float, v_rad_s: float) -> bytes:
    """POS_VEL 位置速度载荷：float32 LE(p_des) + float32 LE(v_des)。

    对照 notes §3 / §7 / §8。单位 rad / rad/s。
    锁定：``p_rad``=当前反馈位置、``v_rad_s=0``，周期发送；
    仲裁 ID 用 :func:`pos_vel_tx_id`。
    """
    return struct.pack("<ff", p_rad, v_rad_s)


def uint_to_float(u: int, x_min: float, x_max: float, bits: int) -> float:
    """定点无符号 → 浮点线性反解（notes §6 / 来源 C）。

    ``x = x_min + u/(2^N-1) * (x_max - x_min)``。
    注意分母是 ``2^N - 1``（65535 / 4095），**不是** ``2^N``：
    ``u=0`` 精确映射到 ``x_min``，``u=2^N-1`` 精确映射到 ``x_max``。
    """
    span = x_max - x_min
    return x_min + (float(u) / float((1 << bits) - 1)) * span


def parse_feedback(
    data: bytes,
    p_max: float,
    v_max: float,
    t_max: float,
) -> Optional[Feedback]:
    """解析 MST_ID 反馈帧（DLC=8，notes §5 字节布局 + §6 量程映射）。

    位域（与 jia-xie ``decode_sensor_feedback`` 一致）：

    ========  ==========================================
    D[0]      低 4bit 控制器 ID；高 4bit ``status``
    D[1]/D[2] ``POS[15:8]`` / ``POS[7:0]``
    D[3]      ``VEL[11:4]``
    D[4]      高半 ``VEL[3:0]`` ｜ 低半 ``T[11:8]``
    D[5]      ``T[7:0]``
    D[6]/D[7] ``T_MOS`` / ``T_Rotor``（℃）
    ========  ==========================================

    量程红线（notes §6）：``p_max/v_max/t_max`` 必须来自 config（或手册/实机寄存器），
    **禁止在驱动里写死未核对的数**（参考：4310 → 12.5/30/10；4310P → 12.5/50/10）。
    映射只用于**反馈解码**；POS_VEL/VEL 控制量本身是 float32，不经定点映射。

    非法长度（``!= 8``）或 ``data is None`` → None。
    """
    if data is None or len(data) != _DLC:
        return None

    status = data[0] >> 4
    id_nibble = data[0] & 0x0F
    pos_u = (data[1] << 8) | data[2]
    vel_u = (data[3] << 4) | (data[4] >> 4)
    torq_u = ((data[4] & 0x0F) << 8) | data[5]
    t_mos = data[6]
    t_rotor = data[7]

    position = uint_to_float(pos_u, -p_max, p_max, 16)
    velocity = uint_to_float(vel_u, -v_max, v_max, 12)
    torque = uint_to_float(torq_u, -t_max, t_max, 12)

    status_name = _STATUS_NAMES.get(status, f"UNKNOWN_0x{status:X}")
    # 0x0/0x1 为正常运行态；≥0x8 为故障（§5.2）。未知 status 保留原文，不静默丢弃。
    errors: tuple[str, ...] = ()
    if status >= 0x8:
        errors = (status_name,)

    return Feedback(
        status=status,
        status_name=status_name,
        id_nibble=id_nibble,
        position=position,
        velocity=velocity,
        torque=torque,
        t_mos=t_mos,
        t_rotor=t_rotor,
        errors=errors,
    )


__all__ = [
    "CTRL_MODE_MIT",
    "CTRL_MODE_POS_VEL",
    "CTRL_MODE_VEL",
    "REG_CMD_ARB",
    "RID_CTRL_MODE",
    "RID_ESC_ID",
    "RID_MST_ID",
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
