"""仿真回包组帧：纯函数 + 仿真旋钮常量（无状态、无锁、无 IO）。

为什么单独成模块：``SimCanBus`` 的职责是「总线外观」——listener、线程、锁、
注入时机；「虚拟电机怎么动、回包字节长什么样」是另一件事。拆开后两边都能被
单独阅读与测试，也避免总线类里塞满位运算。

字节布局逐位照搬第一代 ``host/sim_can_bus.py``（见
``host2/docs/refactor-notes/spec-bus.md`` §10.1）：它与
``wormcontrol.drivers.xinxieji`` / ``wormcontrol.drivers.damiao`` 的 ``parse_*`` 互逆。
改这里等于改协议——必须同步改驱动与测试，**不要**顺手"优化"取整方式。
"""

from __future__ import annotations

import struct

# —— 仿真旋钮（默认值与第一代 host/sim_can_bus.py:36-40 逐字一致）——

TICK_HZ = 50.0
"""物理积分频率（第一代注释：贴近默认 ``lock_hz=50``）。

为什么是 50 Hz：仿真步长与 Hub/UI 的周期刷帧同量级，位置积分才不会被界面看成
「两拍之间跳变」；同时它也是达妙 MST 主动反馈的周期（20 ms）。
"""

TICK_DT = 1.0 / TICK_HZ
"""单次 tick 的积分步长（0.02 s），同时是达妙主动反馈周期。"""

XXJ_TEMP = 35
"""鑫械技回包的温度字节（0xA2/0x9C/0xA4 的 DATA[1]、0x9A 的 DATA[1]）。

第一代硬编码 35 ℃：仿真没有热模型，只需给一个正常值，界面不该因为仿真而报过温。
"""

DM_TEMP = 40
"""达妙反馈 D[6]/D[7]（MOS / 转子温度）。与上面同理：正常值，不触发过温故障。"""

XXJ_VOLTAGE_RAW = 240
"""鑫械技 0x9A 的母线电压（0.1 V/LSB）→ 24.0 V。"""

XXJ_IQ_MOVING_A = 0.3
"""运动中回显的转矩电流（A）。刻意非 0：界面要靠 iq 区分「在转」与「松着」。"""

DM_TORQUE_MOVING_NM = 0.2
"""达妙使能且运动时回显的力矩（N·m），理由同上。"""

XXJ_GOTO_FALLBACK_DPS = 50.0
"""0xA4 报文里限速为 0 时的兜底限速（dps）。

第一代缺省值。为什么不直接 0：限速 0 会让「到位」永远不动，用户看到的是死机；
给个保守速度更接近真机（真机不接受 0 速的绝对位置指令）。
"""

DM_CTRL_MODE_INITIAL = 3
"""达妙 RID10（控制模式）初值 = VEL(3)：上电默认速度模式，与真机默认一致。"""


def clamp_i16(value: float) -> int:
    """四舍五入后夹到 int16。

    协议里速度/角度是 int16 定点；真实电机不会因为超范围回复奇怪值，
    仿真必须自己夹住，否则 ``struct.pack("<h")`` 直接抛错把 tick 线程打挂。
    """
    raw = int(round(value))
    if raw > 32767:
        return 32767
    if raw < -32768:
        return -32768
    return raw


def float_to_uint(x: float, x_min: float, x_max: float, bits: int) -> int:
    """线性浮点 → 定点无符号（达妙 MIT 位域编码，``uint_to_float`` 的逆过程）。

    分母必须是 ``2^bits - 1``（见 spec-drivers §3.3.11 红线），不是 ``2^bits``：
    ``u=0`` 映射 ``x_min``、``u=max_u`` 映射 ``x_max``。用错分母会让反馈角度
    有恒定偏差，位置控制就会一直差一点。
    """
    span = float(x_max) - float(x_min)
    if span <= 0:
        return 0
    max_u = (1 << bits) - 1
    raw = int(round((float(x) - float(x_min)) / span * max_u))
    return max(0, min(max_u, raw))


def pack_xxj_control(
    cmd: int,
    *,
    temp: int,
    iq_a: float,
    speed_dps: float,
    angle_deg: float,
) -> bytes:
    """鑫械技 0xA2/0x9C/0xA4 同布局回包（``parse_control_reply`` 的逆）。

    布局：``[cmd] + int8(temp) + int16(iq*100) + int16(speed) + int16(angle)``。
    ``iq`` 单位 0.01 A、``speed`` 单位 dps、``angle`` 单位 0.01°（int16 会被夹）。
    """
    return bytes([cmd & 0xFF]) + struct.pack(
        "<bhhh",
        int(temp),
        clamp_i16(iq_a * 100.0),
        clamp_i16(speed_dps),
        clamp_i16(angle_deg),
    )


def pack_xxj_94(position_deg: float) -> bytes:
    """鑫械技 0x94 单圈角度回包：uint16，0.01°/LSB，范围 0~35999。

    坑（第一代保留的 quirk）：小数接近 360° 时 ``round`` 会进位到 36000，
    ``% 36000`` 后变成 0 —— 这就是真机的「过零回绕」，不是 bug，别"修"它。
    """
    circle = int(round((position_deg % 360.0) * 100.0)) % 36000
    if circle < 0:
        circle += 36000
    return bytes([0x94, 0, 0, 0, 0, 0]) + struct.pack("<H", circle)


def pack_xxj_92(position_deg: float) -> bytes:
    """鑫械技 0x92 多圈角度回包：int32，0.01°/LSB，可负、可 >360。

    坑（第一代保留的 quirk）：``struct.pack("<i")`` 在
    ``|position_deg| > 21_474_836`` 时抛 ``struct.error``——真机同样发不出这个值。
    """
    raw = int(round(position_deg * 100.0))
    return bytes([0x92, 0, 0, 0]) + struct.pack("<i", raw)


def pack_xxj_9a(*, temp: int) -> bytes:
    """鑫械技 0x9A 状态1 回包：温度 / 抱闸 / 电压 / 错误位。

    ``DATA[1]=temp``、``DATA[3]=brake``（本机无抱闸 → 恒 0）、
    ``DATA[4..5]=电压 0.1V``、``DATA[6..7]=errorState``（0 = 无错）。
    """
    return (
        bytes([0x9A, int(temp) & 0xFF, 0x00, 0x00])
        + struct.pack("<HH", XXJ_VOLTAGE_RAW, 0)
    )


def pack_xxj_read_id_reply(motor_id: int) -> bytes:
    """鑫械技 0x300 读 CAN ID 回包：DATA[6..7] = 0x240 + id（uint16 LE）。

    注意存的是**回复 CAN ID**而不是裸 ID —— ``parse_read_can_id_reply`` 会减 0x240，
    这里写成裸 ID 会让 ID 向导读出 0 或越界，判成读取失败。
    """
    raw = 0x240 + int(motor_id)
    return bytes([0x79, 0x00, 0x01, 0x00, 0x00, 0x00]) + struct.pack("<H", raw)


def pack_damiao_feedback(
    *,
    esc_id: int,
    status: int,
    position: float,
    velocity: float,
    torque: float,
    p_max: float,
    v_max: float,
    t_max: float,
) -> bytes:
    """达妙反馈帧（``parse_feedback`` 的逆）：pos 16bit、vel 12bit、torq 12bit。

    ``D[0]`` 高 4bit = status（0x0 失能 / 0x1 使能），低 4bit = 控制器 ID；
    ``D[6]/D[7]`` = MOS / 转子温度。量程 ``p_max/v_max/t_max`` 来自轴表，
    与驱动解码用同一组数，否则位置会成比例地偏。
    """
    pos_u = float_to_uint(position, -p_max, p_max, 16)
    vel_u = float_to_uint(velocity, -v_max, v_max, 12)
    torq_u = float_to_uint(torque, -t_max, t_max, 12)
    d0 = ((int(status) & 0xF) << 4) | (int(esc_id) & 0x0F)
    d1 = (pos_u >> 8) & 0xFF
    d2 = pos_u & 0xFF
    d3 = (vel_u >> 4) & 0xFF
    d4 = ((vel_u & 0xF) << 4) | ((torq_u >> 8) & 0xF)
    d5 = torq_u & 0xFF
    return bytes([d0, d1, d2, d3, d4, d5, DM_TEMP, DM_TEMP])


def pack_damiao_reg_reply(esc_id: int, rid: int, value_u32: int) -> bytes:
    """达妙寄存器回包：``[esc_lo, esc_hi, 0x33, rid] + uint32 LE``。

    为什么写寄存器（0x55）与保存（0xAA）也用 ``0x33`` 回（与真机回显请求命令字节
    的做法不同，第一代如此）：``0x33`` 会被驱动的 ``parse_register_reply`` 静态
    兜底拦住，绝不会掉进 MIT 反馈解析器；若回 ``0x55/0xAA``，未登记的回包
    （ID 向导直接 ``bus.send``、不经过驱动 ``_send``）会被解成假角度/假力矩写坏
    ``MotorState.position``（spec-drivers §3.5 的硬坑）。仿真选择"绝不作恶"。
    """
    return bytes(
        [
            int(esc_id) & 0xFF,
            (int(esc_id) >> 8) & 0xFF,
            0x33,
            int(rid) & 0xFF,
        ]
    ) + struct.pack("<I", int(value_u32) & 0xFFFFFFFF)
