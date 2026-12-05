"""鑫械技（XinXieJi / YF 系列）CAN 协议：**纯函数**组帧与解析。

权威来源
--------
``reference/电机协议/鑫械技伺服电机控制协议V3.8.pdf``（下称 PDF；仓库原始路径是
``电机文档/鑫械技伺服电机控制协议V3.8(1)(1).pdf``，迁移时抄了一份进 ``reference/``，
见 ``reference/README.md`` 的路径对照表）。每个函数都注明 PDF 章节与通讯示例，
字节**逐字节对照手册**，禁止臆造。

分层
----
本模块只做字节编解码：**不碰总线、不碰 GUI、不持有任何状态**。
「什么时候该发哪一帧」属于状态机，在 :mod:`wormcontrol.drivers.xinxieji`；
那里把本模块的名字原样 re-export，旧导入路径 ``wormcontrol.drivers.xinxieji`` 不受影响。

单位
----
对外一律 **度（°）/ 度每秒（dps）**：协议里速度是 0.01 dps/LSB、角度是 0.01°/LSB。
跨单位换算统一走 :mod:`wormcontrol.core.units`（本模块只在夹取限速时用到 ``clamp``），
不要在别处再写 ``* 180 / math.pi`` 这种魔数。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional

from wormcontrol.core.units import clamp

# DLC 固定 8（PDF §1.1.2 报文格式：标准帧，8 字节数据域）
_DLC = 8

# PDF「CANID设置指令（0x79）」：仲裁 ID 用 0x300（广播，总线上所有设备都会收）。
# 注意：0x300 是**广播**，改 ID 时总线上只准有一台目标电机。
CAN_ID_CFG_ARB = 0x300

# PDF §2.14 System_errorState 状态表1（0x9A 回复的 DATA[6..7] 位图）
_ERROR_BITS: tuple[tuple[int, str], ...] = (
    (0x0002, "电机堵转"),
    (0x0004, "低压"),
    (0x0008, "过压"),
    (0x0010, "相电流过流"),
    (0x0040, "功率超限"),
    (0x0080, "标定参数写入错误"),
    (0x0100, "超速"),
    (0x1000, "电机温度过温"),
    (0x2000, "编码器校准错误"),
)


@dataclass(frozen=True)
class ControlReply:
    """0xA2 / 0x9C / 0xA4 控制回复解析结果（三者布局相同）。

    对照 PDF §2.20.3 / §2.15.3 / §2.21.3：temp / iq / speed / angle。
    字段名与顺序被外部代码按属性访问，不要改名或调序。
    """

    cmd: int
    temp: int  # ℃，1℃/LSB（int8）
    iq: float  # A，0.01A/LSB
    speed: int  # dps，1dps/LSB
    angle: int  # deg，1degree/LSB（粗角度；界面位置用 0x92）


@dataclass(frozen=True)
class Status9A:
    """0x9A 回复解析结果：温度、抱闸、电压、错误标志。

    对照 PDF §2.14.3。
    """

    cmd: int
    temp: int  # ℃，1℃/LSB（int8）
    brake_release: int  # 1=抱闸释放，0=抱闸锁死
    voltage: float  # V，0.1V/LSB
    error_state: int  # uint16 原始位图
    errors: tuple[str, ...]  # 可读错误名列表

    def errors_text(self) -> str:
        """错误位拼成可读字符串；无错误返回空串。"""
        return "；".join(self.errors)


def tx_id(motor_id: int) -> int:
    """主机→电机 CAN 标识符：``0x140 + ID``。

    PDF §1.1.2 报文格式：「单电机指令发送：0x140 + ID(1~32)」。
    """
    return 0x140 + motor_id


def rx_id(motor_id: int) -> int:
    """电机→主机 CAN 标识符：``0x240 + ID``。

    PDF §1.1.2 报文格式：「回复：0x240 + ID(1~32)」。
    """
    return 0x240 + motor_id


def _pad_cmd(cmd: int) -> bytes:
    """命令字节 + 7 个 NULL(0x00)，总长 DLC=8。"""
    return bytes([cmd & 0xFF]) + bytes(7)


def build_speed(dps: float) -> bytes:
    """速度闭环控制帧（0xA2）。对照 PDF §2.20（约第 41–43 页）。

    - DATA[0]=0xA2，DATA[1..3]=NULL
    - DATA[4..7]=speedControl（int32_t，小端），**0.01 dps/LSB**
    - PDF 例：100 dps → speedControl=10000 → ``10 27 00 00``
    - 单位是**输出轴** dps（YF 使用说明：指令控制=减速后 DPS；官方 Assitant
      「B 区速度指令」写的是电机端，和本帧不是同一套单位）
    - 不校验、不 clamp：超出 int32 由 ``struct`` 抛错（与第一代一致）

    取整用 Python 内建 ``round()``（银行家舍入），不要换成 ``floor(x+0.5)``：
    逐位一致要靠它。
    """
    speed_control = int(round(dps * 100.0))
    return bytes([0xA2, 0x00, 0x00, 0x00]) + struct.pack("<i", speed_control)


def build_write_accel(index: int, accel_dps_s: int) -> bytes:
    """写入加减速度到 RAM+ROM（0x43）。对照 PDF §2.5（约第 15–16 页）。

    - DATA[0]=0x43，DATA[1]=index，DATA[2..3]=NULL
    - DATA[4..7]=Accel（uint32 LE），单位 1 dps/s，**范围 100–60000**
    - index：``0x02``=速度规划加速度，``0x03``=速度规划减速度
    - PDF §2.20 备注：速度环最大加速度由此限制；为 0 时靠电流硬顶

    越界抛 ``ValueError``（消息文本被文档/UI 依赖，不要改）。
    """
    if not (100 <= int(accel_dps_s) <= 60000):
        raise ValueError(f"accel_dps_s 须在 100–60000，收到: {accel_dps_s!r}")
    idx = int(index) & 0xFF
    return bytes([0x43, idx, 0x00, 0x00]) + struct.pack(
        "<I", int(accel_dps_s) & 0xFFFFFFFF
    )


def build_query_runmode() -> bytes:
    """读取系统运行模式（0x70）。

    对照 PDF §3.3：回复 DATA[7]=1 电流 / 2 速度 / 3 位置。
    生产代码从不调用，只保留导出（旧导入面兼容）。
    """
    return _pad_cmd(0x70)


def build_stop_lock() -> bytes:
    """电机停止（保持）命令帧（0x81）。对照 PDF §2.18（约第 38 页）。

    DATA[0]=0x81，其余 NULL：停转并**保持不动**。
    """
    return _pad_cmd(0x81)


def build_off() -> bytes:
    """电机关闭命令帧（0x80）。对照 PDF §2.17（约第 37 页）。

    DATA[0]=0x80，其余 NULL：关闭输出、退出闭环（松力矩）。
    """
    return _pad_cmd(0x80)


def build_query_9c() -> bytes:
    """读取电机状态 2（0x9C）。对照 PDF §2.15（约第 34–35 页）。

    回复与 0xA2 同布局：温度 / 转矩电流 / 转速 / 角度。
    """
    return _pad_cmd(0x9C)


def build_query_9a() -> bytes:
    """读取电机状态 1 和错误标志（0x9A）。对照 PDF §2.14（约第 31–33 页）。"""
    return _pad_cmd(0x9A)


def build_query_94() -> bytes:
    """读取单圈角度（0x94）。对照 PDF §2.13。

    回复 circleAngle：0.01°/LSB，范围 0~35999。
    驱动 ``read_abs_position`` 走这一帧（返回单圈 °）。
    """
    return _pad_cmd(0x94)


def build_query_92() -> bytes:
    """读取多圈角度（0x92）。对照 PDF §2.12。

    回复 motorAngle int32 LE，0.01°/LSB（可正可负、可多圈）。
    界面「位」与录制读姿走这一帧。
    """
    return _pad_cmd(0x92)


def build_abs_position(max_speed_dps: float, angle_deg: float) -> bytes:
    """绝对位置闭环（0xA4）。对照 PDF §2.21。

    - DATA[0]=0xA4，DATA[1]=NULL
    - DATA[2..3]=maxSpeed uint16 LE，1dps/LSB（负值取 0，>65535 夹到 65535）
    - DATA[4..7]=angleControl int32 LE，0.01degree/LSB（**不 clamp**：可负、可 >360）
    - PDF 例：500 dps + 360° → ``A4 00 F4 01 A0 8C 00 00``

    单位是 dps / °：调用方（含达妙轴）必须先自己换算好，本函数不做单位转换。
    """
    # 夹取走 core.units 的 clamp，避免各处手写上下限（行为与第一代逐位一致）
    max_speed = int(clamp(int(round(max_speed_dps)), 0, 0xFFFF))
    angle_control = int(round(angle_deg * 100.0))
    return (
        bytes([0xA4, 0x00])
        + struct.pack("<H", max_speed)
        + struct.pack("<i", angle_control)
    )


def build_brake_release() -> bytes:
    """系统抱闸释放（0x77）。对照 PDF §3.6。

    驱动**从不调用**（本机无抱闸），只被测试与文档引用。
    """
    return _pad_cmd(0x77)


def build_system_reset() -> bytes:
    """系统复位（0x76）。对照 PDF §3.5。

    一级错误需检查并重启后才可能继续；电机收到后复位程序，**不再回包**。
    """
    return _pad_cmd(0x76)


def build_read_can_id() -> bytes:
    """组「读 CAN ID」数据域（纯函数，不发总线）。

    对照 PDF「CANID设置指令（0x79）」发送数据域定义与读示例：
    - 仲裁 ID 用 :data:`CAN_ID_CFG_ARB`（0x300），本函数**只返回 DATA**
    - DATA[0]=0x79，DATA[1]=NULL，DATA[2]=wReadWriteFlag=1（读）
    - DATA[3..6]=NULL，DATA[7]=0（读示例为 0），DLC=8
    """
    return bytes([0x79, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00])


def build_write_can_id(new_id: int) -> bytes:
    """组「写 CAN ID」数据域（纯函数，不发总线）。

    对照 PDF「CANID设置指令（0x79）」写示例（约第 72–73 页）：
    - 仲裁 ID 用 :data:`CAN_ID_CFG_ARB`（0x300），本函数只返回 DATA
    - DATA[0]=0x79，DATA[1]=NULL，DATA[2]=wReadWriteFlag=0（写）
    - DATA[3..6]=NULL，DATA[7]=新 CANID（1–32），DLC=8
    - PDF 写例：设为 2 → ``0x300`` / ``79 00 00 00 00 00 00 02``
    - ``new_id`` 非 1–32 抛 ``ValueError``

    历史坑（探测层必须照做）：电机的写确认帧**和发送帧长得一样**，
    所以等待方只能认**电机那一帧 ACK**；绝不要把「本机 TX 回灌」算成 ACK。
    真机 ``CanBus`` 的 TX 只走日志 listener、**不回灌状态 listener**，
    旧实现硬等「第 2 帧」于真机上永远凑不满 → 写 ID 必然误报失败，
    而电机其实已经改名（状态就此不一致）。
    """
    if not (1 <= new_id <= 32):
        raise ValueError(f"new_id 须为 1–32，收到: {new_id!r}")
    return bytes([0x79, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, int(new_id) & 0xFF])


def parse_read_can_id_reply(data: bytes) -> Optional[int]:
    """解析「读 CAN ID」回复，得到电机 ID（1–32）；非法/短帧返回 None。

    对照 PDF「CANID设置指令（0x79）」回复数据域与读示例：
    - DATA[0]=0x79，DATA[1]=NULL，DATA[2]=wReadWriteFlag=1（读）
    - DATA[3..5]=NULL；DATA[6]=CANID 低字节，DATA[7]=CANID 高字节（uint16 LE）
    - 读示例回复 ``79 00 01 00 00 00 42 02`` → DATA[6..7]=0x0242=0x242

    **关键怪癖**：这里存的是**回复 ID（0x240+ID）**，不是裸 ID；所以
    ``motor_id = raw - 0x240``。短于 DLC=8、命令不符、非读标志、ID 越界 → None。
    """
    if data is None or len(data) < _DLC:
        return None
    if data[0] != 0x79:
        return None
    if data[2] != 1:
        return None
    raw = struct.unpack_from("<H", data, 6)[0]
    motor_id = raw - 0x240
    if not (1 <= motor_id <= 32):
        return None
    return motor_id


def decode_error_flags(error_state: int) -> tuple[str, ...]:
    """把 0x9A errorState 位图解码为可读错误名。

    对照 PDF §2.14 System_errorState 状态表1。
    未列入的置位**不得静默丢弃**：保留为 ``未知错误位=0xXXXX`` 附在末尾。
    """
    known = 0
    names: list[str] = []
    for bit, name in _ERROR_BITS:
        if error_state & bit:
            names.append(name)
            known |= bit
    unknown = error_state & ~known & 0xFFFF
    if unknown:
        names.append(f"未知错误位=0x{unknown:04X}")
    return tuple(names)


def parse_control_reply(data: bytes) -> Optional[ControlReply]:
    """解析 0xA2 / 0x9C / 0xA4 回复（三者布局相同）。

    对照 PDF §2.20.3 / §2.15.3 / §2.21.3：
    - DATA[1] temperature int8，1℃/LSB
    - DATA[2..3] iq int16 LE，0.01A/LSB
    - DATA[4..5] speed int16 LE，1dps/LSB
    - DATA[6..7] degree int16 LE，1degree/LSB（粗角度；界面位置用 0x92）

    长度不足或命令字节不是 0xA2/0x9C/0xA4 时返回 None（**不抛异常**：
    总线上任何一帧都可能被派发到这里）。
    """
    if data is None or len(data) < _DLC:
        return None
    cmd = data[0]
    if cmd not in (0xA2, 0x9C, 0xA4):
        return None
    # DATA[1..7]：int8 temp + int16 iq + int16 speed + int16 angle
    temp, iq_raw, speed, angle = struct.unpack_from("<bhhh", data, 1)
    return ControlReply(
        cmd=cmd,
        temp=temp,
        iq=iq_raw * 0.01,
        speed=speed,
        angle=angle,
    )


def parse_92(data: bytes) -> Optional[float]:
    """解析 0x92 多圈角度回复，返回度（°）；非法帧返回 None。

    对照 PDF §2.12.3 / 通讯示例：
    - DATA[0]=0x92，DATA[1..3]=NULL
    - DATA[4..7]=motorAngle int32 LE，0.01°/LSB（有符号，可多圈）
    - 例：``92 00 00 00 A0 8C 00 00`` → 36000 → 360.00°
    """
    if data is None or len(data) < _DLC:
        return None
    if data[0] != 0x92:
        return None
    raw = struct.unpack_from("<i", data, 4)[0]
    return raw * 0.01


def parse_94(data: bytes) -> Optional[float]:
    """解析 0x94 单圈角度回复，返回度（°）；非法帧返回 None。

    对照 PDF §2.13.3 / 通讯示例：
    - DATA[0]=0x94，DATA[1..5]=NULL
    - DATA[6..7]=circleAngle，uint16 小端，0.01°/LSB，合法约 0~35999
    - 例：``94 00 00 00 00 00 10 27`` → 0x2710=10000 → 100.00°
    协议正文写 int16_t，但范围到 35999，按**无符号**解析。
    """
    if data is None or len(data) < _DLC:
        return None
    if data[0] != 0x94:
        return None
    raw = struct.unpack_from("<H", data, 6)[0]
    if raw > 35999:
        return None
    return raw * 0.01


def parse_9a(data: bytes) -> Optional[Status9A]:
    """解析 0x9A 状态1与错误标志回复；非法帧返回 None。

    对照 PDF §2.14.3：
    - DATA[1] temperature int8（℃）
    - DATA[3] 抱闸释放指令 RlyCtrlRslt（1=释放，0=锁死）
    - DATA[4..5] voltage uint16 LE，0.1V/LSB
    - DATA[6..7] errorState uint16 LE
    """
    if data is None or len(data) < _DLC:
        return None
    if data[0] != 0x9A:
        return None
    temp = struct.unpack_from("<b", data, 1)[0]
    brake_release = data[3]
    voltage_raw, error_state = struct.unpack_from("<HH", data, 4)
    errors = decode_error_flags(error_state)
    return Status9A(
        cmd=0x9A,
        temp=temp,
        brake_release=brake_release,
        voltage=voltage_raw * 0.1,
        error_state=error_state,
        errors=errors,
    )


__all__ = [
    "CAN_ID_CFG_ARB",
    "ControlReply",
    "Status9A",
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
