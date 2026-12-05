"""虚拟车队：一台仿真总线上的全部虚拟电机（建表 / 路由 / 推进 / 种子帧）。

为什么集中在一个类：路由需要跨电机查表（鑫械技按 ``tx_id``，达妙按
``esc/vel/pos_vel/0x7FF``），这些映射只有一处持有才不会出现
「两个模块各存一份、电机改名后不同步」。总线外观（listener / 线程 / 锁）
则留在 :mod:`wormcontrol.sim.bus`，它对本类只有四个动作：build/route/tick/seed。

行为基准：第一代 ``host/sim_can_bus.py`` 的 ``SimCanBus._build_motors`` /
``_route`` / ``_physics_tick`` / ``_seed_initial_feedback`` / ``_handle_xxj_id_cfg``
（``host2/docs/refactor-notes/spec-bus.md`` §10.4）。
"""

from __future__ import annotations

from collections.abc import Sequence

from wormcontrol.drivers.damiao import REG_CMD_ARB
from wormcontrol.drivers.xinxieji import CAN_ID_CFG_ARB
from wormcontrol.models import AxisConfig

from .frames import pack_xxj_read_id_reply
from .motors import DamiaoMotor, XinXieJiMotor

_XXJ_READ_ID_FLAG = 1
_XXJ_WRITE_ID_FLAG = 0
_XXJ_QUERY_STATUS = 0x9C


class VirtualFleet:
    """按轴表建虚拟电机，并把总线上的 TX 帧路由成 RX 回包。"""

    def __init__(self) -> None:
        self._xxj: dict[int, XinXieJiMotor] = {}  # tx_id → 电机
        self._xxj_by_id: dict[int, XinXieJiMotor] = {}  # motor_id → 电机（0x300 读写用）
        self._dm: list[DamiaoMotor] = []  # 按轴表顺序，路由/上报都按这个顺序

    def build(self, axes: Sequence[AxisConfig]) -> None:
        """按轴表（重新）建电机；**全建成功才替换**，失败时旧表保持不变。

        半张轴表比空表更糟：缺的轴会静默离线，界面显示"连上了"但少几个轴动，
        很难查。所以先在局部容器里建完再一次性换掉。
        """
        xxj: dict[int, XinXieJiMotor] = {}
        xxj_by_id: dict[int, XinXieJiMotor] = {}
        dm: list[DamiaoMotor] = []
        for axis in axes:
            if axis.is_xinxieji:
                motor = XinXieJiMotor(axis.motor_id)
                xxj[motor.tx] = motor
                xxj_by_id[motor.motor_id] = motor
                continue
            if (
                axis.mst_id is None
                or axis.p_max is None
                or axis.v_max is None
                or axis.t_max is None
            ):
                # 达妙的反馈解码依赖这四个量程，缺一个就没法生成真实字节：
                # 早失败并说清是哪根轴，比默默回 0 位置好（后者会骗过 UI）。
                raise ValueError(f"仿真达妙轴 {axis.name} 缺少 mst_id/p_max/v_max/t_max")
            dm.append(
                DamiaoMotor(
                    axis.motor_id,
                    axis.mst_id,
                    axis.p_max,
                    axis.v_max,
                    axis.t_max,
                )
            )
        self._xxj = xxj
        self._xxj_by_id = xxj_by_id
        self._dm = dm

    def clear(self) -> None:
        self._xxj = {}
        self._xxj_by_id = {}
        self._dm = []

    def route(self, arb_id: int, data: bytes) -> list[tuple[int, bytes]]:
        """把一帧 TX 变成 0..n 帧 RX。

        返回顺序 = 先 0x300 ID 配置回包，再鑫械技，最后按轴顺序的达妙——
        固定顺序让多轴场景下的回包顺序可预期（日志/测试对比更容易）。
        """
        replies: list[tuple[int, bytes]] = []
        if arb_id == CAN_ID_CFG_ARB:
            replies.extend(self._handle_xxj_id_cfg(data))
        xxj = self._xxj.get(int(arb_id))
        if xxj is not None:
            replies.extend(xxj.handle(data))
        for dm in self._dm:
            # 达妙可能听 ESC / VEL / POS_VEL / 0x7FF 四种仲裁 ID
            if arb_id in (dm.esc_id, dm.vel_id, dm.pos_vel_id, REG_CMD_ARB):
                replies.extend(dm.handle(int(arb_id), data))
        return replies

    def tick(self, dt: float) -> list[tuple[int, bytes]]:
        """推进 dt 秒物理，返回需要主动上报的帧。

        只有达妙周期上报 MST（真机行为）：鑫械技是纯应答式，不主动吐帧，
        否则总线上会凭空多出没人要的流量，掩盖真实探活逻辑的 bug。
        """
        frames: list[tuple[int, bytes]] = []
        for motor in self._xxj.values():
            motor.tick(dt)
        for motor_dm in self._dm:
            motor_dm.tick(dt)
            frames.append(motor_dm.feedback_frame())
        return frames

    def seed_frames(self) -> list[tuple[int, bytes]]:
        """开连后立刻灌一帧状态，九轴 UI 不用等稀疏探活才变「在线」。

        鑫械技给 0x9C（状态，含温度/电流/速度/角度）+ 0x94（单圈角），
        达妙给一帧反馈——与第一代完全一致（鑫械技**不**发 0x92 多圈角，
        所以驱动的 position 仍为 None，保持既有等价性）。
        """
        frames: list[tuple[int, bytes]] = []
        for motor in self._xxj.values():
            frames.append(motor.status_frame(_XXJ_QUERY_STATUS))
            frames.append(motor.single_turn_frame())
        for motor_dm in self._dm:
            frames.append(motor_dm.feedback_frame())
        return frames

    def _handle_xxj_id_cfg(self, data: bytes) -> list[tuple[int, bytes]]:
        """0x300 CAN ID 读 / 写。

        读：**每台**鑫械技各回一帧自己的 ID（真机是广播应答，多台时都回）。
        写：总线约定只有一台电机在改 ID，仿真改 ``motor_id`` 最小的那台，
        并回显写指令作 ACK（供 ID 向导等第 2 帧确认）。
        """
        if not data or data[0] != 0x79:
            return []
        out: list[tuple[int, bytes]] = []
        flag = data[2] if len(data) > 2 else 0
        if flag == _XXJ_READ_ID_FLAG:
            return [
                (CAN_ID_CFG_ARB, pack_xxj_read_id_reply(motor.motor_id))
                for motor in self._xxj_by_id.values()
            ]
        if flag == _XXJ_WRITE_ID_FLAG and len(data) >= 8 and self._xxj_by_id:
            target = self._xxj_by_id[min(self._xxj_by_id)]
            old_tx = target.tx
            target.retarget(int(data[7]))
            self._xxj.pop(old_tx, None)
            self._xxj[target.tx] = target
            # 改名后 motor_id → 电机 的映射必须重建（key 变了）
            self._xxj_by_id.clear()
            for motor in self._xxj.values():
                self._xxj_by_id[motor.motor_id] = motor
            out.append((CAN_ID_CFG_ARB, bytes(data)))
        return out
