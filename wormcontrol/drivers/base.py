"""电机驱动抽象基类（§8 MotorDriver）：统一的「一轴一个驱动对象」接口。

本类只定义契约：**不含任何厂商协议、不碰总线实现、不碰 GUI**。
两个具体驱动 :class:`wormcontrol.drivers.xinxieji.XinXieJiDriver` 与
:class:`wormcontrol.drivers.damiao.DamiaoDriver` 继承它，Hub / 界面只依赖这里的方法集
（另加各驱动的非基类扩展方法，如 ``begin_multi_read`` / ``prepare_velocity_mode``）。

线程模型（决定实现里能不能阻塞，必须照做）：

- ``on_frame`` 由**总线收包线程**调用；
- ``on_tick_begin`` / ``plan_tick`` / ``plan_still_wants`` / ``notify_tx`` 由
  **Hub 控制线程**调用（每轴每拍都会 ``on_tick_begin``，即使本拍没分到发送权）；
- 其余即时命令与 ``get_state`` 由 **GUI 主线程**调用。

因此子类实现里**不加锁**：只依赖「单字段赋值是原子的」+ ``threading.Event``
做跨线程唤醒（鑫械技的 ``read_abs_position`` 会在 GUI 主线程阻塞等 RX 线程置位）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from wormcontrol.bus.contracts import TickWant
from wormcontrol.models import MotorState


class MotorDriver(ABC):
    """统一驱动接口。子类实现组帧/解析与总线发送；本类不碰 GUI。"""

    @abstractmethod
    def on_frame(self, arb_id: int, data: bytes) -> None:
        """处理本机相关的 CAN 反馈帧（非法/短帧必须安全返回，不抛莫名异常）。"""

    @abstractmethod
    def set_speed(self, v: float) -> None:
        """进入速度模式并下发速度（单位由具体驱动约定）。"""

    @abstractmethod
    def enter_lock(self) -> None:
        """进入锁定（保持）模式。"""

    @abstractmethod
    def exit_to_idle(self) -> None:
        """退出控制，回到空闲/松弛侧状态。"""

    @abstractmethod
    def emergency_stop(self) -> None:
        """急停本轴。"""

    def enable(self) -> None:
        """默认空操作。达妙应覆盖为使能；鑫械技可保持空操作。"""

    def disable(self) -> None:
        """默认空操作。达妙应覆盖为失能；鑫械技可覆盖为关闭。"""

    def clear_fault(self) -> None:
        """默认空操作。达妙清故障 0xFB；鑫械技系统复位 0x76（本机无抱闸）。"""

    def release(self) -> None:
        """松力矩（拖动示教用）：让这一轴可以被手掰动。

        与 :meth:`exit_to_idle` 的区别只在**语义**：``release`` 表示"这是用户
        主动要求的松手掰臂"，驱动会把 mode 记成 ``released``，界面据此显示橙色
        "正在示教"而不是灰色"空闲"。默认实现退回 :meth:`exit_to_idle`。

        **危险**：重力负载的臂松力矩会往下掉。调用方负责安全流程
        （单轴/双按确认/按住才松/Drop Guard），驱动层不替它决定。
        """
        self.exit_to_idle()

    def hold(self) -> None:
        """原地保持（急停 / 松开手指后的安全态）。默认 = :meth:`enter_lock`。

        第三代把"急停"从"刹停+松力矩"改成了"刹停+保持"：一台重力负载的臂
        松力矩就会砸下来，所以默认安全态必须是**保持**，松力矩要另外显式要求。
        """
        self.enter_lock()

    def read_abs_position(self, timeout_s: float = 0.4) -> Optional[float]:
        """读取用于档位记录的绝对位置；失败返回 None。单位由具体驱动约定。

        ``timeout_s=0.0`` 表示「不要等待，只取当前缓存」——界面会这样调。
        """
        return None

    def go_to_position(self, pos: float, max_speed: float) -> None:
        """走到绝对位置并保持（单位由具体驱动约定）。默认空操作。"""

    def clear_position_tracking(self) -> None:
        """停止位置跟踪态（急停/切速度时调用）。默认空操作。"""

    def on_tick_begin(self) -> None:
        """Hub 每拍对每轴调用：刷新 online、必要时通讯保持。

        默认空操作；有周期通讯的驱动应覆盖。
        """

    def last_rx_monotonic(self) -> Optional[float]:
        """上次本机 RX 的 monotonic 时间；从未收过返回 None。"""
        return None

    def halt_motion(self) -> None:
        """显式停运动（内部 API）。静默恢复路径不得调用（会掉臂/掉使能）。

        目前无生产调用方，只有测试会 monkey-patch 统计它；语义必须保留为
        「显式停 + 失能」。
        """

    def plan_tick(self) -> list[TickWant]:
        """申报本拍想发的周期帧（0～2 条：最多 1 control + 1 keep）。

        只是**申报**；是否真发由 Hub 的 BusScheduler 决定；默认不申报。
        """
        return []

    def plan_still_wants(self, kind: str) -> bool:
        """发送前复核：申报后若用户已松手/切模式，返回 False 让 Hub 丢弃过期帧。

        返回 False 时 Hub 既不发送也不回调 ``notify_tx``（相位不得前进）。
        """
        return True

    def notify_tx(self, kind: str) -> None:
        """本拍某条申报**真的发出后**回调，供驱动推进相位。默认空操作。"""

    @abstractmethod
    def get_state(self) -> MotorState:
        """返回当前缓存的电机状态（副本；调用方可自由修改）。"""
