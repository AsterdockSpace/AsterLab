"""仿真 CAN 总线：按轴表虚拟鑫械技 / 达妙回包，接口对齐 ``CanBus``。

不碰串口：上位机照常发真协议帧，本模块用**真实协议字节**回灌合法 RX，
驱动 ``on_frame`` 即可更新状态，界面与日志能看到真的 TX/RX。
``open()`` 只建虚拟电机、起物理 tick 线程，绝不 import / 打开 pyserial。

公开面（含**故意缺失**的成员）必须与第一代 ``host/sim_can_bus.py`` 一致：
本类**没有** ``port`` / ``flush_tx`` / ``snapshot_stats`` / ``dump_rings`` /
``note_hub_burst`` / ``link_dead`` / ``link_dead_reason`` /
``last_error_register`` / ``seconds_since_tx``。MotorHub 与 id_probe 对这些
一律用 ``getattr`` / ``hasattr`` 探测，缺失即走「真机专属能力不做」的降级路径；
补上它们会悄悄改掉仿真的静默/告警分支（spec-bus §10.4）。

虚拟电机模型与回包组帧在 :mod:`wormcontrol.sim`，本模块只做总线外观：
listener 分发、物理 tick 线程、锁与注入时机。
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from typing import Optional

from wormcontrol.bus.can_bus import CanBusNotOpenError, Listener, LogListener
from wormcontrol.models import AxisConfig
from wormcontrol.sim import TICK_DT, VirtualFleet

logger = logging.getLogger(__name__)

__all__ = [
    "SimCanBus",
    "CanBusNotOpenError",
]


class SimCanBus:
    """仿真总线：open/close/send/listener 对齐真机 ``CanBus``。

    默认与旋钮：物理积分步长与达妙反馈周期 = ``wormcontrol.sim.TICK_DT``（50 Hz，
    来历见 :mod:`wormcontrol.sim.frames`）；温度/电压/力矩等回显常量同样在那里，
    与第一代 ``host/sim_can_bus.py`` 逐字一致。
    """

    def __init__(self) -> None:
        self._open = False
        self._axes: list[AxisConfig] = []
        self._fleet = VirtualFleet()
        self._listeners: list[Listener] = []
        self._log_listeners: list[LogListener] = []
        self._listeners_lock = threading.Lock()
        # _rx_lock 保护「虚拟车队」这一共享状态：物理 tick 线程在写位置，
        # 而 send() 的线程在读/写电机（路由回包）——两者必须串行。
        self._rx_lock = threading.Lock()
        # _send_lock 保证一次 send 的路由+注入序列不被打断（多线程同拍发帧时
        # 回包顺序仍与 TX 顺序一致，日志才读得懂）。
        self._send_lock = threading.Lock()
        self._tick_thread: Optional[threading.Thread] = None
        self._tick_stop = threading.Event()
        # 记录 open() 传入的波特率。仿真不真的上总线，但保留这个字段：
        # 界面/日志排查"到底按什么速率连的"时它和真机 CanBus._bitrate 同义。
        self._bitrate = 1_000_000

    @property
    def is_open(self) -> bool:
        return self._open

    def set_axes(self, axes: Sequence[AxisConfig]) -> None:
        """设置轴表。

        重建时机：``open()`` 时据此建虚拟电机；若总线**已经开着**，当场重建并
        重灌种子帧。为什么开着的也要重建——界面「切换轴表」后若还按旧电机回包，
        用户看到的是"改了配置却没生效"的假象（第一代只在 open 时建，
        等价性测试不覆盖这条路径，但要求明确：切表后必须重建）。
        """
        self._axes = list(axes)
        if not self._open:
            return
        with self._rx_lock:
            self._fleet.build(self._axes)
            frames = self._fleet.seed_frames()
        for arb, data in frames:
            self._inject_rx(arb, data)

    def add_listener(self, callback: Listener) -> None:
        if not callable(callback):
            raise TypeError("callback 须为可调用对象")
        with self._listeners_lock:
            self._listeners.append(callback)

    def add_log_listener(self, callback: LogListener) -> None:
        if not callable(callback):
            raise TypeError("callback 须为可调用对象")
        with self._listeners_lock:
            self._log_listeners.append(callback)

    def remove_listener(self, callback: Listener) -> None:
        """注销状态 listener（幂等）。探测/向导用完必须摘，否则永久监听。"""
        with self._listeners_lock:
            try:
                self._listeners.remove(callback)  # type: ignore[arg-type]
            except ValueError:
                pass

    def remove_log_listener(self, callback: LogListener) -> None:
        """注销 TX/RX 日志 listener（幂等）。"""
        with self._listeners_lock:
            try:
                self._log_listeners.remove(callback)  # type: ignore[arg-type]
            except ValueError:
                pass

    def open(self, port: str = "sim", bitrate: int = 1_000_000) -> None:
        """打开仿真通道。``port`` 仅作签名占位，**不访问任何串口**。"""
        _ = port
        if self._open:
            self.close()
        if not self._axes:
            raise ValueError("SimCanBus.open 前须 set_axes(轴表)")
        self._bitrate = int(bitrate)
        self._fleet.build(self._axes)
        self._open = True
        self._start_tick_thread()
        # 开连后立刻灌种子帧：九轴 UI 不用等稀疏探活才变「在线」
        for arb, data in self._fleet.seed_frames():
            self._inject_rx(arb, data)

    def close(self) -> None:
        """关闭并清空虚拟电机（幂等）。先停 tick 线程再清表，避免边跑边清。"""
        self._stop_tick_thread()
        self._open = False
        self._fleet.clear()

    def recover(self) -> bool:
        """仿真不重绑：与真机拆除 recover 后的空实现对齐，恒 False。"""
        return False

    def pause_periodic(self) -> None:
        """空实现：仿真没有真机上"暂停周期出队"的需要，仅为兼容旧调用保留。"""
        return

    def resume_periodic(self) -> None:
        """空实现，理由同 :meth:`pause_periodic`。"""
        return

    def request_error_dump(self) -> None:
        """空实现：仿真没有适配器错误寄存器可读（也没有 last_error_register）。"""
        return

    def seconds_since_rx(self) -> Optional[float]:
        """开着时恒 0.0：永远「刚收到包」，Hub 不会把仿真当成静默停探活。"""
        if not self._open:
            return None
        return 0.0

    def seconds_since_open(self) -> Optional[float]:
        """未开 → None；开着 → 0.0（与第一代一致，不维护真实计时）。"""
        if not self._open:
            return None
        return 0.0

    def send(
        self,
        arbitration_id: int,
        data: bytes,
        is_extended: bool = False,
        *,
        priority: str = "control",
    ) -> None:
        """发一帧：路由出回包并**同步**注入 listener（send 返回前 listener 已收到）。

        校验顺序与真机 ``CanBus.send`` 完全一致（TypeError → ValueError →
        CanBusNotOpenError），这样界面/驱动不会在仿真与真机下遇到不同的异常种类。
        """
        _ = is_extended
        _ = priority
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError(f"data 须为 bytes，收到 {type(data).__name__}")
        if len(data) > 8:
            raise ValueError(f"CAN 数据长度不能超过 8 字节，当前为 {len(data)}")
        payload = bytes(data)
        arb = int(arbitration_id)
        # 与真机一致：持 _send_lock 完成"上车"，但注入回包放在锁外——
        # listener 里若再调 send（驱动回帧）不会自锁死。
        with self._send_lock:
            if not self._open:
                raise CanBusNotOpenError("SimCanBus 未打开，请先调用 open()")
            replies = self._route(arb, payload)
        # 对齐真机：TX 只进日志，不进状态 listener（驱动只吃真 RX）
        self._notify_log_listeners("TX", arb, payload)
        for rx_arb, rx_data in replies:
            self._inject_rx(rx_arb, rx_data)

    # —— 内部：路由 / 注入 / tick ——

    def _route(self, arb_id: int, data: bytes) -> list[tuple[int, bytes]]:
        with self._rx_lock:
            return self._fleet.route(arb_id, data)

    def _inject_rx(self, arb_id: int, data: bytes) -> None:
        """把一帧注入总线：先状态 listener，再日志 listener（与真机收包顺序一致）。"""
        payload = bytes(data)
        self._notify_listeners(int(arb_id), payload)
        self._notify_log_listeners("RX", int(arb_id), payload)

    def _start_tick_thread(self) -> None:
        self._stop_tick_thread()
        self._tick_stop.clear()
        thread = threading.Thread(
            target=self._tick_loop,
            name="SimCanBus-tick",
            daemon=True,
        )
        self._tick_thread = thread
        thread.start()

    def _stop_tick_thread(self) -> None:
        self._tick_stop.set()
        thread = self._tick_thread
        self._tick_thread = None
        if thread is None:
            return
        if thread is threading.current_thread():
            return
        thread.join(timeout=2.0)

    def _tick_loop(self) -> None:
        """50 Hz 物理循环。补偿睡眠用 ``Event.wait``，close 能立刻打断。"""
        while not self._tick_stop.is_set():
            if not self._open:
                break
            t0 = time.monotonic()
            try:
                self._physics_tick(TICK_DT)
            except Exception:
                logger.exception("SimCanBus 物理 tick 异常")
            elapsed = time.monotonic() - t0
            remain = TICK_DT - elapsed
            if remain > 0:
                self._tick_stop.wait(remain)

    def _physics_tick(self, dt: float) -> None:
        """推进所有虚拟电机，再把达妙的周期反馈注入总线。

        锁内只做"改状态 + 生成字节"，锁外才回调 listener：listener（驱动）
        可能反过来调 ``send``，持锁回调就是自锁死。
        """
        with self._rx_lock:
            frames = self._fleet.tick(dt)
        for arb, data in frames:
            self._inject_rx(arb, data)

    def _notify_listeners(self, arb_id: int, data: bytes) -> None:
        with self._listeners_lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(arb_id, data)
            except Exception:
                logger.exception("SimCanBus listener 异常，已忽略")

    def _notify_log_listeners(self, direction: str, arb_id: int, data: bytes) -> None:
        with self._listeners_lock:
            listeners = list(self._log_listeners)
        for cb in listeners:
            try:
                cb(direction, arb_id, data)
            except Exception:
                logger.exception("SimCanBus log_listener 异常，已忽略")
