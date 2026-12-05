"""仿真内部实现包（电机模型 / 组帧 / 车队）。

**公开入口不是这里**：外界（界面、测试）一律 ``from wormcontrol.sim.bus import
SimCanBus``；本包只是把「虚拟电机 + 回包字节」从总线外观里拆出来的内部实现。

为什么拆：``sim_can_bus.py`` 要保持薄——它管 listener、锁、tick 线程、注入时机，
这些和「电机怎么动、字节怎么排」是两类改动，混在一起时任何一处协议调整都得
重读整个总线类。
"""

from __future__ import annotations

from .fleet import VirtualFleet
from .frames import TICK_DT, TICK_HZ
from .motors import DamiaoMotor, XinXieJiMotor

__all__ = [
    "VirtualFleet",
    "XinXieJiMotor",
    "DamiaoMotor",
    "TICK_HZ",
    "TICK_DT",
]
