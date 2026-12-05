"""wormControl：七轴臂 + 两个锚点电机的真机上位机（candleLight / gs_usb），Windows 与 macOS 通用。

包结构见 ``docs/PLAN.md``。本文件故意**不 import 任何子模块**：``import wormcontrol``
必须是零副作用的（不开设备、不建 QApplication），冒烟测试与工具脚本都依赖这一点。
"""

__version__ = "0.1.0"