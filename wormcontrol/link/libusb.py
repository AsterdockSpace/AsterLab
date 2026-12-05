"""libusb 的加载：三个平台都用 PyPI 包 ``libusb-package`` 自带的那一份。

``python-can`` 的 gs_usb 后端经 **pyusb** 打开设备，而 pyusb 只是绑定，真正的 USB 传输由
**libusb-1.0** 完成。``pip install python-can[gs-usb]`` 不带它：Windows 上系统里没有，
macOS 上 Homebrew 装在 ``/opt/homebrew/lib``，pyusb 默认的查找也看不到。缺了它，
``usb.backend.libusb1.get_backend()`` 返回 ``None``，打开设备时报 ``No backend available``，
界面上看到的却是“没找到适配器”。

``libusb-package`` 的 wheel 里带 Windows、macOS、Linux 的 libusb 二进制。:func:`backend`
用它的路径让 pyusb 加载一次；pyusb 会记住已加载的库，此后 ``gs_usb`` 包里不带参数的
``usb.core.find()`` 用的也是这一份。

本模块只加载库，不判断设备、不打开总线，也不抛异常：缺库时程序仍要能开窗、能仿真。
"""

from __future__ import annotations

from typing import Optional

INSTALL_HINT = "运行 SETUP.bat（macOS / Linux 为 ./setup.sh）重新安装依赖"
"""缺 pyusb 或 libusb-package 时给用户的做法。"""


def library_path() -> Optional[str]:
    """``libusb-package`` 自带的 libusb 动态库路径；包没装或库文件不在时返回 ``None``。"""
    try:
        import libusb_package

        path = libusb_package.get_library_path()
    except Exception:
        return None
    return str(path) if path else None


def backend() -> Optional[object]:
    """pyusb 的 libusb 后端；不可用返回 ``None``。

    判据是后端对象非 ``None``，不是 ``import usb`` 成功：pyusb 装好但没有 libusb 时
    import 一切正常，枚举才抛错。
    """
    try:
        import libusb_package

        return libusb_package.get_libusb1_backend()
    except Exception:
        return None


def status() -> tuple[bool, str]:
    """``(可用?, 给诊断页的一句说明)``。"""
    path = library_path()
    if path is None:
        return False, f"缺少 libusb（PyPI 包 libusb-package 未安装或不完整）\n{INSTALL_HINT}"
    if backend() is None:
        return False, f"libusb 加载失败：{path}\n{INSTALL_HINT}"
    return True, f"libusb 可用：{path}"


__all__ = ["INSTALL_HINT", "backend", "library_path", "status"]
