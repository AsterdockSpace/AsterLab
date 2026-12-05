"""gs_usb 设备枚举回归：没有板子 / 没装 pyusb 时也必须能给出一张（空）列表。

为什么值得单独测：现场最常见的翻车就是"下拉框是空的"，而空列表有两种完全不同的
原因 —— （a）设备真没插/没刷 candleLight 固件；（b）``pyusb`` 或 libusb 没装好。
程序必须两种都能开窗、都能给出一句人话，所以 ``list_gs_usb_devices()`` 的契约是
**任何失败都返回 ``[]`` 且绝不抛**。

本文件不需要真的 pyusb：``usb.core.find`` 被换成假的（连 ``usb`` 模块本身都是假的）。
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_TESTS = Path(__file__).resolve().parent
_ROOT = _TESTS.parent
for _p in (str(_ROOT), str(_TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wormcontrol.link import gs_usb as gs_usb_mod  # noqa: E402
from wormcontrol.link.gs_usb import (  # noqa: E402
    GS_USB_IDS,
    GsUsbDevice,
    GsUsbSelectionError,
    format_device_label,
    gs_usb_available,
    list_gs_usb_devices,
    parse_gs_usb_index,
)

CANDLELIGHT = (0x1D50, 0x606F)
NATIVE = (0x1209, 0x2323)


class _FakeUsbDevice:
    """pyusb 设备的最小替身（只要枚举用到的几个属性）。"""

    def __init__(
        self,
        vid: int,
        pid: int,
        *,
        product: str | None = "CANable gs_usb",
        serial: str | None = "SN0001",
        bus: int = 1,
        address: int = 5,
        raise_on_product: bool = False,
    ) -> None:
        self.idVendor = vid
        self.idProduct = pid
        self.bus = bus
        self.address = address
        self._product = product
        self.serial_number = serial
        self._raise_on_product = raise_on_product

    @property
    def product(self):
        if self._raise_on_product:
            raise OSError("descriptor read failed")
        return self._product


def _patch_usb(devices, *, find_raises: Exception | None = None):
    """把 ``usb.core.find`` 换成假实现（连 ``usb`` 模块都是假的）。

    ``list_gs_usb_devices()`` 在函数体内 import，所以只要往 ``sys.modules`` 里塞
    两个假模块就够，不需要真的 pyusb。
    """

    def _find(*args, **kwargs):
        _ = args, kwargs
        if find_raises is not None:
            raise find_raises
        return list(devices)

    fake_core = types.ModuleType("usb.core")
    fake_core.find = _find  # type: ignore[attr-defined]
    fake_usb = types.ModuleType("usb")
    fake_usb.core = fake_core  # type: ignore[attr-defined]
    return patch.dict(sys.modules, {"usb": fake_usb, "usb.core": fake_core})


class TestListDevices(unittest.TestCase):
    def test_empty_when_no_device(self) -> None:
        with _patch_usb([]):
            self.assertEqual(list_gs_usb_devices(), [])

    def test_filters_non_gs_usb_devices(self) -> None:
        """只认 gs_usb 家族 VID:PID，别把键盘鼠标也列进来。"""
        devices = [
            _FakeUsbDevice(0x05AC, 0x024F),  # 苹果键盘
            _FakeUsbDevice(*CANDLELIGHT),
            _FakeUsbDevice(0x1A86, 0x7523),  # CH340 串口
        ]
        with _patch_usb(devices):
            found = list_gs_usb_devices()
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0].vid, found[0].pid), CANDLELIGHT)
        self.assertEqual(found[0].index, 0)

    def test_two_devices_get_sequential_index(self) -> None:
        devices = [
            _FakeUsbDevice(*CANDLELIGHT, serial="SN-A", address=5),
            _FakeUsbDevice(*NATIVE, product="candleLight", serial="SN-B", address=6),
        ]
        with _patch_usb(devices):
            found = list_gs_usb_devices()
        self.assertEqual([d.index for d in found], [0, 1])
        self.assertEqual([d.serial for d in found], ["SN-A", "SN-B"])
        self.assertFalse(found[0].is_candlelight_native)
        self.assertTrue(found[1].is_candlelight_native)
        self.assertEqual(found[0].vid_pid, "1D50:606F")

    def test_enumeration_failure_returns_empty(self) -> None:
        """没装 libusb / 没权限时 ``usb.core.find`` 会抛 —— 必须吞掉返回 []。"""
        with _patch_usb([], find_raises=OSError("libusb not found")):
            self.assertEqual(list_gs_usb_devices(), [])

    def test_missing_pyusb_returns_empty(self) -> None:
        """连 ``usb`` 模块都 import 不到时也必须返回 []（不是 ImportError）。"""
        with patch.dict(sys.modules, {"usb": None, "usb.core": None}):
            self.assertEqual(list_gs_usb_devices(), [])

    def test_unreadable_descriptor_falls_back_to_generic_name(self) -> None:
        """读描述符失败不能让整张列表消失：那一台退化成通用名继续列出来。

        （真机上确实会遇到：设备刚插上、描述符还没就绪；此时宁可让用户看到一个
        通用名，也不要让"下拉框是空的"把他引到"板子没插好"的错误方向。）
        """
        devices = [
            _FakeUsbDevice(*CANDLELIGHT, raise_on_product=True),
            _FakeUsbDevice(*CANDLELIGHT, serial="SN-B"),
        ]
        with _patch_usb(devices):
            found = list_gs_usb_devices()
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0].product, "gs_usb adapter")
        self.assertEqual(found[1].product, "CANable gs_usb")
        # 序号按枚举顺序，保证与下拉框里的 gs_usb#n 一致
        self.assertEqual([d.index for d in found], [0, 1])

    def test_device_without_descriptors_still_labelled(self) -> None:
        devices = [_FakeUsbDevice(*CANDLELIGHT, product=None, serial=None)]
        with _patch_usb(devices):
            found = list_gs_usb_devices()
        self.assertEqual(found[0].product, "gs_usb adapter")
        self.assertIsNone(found[0].serial)


class TestLabels(unittest.TestCase):
    def test_label_starts_with_parsable_prefix(self) -> None:
        dev = GsUsbDevice(
            index=2, bus=1, address=9, vid=0x1D50, pid=0x606F, product="CANable", serial="SN9"
        )
        label = format_device_label(dev)
        self.assertTrue(label.startswith("gs_usb#2 "))
        self.assertIn("CANable", label)
        self.assertIn("SN:SN9", label)
        self.assertEqual(parse_gs_usb_index(label), 2)

    def test_label_without_serial(self) -> None:
        dev = GsUsbDevice(
            index=0, bus=1, address=3, vid=0x1209, pid=0x2323, product="candleLight"
        )
        label = format_device_label(dev)
        self.assertNotIn("SN:", label)
        self.assertEqual(parse_gs_usb_index(label), 0)

    def test_parse_rejects_non_gs_usb_labels(self) -> None:
        for bad in ("", "  ", "/dev/cu.usbmodem21201", "COM7", "gs_usb#x", "usb#0"):
            with self.assertRaises(GsUsbSelectionError):
                parse_gs_usb_index(bad)

    def test_parse_bool_is_rejected(self) -> None:
        """``True`` 是 ``int`` 的子类：不能悄悄当成 index=1。"""
        with self.assertRaises(GsUsbSelectionError):
            parse_gs_usb_index(True)  # type: ignore[arg-type]


class TestAvailability(unittest.TestCase):
    """`gs_usb_available()` 的契约：**模块齐 + libusb 后端可用**才为真。

    为什么要把后端也算进来：只 import 成功是假绿灯 —— pyusb 装了但没装 libusb 时，
    import 一切正常、枚举才抛 NoBackendError，用户会看到"未发现适配器"然后跑去查线材。
    所以"缺 libusb"必须也算依赖不齐，界面才会给出 `brew install libusb`。
    """

    def setUp(self) -> None:
        # 每条用例都从"没缓存过"开始（成功结果会被缓存，跨用例会串味）
        self._cache_patch = patch.object(gs_usb_mod, "_BACKEND_OK", False)
        self._cache_patch.start()
        self.addCleanup(self._cache_patch.stop)

    @staticmethod
    def _fake_modules():
        """假 ``usb`` / ``usb.core`` / ``gs_usb`` 三个模块。

        ⚠️ `usb.core` 必须**单独**塞进 `sys.modules`：`gs_usb_available()` 里是
        `import usb.core`，只给假 `usb` 是过不了子模块那一关的
        （这个坑一开始就让我把两条用例写红了）。
        """
        fake_gs = types.ModuleType("gs_usb")
        fake_core = types.ModuleType("usb.core")
        fake_usb = types.ModuleType("usb")
        fake_usb.core = fake_core  # type: ignore[attr-defined]
        return patch.dict(
            sys.modules,
            {"gs_usb": fake_gs, "usb": fake_usb, "usb.core": fake_core},
        )

    def test_false_when_modules_missing(self) -> None:
        with patch.dict(sys.modules, {"gs_usb": None, "usb": None, "usb.core": None}):
            self.assertFalse(gs_usb_available())

    def test_true_when_modules_and_backend_available(self) -> None:
        with (
            self._fake_modules(),
            patch.object(gs_usb_mod, "_usb_backend_available", lambda: True),
        ):
            self.assertTrue(gs_usb_available())

    def test_false_when_libusb_backend_missing(self) -> None:
        """模块在、libusb 不在 → 仍算依赖不齐（真机第一次跑最常见的坑）。"""
        with (
            self._fake_modules(),
            patch.object(gs_usb_mod, "_usb_backend_available", lambda: False),
        ):
            self.assertFalse(gs_usb_available())

    def test_success_is_cached_failure_is_not(self) -> None:
        """成功要缓存（界面每 50ms 查一次，不缓存就是每 50ms 探一次 USB）；
        失败**不**缓存（用户装完 libusb 不必重启程序就能连上）。"""
        calls = {"n": 0}

        def _probe() -> bool:
            calls["n"] += 1
            return True

        with (
            self._fake_modules(),
            patch.object(gs_usb_mod, "_usb_backend_available", _probe),
        ):
            self.assertTrue(gs_usb_available())
            self.assertTrue(gs_usb_available())
            self.assertEqual(calls["n"], 1, "成功结果应被缓存")

        # 失败侧：每次都真探
        fail_calls = {"n": 0}

        def _probe_fail() -> bool:
            fail_calls["n"] += 1
            return False

        with (
            patch.object(gs_usb_mod, "_BACKEND_OK", False),
            patch.object(gs_usb_mod, "_usb_backend_available", _probe_fail),
        ):
            self.assertFalse(gs_usb_available())
            self.assertFalse(gs_usb_available())
            self.assertEqual(fail_calls["n"], 2, "失败不该被缓存")


class TestDeviceIds(unittest.TestCase):
    def test_known_ids_cover_candlelight_families(self) -> None:
        self.assertIn(CANDLELIGHT, GS_USB_IDS)
        self.assertIn(NATIVE, GS_USB_IDS)

    def test_module_exports_public_names(self) -> None:
        for name in (
            "GS_USB_IDS",
            "GsUsbDevice",
            "GsUsbSelectionError",
            "describe_error_frame",
            "format_device_label",
            "gs_usb_available",
            "is_error_frame",
            "list_gs_usb_devices",
            "parse_gs_usb_index",
        ):
            self.assertIn(name, gs_usb_mod.__all__)


if __name__ == "__main__":
    unittest.main()
