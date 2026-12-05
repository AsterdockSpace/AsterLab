"""体检项：**每一项都能单独跑、单独解释**，不依赖界面。

分层约定（很重要）
------------------

- 本模块只做**不需要电机应答**的检查：Python/依赖/libusb/USB 枚举/驱动绑定/配置文件。
- 需要真的打开总线、听帧、点名电机的检查在 :mod:`wormcontrol.diag.scan`（P2），
  因为它们要拿到 ``CanBus`` 与 ``MotorHub``，属于"会占用硬件"的动作。
- 界面只负责把结果画成列表；**结论与建议文案全在这里**，这样诊断报告、
  命令行自检、界面三处说法一致，不会出现"界面说 A、报告说 B"。

状态语义：

- ``ok``   通过
- ``warn`` 能用，但有问题值得知道（例如"配置里达妙量程还没核对"）
- ``fail`` 这一步过不去，后面的检查没有意义
- ``skip`` 没条件检查（例如"没有设备"时就不该去检查驱动绑定）
"""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Literal, Optional, Sequence

from wormcontrol.diag import translate
from wormcontrol.link.libusb import INSTALL_HINT

Status = Literal["ok", "warn", "fail", "skip"]

STATUS_TEXT: dict[str, str] = {
    "ok": "通过",
    "warn": "注意",
    "fail": "不通过",
    "skip": "跳过",
}

STATUS_ICON: dict[str, str] = {
    "ok": "✓",
    "warn": "!",
    "fail": "✗",
    "skip": "·",
}


@dataclass(frozen=True)
class CheckResult:
    """一项检查的结果（不可变，方便直接塞进报告）。"""

    id: str
    title: str
    status: Status
    detail: str = ""
    actions: tuple[str, ...] = ()
    data: dict[str, object] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def blocking(self) -> bool:
        """是否是"必须解决才能继续"的那类失败。"""
        return self.status == "fail"

    @property
    def status_text(self) -> str:
        return STATUS_TEXT.get(self.status, self.status)

    @property
    def icon(self) -> str:
        return STATUS_ICON.get(self.status, "?")

    def as_line(self) -> str:
        """诊断报告里的一行。"""
        line = f"[{self.status_text}] {self.title}"
        if self.detail:
            line += f"：{self.detail}"
        return line

    def as_text(self) -> str:
        """界面里展开的完整文本（含可照做的动作）。"""
        lines = [f"{self.icon} {self.title} —— {self.status_text}"]
        if self.detail:
            lines.append(f"   {self.detail}")
        for i, action in enumerate(self.actions, 1):
            lines.append(f"   {i}) {action}")
        return "\n".join(lines)


def ok(result_id: str, title: str, detail: str = "", **data: object) -> CheckResult:
    return CheckResult(result_id, title, "ok", detail, (), dict(data))


def warn(
    result_id: str,
    title: str,
    detail: str = "",
    actions: Sequence[str] = (),
    **data: object,
) -> CheckResult:
    return CheckResult(result_id, title, "warn", detail, tuple(actions), dict(data))


def fail(
    result_id: str,
    title: str,
    detail: str = "",
    actions: Sequence[str] = (),
    **data: object,
) -> CheckResult:
    return CheckResult(result_id, title, "fail", detail, tuple(actions), dict(data))


def skip(result_id: str, title: str, detail: str = "") -> CheckResult:
    return CheckResult(result_id, title, "skip", detail)


def from_explanation(result_id: str, title: str, exc: object) -> CheckResult:
    """把一个异常/报错文本翻译成 fail 结果（统一入口，别在别处手写文案）。"""
    explanation = translate.explain(exc)
    return fail(result_id, title, explanation.summary, explanation.actions)


# --------------------------------------------------------------------------
# 1. Python 版本
# --------------------------------------------------------------------------

_MIN_PY = (3, 10)


def check_python() -> CheckResult:
    """Python 版本与位数（libusb-package 只带 64 位库）。"""
    version = sys.version_info
    bits = 64 if sys.maxsize > 2**32 else 32
    detail = (
        f"Python {version.major}.{version.minor}.{version.micro} "
        f"({bits} 位) / {platform.system()} {platform.release()}"
    )
    if (version.major, version.minor) < _MIN_PY:
        return fail(
            "python",
            "Python 版本",
            detail + f"；需要 {_MIN_PY[0]}.{_MIN_PY[1]} 或更新",
            [f"安装 Python {_MIN_PY[0]}.{_MIN_PY[1]} 或更新版本", INSTALL_HINT],
            bits=bits,
        )
    if bits != 64:
        return warn(
            "python",
            "Python 版本",
            detail + "；32 位 Python 用不了随依赖安装的 64 位 libusb",
            ["建议改用 64 位 Python（现在绝大多数电脑都是 64 位）"],
            bits=bits,
        )
    return ok("python", "Python 版本", detail, bits=bits)


# --------------------------------------------------------------------------
# 2. 依赖
# --------------------------------------------------------------------------

_REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("PySide6", "界面"),
    ("can", "python-can，CAN 总线库"),
    ("usb", "pyusb，USB 访问"),
    ("gs_usb", "gs_usb，candleLight 协议"),
)


def check_dependencies() -> CheckResult:
    """逐个 import 必需依赖，缺哪个就点名哪个（别让用户猜）。"""
    missing: list[str] = []
    versions: list[str] = []
    for module_name, purpose in _REQUIRED_PACKAGES:
        try:
            module = __import__(module_name)
            version = getattr(module, "__version__", "") or "?"
            versions.append(f"{module_name} {version}")
        except Exception:
            missing.append(f"{module_name}（{purpose}）")
    if missing:
        return fail(
            "deps",
            "依赖库",
            "缺少：" + "、".join(missing),
            [INSTALL_HINT],
            missing=missing,
        )
    return ok("deps", "依赖库", " / ".join(versions), versions=versions)


# --------------------------------------------------------------------------
# 3. libusb
# --------------------------------------------------------------------------


def check_libusb() -> CheckResult:
    """libusb 后端是否真的可用（不是"import usb 成功"就算过）。"""
    from wormcontrol.link import libusb

    available, message = libusb.status()
    summary, *actions = message.splitlines()
    data = {"库文件": libusb.library_path() or "(未找到)", "平台": sys.platform}
    if available:
        return ok("libusb", "USB 驱动库 libusb", summary, **data)
    return fail("libusb", "USB 驱动库 libusb", summary, actions, **data)


# --------------------------------------------------------------------------
# 4. USB 枚举
# --------------------------------------------------------------------------


def check_usb_devices() -> CheckResult:
    """能不能在 USB 上看见 candleLight 适配器（VID:PID 1d50:606f / 1209:2323）。"""
    from wormcontrol.link.gs_usb import format_device_label, gs_usb_available, list_gs_usb_devices

    if not gs_usb_available():
        return skip(
            "usb_enum",
            "找适配器",
            "跳过：libusb 不可用，枚举一定失败（先解决上一项）",
        )
    devices = list_gs_usb_devices()
    if not devices:
        return fail(
            "usb_enum",
            "找适配器",
            "USB 上没看到 candleLight 适配器（VID:PID 1D50:606F 或 1209:2323）",
            [
                "换一根**能传数据**的 USB 线（很多线只供电）",
                "直插主板后面的 USB 口，不要走扩展坞 / 前置面板",
                "确认适配器刷的是 candleLight 固件（不是老的 slcan 串口固件）",
                "Windows：打开设备管理器，若出现带黄色感叹号的未知设备，说明是驱动问题 → 用 Zadig 装 WinUSB",
            ],
        )
    labels = [format_device_label(d) for d in devices]
    return ok(
        "usb_enum",
        "找适配器",
        f"发现 {len(devices)} 台：" + "；".join(labels),
        labels=labels,
    )


# --------------------------------------------------------------------------
# 5. 能不能真的打开设备（Windows 驱动绑定 / 被占用）
# --------------------------------------------------------------------------


def check_device_openable() -> CheckResult:
    """尝试真的打开每台适配器，用来区分"没驱动"和"被占用"。

    这是一个**会占用设备**的动作（几百毫秒），所以只在用户显式点「开始体检」时跑。
    用 ``set_configuration()`` 而不是 ``claim_interface``：前者不需要知道接口号，
    且对已经配置好的设备是幂等的，不会把 python-can 的使用弄乱。
    """
    from wormcontrol.link.gs_usb import gs_usb_available, list_gs_usb_devices

    if not gs_usb_available():
        return skip("usb_open", "打开适配器", "跳过：libusb 不可用")
    devices = list_gs_usb_devices()
    if not devices:
        return skip("usb_open", "打开适配器", "跳过：没有设备可打开")

    try:
        import usb.core

        raw = list(usb.core.find(find_all=True) or [])
    except Exception as exc:
        return from_explanation("usb_open", "打开适配器", exc)

    from wormcontrol.link.gs_usb import GS_USB_IDS

    errors: list[str] = []
    opened: list[str] = []
    for device in raw:
        try:
            vid = int(getattr(device, "idVendor", 0))
            pid = int(getattr(device, "idProduct", 0))
            if (vid, pid) not in GS_USB_IDS:
                continue
            device.set_configuration()
            opened.append(f"{vid:04X}:{pid:04X} bus{device.bus} addr{device.address}")
        except Exception as exc:
            errors.append(str(exc) or type(exc).__name__)

    if opened:
        return ok("usb_open", "打开适配器", "可以打开：" + "；".join(opened))
    explanation = translate.explain(errors[0] if errors else "unknown")
    return fail(
        "usb_open",
        "打开适配器",
        explanation.summary,
        explanation.actions,
        errors=errors,
    )


# --------------------------------------------------------------------------
# 6. 配置文件
# --------------------------------------------------------------------------

_ANCHOR_HINT = (
    "锚点轴建议在「设置」页学习一次夹紧位/松开位："
    "不学习的话只能手动点动，就绪检查也无法判断\"是否真的夹紧了\""
)


def check_config(config_path: Optional[Path] = None) -> CheckResult:
    """读配置并对明显问题给出提示（不打开总线）。"""
    from wormcontrol import paths
    from wormcontrol.hub.hub import MotorHubConfigError, load_axis_configs

    path = Path(config_path) if config_path is not None else paths.config_path()
    if not path.is_file():
        return fail(
            "config",
            "配置文件",
            f"找不到：{path}",
            ["把仓库里的 config.json 复制到程序目录", "或删除后用默认配置（见 docs）"],
            path=str(path),
        )
    try:
        axes, bitrate, tick_hz = load_axis_configs(path)
    except MotorHubConfigError as exc:
        return fail("config", "配置文件", str(exc), ["按提示修正 config.json 后重试"], path=str(path))

    joints = [a for a in axes if a.is_joint]
    anchors = [a for a in axes if a.is_anchor]
    details = (
        f"{len(axes)} 轴（{len(joints)} 关节 + {len(anchors)} 锚点）；"
        f"{bitrate // 1000} kbps；周期 {tick_hz:g} Hz"
    )
    notes: list[str] = []
    for anchor in anchors:
        config = anchor.anchor
        if config is not None and config.mode == "clamp" and not config.learned():
            notes.append(f"{anchor.name} 还没学习夹紧位/松开位")
    if notes:
        return warn("config", "配置文件", details + "；" + "；".join(notes), [_ANCHOR_HINT], path=str(path))
    return ok("config", "配置文件", details, path=str(path))


# --------------------------------------------------------------------------
# 汇总入口
# --------------------------------------------------------------------------


def run_environment_checks(
    config_path: Optional[Path] = None,
    *,
    include_device_open: bool = True,
) -> list[CheckResult]:
    """跑"不依赖电机应答"的那一组检查（界面「开始体检」的前半段）。

    每一项都单独 try：**一项炸了不能带走整份体检报告**。
    """
    tasks: list[tuple[str, Callable[[], CheckResult]]] = [
        ("python", check_python),
        ("deps", check_dependencies),
        ("libusb", check_libusb),
        ("usb_enum", check_usb_devices),
        ("config", lambda: check_config(config_path)),
    ]
    if include_device_open:
        tasks.insert(4, ("usb_open", check_device_openable))

    results: list[CheckResult] = []
    for result_id, task in tasks:
        try:
            results.append(task())
        except Exception as exc:  # pragma: no cover - 防御：单项异常不中断体检
            results.append(
                from_explanation(result_id, f"检查项 {result_id}", exc)
            )
    return results


def summarize(results: Iterable[CheckResult]) -> tuple[int, int, int, int]:
    """数一数 ``(ok, warn, fail, skip)`` 各几项（顶部汇总用）。"""
    counts = {"ok": 0, "warn": 0, "fail": 0, "skip": 0}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    return counts["ok"], counts["warn"], counts["fail"], counts["skip"]


__all__ = [
    "CheckResult",
    "STATUS_ICON",
    "STATUS_TEXT",
    "Status",
    "check_config",
    "check_dependencies",
    "check_device_openable",
    "check_libusb",
    "check_python",
    "check_usb_devices",
    "fail",
    "from_explanation",
    "ok",
    "run_environment_checks",
    "skip",
    "summarize",
    "warn",
]
