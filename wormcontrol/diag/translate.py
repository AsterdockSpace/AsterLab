"""英文报错 → 中文"下一步做什么"的翻译表。

设计原则（这一条比代码本身重要）
--------------------------------

用户**不懂 CAN，也不该被迫读英文栈**。所以：

1. 每条映射给出三样东西：**人话结论**、**可能原因**、**可照做的动作**（点哪里、
   运行什么命令、看设备管理器的哪一项）。
2. 匹配用**子串 + 大小写不敏感**，按列表顺序取第一条命中 —— 越具体的放越前面
   （例如 ``No backend available`` 必须排在泛化的 ``USBError`` 之前）。
3. **没命中也要给东西**：返回一句"没认出来的错误"+ 原始文本 + 通用三连
   （刷新 / 诊断页 / 复制报告），绝不返回空字符串让界面显示一个空弹窗。

本模块是纯函数、无副作用、不 import 第三方库 —— 驱动层、界面、诊断报告共用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from wormcontrol.link.libusb import INSTALL_HINT


@dataclass(frozen=True)
class Explanation:
    """一条翻译结果。"""

    key: str
    """命中的规则 id（``unmatched`` 表示没命中）。"""

    summary: str
    """一句话结论（给人看的标题）。"""

    causes: tuple[str, ...] = ()
    """可能原因（按最常见排序）。"""

    actions: tuple[str, ...] = ()
    """可照做的动作（界面里显示成编号列表）。"""

    @property
    def matched(self) -> bool:
        return self.key != "unmatched"

    def as_text(self) -> str:
        """拼成一段可直接放进 QMessageBox / 日志的文本。"""
        lines = [self.summary]
        if self.causes:
            lines.append("")
            lines.append("可能是：")
            lines.extend(f"  · {c}" for c in self.causes)
        if self.actions:
            lines.append("")
            lines.append("可以这样试：")
            lines.extend(f"  {i}) {a}" for i, a in enumerate(self.actions, 1))
        return "\n".join(lines)


# --------------------------------------------------------------------------
# 规则表：顺序 = 优先级
# --------------------------------------------------------------------------

_RULES: tuple[tuple[str, tuple[str, ...], Explanation], ...] = (
    # ---- libusb / pyusb 层 ----
    (
        "no_backend",
        ("no backend available", "nobackenderror"),
        Explanation(
            key="no_backend",
            summary="缺少 USB 驱动库 libusb（不是板子坏了）",
            causes=(
                "PyPI 包 libusb-package 没装上（pyusb 只是绑定，libusb 本体由它提供）",
                "libusb-package 里的库文件被安全软件隔离或删除",
            ),
            actions=(
                INSTALL_HINT,
                "装好后回「诊断」页点「重新检查」",
            ),
        ),
    ),
    (
        "libusb_not_found",
        ("libusb-1.0.dll", "libusb0", "cannot open shared object", "dll load failed"),
        Explanation(
            key="libusb_not_found",
            summary="libusb 动态库加载失败",
            causes=("Python 是 32 位的（libusb-package 只带 64 位库）", "库文件不完整"),
            actions=(
                "确认 Python 是 64 位",
                INSTALL_HINT,
            ),
        ),
    ),
    # ---- 权限 / 占用 ----
    (
        "access_denied",
        ("access denied", "libusb_error_access", "insufficient permissions", "permission denied"),
        Explanation(
            key="access_denied",
            summary="设备被别的程序占用，或驱动没绑定好",
            causes=(
                "cangaroo / 厂家上位机 / 另一个本程序窗口正开着同一台适配器",
                "Windows 上设备还没绑 WinUSB 驱动",
            ),
            actions=(
                "关掉 cangaroo、厂家调试助手、以及所有本程序的其它窗口，再点「连接」",
                "若仍失败（Windows）：设备管理器里找到 CANable → 用 Zadig 装 WinUSB（详见 docs/wormcontrol/接线与排障.md）",
            ),
        ),
    ),
    (
        "busy",
        ("resource busy", "device or resource busy", "libusb_error_busy", "could not open port"),
        Explanation(
            key="busy",
            summary="适配器正被占用",
            causes=("另一个上位机开着", "上一次连接没退干净（进程还在）"),
            actions=(
                "关掉其它上位机与多余的窗口",
                "结束残留的 python 进程（Windows 任务管理器 / macOS 活动监视器），再重开本程序",
            ),
        ),
    ),
    # ---- 拔插 / 设备消失 ----
    (
        "disappeared",
        (
            "usb adapter disappeared",
            "entity not found",
            "no such device",
            "device not found",
            "device not configured",
            "libusb_error_no_device",
        ),
        Explanation(
            key="disappeared",
            summary="适配器已经不在线（被拔掉了 / 换了 USB 口 / USB 掉线）",
            causes=("USB 线松动或只供电不传数据", "USB 口供电不足（扩展坞常见）"),
            actions=(
                "重新插紧适配器（尽量直插主板 USB 口）",
                "点「刷新」→ 重新选适配器 → 点「连接」",
                "反复出现：换一根能传数据的线，并把 USB 地与电机电源地接在一起",
            ),
        ),
    ),
    # ---- 发送失败（总线上没人 ACK）----
    (
        "tx_failed",
        ("the message could not be sent", "txfail", "ack error", "not acked"),
        Explanation(
            key="tx_failed",
            summary="帧发出去了，但总线上没有任何设备应答",
            causes=(
                "电机**没上强电**（驱动器不上电就不会 ACK）",
                "120Ω 终端电阻没拨 / 只接一台时两端都没接",
                "CANH / CANL 接反，或接到了电源上",
                "波特率不是 1 Mbps",
                "电机 ID 与配置对不上（没人用这个 ID 回你）",
            ),
            actions=(
                "先上电机电源，再点「诊断」→「听 3 秒总线」看有没有帧",
                "拨动适配器上的 120R 拨码（只接一台时通常要接上）",
                "对着电机说明书确认 CANH/CANL 没有接反",
                "点「诊断」→「扫描波特率」，1M 听不到帧就试 500k / 250k",
            ),
        ),
    ),
    # ---- 总线错误帧类别（gs_usb 错误帧说明里会出现这些词）----
    (
        "err_ack",
        ("ack",),
        Explanation(
            key="err_ack",
            summary="总线错误：没人应答（ACK 错）",
            causes=("电机没上电 / 终端电阻缺失 / 波特率不对", "CANH-CANL 断线"),
            actions=(
                "上电机强电；接 120Ω；确认两段线都通",
                "「听 3 秒总线」若 0 帧，先查线与波特率",
            ),
        ),
    ),
    (
        "err_bit",
        ("bit error", "bit stuff", "stuff error"),
        Explanation(
            key="err_bit",
            summary="总线错误：位错误（线材/干扰/两端配置不一致）",
            causes=("CANH/CANL 接触不良", "缺少共地", "总线上有两种波特率"),
            actions=(
                "把 CANable 的 USB 地、电机电源地、CAN 屏蔽地接在一起",
                "缩短杜邦线、远离电机动力线",
                "确认所有设备都是 1 Mbps",
            ),
        ),
    ),
    (
        "err_crc",
        ("crc", "form error"),
        Explanation(
            key="err_crc",
            summary="总线错误：CRC/格式错（干扰或接线问题）",
            causes=("线太长 / 无终端电阻 / 强电干扰",),
            actions=(
                "接 120Ω 终端电阻（总线两端）",
                "电机线与信号线分开走，必要时给适配器单独供电",
            ),
        ),
    ),
    # ---- 驱动层状态 ----
    (
        "stalled",
        ("stall", "halt", "timeout", "timed out"),
        Explanation(
            key="stalled",
            summary="请求超时（设备没响应）",
            causes=("适配器假死", "USB 口供电不足"),
            actions=(
                "拔插适配器 → 刷新 → 重连",
                "换一个 USB 口（别用前置面板/扩展坞）",
            ),
        ),
    ),
    (
        "not_open",
        ("canbus 未打开", "not open", "未打开"),
        Explanation(
            key="not_open",
            summary="总线还没连接",
            causes=("还没点「连接」", "刚断开"),
            actions=("先在顶栏选适配器并点「连接」",),
        ),
    ),
)

_UNMATCHED_GENERIC_ACTIONS: tuple[str, ...] = (
    "点顶栏「刷新」再点「连接」试一次（拔插一次适配器最有效）",
    "打开「诊断」页跑一遍体检（它会告诉你哪一环断了）",
    "把这份报告复制出来（诊断页有按钮），连同操作步骤一起发给维护者",
)


def explain(text: object) -> Explanation:
    """把任意异常/字符串翻译成中文解释（永不抛异常、永不返回空）。"""
    raw = "" if text is None else str(text)
    lowered = raw.lower()
    for key, patterns, explanation in _RULES:
        for pattern in patterns:
            if pattern in lowered:
                # 规则表里的 key 与 Explanation.key 必须一致；不一致时以规则表为准。
                if explanation.key != key:  # pragma: no cover - 防呆
                    return Explanation(
                        key=key,
                        summary=explanation.summary,
                        causes=explanation.causes,
                        actions=explanation.actions,
                    )
                return explanation
    return Explanation(
        key="unmatched",
        summary=f"出现了一个没见过的错误：{raw.strip() or '(空)'}",
        causes=("可能是新出现的驱动/系统问题",),
        actions=_UNMATCHED_GENERIC_ACTIONS,
    )


def explain_exception(exc: BaseException) -> Explanation:
    """异常优先用 ``str(exc)``，为空时退化成类名。"""
    text = str(exc).strip()
    if not text:
        text = type(exc).__name__
    return explain(text)


def summarize(explanation: Explanation) -> str:
    """一行短文案（状态栏用）：只要结论，不要步骤。"""
    return explanation.summary


def known_keys() -> Iterable[str]:
    """已覆盖的规则 id（测试用来断言表没被写坏）。"""
    return (rule[0] for rule in _RULES)


__all__ = [
    "Explanation",
    "explain",
    "explain_exception",
    "known_keys",
    "summarize",
]
