"""电机 ID 探测：结果类型 + 鑫械技/达妙读探测 + 写探测（写后必须读回校验）。

协议依据：``docs/compose/电机ID映射.md`` 硬红线 1–3、
``docs/protocol/damiao-notes.md`` §9（``0x55`` 写 / ``0xAA`` 保存 / 保存前先失能）。

七条红线在代码里的落点：

1. **禁止猜测 ID 冒充读成功**：一切实读值都从"收到的帧"解析出来，收集容器在收到
   之前保持空；超时/无合法回包 → ``ProbeResult.failure``，且失败结果**不带**
   ``motor_id`` / ``mst_id``（``ProbeResult.__post_init__`` 会把带 ID 的失败直接拒掉）。
2. **写 ID 必须显式指定目标，写后必须读回**：``write_*`` 的目标 ID 都是必填参数；
   读回与目标不一致 → 失败，文案含「写后读回不一致」，绝不进成功态。
3. **鑫械技写 ID 只等电机那一帧 ACK**：真机 ``CanBus`` 的 TX 只通知 log listener，
   状态 listener 收不到本机 TX（``SimCanBus`` 同），所以按"第 2 帧"计数必然超时——
   那是已修 bug，这里只等第一次命中。
4. **达妙写 MST / 写 ESC / 保存三条都是 ``0x7FF`` 且前两字节同一个 ESC**：
   ``CanBus`` 的 TX 合并键是 ``(仲裁 ID, data[:2])``，两条之间不排空就会被后一条顶掉
   （实测"写 MST 被写 ESC 顶掉"→ 误报读回不一致），故每条之间 ``_flush``。
5. **达妙保存只在失能模式有效**：保存前先发失能帧；成功文案必须写明"读回只证明 RAM，
   请断电再读一次"（``0x55`` 立即生效但不落闪存）。
6. **探测用 listener 用完必须摘**：``_FrameCatcher`` 在 ``finally`` 里 ``_detach``；
   对没有 ``remove_listener`` 的假总线优雅退化（``getattr`` 守卫）。
7. **区间校验**（鑫械技 ``1..32``、达妙 ``[0, 0x7FF]``）放在 ``axis_map._validate_ids``，
   本模块只负责把驱动层抛出的 ``ValueError`` 收成中文失败文案。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

from wormcontrol.bus.can_bus import CanBusNotOpenError
from wormcontrol.drivers.damiao import (
    REG_CMD_ARB,
    RID_ESC_ID,
    RID_MST_ID,
    build_disable,
    build_read_register,
    build_store_params,
    build_write_register,
    mst_id_from_feedback_arb,
    parse_register_reply,
)
from wormcontrol.drivers.xinxieji import (
    CAN_ID_CFG_ARB,
    build_read_can_id,
    build_write_can_id,
    parse_read_can_id_reply,
)
from wormcontrol.models import Vendor

__all__ = [
    "ProbeResult",
    "probe_xinxieji",
    "probe_damiao",
    "write_xinxieji_id",
    "write_damiao_ids",
]

# 达妙 Save Parameters 写闪存最长约 30 ms（damiao-notes §9.3），读回前留出余量。
_DAMIAO_STORE_SETTLE_S = 0.05
# 鑫械技写 CAN ID 后短等再读：给电机落 ID 留时间（PDF §5 写回应回原指令）。
_XXJ_WRITE_SETTLE_S = 0.05
# 写后读回不一致时最多再读几次（总线忙 / 落 ID 稍慢）。
_XXJ_READBACK_TRIES = 3

# 帧匹配器：命中返回非 None 的值（值可以是 0，判空一律用 None），未命中返回 None。
_Matcher = Callable[[int, bytes], Optional[object]]


class _ProbeBus(Protocol):
    """探测所需的最小总线接口（与 ``CanBus`` 一致）。"""

    def add_listener(self, callback: object) -> None: ...

    def remove_listener(self, callback: object) -> None: ...

    def send(
        self,
        arbitration_id: int,
        data: bytes,
        is_extended: bool = False,
    ) -> None: ...


def _flush(bus: object, timeout_s: float = 0.5) -> None:
    """排空本机 TX 队列后再发下一条寄存器帧（红线 4）。

    ``CanBus`` 的 TX 合并键是 ``(仲裁 ID, data[:2])``；达妙"写 MST / 写 ESC / 保存"
    三条帧的仲裁 ID 都是 ``0x7FF``、前两字节又是同一个 ESC，连着发会被当成同一槽位
    的旧帧丢掉一条。掉帧后读回自然不一致，向导就会误报「写后读回不一致」。
    没有 ``flush_tx`` 的假总线（老 FakeBus / MockProbeBus）退化成一个短等待。
    """
    flush = getattr(bus, "flush_tx", None)
    if callable(flush):
        try:
            flush(timeout_s=timeout_s)
            return
        except TypeError:
            pass  # 只接受位置参数的旧实现
        except Exception:  # noqa: BLE001 — 排空失败不该炸掉探测流程
            pass
        try:
            flush(timeout_s)
            return
        except Exception:  # noqa: BLE001
            pass
    time.sleep(0.05)


def _detach(bus: object, callback: object) -> None:
    """注销探测用的 listener（幂等；红线 6）。

    ``CanBus`` 早先没有 remove API，于是每次读/写探测都往总线挂一个永不摘除的闭包
    （写一次 ID 最多挂 4 个，越用越多）。没有 ``remove_listener`` 的旧总线静默跳过。
    """
    remove = getattr(bus, "remove_listener", None)
    if not callable(remove):
        return
    try:
        remove(callback)
    except Exception:  # noqa: BLE001 — 摘 listener 失败不影响探测结果
        pass


def _send_frame(
    bus: _ProbeBus,
    arbitration_id: int,
    payload: bytes,
    *,
    not_open_msg: str,
    send_err_prefix: str,
) -> Optional[str]:
    """发一帧；成功返回 ``None``，失败返回中文原因（不冒成功）。"""
    try:
        bus.send(arbitration_id, payload, False)
    except CanBusNotOpenError:
        return not_open_msg
    except Exception as exc:  # noqa: BLE001 — 探测层收成中文失败，绝不冒成功
        return f"{send_err_prefix}：{exc}"
    return None


class _FrameCatcher:
    """一次性帧捕获：先挂 listener → 等第一帧命中 → ``finally`` 里摘掉（红线 6）。

    为什么抽出来：鑫械技读回复、鑫械技写 ACK、达妙寄存器读回复、达妙两阶段探测
    都是"先挂 listener 再 send、只认第一帧命中、且必须摘 listener"的同一模式。
    集中在一个类里，才不会出现"某条路径忘了摘"或"重复挂"。

    ``reset()`` 支持同一 listener 复用（达妙扫 ESC 要连发多轮读请求，规格 §6.9 要求
    每个探测函数**恰好** add 1 个 listener）。
    """

    def __init__(self, bus: _ProbeBus, matcher: _Matcher) -> None:
        self._bus = bus
        self._matcher = matcher
        self._event = threading.Event()
        self._values: list[object] = []
        self._detached = False
        bus.add_listener(self._on_frame)

    def _on_frame(self, arb_id: int, data: bytes) -> None:
        if self._event.is_set():
            return
        value = self._matcher(arb_id, data)
        if value is None:
            return
        self._values.append(value)
        self._event.set()

    def reset(self) -> None:
        """清掉上一轮的命中，准备收新一轮（不清 list 里的原始值由调用方负责）。"""
        self._values.clear()
        self._event.clear()

    @property
    def has_value(self) -> bool:
        return bool(self._values)

    @property
    def value(self) -> Optional[object]:
        return self._values[0] if self._values else None

    def wait(self, timeout_s: float) -> bool:
        return self._event.wait(timeout=timeout_s)

    def detach(self) -> None:
        """摘 listener（幂等）；置位 event，保证迟到的回包也不会再被处理。"""
        if self._detached:
            return
        self._detached = True
        self._event.set()
        _detach(self._bus, self._on_frame)


def _await_reply(
    bus: _ProbeBus,
    arbitration_id: int,
    payload: bytes,
    matcher: _Matcher,
    timeout_s: float,
    *,
    not_open_msg: str,
    send_err_prefix: str,
    timeout_msg: str,
    empty_msg: str,
) -> tuple[Optional[object], str]:
    """「发一帧 + 等第一条命中回包」小 helper；成功 ``(值, "")``，失败 ``(None, 原因)``。

    三个调用点共用：``probe_xinxieji``（等电机读回复）、``write_xinxieji_id``
    （等电机写 ACK）、``_read_damiao_rid``（等寄存器读回复）。等不到就是等不到——
    这里没有"等不到就给默认值"的分支（红线 1）。
    """
    catcher = _FrameCatcher(bus, matcher)
    try:
        err = _send_frame(
            bus,
            arbitration_id,
            payload,
            not_open_msg=not_open_msg,
            send_err_prefix=send_err_prefix,
        )
        if err is not None:
            return None, err
        if not catcher.wait(timeout_s):
            return None, timeout_msg
        if not catcher.has_value:
            # 理论上置位时必有值；仍不猜，走失败。
            return None, empty_msg
        return catcher.value, ""
    finally:
        catcher.detach()


@dataclass(frozen=True)
class ProbeResult:
    """一次读/写探测的结果。

    - 成功：``ok=True``，必有 ``vendor`` 与 ``motor_id``；达妙可带 ``mst_id``。
    - 失败：``ok=False``，必有中文 ``message``；``motor_id`` / ``mst_id`` 必须为
      ``None``（不得用默认 ID 冒充读成功——红线 1 由构造器强制）。
    """

    ok: bool
    message: str = ""
    vendor: Optional[Vendor] = None
    motor_id: Optional[int] = None
    mst_id: Optional[int] = None

    def __post_init__(self) -> None:
        if self.ok:
            if self.vendor is None:
                raise ValueError("探测成功时必须提供 vendor")
            if self.motor_id is None:
                raise ValueError(
                    "探测成功时必须提供 motor_id（禁止默认 ID 冒充成功）"
                )
        else:
            if not self.message:
                raise ValueError("探测失败时必须提供中文 message")
            if self.motor_id is not None or self.mst_id is not None:
                raise ValueError(
                    "探测失败时不得附带 motor_id / mst_id（禁止猜测 ID）"
                )

    @classmethod
    def success(
        cls,
        vendor: Vendor,
        motor_id: int,
        *,
        mst_id: Optional[int] = None,
        message: str = "",
    ) -> ProbeResult:
        """构造成功结果；``motor_id`` 必须由调用方显式传入（没有默认值）。"""
        return cls(
            ok=True,
            message=message,
            vendor=vendor,
            motor_id=motor_id,
            mst_id=mst_id,
        )

    @classmethod
    def failure(cls, message: str) -> ProbeResult:
        """构造失败结果；只带中文说明，**不带任何 ID**。"""
        return cls(ok=False, message=message)


def _is_xxj_write_ack(data: bytes, new_id: int) -> bool:
    """鑫械技写 CAN ID 的成功回复（PDF §5.4：与发送帧相同，DATA[2]=0、DATA[7]=新 ID）。"""
    if data is None or len(data) < 8:
        return False
    return (
        data[0] == 0x79
        and data[2] == 0x00
        and data[7] == (int(new_id) & 0xFF)
    )


def probe_xinxieji(bus: _ProbeBus, timeout_s: float) -> ProbeResult:
    """读探测鑫械技当前 CAN ID（实发总线，不猜）。

    1. 先挂 listener，再向 ``CAN_ID_CFG_ARB``（0x300）发 ``build_read_can_id()``；
    2. 让 ``parse_read_can_id_reply`` 真解析收到的 DATA，解析出合法 ID 才算成功；
    3. ``timeout_s`` 内无合法回包 → 失败（不填默认 ID）。

    读请求帧 DATA[6..7]=0，``parse_read_can_id_reply`` 对它返回 ``None``，就算哪天真机
    把 TX 回灌给状态 listener 也不会误当成功（双保险）。
    """
    if timeout_s is None or timeout_s <= 0:
        return ProbeResult.failure("超时时间无效，无法探测鑫械技 CAN ID")

    # arb 一律忽略：0x300 是广播语义，只认数据域是合法 0x79 读回复的帧。
    def _match(_arb_id: int, data: bytes) -> Optional[object]:
        return parse_read_can_id_reply(data)

    motor_id, err = _await_reply(
        bus,
        CAN_ID_CFG_ARB,
        build_read_can_id(),
        _match,
        timeout_s,
        not_open_msg="总线未打开，无法读鑫械技 CAN ID",
        send_err_prefix="发送鑫械技读 CAN ID 失败",
        timeout_msg="超时未收到鑫械技读 CAN ID 回复（未接电机或无回包）",
        empty_msg="未解析到合法鑫械技 CAN ID（禁止猜测）",
    )
    if err or motor_id is None:
        return ProbeResult.failure(err or "未解析到合法鑫械技 CAN ID（禁止猜测）")
    return ProbeResult.success("xinxieji", int(motor_id))


def write_xinxieji_id(
    bus: _ProbeBus, new_id: int, timeout_s: float
) -> ProbeResult:
    """写鑫械技 CAN ID，等写确认后再读回校验（红线 2、3）。

    对照 PDF「CANID设置指令（0x79）」：仲裁 ID ``0x300`` 是**广播**语义，所以总线上
    只准接一台；写完**必须再发读命令校验**，读回 ``== new_id`` 才算成功。

    流程：
    1. ``build_write_can_id(new_id)`` → 发到 ``CAN_ID_CFG_ARB``（非法 ID 由它抛 ValueError）；
    2. 等**电机那一帧 ACK**（红线 3：真机/SimCanBus 的 TX 不回灌状态 listener，
       所以不能像旧实现那样等第 2 帧——那会让真机必然误报失败，而电机其实已改名）；
    3. 短等后 ``probe_xinxieji`` 再读；不一致可再读若干次；
    4. 读回 ``== new_id`` → 成功（``motor_id`` 用实读值）；否则失败，文案含
       「写后读回不一致」。
    """
    if timeout_s is None or timeout_s <= 0:
        return ProbeResult.failure("超时时间无效，无法写鑫械技 CAN ID")

    try:
        payload = build_write_can_id(new_id)
    except ValueError as exc:
        return ProbeResult.failure(f"鑫械技目标 CAN ID 非法：{exc}")

    def _match_write_ack(arb_id: int, data: bytes) -> Optional[object]:
        if int(arb_id) != CAN_ID_CFG_ARB:
            return None
        return True if _is_xxj_write_ack(data, new_id) else None

    ack_timeout_msg = (
        f"写后未收到电机确认回包（目标 ID={new_id}；"
        "请确认只接一台、强电已上、总线不忙）"
    )
    _ack, err = _await_reply(
        bus,
        CAN_ID_CFG_ARB,
        payload,
        _match_write_ack,
        timeout_s,
        not_open_msg="总线未打开，无法写鑫械技 CAN ID",
        send_err_prefix="发送鑫械技写 CAN ID 失败",
        timeout_msg=ack_timeout_msg,
        empty_msg=ack_timeout_msg,
    )
    if err:
        return ProbeResult.failure(err)

    # 硬红线：写完必须再读；读失败或读回 != new_id 都不得当成功。
    last_failure = ""
    for _ in range(_XXJ_READBACK_TRIES):
        time.sleep(_XXJ_WRITE_SETTLE_S)
        readback = probe_xinxieji(bus, timeout_s)
        if not readback.ok:
            last_failure = f"写后读回失败：{readback.message}"
            continue
        if readback.motor_id != new_id:
            last_failure = (
                f"写后读回不一致：目标 ID={new_id}，"
                f"读回 ID={readback.motor_id}"
            )
            continue
        # motor_id 用实读值，不用目标值冒充。
        return ProbeResult.success(
            "xinxieji",
            readback.motor_id,
            message=f"写入并读回确认 CAN ID={readback.motor_id}",
        )

    return ProbeResult.failure(
        last_failure or f"写后读回失败：目标 ID={new_id}"
    )


def _read_damiao_rid(
    bus: _ProbeBus,
    esc_for_addr: int,
    rid: int,
    expect_mst: int,
    timeout_s: float,
) -> tuple[Optional[int], str]:
    """按 ESC 寻址读一个达妙寄存器；成功 ``(值, "")``，失败 ``(None, 中文原因)``。

    读请求发到 ``0x7FF``，回复仲裁 ID = ``expect_mst``、``D[2]=0x33``
    （规格 §6.6）。只用 ``parse_register_reply`` 真解析；超时/无合法包不猜值。
    """
    # 过滤顺序有讲究：先挡本机读请求回灌（0x7FF），再按 MST 过滤，然后才解析——
    # 免得普通反馈帧或别的轴的回包被当成这次读的结果。
    def _match(arb_id: int, data: bytes) -> Optional[object]:
        if arb_id == REG_CMD_ARB:
            return None
        if arb_id != expect_mst:
            return None
        if data is None or len(data) != 8:
            return None
        parsed = parse_register_reply(data)
        if parsed is None:
            return None
        got_rid, value = parsed
        if got_rid != rid:
            return None
        return int(value)  # 值可以是 0（合法寄存器值），判空只能用 None

    try:
        arb, payload = build_read_register(esc_for_addr, rid)
    except ValueError as exc:
        return None, f"发送达妙读寄存器失败：{exc}"

    empty_msg = f"未解析到合法达妙 RID{rid} 值（禁止猜测）"
    value, err = _await_reply(
        bus,
        arb,
        payload,
        _match,
        timeout_s,
        not_open_msg="总线未打开，无法读达妙寄存器",
        send_err_prefix="发送达妙读寄存器失败",
        timeout_msg=(
            f"超时未收到达妙 RID{rid} 读回复"
            f"（寻址 ESC={esc_for_addr}，期望 MST={expect_mst}）"
        ),
        empty_msg=empty_msg,
    )
    if err or value is None:
        return None, err or empty_msg
    return int(value), ""


def write_damiao_ids(
    bus: _ProbeBus,
    esc_id: int,
    mst_id: int,
    current_esc_for_addr: int,
    timeout_s: float,
) -> ProbeResult:
    """写达妙 ESC_ID（RID8）与 MST_ID（RID7），保存后读回校验。

    对照 ``damiao-notes.md`` §9.2–§9.4 与
    https://jia-xie.github.io/python-damiao-driver/dev/concept/registers/

    参数：
    - ``esc_id`` / ``mst_id``：要写入的目标（**显式指定**，红线 2；不猜）；
    - ``current_esc_for_addr``：写寄存器帧内 ``CANID_L/H`` 用的**当前** ESC
      （通常为写前读到的旧 ESC；手册：寻址填"发命令时电机当前 ESC"，
      刚改过 ESC 后后续命令要用新 ESC——notes §9.4 第 5 条）；
    - ``timeout_s``：每步读回等待上限。

    流程（任一步失败 → 失败，不冒成功）：
    1. 用旧 ESC 写 RID7（MST）再写 RID8（ESC）；**两条之间必须 flush**（红线 4）；
    2. **先失能**（notes §9.3 注 1：仅在失能模式下 Save 有效），新旧 ESC 各发一遍
       失能帧，再发 ``build_store_params``（``D[2]=0xAA``）落闪存，等写闪存（≤30 ms）；
    3. 用新 ``esc_id`` 读回 RID8 / RID7（回复听 ``mst_id`` 仲裁），两者都须与目标一致；
       否则失败，中文含「写后读回不一致」。

    注意：第 3 步读回**只能证明 RAM 里的值**（``0x55`` 立即生效但不落闪存）。要确认真
    存住，得断电再读一次——成功文案不得声称已持久化（红线 5）。
    """
    if timeout_s is None or timeout_s <= 0:
        return ProbeResult.failure("超时时间无效，无法写达妙 ID")

    try:
        write_mst = build_write_register(
            current_esc_for_addr, RID_MST_ID, mst_id
        )
        write_esc = build_write_register(
            current_esc_for_addr, RID_ESC_ID, esc_id
        )
        store = build_store_params(esc_id)  # 用【新】ESC 寻址
    except ValueError as exc:
        return ProbeResult.failure(f"达妙目标 ESC/MST 或寻址非法：{exc}")

    disable = build_disable()

    # —— 1. 写 RID7 / RID8（仍用旧 ESC 寻址）；每条之间 flush 防 TX 合并丢帧 ——
    err = _send_frame(
        bus,
        write_mst[0],
        write_mst[1],
        not_open_msg="总线未打开，无法写达妙 ESC/MST",
        send_err_prefix="发送达妙写寄存器失败",
    )
    if err:
        return ProbeResult.failure(err)
    _flush(bus, timeout_s)

    err = _send_frame(
        bus,
        write_esc[0],
        write_esc[1],
        not_open_msg="总线未打开，无法写达妙 ESC/MST",
        send_err_prefix="发送达妙写寄存器失败",
    )
    if err:
        return ProbeResult.failure(err)
    _flush(bus, timeout_s)

    # —— 2. 保存前必须失能（红线 5）：旧 ESC 与新 ESC 都发一遍，覆盖两种寻址约定 ——
    err = _send_frame(
        bus,
        current_esc_for_addr,
        disable,
        not_open_msg="总线未打开，无法失能达妙电机",
        send_err_prefix="发送达妙失能帧失败",
    )
    if err:
        return ProbeResult.failure(err)
    if esc_id != current_esc_for_addr:
        # 刚写进去的 ESC 立即生效，所以两条失能帧之间也要排空
        _flush(bus, timeout_s)
        err = _send_frame(
            bus,
            esc_id,
            disable,
            not_open_msg="总线未打开，无法失能达妙电机",
            send_err_prefix="发送达妙失能帧失败",
        )
        if err:
            return ProbeResult.failure(err)
    _flush(bus, timeout_s)

    # —— 3. 保存（用新 esc_id 寻址）——
    err = _send_frame(
        bus,
        store[0],
        store[1],
        not_open_msg="总线未打开，无法保存达妙参数",
        send_err_prefix="发送达妙保存参数失败",
    )
    if err:
        return ProbeResult.failure(err)
    _flush(bus, timeout_s)

    time.sleep(_DAMIAO_STORE_SETTLE_S)

    # —— 4. 读回校验（禁止用目标值冒充；不一致含「写后读回不一致」）——
    read_esc, err_esc = _read_damiao_rid(
        bus, esc_id, RID_ESC_ID, mst_id, timeout_s
    )
    if read_esc is None:
        return ProbeResult.failure(f"写后读回失败（ESC）：{err_esc}")

    read_mst, err_mst = _read_damiao_rid(
        bus, esc_id, RID_MST_ID, mst_id, timeout_s
    )
    if read_mst is None:
        return ProbeResult.failure(f"写后读回失败（MST）：{err_mst}")

    if read_esc != esc_id or read_mst != mst_id:
        return ProbeResult.failure(
            f"写后读回不一致：目标 ESC={esc_id}/MST={mst_id}，"
            f"读回 ESC={read_esc}/MST={read_mst}"
        )

    return ProbeResult.success(
        "damiao",
        read_esc,
        mst_id=read_mst,
        message=(
            f"写入并读回确认 ESC_ID={read_esc}，MST_ID={read_mst}"
            "（读回只证明 RAM 值；要确认已存进闪存，请断电后再读一次）"
        ),
    )


def _is_plausible_damiao_mst_arb(arb_id: int) -> bool:
    """粗过滤：反馈 / 寄存器回复的仲裁 ID 才是 MST，不是我们发出去的控制口。

    对照 damiao-notes §3：POS_VEL=``0x100+ESC``、VEL=``0x200+ESC``、
    FORCE_POS=``0x300+ESC``。这些是本机 TX 的控制口；Hub 的 TX 回灌（如 ``0x106``）
    被当成 MST 的话，后续寄存器读必失败。MST 合法范围仍是 ``[0, 0x7FF]``（§9）。
    """
    if arb_id == REG_CMD_ARB:
        return False
    if 0x100 <= arb_id <= 0x3FF:
        return False
    return 0 <= arb_id <= 0x7FF


def _damiao_esc_sweep_candidates(preferred: Optional[int] = None) -> list[int]:
    """单机探测时的 ESC 寻址候选（显式列表；"没听到"绝不当成功）。

    优先：反馈提示 / 默认表常见值，再扫 ``0..32``（手册 ESC 常用小 ID）。
    """
    ordered: list[int] = []
    for esc in (
        ([preferred] if preferred is not None else [])
        + [1, 2, 3, 4, 5, 6, 7, 0]
        + list(range(0, 33))
    ):
        if esc is None:
            continue
        e = int(esc)
        if e < 0 or e > 0x7FF:
            continue
        if e not in ordered:
            ordered.append(e)
    return ordered


def probe_damiao(bus: _ProbeBus, timeout_s: float) -> ProbeResult:
    """读探测达妙当前 ESC_ID + MST_ID（实听实读，不猜）。

    策略（针对"电机不主动发反馈"的现场）：
    1. **短听反馈**：非控制口的 8 字节帧 → ``mst_id = mst_id_from_feedback_arb(arb)``，
       ``D[0] & 0x0F`` 当 ESC 寻址提示。没听到**绝不**冒充 ``mst=0``；
    2. **再寄存器读 ESC**（``0x7FF`` / ``D[2]=0x33`` / RID8）：有提示先按提示 ESC 读；
       没提示或提示读失败 → 按候选 ESC 扫读（单机场景，任一次合法 RID8 回复即成功，
       回复 arb 即 MST，值即 ESC）；
    3. 全程失败 → ``ProbeResult.failure``（不带假 ID）。

    本机 ``send`` 的 TX 回灌只进 log listener；真出现控制口回灌时由
    ``_is_plausible_damiao_mst_arb`` 过滤掉。
    """
    if timeout_s is None or timeout_s <= 0:
        return ProbeResult.failure("超时时间无效，无法探测达妙 ID")

    deadline = time.monotonic() + float(timeout_s)
    # 未收到前保持空；禁止预填 mst=0 / 默认 ESC（红线 1）。
    captured_mst: list[int] = []
    captured_esc_hint: list[int] = []
    captured_esc: list[int] = []
    # "fb" → 等反馈；"reg" → 等寄存器读回复；"done" → 收尾空跑。
    phase: list[str] = ["fb"]
    expect_mst: list[Optional[int]] = [None]  # None = 扫读时接受任意合法 MST

    def _remaining() -> float:
        return max(0.0, deadline - time.monotonic())

    def _on_frame(arb_id: int, data: bytes) -> Optional[object]:
        if arb_id == REG_CMD_ARB:
            return None
        if data is None or len(data) != 8:
            return None
        if not _is_plausible_damiao_mst_arb(arb_id):
            return None

        if phase[0] == "fb":
            # 寄存器回包也带 MST 仲裁 ID：若碰巧先到，同样可当反馈源（仍不猜）。
            captured_mst.append(mst_id_from_feedback_arb(arb_id))
            captured_esc_hint.append(int(data[0]) & 0x0F)
            return True

        if phase[0] == "reg":
            if expect_mst[0] is not None and arb_id != expect_mst[0]:
                return None
            parsed = parse_register_reply(data)
            if parsed is None:
                return None
            rid, value = parsed
            if rid != RID_ESC_ID:
                return None
            # 扫读时以实收 arb 为 MST；有期望 MST 时上面已过滤。
            if not captured_mst:
                captured_mst.append(mst_id_from_feedback_arb(arb_id))
            elif expect_mst[0] is None:
                # 扫读成功：MST 以本次回复的 arb 为准（覆盖反馈阶段可能的噪声）
                captured_mst[0] = mst_id_from_feedback_arb(arb_id)
            captured_esc.append(int(value))
            return True

        return None

    # 整个探测只挂这一个 listener；扫读各轮用 reset() 复用（红线 6 + 规格 §6.9）。
    catcher = _FrameCatcher(bus, _on_frame)

    def _try_read_esc(
        esc_for_addr: int,
        *,
        require_mst: Optional[int],
        wait_s: float,
    ) -> bool:
        """发 RID8 读并等合法回复（返回是否拿到值）。失败不猜。"""
        if wait_s <= 0:
            return False
        catcher.reset()
        captured_esc.clear()
        expect_mst[0] = require_mst
        phase[0] = "reg"
        try:
            arb, payload = build_read_register(esc_for_addr, RID_ESC_ID)
            bus.send(arb, payload, False)
        except CanBusNotOpenError:
            raise  # 总线没开是"环境错误"，交给主流程转成明确文案
        except Exception:  # noqa: BLE001 — 单次读失败就当这一轮没读到
            return False
        return catcher.wait(wait_s) and bool(captured_esc)

    try:
        # —— 阶段 1：短听反馈（电机持续发就能直接用；不发也不冒充）——
        listen_s = min(0.35, max(0.05, float(timeout_s) * 0.25))
        listen_s = min(listen_s, _remaining())
        catcher.wait(listen_s)

        esc_hint: Optional[int] = None
        known_mst: Optional[int] = None
        if captured_mst and captured_esc_hint:
            known_mst = captured_mst[0]
            esc_hint = captured_esc_hint[0]

        # —— 阶段 2a：有反馈提示则先按提示 ESC 读 ——
        if known_mst is not None and esc_hint is not None and _remaining() > 0:
            try:
                if _try_read_esc(
                    esc_hint,
                    require_mst=known_mst,
                    wait_s=min(0.4, _remaining()),
                ):
                    return ProbeResult.success(
                        "damiao",
                        captured_esc[0],
                        mst_id=known_mst,
                    )
            except CanBusNotOpenError:
                return ProbeResult.failure("总线未打开，无法读达妙 ESC_ID")

        # —— 阶段 2b：无反馈或提示读失败 → 扫 ESC 寄存器读（单机）——
        # 清掉可能失败的半结果；成功必须以本轮寄存器回复为准。
        captured_esc.clear()
        if known_mst is None:
            captured_mst.clear()

        candidates = _damiao_esc_sweep_candidates(esc_hint)
        n = max(1, len(candidates))
        for esc in candidates:
            left = _remaining()
            if left <= 0:
                break
            # 每个候选分一点时间：至少 20ms、至多 120ms
            per = min(0.12, max(0.02, left / max(1, n // 4)))
            per = min(per, left)
            try:
                ok = _try_read_esc(esc, require_mst=None, wait_s=per)
            except CanBusNotOpenError:
                return ProbeResult.failure("总线未打开，无法读达妙 ESC_ID")
            if ok and captured_esc and captured_mst:
                return ProbeResult.success(
                    "damiao",
                    captured_esc[0],
                    mst_id=captured_mst[0],
                )

        if known_mst is not None:
            return ProbeResult.failure(
                "听到达妙反馈但寄存器读 ESC 失败"
                "（提示 ESC 不对或电机未回包；禁止猜测）"
            )
        return ProbeResult.failure(
            "未听到达妙反馈，且扫 ESC 寄存器读均无合法回包"
            "（未接电机/波特率不对/非达妙；禁止猜测）"
        )
    finally:
        phase[0] = "done"
        catcher.detach()
