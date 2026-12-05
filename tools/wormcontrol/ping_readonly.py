"""只读点名：J1–J7 到底谁在总线上说话（**不发任何动作帧**）。

只发两种命令，都是"读"：

- ``0x92`` 读多圈角；
- ``0x9A`` 读状态（温度 / 母线电压 / 抱闸 / 错误位）。

**绝不发** ``0x80``（关输出）、``0x81``（刹停保持）、``0xA2``（速度）、``0xA4``
（位置）、``0x76``（复位）；默认也**不发** ``0x79``（广播读 ID）—— 在 YF 这批固件上
广播会引出好几秒、每秒上千帧的 ID 回包，把总线灌满，后面的读全被淹掉（界面上的
「鑫械技 ID 盘点」就是发这个）。真要盘点再加 ``--inventory``，而且放在最后做。

用法::

    python tools/wormcontrol/ping_readonly.py
    python tools/wormcontrol/ping_readonly.py --ids 1,2,3,4,5,6,7
    python tools/wormcontrol/ping_readonly.py --inventory     # 额外做一次广播读 ID

报告同时写到 ``local/wormcontrol/logs/ping_readonly-*.txt``。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol import paths  # noqa: E402
from wormcontrol.link import libusb  # noqa: E402

libusb.backend()

import can  # noqa: E402

from wormcontrol.protocol import xinxieji as P  # noqa: E402

BITRATE = 1_000_000
REPLY_WAIT_S = 0.25

_LINES: list[str] = []


def say(text: str = "") -> None:
    print(text)
    _LINES.append(text)


class _Rx:
    """收集总线上的帧（过滤掉自己的发送回显）。"""

    def __init__(self, bus: "can.BusABC") -> None:
        self.bus = bus
        self.frames: list[tuple[int, bytes]] = []

    def drain(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            msg = self.bus.recv(timeout=0.02)
            if msg is None:
                continue
            if getattr(msg, "is_error_frame", False):
                continue
            if getattr(msg, "is_rx", True) is False:
                continue
            self.frames.append((msg.arbitration_id, bytes(msg.data)))

    def take(self) -> list[tuple[int, bytes]]:
        out = self.frames
        self.frames = []
        return out


def _send(bus: "can.BusABC", arb: int, data: bytes) -> None:
    bus.send(can.Message(arbitration_id=arb, data=data, is_extended_id=False))


def main(argv: Optional[list[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="鑫械技只读点名（不改任何东西）")
    parser.add_argument("--ids", default="1,2,3,4,5,6,7", help="逐个读的 ID 列表")
    parser.add_argument(
        "--inventory", action="store_true", help="额外做一次 0x79 广播读 ID（会灌总线几秒）"
    )
    args = parser.parse_args(argv)

    ids = [int(item) for item in str(args.ids).split(",") if item.strip()]

    say("鑫械技只读点名（0x92 / 0x9A，全程不动作）")
    say(f"时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    say()

    try:
        bus = can.Bus(interface="gs_usb", channel=0, index=0, bitrate=BITRATE)
    except Exception as exc:
        say(f"打不开适配器：{exc}")
        say("多半是界面还开着、或另一个程序（厂家助手/cangaroo）占着适配器。")
        return _write_report(1)

    rx = _Rx(bus)
    replied: list[int] = []
    try:
        for mid in ids:
            hits = 0
            angle = None
            for _ in range(3):
                _send(bus, P.tx_id(mid), P.build_query_92())
                rx.drain(REPLY_WAIT_S)
                frames = [item for item in rx.take() if item[0] == P.rx_id(mid)]
                hits += len(frames)
                for _arb, data in frames:
                    value = P.parse_92(data)
                    if value is not None:
                        angle = value
            if hits:
                replied.append(mid)
                text = f"，角度 {angle:.2f}°" if angle is not None else ""
                say(f"  ID {mid}: 角度回包 {hits}/3{text}")
            else:
                say(f"  ID {mid}: 角度 0/3 —— 没答")

            hits = 0
            status = None
            for _ in range(2):
                _send(bus, P.tx_id(mid), P.build_query_9a())
                rx.drain(REPLY_WAIT_S)
                frames = [item for item in rx.take() if item[0] == P.rx_id(mid)]
                hits += len(frames)
                for _arb, data in frames:
                    parsed = P.parse_9a(data)
                    if parsed is not None:
                        status = parsed
            if not hits:
                say(f"       状态 0/2 —— 没答")
            elif status is None:
                say(f"       状态有回包但解析不了")
            else:
                err = (
                    f"，错误位 0x{status.error_state:04X}（{status.errors_text()}）"
                    if status.errors
                    else "，无错误位"
                )
                say(
                    f"       状态 {status.temp}℃ / {status.voltage:.1f}V / "
                    f"抱闸{'松开' if status.brake_release else '锁死'}{err}"
                )

        if args.inventory:
            say()
            say("== 0x79 广播读 ID（末尾做；随后会有几秒 ID 回包洪水，属正常）==")
            _send(bus, P.CAN_ID_CFG_ARB, P.build_read_can_id())
            rx.drain(3.0)
            seen: dict[int, int] = {}
            for arb, data in rx.take():
                motor_id = P.parse_read_can_id_reply(data)
                if motor_id is None and 0x241 <= arb <= 0x260:
                    motor_id = arb - 0x240
                if motor_id is not None:
                    seen[int(motor_id)] = seen.get(int(motor_id), 0) + 1
            if seen:
                say("  总线上有：" + "、".join(f"ID {k}" for k in sorted(seen)))
            else:
                say("  一个都没回")
        say()

        say("== 结论 ==")
        missing = [mid for mid in ids if mid not in replied]
        if not replied:
            say("  全部没回包 —— 先查供电 / 接线 / 120Ω。")
        elif missing:
            say(f"  有回包：{replied}")
            say(f"  没回包：{missing}")
        else:
            say(f"  全部有回包：{replied} —— 总线侧没问题。")
    finally:
        try:
            bus.shutdown()
        except Exception:
            pass

    return _write_report(0)


def _write_report(code: int) -> int:
    try:
        paths.ensure_logs_dir()
        target = paths.logs_dir() / time.strftime("ping_readonly-%Y%m%d-%H%M%S.txt")
        target.write_text("\n".join(_LINES) + "\n", encoding="utf-8")
        print(f"\n报告已保存：{target}")
    except Exception:
        pass
    return code


if __name__ == "__main__":
    raise SystemExit(main())
