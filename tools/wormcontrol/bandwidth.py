"""带宽压测：这条 USB/CAN 链路到底能撑多少帧每秒？

为什么需要
----------

配置里的 ``bus.tick_hz × max_tx_per_tick``（默认 30 × 9 ≈ 270 帧/秒）是**估**出来的：
gs_usb 的物理上限远高于串口，但真正卡脖子的是 pyusb 的每次控制传输开销。
不做一次实测就不知道"270 帧/秒"是保守还是已经在丢帧。

本工具发的是**只读查询帧**（鑫械技 ``0x92`` 读角度、达妙读寄存器），
不改变任何电机状态，所以可以在装好机器后随时跑。

用法::

    python tools/wormcontrol/bandwidth.py                # 默认 300 帧
    python tools/wormcontrol/bandwidth.py --frames 600
    python tools/wormcontrol/bandwidth.py --hold-s 3     # 连续发 3 秒

输出：实际帧率、队列丢弃数、以及"按这个结果建议 tick_hz 取多少"。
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

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.drivers.xinxieji import build_query_92  # noqa: E402
from wormcontrol.protocol import damiao as dm_proto  # noqa: E402


def _frames_for(config) -> list[tuple[int, bytes]]:
    """按轴表造一串**无害**的查询帧。"""
    frames: list[tuple[int, bytes]] = []
    for axis in config.axes:
        if axis.vendor == "xinxieji":
            frames.append((0x140 + axis.motor_id, build_query_92()))
        else:
            arb, data = dm_proto.build_read_register(axis.motor_id, dm_proto.RID_MST_ID)
            frames.append((arb, data))
    return frames or [(0x601, bytes(8))]


def main(argv: Optional[list[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="wormControl 带宽压测")
    parser.add_argument("--frames", type=int, default=300, help="总共发多少帧")
    parser.add_argument("--hold-s", type=float, default=0.0, help="改为按时间压测")
    parser.add_argument("--yes", action="store_true", help="不询问，直接连")
    args = parser.parse_args(argv)

    from wormcontrol.link.gs_usb import (
        format_device_label,
        gs_usb_available,
        list_gs_usb_devices,
    )

    print("wormControl 带宽压测（只发只读查询帧）")
    if not gs_usb_available():
        print("真机不可用：缺少 libusb/gs_usb（先跑 python -m wormcontrol.envcheck）")
        return 2
    devices = list_gs_usb_devices()
    if not devices:
        print("没发现 candleLight 适配器。")
        return 2
    adapter = format_device_label(devices[0])
    if len(devices) > 1:
        for index, device in enumerate(devices):
            print(f"  [{index}] {format_device_label(device)}")
        try:
            choice = int(input("选哪一台？").strip() or "0")
        except (EOFError, ValueError):
            choice = 0
        adapter = format_device_label(devices[choice])

    config = config_module.load_app_config()
    from wormcontrol.bus.can_bus import CanBus

    bus = CanBus(tx_min_interval_s=config.bus.tx_min_interval_s)
    try:
        bus.open(adapter, config.bus.bitrate)
    except Exception as exc:
        print(f"打不开适配器：{exc}")
        return 1

    frames = _frames_for(config)
    try:
        time.sleep(0.3)
        before = bus.snapshot_stats()
        started = time.monotonic()
        sent = 0
        if args.hold_s > 0:
            deadline = started + args.hold_s
            while time.monotonic() < deadline:
                arb, data = frames[sent % len(frames)]
                bus.send(arb, data)
                sent += 1
        else:
            for _ in range(max(1, args.frames)):
                arb, data = frames[sent % len(frames)]
                bus.send(arb, data)
                sent += 1
        bus.flush_tx(timeout_s=5.0)
        elapsed = max(1e-6, time.monotonic() - started)
        after = bus.snapshot_stats()
    finally:
        bus.close()

    # 键名以 CanBus.snapshot_stats 为准：tx 是真正写上总线的帧数，tx_q_replaced 是被同槽新帧顶掉、没写出去的帧数。
    tx_before = int(before.get("tx", 0) or 0)
    tx_after = int(after.get("tx", 0) or 0)
    drops = int(after.get("tx_q_replaced", 0) or 0) - int(
        before.get("tx_q_replaced", 0) or 0
    )
    achieved = (tx_after - tx_before) / elapsed
    print()
    print(f"请求帧数：{sent}　实际发出：{tx_after - tx_before}　耗时：{elapsed:.2f} s")
    print(f"实测帧率：{achieved:.0f} 帧/秒　队列丢弃：{drops}")
    print()
    if drops > 0:
        print("结论：这条链路在丢帧——把「设置」里的周期频率（tick_hz）或每拍帧数调低一档。")
    else:
        per_tick = max(1, int(config.bus.max_tx_per_tick))
        suggested = max(10, int(achieved / per_tick * 0.6))
        print(
            f"结论：没有丢帧。按每拍 {per_tick} 帧算，"
            f"tick_hz 取 {suggested} 以内是安全的（现在配置是 {config.bus.tick_hz:g}）。"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
