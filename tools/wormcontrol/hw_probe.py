"""真机体检（一条命令带你走一遍）：尤其要确认"松力矩时还回不回包"。

为什么必须上真机才知道
----------------------

设计里有两件事**只能靠真机确认**（见 docs/PLAN.md §10 R1）：

1. **鑫械技在 ``0x80``（关输出）状态下还回不回 ``0x92``？**
   - 回：防坠守卫能在松手期间监视角速度；
   - 不回：示教流程**仍然可用**（我们本来就在回锁后才读角，见 PLAN §1.4），
     但松手期间守不住，界面必须提示"扶稳"。
2. **达妙的寄存器读在这台机器上通不通？**（ID 盘点、量程核对都靠它）

这个脚本就是去回答它们的。它只做只读查询与"松手/回锁"这一对动作，
**不发任何运动指令**，每一步都会先把要做什么打出来。

用法::

    python tools/wormcontrol/hw_probe.py                 # 交互式（每步按回车继续）
    python tools/wormcontrol/hw_probe.py --yes           # 不询问，直接跑
    python tools/wormcontrol/hw_probe.py --axis J1       # 指定要试的鑫械技轴

跑完会在控制台打印报告，并写一份 ``local/wormcontrol/logs/hw_probe-*.txt``。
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
from wormcontrol import paths  # noqa: E402
from wormcontrol.diag import scan, translate  # noqa: E402
from wormcontrol.drivers.xinxieji import build_query_92  # noqa: E402
from wormcontrol.hub.session import RigSession  # noqa: E402
from wormcontrol.protocol import damiao as dm_proto  # noqa: E402

_LINES: list[str] = []


def say(text: str = "") -> None:
    print(text)
    _LINES.append(text)


def step(title: str) -> None:
    say()
    say("=" * 62)
    say(f" {title}")
    say("=" * 62)


def ask(prompt: str, *, assume_yes: bool) -> bool:
    if assume_yes:
        say(f"{prompt} → 自动继续（--yes）")
        return True
    try:
        answer = input(f"{prompt} [回车继续 / n 跳过] ").strip().lower()
    except EOFError:
        return False
    return answer not in ("n", "no", "q")


def probe_xxj_feedback(session: RigSession, axis_name: str, *, assume_yes: bool) -> str:
    """松手 3 秒，看还有没有 0x92 回包；然后回锁。返回结论文本。"""
    hub = session.hub
    if hub is None:
        return "未连接"
    driver = hub.get_driver(axis_name)
    axis = next((a for a in session.config.axes if a.name == axis_name), None)
    if axis is None:
        return f"配置里没有 {axis_name}"

    counter: dict[str, int] = {"rx": 0}

    def listener(direction: str, arb_id: int, data: bytes) -> None:
        if direction == "RX" and arb_id == 0x240 + axis.motor_id:
            counter["rx"] += 1

    session.add_log_listener(listener)
    try:
        driver.release()
        send = getattr(session.bus, "send", None)
        # 松手期间主动轮询 3 秒：每 100 ms 发一帧 0x92（只读）
        for _ in range(30):
            if callable(send):
                send(0x140 + axis.motor_id, build_query_92())
            time.sleep(0.1)
    finally:
        session.remove_log_listener(listener)
        session.hold_axis(axis_name)

    if counter["rx"] > 0:
        return (
            f"{axis_name}：松手期间收到 {counter['rx']} 帧回包 → "
            "**可以**在松手时监测角度（防坠守卫可用）"
        )
    return (
        f"{axis_name}：松手期间 0 帧回包 → 松手时拿不到角度。"
        "示教流程仍然可用（回锁后再读角），但防坠守卫守不住这一轴，界面必须提示扶稳。"
    )


def probe_damiao_register(session: RigSession, axis_name: str) -> str:
    hub = session.hub
    if hub is None:
        return "未连接"
    axis = next((a for a in session.config.axes if a.name == axis_name), None)
    if axis is None:
        return f"配置里没有 {axis_name}"
    send = getattr(session.bus, "send", None)
    received: list[tuple[int, bytes]] = []

    def listener(direction: str, arb_id: int, data: bytes) -> None:
        if direction == "RX":
            received.append((arb_id, data))

    session.add_log_listener(listener)
    try:
        if callable(send):
            arb, data = dm_proto.build_read_register(axis.motor_id, dm_proto.RID_MST_ID)
            send(arb, data)
            time.sleep(0.4)
            arb2, data2 = dm_proto.build_read_register(axis.motor_id, 21)  # PMAX
            send(arb2, data2)
            time.sleep(0.4)
    finally:
        session.remove_log_listener(listener)

    mst_replies = [
        item for item in received if item[0] not in (dm_proto.REG_CMD_ARB, 0)
    ]
    if not mst_replies:
        return (
            f"{axis_name}：寄存器读没有回包。可能这台达妙固件不认 0x7FF 读，"
            "或者 ID 不是 "
            f"{axis.motor_id}。ID 盘点/量程核对在这种机器上要改用厂家助手。"
        )
    return (
        f"{axis_name}：寄存器读**有回包**（{len(mst_replies)} 帧，"
        f"首次仲裁 0x{mst_replies[0][0]:03X}）→ ID 盘点与量程核对可用"
    )


def main(argv: Optional[list[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="wormControl 真机体检")
    parser.add_argument("--yes", action="store_true", help="不询问，直接跑")
    parser.add_argument("--axis", default="J1", help="要试的鑫械技轴（默认 J1）")
    parser.add_argument("--damiao", default="L0", help="要试的达妙轴（默认 L0）")
    args = parser.parse_args(argv)

    say("wormControl 真机体检")
    say(f"时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    say("说明：全程只读查询 + 松手/回锁，不发运动指令。请确保机械臂有支撑。")

    step("1. 连接总线")
    config = config_module.load_app_config()
    session = RigSession(config)
    try:
        adapter = _pick_adapter()
        if not adapter:
            return _write_report(1)
        session.connect(adapter)
        time.sleep(0.8)
        say(f"已连接：{adapter}")
    except Exception as exc:
        explanation = translate.explain_exception(exc)
        say(explanation.as_text())
        return _write_report(1)

    try:
        step("2. 听 3 秒总线（有没有人说话）")
        if ask("准备听总线？", assume_yes=args.yes):
            report = scan.listen_bus(session.bus, 3.0, axes=config.axes)
            say(report.summary())

        step("3. 逐轴点名")
        if ask("准备点名？", assume_yes=args.yes):
            ping = scan.ping_axes(session.bus, config.axes)
            say(ping.summary())
            for axis in ping.axes:
                say(f"  {axis.name:<4}{axis.status_text}")

        step("4. 鑫械技：松手期间还回不回包（决定防坠守卫能不能用）")
        if ask(
            f"准备松手 {args.axis} 3 秒（请先扶住这一轴！）", assume_yes=args.yes
        ):
            say(probe_xxj_feedback(session, args.axis, assume_yes=args.yes))

        step("5. 达妙：寄存器读通不通（决定 ID 盘点/量程核对）")
        if ask(f"准备读 {args.damiao} 的寄存器？", assume_yes=args.yes):
            say(probe_damiao_register(session, args.damiao))

        step("6. ID 盘点（只读广播，不会改任何电机）")
        if ask("准备盘点鑫械技 ID？", assume_yes=args.yes):
            say(scan.inventory_xxj(session.bus).summary())
    finally:
        session.disconnect()
        say()
        say("已断开（断开前已让全轴保持）。")

    return _write_report(0)


def _pick_adapter() -> Optional[str]:
    from wormcontrol.link.gs_usb import format_device_label, gs_usb_available, list_gs_usb_devices

    if not gs_usb_available():
        say("真机不可用：缺少 libusb/gs_usb。先运行 python -m wormcontrol.envcheck 看看。")
        return None
    devices = list_gs_usb_devices()
    if not devices:
        say("没发现 candleLight 适配器（1D50:606F / 1209:2323）。")
        return None
    if len(devices) == 1:
        return format_device_label(devices[0])
    for index, device in enumerate(devices):
        say(f"  [{index}] {format_device_label(device)}")
    try:
        choice = int(input("选哪一台？输入序号：").strip() or "0")
    except (EOFError, ValueError):
        choice = 0
    return format_device_label(devices[choice])


def _write_report(code: int) -> int:
    paths.ensure_logs_dir()
    target = paths.logs_dir() / time.strftime("hw_probe-%Y%m%d-%H%M%S.txt")
    try:
        target.write_text("\n".join(_LINES) + "\n", encoding="utf-8")
        print(f"\n报告已保存：{target}")
    except OSError as exc:
        print(f"\n报告写不进去（{exc}），请复制上面的内容。")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
