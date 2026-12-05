"""端到端离屏冒烟：真的建窗口、连仿真、点动、记点、急停、恢复、关窗。

它测的不是"某个函数对不对"，而是**装配对不对**：Qt 事件循环、定时刷新、
页面绑定、会话状态机、关窗顺序。这些在单元测试里全都看不到，但它们恰好是
"双击打开就崩"的高发区。

用法::

    python tools/wormcontrol/smoke_ui.py            # 桌面档，连仿真跑完整流程
    python tools/wormcontrol/smoke_ui.py --touch    # 触屏档（大按钮/标签页/安全区）
    python tools/wormcontrol/smoke_ui.py --shots DIR --touch   # 额外保存每页截图
    python tools/wormcontrol/smoke_ui.py --real     # 不连仿真，只验证"没硬件也能开窗"

退出码 0 = 全过。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# 冒烟要走急停/记点，这些都会 vibrate()。用假手柄，免得开发机上的真手柄自己震。
os.environ.setdefault("WORMCONTROL_GAMEPAD", "fake")

from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.hub.session import Phase, RigSession  # noqa: E402
from wormcontrol.input.router import Action  # noqa: E402
from wormcontrol.ui.main_window import MainWindow  # noqa: E402
from wormcontrol.ui.theme import build_profile  # noqa: E402

_CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    _CHECKS.append((name, bool(condition), detail))


def pump(app: QApplication, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="wormControl 离屏冒烟")
    parser.add_argument("--real", action="store_true", help="不连仿真，只验证开窗")
    parser.add_argument("--touch", action="store_true", help="用触屏档跑（大按钮/可滚动/操作标签页）")
    parser.add_argument("--shots", default="", help="把每页截图保存到这个目录（仅离屏有效）")
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv)
    config = config_module.load_app_config()
    session = RigSession(config)
    profile = build_profile(touch=args.touch)
    window = MainWindow(session, profile=profile)
    window.show()
    pump(app, 0.3)
    check("开窗", window.isVisible())
    check("七个标签页", window.tabs.count() == 7, f"实际 {window.tabs.count()}")
    check("放松页", hasattr(window, "stress_page")
          and window.stress_page.order_edit.text() == "123 4 567",
          f"顺序 {getattr(getattr(window, 'stress_page', None), 'order_edit', None)}")
    check("手柄设置页", hasattr(window.gamepad_page, "pad")
          and window.gamepad_page.binding_table.rowCount() > 0)
    if args.touch:
        check("触屏档生效", window.profile.touch)
        check("七个页面都在左侧栏", len(getattr(window, "nav_buttons", [])) == 7,
              f"实际 {len(getattr(window, 'nav_buttons', []))}")
        check("窗口能塞进 720", window.minimumSizeHint().height() <= 720,
              f"最小需要 {window.minimumSizeHint().height()}")
        check("E-stop 够大", window.estop_btn.minimumHeight() >= 60,
              f"实际 {window.estop_btn.minimumHeight()}")
        check("录制操作标签页", window.record_page.action_tabs is not None
              and window.record_page.action_tabs.count() == 4)
        check("手柄页左栏", window.gamepad_page.findChild(QWidget, "gamepadSidePanel") is not None)
        check("设置页左栏", window.settings_page.findChild(QWidget, "settingsSidePanel") is not None)
        check("诊断分区标签页", window.diag_page.section_tabs is not None
              and window.diag_page.section_tabs.count() == 3)
        check("点动卡片可滚动", hasattr(window.jog_page, "card_scroll"))

    if not args.real:
        window.sim_check.setChecked(True)
        window._on_connect()  # noqa: SLF001 - 冒烟脚本有意直接调内部槽
        pump(app, 1.0)
        snapshot = window._last_snapshot  # noqa: SLF001
        assert snapshot is not None
        check("仿真连接", snapshot.connected)
        check("九轴在线", sum(1 for a in snapshot.axes if a.online) == 9)
        if args.touch:
            check("3D 页在左栏出现", window.sim_nav_btn.isVisible())
            check("触屏 720 仍塞得下", window.minimumSizeHint().height() <= 720,
                  f"最小需要 {window.minimumSizeHint().height()}")
        else:
            check("3D 标签页出现", window.tabs.isTabVisible(window._sim_page_index))  # noqa: SLF001

        # 3D 页：仿真连接后打开，手柄点动要真的让画面里的 TCP 动
        window.tabs.setCurrentWidget(window.sim_page)  # noqa: SLF001
        pump(app, 0.4)
        check("3D 页可打开", window.tabs.currentWidget() is window.sim_page)
        check("3D 走软件绘制", window.sim_page.render_mode == "software",
              window.sim_page.render_mode)
        zero_tcp = window.sim_page.last_tcp
        window._on_gamepad_action(Action("jog", "J2", 5.0))  # noqa: SLF001
        pump(app, 0.6)
        window._on_gamepad_action(Action("jog_stop", "J2"))  # noqa: SLF001
        pump(app, 0.2)
        moved_tcp = window.sim_page.last_tcp
        check("3D 跟着点动",
              zero_tcp is not None and moved_tcp is not None
              and sum(abs(moved_tcp[i] - zero_tcp[i]) for i in range(3)) > 0.1,
              f"{zero_tcp} -> {moved_tcp}")
        check("3D 点动可停", window._last_snapshot is not None
              and window._last_snapshot.phase is Phase.READY)  # noqa: SLF001
        window.tabs.setCurrentWidget(window.stress_page)  # noqa: SLF001
        pump(app, 0.2)
        if args.touch:
            from PySide6.QtWidgets import QAbstractScrollArea

            def in_scroll(widget) -> bool:
                parent = widget.parentWidget()
                while parent is not None:
                    if isinstance(parent, QAbstractScrollArea):
                        return True
                    parent = parent.parentWidget()
                return False

            check("点动安全按钮不在滚动区", not in_scroll(window.jog_page.hold_all_btn)
                  and not in_scroll(window.jog_page.release_all_btn))
            check("E-stop 不在滚动区", not in_scroll(window.estop_btn))
            check("录制示教按钮不在滚动区", not in_scroll(window.record_page.teach_all_btn))
            check("放松开始/停止不在滚动区",
                  not in_scroll(window.stress_page.start_btn)
                  and not in_scroll(window.stress_page.stop_btn))
            pump(app, 0.3)
            check("点动页无横向滚动",
                  window.jog_page.card_scroll.horizontalScrollBar().maximum() == 0,
                  f"最大 {window.jog_page.card_scroll.horizontalScrollBar().maximum()}")

        # 页面错误信号会弹模态框，自动化里换成收集
        errors: list[str] = []
        for page in (
            window.jog_page,
            window.record_page,
            window.gamepad_page,
            window.settings_page,
            window.stress_page,
        ):
            try:
                page.error.disconnect()
            except (RuntimeError, TypeError):
                pass
            page.error.connect(errors.append)
        window.record_page._ask_note = lambda default="": ("冒烟点", True)  # type: ignore[assignment]  # noqa: SLF001

        # 冒烟不依赖这台机器 config.json 里有没有学过锚点位置：显式清掉学习值，
        # 让就绪检查走"只提醒不拦"的分支。真机该夹紧还是要夹紧，那是运行期的事。
        from dataclasses import replace

        try:
            session_config = window._session.config  # noqa: SLF001
            cleared_axes = [
                replace(
                    axis,
                    anchor=replace(axis.anchor, clamp_deg=None, release_deg=None),
                )
                if axis.anchor is not None
                else axis
                for axis in session_config.axes
            ]
            window._session.apply_config(  # noqa: SLF001
                config_module.with_axes(session_config, cleared_axes)
            )
        except Exception:
            pass

        # 就绪检查（此时锚点还没学习，应该只提醒不拦）
        readiness = window._session.readiness()  # noqa: SLF001
        check("就绪检查可跑", bool(readiness.items), readiness.summary())

        # 放松：用 1 轮 / 0.05s 停留把整条流程走一遍（仿真里 iq 恒为 0）
        fast_config = replace(
            window._session.config,  # noqa: SLF001
            stress_release=replace(
                window._session.config.stress_release,  # noqa: SLF001
                rounds=1,
                release_settle_s=0.05,
                lock_settle_s=0.05,
            ),
        )
        window._session.apply_config(fast_config)  # noqa: SLF001
        window.stress_page.bind_session(window._session)  # noqa: SLF001
        window.tabs.setCurrentWidget(window.stress_page)  # noqa: SLF001
        pump(app, 0.3)
        window.stress_page._begin_run()  # noqa: SLF001
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and window.stress_page.is_running:  # noqa: SLF001
            app.processEvents()
            time.sleep(0.02)
        pump(app, 0.2)
        check("放松跑完", not window.stress_page.is_running)  # noqa: SLF001
        result_text = window.stress_page.result_label.text()  # noqa: SLF001
        check("放松有结果", ("最大转矩电流" in result_text) or ("没有读到" in result_text),
              result_text[:80])
        check("放松后回保持", window._last_snapshot is not None
              and window._last_snapshot.phase is Phase.READY,
              str(getattr(window._last_snapshot, "phase", None)))

        # 点动 J1
        window.jog_page._on_jog("J1", 5.0)  # noqa: SLF001
        pump(app, 0.6)
        window.jog_page._on_jog_release("J1")  # noqa: SLF001
        pump(app, 0.2)
        j1 = window._last_snapshot.axis("J1")  # noqa: SLF001
        check("点动有位移", bool(j1 and j1.position not in (None, 0.0)))

        # 记三个点（带备注），每点之间挪一下 J1
        for angle in (8.0, 20.0, 3.0):
            window._session.move_to_pose({"J1": angle}, speed_deg_s=30.0)  # noqa: SLF001
            pump(app, 0.35)
            window.record_page._on_record()  # noqa: SLF001
        pump(app, 0.2)
        check("记录点位", len(window.record_page._doc.waypoints) == 3)  # noqa: SLF001

        # 平滑回放（0.5× 起步更快）
        window.record_page.speed_combo.setCurrentIndex(1)  # noqa: SLF001
        window.record_page._on_play()  # noqa: SLF001
        pump(app, 0.5)
        check("回放已启动", window.record_page.playing)  # noqa: SLF001
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and window.record_page.playing:  # noqa: SLF001
            app.processEvents()
            time.sleep(0.02)
        check("回放结束回到就绪", not window.record_page.playing)  # noqa: SLF001
        check("回放没报错", not errors, "；".join(errors[:2]))

        # 急停 → 恢复
        window._on_estop()  # noqa: SLF001
        pump(app, 0.4)
        check("急停相位", window._last_snapshot.phase is Phase.ESTOP)  # noqa: SLF001
        check("急停横幅", window.banner.isVisible())
        check("恢复按钮出现", window.recover_btn.isVisible())
        window._on_recover()  # noqa: SLF001
        pump(app, 0.3)
        check("恢复相位", window._last_snapshot.phase is Phase.READY)  # noqa: SLF001

        # 手柄：没有手柄时也要"优雅不可用"，不能崩
        check("手柄桥状态可查", isinstance(window._gamepad_ready, bool))  # noqa: SLF001

        # 诊断页（同步跑，避免线程）
        window.diag_page.run_checks()
        pump(app, 0.1)
        check("体检有结果", len(window.diag_page._results) >= 5)  # noqa: SLF001
        check("体检报告可复制", "wormControl" in window.diag_page.report_text())

    if args.shots:
        shot_dir = Path(args.shots)
        shot_dir.mkdir(parents=True, exist_ok=True)
        sizes = [(1280, 720), (1024, 600)]
        pages = [
            ("stress", window.stress_page),
            ("record", window.record_page),
            ("jog", window.jog_page),
            ("gamepad", window.gamepad_page),
            ("diag", window.diag_page),
            ("settings", window.settings_page),
        ]
        if window._sim_page_available:  # noqa: SLF001
            pages.append(("sim3d", window.sim_page))
        for width, height in sizes:
            window.resize(width, height)
            pump(app, 0.3)
            for name, page in pages:
                window.tabs.setCurrentWidget(page)
                pump(app, 0.15)
                target = shot_dir / f"{'touch' if args.touch else 'desktop'}_{width}x{height}_{name}.png"
                window.grab().save(str(target))
            if args.touch and window.record_page.action_tabs is not None:
                window.tabs.setCurrentWidget(window.record_page)
                tabs = window.record_page.action_tabs
                for index in range(tabs.count()):
                    tabs.setCurrentIndex(index)
                    pump(app, 0.15)
                    target = shot_dir / (
                        f"touch_{width}x{height}_record_tab{index}.png"
                    )
                    window.grab().save(str(target))
        print(f"截图：{shot_dir}")

    window.close()
    pump(app, 0.2)
    check("关窗后断开", not window._session.is_connected)  # noqa: SLF001

    failed = [item for item in _CHECKS if not item[1]]
    for name, ok, detail in _CHECKS:
        print(f"[{'OK  ' if ok else 'FAIL'}] {name}" + (f"　{detail}" if detail and not ok else ""))
    print()
    if failed:
        print(f"失败 {len(failed)}/{len(_CHECKS)}")
        return 1
    print(f"全部通过：{len(_CHECKS)}/{len(_CHECKS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
