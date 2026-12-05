"""应用装配与入口：``python -m wormcontrol``。

设计约束（与仓库前两代一致，冒烟测试依赖）：

- **import 本模块不建 QApplication、不打开设备、不建窗口**；
- :func:`create_app` 可重复调用（已有实例就复用），否则离屏冒烟会崩；
- :func:`environment_warnings` 只做只读探测，缺依赖时给一句"能照做"的中文；
- 未捕获异常统一进 :func:`install_excepthook`：写 ``logs/crash.log`` + 弹一个
  可复制的对话框。**界面程序最怕"闪退且什么都没留下"**。
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Optional

from wormcontrol import paths


def environment_warnings() -> list[str]:
    """启动自检：返回需要提示用户的问题（人话）。没有问题返回空列表。"""
    warnings: list[str] = []
    try:
        from wormcontrol.diag import checks

        libusb = checks.check_libusb()
        if not libusb.ok:
            warnings.append(
                "真机连接不可用：" + libusb.detail + "\n（仿真模式不受影响；"
                "详见「诊断」页）"
            )
    except Exception as exc:  # pragma: no cover - 自检本身不该影响启动
        warnings.append(f"环境自检失败（不影响仿真）：{exc}")
    return warnings


def install_excepthook() -> None:
    """把未捕获异常写进 ``logs/crash.log``，并在 GUI 里弹窗提示。"""

    def _hook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        paths.ensure_logs_dir()
        try:
            with open(paths.crash_log_path(), "a", encoding="utf-8") as handle:
                handle.write(f"\n==== {__import__('time').strftime('%Y-%m-%d %H:%M:%S')} ====\n")
                handle.write(text)
        except OSError:
            pass
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            if QApplication.instance() is not None:
                box = QMessageBox()
                box.setIcon(QMessageBox.Icon.Critical)
                box.setWindowTitle("程序出错了")
                box.setText("发生了一个未预料的错误，已写进日志。")
                box.setDetailedText(text)
                box.setInformativeText(f"日志：{paths.crash_log_path()}")
                box.exec()
        except Exception:
            pass
        try:
            sys.stderr.write(text)
        except Exception:
            pass

    sys.excepthook = _hook


def create_app(argv: Optional[list[str]] = None) -> "QApplication":  # noqa: F821
    """获取或创建 QApplication（已存在则复用）。"""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    existing = QApplication.instance()
    if existing is not None:
        return existing  # type: ignore[return-value]
    # 150% 缩放时不要四舍五入成 200%，否则整个界面会平白放大一圈。
    try:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    except Exception:
        pass
    # macOS 上 Qt 的平台插件要在建 QApplication 之前登记，与 WormLab 共用同一处。
    from wormlab.qt_runtime import prepare_qt_plugins

    prepare_qt_plugins()
    if sys.platform == "darwin":
        from PySide6.QtGui import QSurfaceFormat

        from wormcontrol.ui.widgets.sim3d_gl import surface_format

        QSurfaceFormat.setDefaultFormat(surface_format())
    app = QApplication(list(sys.argv if argv is None else argv))
    app.setApplicationName("wormControl")
    app.setOrganizationName("wormControl")
    return app


def _log_console(text: str) -> None:
    """启动期提示：有控制台就打印，没有（pythonw）就写日志，绝不因为 stderr 为 None 崩掉。"""
    line = f"[wormcontrol] {text}"
    try:
        if sys.stderr is not None:
            print(line, file=sys.stderr)
            return
    except Exception:
        pass
    try:
        paths.ensure_logs_dir()
        with open(paths.logs_dir() / "startup.log", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except Exception:
        pass


def create_main_window(
    profile: Optional[object] = None,
    *,
    ui_override: Optional[bool] = None,
    scale_override: Optional[float] = None,
) -> "MainWindow":  # noqa: F821
    """建主窗（加载 config.json，不打开适配器）。"""
    from wormcontrol import config as config_module
    from wormcontrol.hub.session import RigSession
    from wormcontrol.ui.main_window import MainWindow
    from wormcontrol.ui.theme import build_profile, profile_for_window

    config = config_module.load_app_config_or_default()
    session = RigSession(config)
    if profile is None:
        profile = profile_for_window(config.ui, override=ui_override)
        if scale_override is not None:
            profile = build_profile(
                touch=bool(getattr(profile, "touch", False)),
                scale=float(scale_override),
            )
    return MainWindow(session, profile=profile)  # type: ignore[arg-type]


def main(argv: Optional[list[str]] = None) -> int:
    """启动 GUI。"""
    install_excepthook()
    args = list(sys.argv[1:] if argv is None else argv)
    # 自定义参数只给我们自己解析；不要交给 QApplication，免得 Qt 把 --touch 当未知选项
    app = create_app([sys.argv[0]])

    from wormcontrol import config as config_module
    from wormcontrol.ui.theme import (
        apply_app_theme,
        build_profile,
        parse_ui_args,
        profile_for_window,
    )

    options = parse_ui_args(args)
    config = config_module.load_app_config_or_default()
    profile = profile_for_window(config.ui, override=options.get("touch"))  # type: ignore[arg-type]
    if options.get("scale") is not None:
        profile = build_profile(
            touch=profile.touch,
            scale=float(options["scale"]),  # type: ignore[arg-type]
        )
    apply_app_theme(app, profile)

    warnings = environment_warnings()
    for text in warnings:
        _log_console(text)

    window = create_main_window(profile=profile)
    # pythonw 没有控制台：把第一条环境问题放进状态栏，别让它静默消失
    if warnings:
        try:
            window.report_startup_warning(warnings[0])
        except Exception:
            pass
    fullscreen = options.get("fullscreen")
    if fullscreen is None:
        fullscreen = bool(config.ui.fullscreen)
    if fullscreen:
        window.showFullScreen()
    elif profile.touch:
        window.showMaximized()
    else:
        window.show()
    return int(app.exec())


__all__ = [
    "create_app",
    "create_main_window",
    "environment_warnings",
    "install_excepthook",
    "main",
]
