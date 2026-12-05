"""What differs between desktops: Qt's plugins at startup, and the interface font."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import sys

# A family with Chinese for the interface, in order of preference: Windows, macOS, Linux.
UI_FONTS = ("Microsoft YaHei UI", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Micro Hei")
_ui_font = None


def ui_font():
    """The interface font: the first of the preferred families this system has, else Qt's own default.

    Naming a family the system lacks makes Qt search every font for a stand-in at startup.
    """
    global _ui_font
    if _ui_font is None:
        from PySide6.QtGui import QFontDatabase, QGuiApplication
        installed = set(QFontDatabase.families())
        _ui_font = next((family for family in UI_FONTS if family in installed), QGuiApplication.font().family())
    return _ui_font


def prepare_qt_plugins():
    if sys.platform != "darwin":
        return

    import PySide6
    from PySide6.QtCore import QCoreApplication, Qt

    # Qt reports the Command key as Control on macOS and the Control key as
    # Meta. The robot is driven with the physical Control key on every
    # platform, so keep the keys as they are labelled.
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_MacDontSwapCtrlAndMeta)

    plugins = Path(PySide6.__file__).resolve().parent / "Qt" / "plugins"
    if not plugins.is_dir():
        return

    # Qt's plugin scanner excludes files carrying macOS's UF_HIDDEN flag,
    # even when their directory is correctly registered with Qt. Clear only
    # that flag; preserve all other flags, contents and permissions.
    for path in (plugins, *plugins.rglob("*")):
        flags = path.stat().st_flags
        if flags & stat.UF_HIDDEN:
            os.chflags(path, flags & ~stat.UF_HIDDEN)
    # Register the venv's plugin directory before QApplication asks for the
    # native backend; do not rely on a wheel's compiled-in search location.
    from PySide6.QtCore import QCoreApplication
    QCoreApplication.addLibraryPath(str(plugins))
    os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH",str(plugins/"platforms"))
