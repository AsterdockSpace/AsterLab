"""真实窗口的 OpenGL 3D 冒烟（人工/开发机用，不属于离线单测）。

离屏平台（``QT_QPA_PLATFORM=offscreen``）没有 OpenGL 上下文，所以 ``smoke_ui.py``
只能验证软件线框。这个脚本用系统默认的 Qt 平台开一个真窗口，验证：

1. OpenGL 3.3 上下文和着色器能起来；
2. 3D 页能切过去并抓到非空画面（抓 GL 的 FBO，HUD 也包含在内）；
3. 手柄点动 J2 时 TCP 真的变了；
4. 关窗时断开，不碰真机、不碰真手柄。

用法::

    python tools/wormcontrol/smoke_3d_gl.py
    python tools/wormcontrol/smoke_3d_gl.py --out 3d_gl_smoke.png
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

# 绝不碰真手柄：急停/记点都会 vibrate。
os.environ.setdefault("WORMCONTROL_GAMEPAD", "fake")

from PySide6.QtWidgets import QApplication  # noqa: E402

from wormcontrol import config as config_module  # noqa: E402
from wormcontrol.app import create_app  # noqa: E402
from wormcontrol.hub.session import Phase, RigSession  # noqa: E402
from wormcontrol.input.router import Action  # noqa: E402
from wormcontrol.ui.main_window import MainWindow  # noqa: E402
from wormcontrol.ui.theme import build_profile  # noqa: E402


def pump(app: QApplication, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenGL 3D smoke test")
    parser.add_argument("--out", default="3d_gl_smoke.png", help="screenshot path")
    args = parser.parse_args(argv)

    platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if platform in ("offscreen", "minimal"):
        print(f"QT_QPA_PLATFORM={platform} has no OpenGL; run without it (or with windows).")
        return 2

    app = create_app(sys.argv)
    session = RigSession(config_module.load_app_config())
    window = MainWindow(session, profile=build_profile(touch=False))
    window.resize(1180, 820)
    window.show()
    pump(app, 0.4)

    window.sim_check.setChecked(True)
    window._on_connect()  # noqa: SLF001
    pump(app, 0.8)
    if not session.is_connected or not session.is_sim:
        print("simulation connection failed")
        window.close()
        return 1

    window.tabs.setCurrentWidget(window.sim_page)  # noqa: SLF001
    pump(app, 0.8)
    view = window.sim_page.view
    print("render_mode:", view.render_mode)
    gl = getattr(view, "_gl", None)
    if view.render_mode != "opengl" or gl is None:
        print("OpenGL view is not active; check stderr for context/shader errors.")
        window.close()
        return 1
    version = gl.context().format().version() if gl.context() is not None else (0, 0)
    print("OpenGL version:", version)
    if tuple(version) < (3, 3):
        print("OpenGL 3.3 is required for this view.")
        window.close()
        return 1

    zero_tcp = window.sim_page.last_tcp
    window._on_gamepad_action(Action("jog", "J2", 5.0))  # noqa: SLF001
    pump(app, 0.7)
    window._on_gamepad_action(Action("jog_stop", "J2"))  # noqa: SLF001
    pump(app, 0.3)
    moved_tcp = window.sim_page.last_tcp
    moved = (
        zero_tcp is not None
        and moved_tcp is not None
        and sum(abs(moved_tcp[i] - zero_tcp[i]) for i in range(3)) > 0.1
    )
    print("tcp:", zero_tcp, "->", moved_tcp, "moved:", moved)
    print("phase:", getattr(window._last_snapshot, "phase", None))  # noqa: SLF001

    image = gl.grabFramebuffer()
    target = Path(args.out)
    ok_image = not image.isNull() and image.width() > 100
    if ok_image:
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(str(target))
        print("screenshot:", target, image.width(), "x", image.height())
    else:
        print("grabFramebuffer returned an empty image")

    ok_phase = window._last_snapshot is not None and window._last_snapshot.phase is Phase.READY  # noqa: SLF001
    window.close()
    pump(app, 0.2)
    ok_closed = not session.is_connected
    print("closed:", ok_closed)
    return 0 if (moved and ok_image and ok_phase and ok_closed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
