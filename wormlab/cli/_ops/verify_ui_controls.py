"""Exercise spacebar pause during planning, motion and support transfer."""
from __future__ import annotations

import argparse
import json
import time

from wormlab.cli import ROOT


def verify(w, output):
    import numpy as np
    from PIL import Image
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLineEdit
    from wormlab.ui_keyboard_checks import verify as verify_keyboard
    from .verify_hud_text_layout import verify as verify_layout

    app = QApplication.instance()
    w.timer.stop()
    output.mkdir(parents=True, exist_ok=True)
    checks = {}
    # The keyboard checks give focus to fields of the control page, which must be the page shown.
    w.tabs.setCurrentIndex(w.CONTROL_PAGE)
    app.processEvents()
    checks['content_layout'] = verify_layout(w, output / 'layout')['success']
    checks.update(verify_keyboard(w))
    w.timer.stop()
    w.resize(1600, 900)
    w.reset_scene()
    w.controller.scene.route = ['g1']
    w.loop_box.setChecked(False)
    w.canvas.setFocus()
    assert not w.pause_button.isEnabled()
    assert w.planning_metrics.text().count('-') == 7
    w.start_route()
    assert w.runner.active and w._busy and w.runner.stage == 'planning'
    QTest.keyClick(w.canvas, Qt.Key.Key_Space)
    assert w.runner.paused and '继续' in w.pause_button.text()
    frozen = w.controller.physics.data.qpos.copy()
    frozen_velocity = w.controller.physics.data.qvel.copy()
    frozen_time = w.controller.physics.data.time
    index, cycles = w.runner.index, w.runner.cycles
    deadline = time.perf_counter() + 20
    while w._busy and time.perf_counter() < deadline:
        QTest.qWait(20)
        w.tick()
    assert not w._busy and w.runner.stage == 'moving', w.plan_info.text()
    np.testing.assert_array_equal(w.controller.physics.data.qpos, frozen)
    np.testing.assert_array_equal(w.controller.physics.data.qvel, frozen_velocity)
    assert w.controller.physics.data.time == frozen_time
    assert (w.runner.index, w.runner.cycles) == (index, cycles)
    assert w.controller.execution is not None
    checks['planning_can_finish_while_simulation_remains_paused'] = True
    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, ' ', True)
    app.sendEvent(w.canvas, event)
    assert w.runner.paused
    checks['space_autorepeat_does_not_toggle'] = True
    text = QLineEdit(w.hud)
    text.show()
    text.setFocus()
    app.processEvents()
    QTest.keyClick(text, Qt.Key.Key_Space)
    assert text.text() == ' ' and w.runner.paused
    text.hide()
    text.deleteLater()
    w.canvas.setFocus()
    checks['typing_space_does_not_resume_demo'] = True
    execution = w.controller.execution
    QTest.keyClick(w.canvas, Qt.Key.Key_Space)
    assert not w.runner.paused and w.controller.execution is execution
    for _ in range(5):
        w._last_wall = time.perf_counter() - .04
        w.tick()
    assert w.controller.physics.data.time > frozen_time and w.controller.phase == 'MOVING'
    QTest.mouseClick(w.pause_button, Qt.MouseButton.LeftButton)
    assert w.runner.paused
    frozen = w.controller.physics.data.qpos.copy()
    frozen_time = w.controller.physics.data.time
    for _ in range(6):
        w._last_wall = time.perf_counter() - .12
        w.tick()
    assert w.controller.physics.data.time == frozen_time
    np.testing.assert_array_equal(w.controller.physics.data.qpos, frozen)
    assert w.controller.execution is execution
    camera = w.view.camera.lookat.copy()
    QTest.keyPress(w.canvas, Qt.Key.Key_D)
    w.keyboard_tick(.1)
    QTest.keyRelease(w.canvas, Qt.Key.Key_D)
    assert np.linalg.norm(w.view.camera.lookat - camera) > .05
    np.testing.assert_array_equal(w.controller.physics.data.qpos, frozen)
    checks['motion_pause_keeps_trajectory_and_observer_controls'] = True
    w.grab().save(str(output / 'paused_motion.png'))
    QTest.keyClick(w.canvas, Qt.Key.Key_Space)
    for _ in range(250):
        w._last_wall = time.perf_counter() - .1
        w.tick()
        if w.controller.phase == 'TRANSFER':
            break
    assert w.controller.phase == 'TRANSFER', w.controller.message
    QTest.keyClick(w.canvas, Qt.Key.Key_Space)
    assert w.runner.paused
    frozen = w.controller.physics.data.qpos.copy()
    frozen_time = w.controller.physics.data.time
    attached = w.controller.attached.copy()
    # The handover has just begun: the new end's lock is turning and the old support still bears.
    assert w.controller.transfer_stage == 'clamping' and any(attached.values())
    for _ in range(6):
        w._last_wall = time.perf_counter() - .12
        w.tick()
    assert w.controller.physics.data.time == frozen_time and w.controller.attached == attached
    np.testing.assert_array_equal(w.controller.physics.data.qpos, frozen)
    QTest.keyClick(w.canvas, Qt.Key.Key_Space)
    for _ in range(400):
        w._last_wall = time.perf_counter() - .1
        w.tick()
        if not w.runner.active:
            break
    assert w.runner.cycles == 1 and w.runner.stage == 'complete'
    assert w.controller.support == 'B' and sum(w.controller.attached.values()) == 1
    checks['support_transfer_pause_resumes_to_complete_cycle'] = True
    assert all(w.controller.physics.model.geom(i).name != 'stator_1'
               for i in range(w.controller.physics.model.ngeom))
    for end in ('A', 'B'):
        Image.fromarray(w.view.render_first_person(end)).save(output / f'end_camera_{end}.png')
    w.view.camera.lookat[:] = w.controller.physics.tcp('A')[:3, 3] + [0, 0, .02]
    w.view.camera.distance = .27
    w.view.camera.elevation = -15
    for angle in (45, 135, 225):
        w.view.camera.azimuth = angle
        Image.fromarray(w.view.render()).save(output / f'gripper_after_{angle}.png')
    checks['green_gripper_duplicate_dark_annulus_removed'] = True
    w.start_route()
    QTest.keyClick(w.canvas, Qt.Key.Key_Space)
    assert w.runner.paused
    QTest.keyClick(w.canvas, Qt.Key.Key_Escape)
    assert not w.runner.active and not w.runner.paused and w.controller.phase == 'HELD'
    assert w.controller.execution is None and not w.pause_button.isEnabled()
    checks['escape_cancels_paused_demo'] = True
    deadline = time.perf_counter() + 10
    while w._busy and time.perf_counter() < deadline:
        QTest.qWait(20)
    assert not w._busy
    w.reset_scene()
    w.controller.scene.route = ['g1', 'g2']
    w.loop_box.setChecked(False)
    w.canvas.setFocus()
    QTest.keyClick(w.canvas, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    for _ in range(500):
        if w._busy:
            QTest.qWait(20)
        w._last_wall = time.perf_counter() - .1
        w.tick()
        if w.runner.waiting:
            break
    w.refresh()
    app.processEvents()
    assert w.runner.active and w.runner.waiting and not w.runner.paused and not w.paused
    assert w.runner.index == 1 and w.controller.support == 'B' and w.controller.phase == 'IDLE'
    assert 'PAUSED' not in w.footer.text() and not w.hud.history.isVisible()
    assert '暂停' in w.pause_button.text() and w.start_button.isEnabled()
    step_time = w.controller.physics.data.time
    for _ in range(4):
        w._last_wall = time.perf_counter() - .05
        w.tick()
    assert w.controller.physics.data.time > step_time and w.runner.waiting and w.runner.index == 1
    QTest.keyClick(w.canvas, Qt.Key.Key_Return)
    assert w.runner.active and not w.runner.waiting and not w.paused
    for _ in range(500):
        if w._busy:
            QTest.qWait(20)
        w._last_wall = time.perf_counter() - .1
        w.tick()
        if not w.runner.active:
            break
    assert w.runner.stage == 'complete' and w.runner.cycles == 1 and w.controller.support == 'A'
    checks['single_step_completes_without_auto_pause_and_enter_continues'] = True
    w.reset_scene()
    assert w.planning_metrics.text().count('-') == 7
    assert 'PAUSED' not in w.footer.text()
    checks['reset_clears_pause_and_restores_statistics_placeholders'] = True
    w.refresh()
    app.processEvents()
    w.grab().save(str(output / 'idle_final.png'))
    report = dict(success=True, checks=checks, source='actual Qt input and MuJoCo physics/rendering')
    (output / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "分项验收")
    parser.parse_args(argv)
    try:
        from wormlab.qt_runtime import prepare_qt_plugins
        prepare_qt_plugins()
        from PySide6.QtWidgets import QApplication
        from wormlab.workbench import Workbench
    except ImportError as exc:
        raise RuntimeError("此分项验收需要 Qt 环境 (PySide6)，请在 .venv 环境下运行。") from exc
    app = QApplication.instance() or QApplication([])
    w = Workbench()
    # The checks watch individual phases go by, so they run at a fixed playback rate.
    w.speed.setValue(4)
    w.show()
    app.processEvents()
    try:
        print(json.dumps(verify(w, ROOT / "outputs/ui_controls"), ensure_ascii=False), flush=True)
    finally:
        w.close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())