"""Native keyboard, joint scrubbing, endpoint state and button-style checks."""
from __future__ import annotations

import argparse
import json
import time

from wormlab.cli import ROOT


def verify(w):
    import numpy as np
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QEnterEvent, QKeyEvent, QMouseEvent, QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLineEdit
    from wormlab.controller import Refused

    out=ROOT/'outputs/manual_controls';out.mkdir(parents=True,exist_ok=True);app=QApplication.instance()
    w.timer.stop();w.resize(1600,1000);w.activateWindow();w.raise_();QTest.qWait(100);app.processEvents();checks={};g=w.hud.gauges
    no=Qt.KeyboardModifier.NoModifier;alt=Qt.KeyboardModifier.AltModifier
    def drag(index,dx,modifiers=no):
        start=g.joint_rect(index).center().toPoint();end=start+QPoint(dx,0)
        QTest.mouseMove(g,start);QTest.mousePress(g,Qt.MouseButton.LeftButton,modifiers,start)
        event=QMouseEvent(QEvent.Type.MouseMove,QPointF(end),QPointF(g.mapToGlobal(end)),Qt.MouseButton.NoButton,Qt.MouseButton.LeftButton,modifiers)
        app.sendEvent(g,event);QTest.mouseRelease(g,Qt.MouseButton.LeftButton,modifiers,end)
    def cancel():
        w.stop_all();deadline=time.perf_counter()+10
        while w._busy and time.perf_counter()<deadline:QTest.qWait(10)
        assert not w._busy
        w.reset_scene();w.object_mode.setCurrentIndex(0);app.processEvents()
    def render():
        w.canvas.repaint()
        w.refresh();app.processEvents()
    assert w.surface_margin.value()==400
    np.testing.assert_allclose(w.controller.physics.model.geom('ground').size[:2]*2,[2.8,.8])
    checks['default_auto_margin_400mm']=True
    for field in (w.inputs[0],w.inputs[0].lineEdit()):
        field.setFocus();QTest.keyClick(field,Qt.Key.Key_Return)
        assert not w.runner.active and not w._busy
    text=QLineEdit(w.hud);text.show();text.setFocus();QTest.keyClick(text,Qt.Key.Key_Return)
    assert not w.runner.active;text.hide();text.deleteLater()
    w.scene_combo.setFocus();QTest.keyClick(w.scene_combo,Qt.Key.Key_Return)
    assert w.runner.active and w._busy
    token=w._token;controller=w.controller
    event=QKeyEvent(QEvent.Type.KeyPress,Qt.Key.Key_Return,no,'\r',True)
    app.sendEvent(w.canvas,event);assert w.controller is controller and w._token==token
    qpos=controller.physics.data.qpos.copy();drag(0,20)
    np.testing.assert_array_equal(controller.physics.data.qpos,qpos);assert g._drag is None
    w.canvas.setFocus();QTest.keyClick(w.canvas,Qt.Key.Key_Space);assert w.runner.paused
    QTest.keyClick(w.canvas,Qt.Key.Key_Return);assert w.runner.paused and w.controller is controller
    cancel();w.canvas.setFocus();QTest.keyClick(w.canvas,Qt.Key.Key_Enter);assert w.runner.active
    cancel();checks['enter_starts_scene_without_text_autostart_or_active_task_restart']=True
    checks['joints_disabled_during_demo_and_pause']=True
    w.follow_box.setChecked(True);before=w.view.camera.distance
    position=w.canvas.rect().center()
    event=QWheelEvent(QPointF(position),QPointF(w.canvas.mapToGlobal(position)),QPoint(),QPoint(0,240),Qt.MouseButton.NoButton,no,Qt.ScrollPhase.ScrollUpdate,False)
    app.sendEvent(w.canvas,event);chosen=w.view.camera.distance
    assert chosen<before and w.follow_box.isChecked()
    assert np.isclose(chosen,before*np.exp(-240/1600))
    for _ in range(40):w.view.update_camera(.04);assert w.view.camera.distance==chosen
    w.apply_surface_settings();app.processEvents();assert w.view.camera.distance==chosen and w.view.follow_enabled
    checks['wheel_zoom_is_immediate_and_follow_keeps_the_selected_scale']=True
    for index in range(7):
        w.reset_scene();w.object_mode.setCurrentIndex(0);app.processEvents();c=w.controller
        initial=c.physics.desired.copy();qpos=c.physics.data.qpos.copy();drag(index,2)
        assert c.phase=='JOGGING'
        expected=initial.copy();expected[index]+=np.deg2rad(1)
        np.testing.assert_allclose(c._jog_goal,expected,atol=1e-10)
        np.testing.assert_array_equal(c.physics.data.qpos,qpos)
        for _ in range(1800):
            velocity=c.physics.desired_velocity.copy();c.step()
            assert np.max(np.abs(c.physics.desired_velocity))<=c.config.vmax+1e-8
            assert np.max(np.abs(c.physics.desired_velocity-velocity))<=c.config.amax*c.config['timestep_s']+1e-8
            if c.phase=='IDLE':break
        assert c.phase=='IDLE',c.message
        assert abs(np.rad2deg(c.physics.q[index]-initial[index])-1)<.2
        assert c.attached=={'A':True,'B':False}
    checks['all_seven_joint_drags_execute_with_speed_acceleration_and_support_limits']=True
    w.reset_scene();initial=w.controller.physics.desired[0];drag(0,20)
    normal=w.controller._jog_goal[0]-initial
    w.reset_scene();drag(0,20,alt);fine=w.controller._jog_goal[0]-initial
    assert np.isclose(fine/normal,.2)
    w.reset_scene();drag(0,1000);assert np.rad2deg(w.controller._jog_goal[0])==190
    bad=w.controller._jog_goal.copy();bad[0]=np.deg2rad(190.1)
    try:w.controller.jog_joints(bad)
    except Refused:pass
    else:raise AssertionError('Out-of-range joint goal was accepted')
    checks['alt_fine_drag_and_absolute_joint_limit']=True
    w.reset_scene();c=w.controller
    from wormlab.scene import CollisionChecker
    checker=CollisionChecker(c.config,c.support,c.anchor,c.scene)
    blocked=None
    for index in range(7):
        for delta in (-1.2,1.2,-2.4,2.4):
            goal=c.physics.desired.copy();goal[index]+=delta
            if c.config.in_limits(goal) and not checker.edge(c.physics.desired,goal):blocked=goal;break
        if blocked is not None:break
    assert blocked is not None
    qpos=c.physics.data.qpos.copy();assert not c.jog_joints(blocked)
    np.testing.assert_array_equal(c.physics.data.qpos,qpos);assert c._jog_goal is None
    w.stop_all();drag(0,20);assert c.phase=='HELD' and c._jog_goal is None
    w.reset_scene();w.object_mode.setCurrentIndex(1);qpos=c.physics.data.qpos.copy();drag(0,20)
    np.testing.assert_array_equal(c.physics.data.qpos,qpos);assert c._jog_goal is None
    w.object_mode.setCurrentIndex(0);checks['collision_hold_and_anchor_editing_block_joint_motion']=True
    render();w.grab().save(str(out/'manual_A_support.png'))
    assert g.end_status('A')[0]=='已锚定' and g.end_status('B')[0]=='未锚定'
    c.select_anchor('g1');result=c.plan_target();assert result.success;c.execute(result)
    while c.phase=='MOVING':c.step(25)
    assert c.phase=='IDLE';c.request_transfer('g1')
    # The lock of the new end turns for a while before it bears; then both ends are held until the support is confirmed.
    assert g.end_status('A')[0]=='已锚定' and g.end_status('B')[0]=='夹紧中' and not c.attached['B']
    while not c.attached['B']:c.step(25)
    assert all(c.attached.values()) and g.end_status('B')[0]=='夹紧中'
    while c.transfer_stage!='releasing':c.step(25)
    assert c.support=='B' and g.end_status('A')[0]=='松开中' and g.end_status('B')[0]=='已锚定'
    while c.phase=='TRANSFER':c.step(25)
    assert c.support=='B' and g.end_status('A')[0]=='未锚定' and g.end_status('B')[0]=='已锚定'
    render();w.grab().save(str(out/'manual_B_support.png'))
    checks['endpoint_states_follow_actual_double_lock_and_support_transfer']=True
    colors={}
    for button in (w.plan_button,w.go_anchor_button):
        def sample():
            app.processEvents();shot=button.grab().toImage();dpr=shot.devicePixelRatio()
            return shot.pixelColor(round(5*dpr),round(5*dpr)).getRgb()[:3]
        # The pointer's arrival and departure are sent to the button itself: a simulated move of the real pointer does not hover a button on macOS.
        centre=QPointF(button.rect().center());away=QPointF(-1,-1)
        def over(inside):
            place=centre if inside else away;move=QMouseEvent(QEvent.Type.MouseMove,place,button.mapToGlobal(place),Qt.MouseButton.NoButton,Qt.MouseButton.NoButton,no)
            if inside:app.sendEvent(button,QEnterEvent(centre,centre,button.mapToGlobal(centre)));app.sendEvent(button,move)
            else:app.sendEvent(button,move);app.sendEvent(button,QEvent(QEvent.Type.Leave))
        button.setEnabled(True);over(False);normal=sample()
        over(True);hover=sample()
        button.setEnabled(False);disabled=sample()
        assert np.linalg.norm(np.array(normal,float)-hover)>10,(normal,hover)
        assert np.linalg.norm(np.array(disabled,float)-hover)>10,(disabled,hover)
        button.setEnabled(True);colors[button.text()]={'normal':normal,'hover':hover,'disabled':disabled}
    w.refresh();checks['primary_buttons_have_distinct_hover_and_disabled_rendering']=True
    result={'success':True,'checks':checks,'button_colors':colors}
    (out/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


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
    w.show()
    app.processEvents()
    try:
        print(json.dumps(verify(w), ensure_ascii=False), flush=True)
    finally:
        w.close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())