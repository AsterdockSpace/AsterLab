"""Native Qt input checks, including mode switching while a key is held."""
import numpy as np
from scipy.spatial.transform import Rotation
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest


def verify(window):
    w=window;checks={};timer_active=w.timer.isActive();live=w.live_box.isChecked();lookat=w.view.camera.lookat.copy()
    w.timer.stop();w.reset_scene();w.live_box.setChecked(False);w.canvas.setFocus()
    no=Qt.KeyboardModifier.NoModifier;shift=Qt.KeyboardModifier.ShiftModifier;ctrl=Qt.KeyboardModifier.ControlModifier;alt=Qt.KeyboardModifier.AltModifier
    def stroke(key,modifiers=no):
        QTest.keyPress(w.canvas,key,modifiers);w.keyboard_tick(.1);QTest.keyRelease(w.canvas,key,modifiers)
    def angle(a,b):return float(Rotation.from_matrix(b[:3,:3] @ a[:3,:3].T).magnitude())
    try:
        w.view.render();cal=w.view.calibration();r=np.asarray(cal["camera_optical_to_world"])[:3,:3]
        right,up,forward=r[:,0],-r[:,1],r[:,2]
        target=w.controller.target.copy();orbit=(w.view.camera.distance,w.view.camera.azimuth,w.view.camera.elevation)
        for key,axis in ((Qt.Key.Key_W,forward),(Qt.Key.Key_S,-forward),(Qt.Key.Key_A,-right),(Qt.Key.Key_D,right),(Qt.Key.Key_Q,up),(Qt.Key.Key_E,-up)):
            before=w.view.camera.lookat.copy();stroke(key);delta=w.view.camera.lookat-before
            assert np.allclose(delta,axis*.06,atol=1e-7),(key,delta,axis)
            np.testing.assert_array_equal(w.controller.target,target)
        checks["observer_six_directions"]=True
        assert orbit==(w.view.camera.distance,w.view.camera.azimuth,w.view.camera.elevation)
        checks["observer_preserves_orbit"]=True

        before=w.view.camera.lookat.copy();w._busy=True;w.runner.active=True
        try:stroke(Qt.Key.Key_D)
        finally:w._busy=False;w.runner.active=False
        assert np.linalg.norm(w.view.camera.lookat-before)>.05
        checks["observer_during_task"]=True

        before=w.view.camera.lookat.copy();stroke(Qt.Key.Key_D);normal=np.linalg.norm(w.view.camera.lookat-before)
        before=w.view.camera.lookat.copy();stroke(Qt.Key.Key_D,alt);fine=np.linalg.norm(w.view.camera.lookat-before)
        assert np.isclose(fine/normal,.2,atol=1e-8)
        before=w.controller.target.copy();stroke(Qt.Key.Key_D,shift);normal=np.linalg.norm(w.controller.target[:3,3]-before[:3,3])
        before=w.controller.target.copy();stroke(Qt.Key.Key_D,shift|alt);fine=np.linalg.norm(w.controller.target[:3,3]-before[:3,3])
        assert np.isclose(fine/normal,.2,atol=1e-8)
        before=w.controller.target.copy();stroke(Qt.Key.Key_D,ctrl);normal=angle(before,w.controller.target)
        before=w.controller.target.copy();stroke(Qt.Key.Key_D,ctrl|alt);fine=angle(before,w.controller.target)
        assert np.isclose(fine/normal,.2,atol=1e-8)
        checks["keyboard_alt_fine_all_modes"]=True

        # With Shift the keys move the target the way the same keys move the view: W away, A to the left, level with the floor, and Q up.
        host=w.controller.physics.host_pose()[:3,:3];seen=[host.T @ axis for axis in (right,up,forward)];axes=w.key_axes()
        for key,column,sign in ((Qt.Key.Key_D,0,1),(Qt.Key.Key_A,0,-1),(Qt.Key.Key_Q,1,1),(Qt.Key.Key_E,1,-1),(Qt.Key.Key_W,2,1),(Qt.Key.Key_S,2,-1)):
            before=w.controller.target.copy();stroke(key,shift);moved=w.controller.target[:3,3]-before[:3,3]
            assert np.allclose(moved,sign*axes[:,column]*.006,atol=1e-7) and moved @ seen[column]*sign>.003,(key,moved)
        assert np.allclose(axes[:,1],[0,0,1]) and abs(axes[2,0])<1e-9 and abs(axes[2,2])<1e-9 and np.allclose(axes.T @ axes,np.eye(3),atol=1e-9)
        checks["keyboard_moves_target_as_the_view"]=True

        QTest.keyPress(w.canvas,Qt.Key.Key_D);w.keyboard_tick(.1)
        camera=w.view.camera.lookat.copy();before=w.controller.target.copy()
        QTest.keyPress(w.canvas,Qt.Key.Key_Shift);w.keyboard_tick(.1)
        assert (w.controller.target[:3,3]-before[:3,3]) @ w.key_axes()[:,0]>.005
        np.testing.assert_array_equal(camera,w.view.camera.lookat)
        before=w.controller.target.copy();QTest.keyPress(w.canvas,Qt.Key.Key_Control);w.keyboard_tick(.1)
        np.testing.assert_array_equal(before[:3,3],w.controller.target[:3,3]);assert angle(before,w.controller.target)>.03
        QTest.keyRelease(w.canvas,Qt.Key.Key_Control);QTest.keyRelease(w.canvas,Qt.Key.Key_Shift)
        before=w.controller.target.copy();w.keyboard_tick(.1)
        assert np.linalg.norm(w.view.camera.lookat-camera)>.05
        np.testing.assert_array_equal(before,w.controller.target)
        QTest.keyRelease(w.canvas,Qt.Key.Key_D)
        checks["keyboard_live_modifier_switch"]=True

        station=w.controller.scene.anchor(w.canvas.selected_anchor);original=station.pose.copy()
        w.object_mode.setCurrentIndex(1);stroke(Qt.Key.Key_D,shift)
        assert w.object_mode.currentIndex()==0
        np.testing.assert_array_equal(station.pose,original)
        checks["keyboard_robot_mode_does_not_edit_anchor"]=True

        QTest.keyPress(w.canvas,Qt.Key.Key_D);w.keyboard_box.setChecked(False)
        before=w.view.camera.lookat.copy();w.keyboard_tick(.1)
        assert not w._keys;np.testing.assert_array_equal(before,w.view.camera.lookat)
        QTest.keyRelease(w.canvas,Qt.Key.Key_D);w.keyboard_box.setChecked(True)
        checks["keyboard_disable_clears_hold"]=True

        QTest.keyPress(w.canvas,Qt.Key.Key_D);w.inputs[0].setFocus()
        before=w.view.camera.lookat.copy();w.keyboard_tick(.1)
        assert not w._keys;np.testing.assert_array_equal(before,w.view.camera.lookat)
        QTest.keyRelease(w.inputs[0],Qt.Key.Key_D)
        QTest.keyPress(w.inputs[0],Qt.Key.Key_W);w.keyboard_tick(.1);QTest.keyRelease(w.inputs[0],Qt.Key.Key_W)
        np.testing.assert_array_equal(before,w.view.camera.lookat)
        checks["keyboard_text_focus_protected"]=True
        assert w.keyboard_box.text()=="启用按键控制";checks["keyboard_label"]=True
    finally:
        w._busy=False;w.runner.active=False;w.clear_keyboard();w.reset_scene();w.view.camera.lookat[:]=lookat
        w.live_box.setChecked(live);w.canvas.setFocus();w.view.render()
        if timer_active:w.timer.start()
    return checks
