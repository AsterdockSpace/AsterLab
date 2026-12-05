"""Native-window tests for adaptive viewport, picking and smooth follow."""
import time
import numpy as np
from PySide6.QtCore import Qt,QPoint,QPointF
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

def verify(w):
    active=w.timer.isActive();oldsize=w.size();oldfollow=w.follow_box.isChecked();checks={}
    w.timer.stop()
    try:
        for width,height in ((1280,900),(1550,780)):
            w.resize(width,height);QApplication.processEvents()
            w.canvas.repaint()
            assert (w.view.width,w.view.height)==(w.canvas.width(),w.canvas.height())
            assert w.canvas.anchor_hits
            for anchor in w.controller.scene.anchors:
                if anchor.id in w.canvas.anchor_hits:
                    np.testing.assert_allclose(w.canvas.anchor_hits[anchor.id],w.canvas.project(anchor.pose[:3,3]))
        checks['viewport_adapts_and_picking_aligns']=True
        # The window shares its GL context with Qt. The sky is where that
        # sharing shows first, so compare it with a render in a context of its own.
        from PySide6.QtGui import QImage
        from .rendering import View
        w.canvas.repaint();shot=w.canvas.grabFramebuffer().scaled(w.view.width,w.view.height).convertToFormat(QImage.Format.Format_RGB888)
        window=np.frombuffer(shot.constBits(),dtype=np.uint8).reshape(shot.height(),shot.bytesPerLine())[:,:shot.width()*3].reshape(shot.height(),shot.width(),3)
        alone=View(w.controller.physics,w.view.width,w.view.height)
        try:
            alone.camera.lookat[:]=w.view.camera.lookat
            for key in ('distance','azimuth','elevation'):setattr(alone.camera,key,getattr(w.view.camera,key))
            reference=alone.render()
        finally:alone.close()
        strip=slice(0,w.view.height//8)
        assert np.abs(window[strip].astype(float)-reference[strip]).mean()<12
        checks['window_sky_matches_an_independent_render']=True
        target=w.controller.target.copy();q=w.controller.physics.q.copy()
        w.follow_box.setChecked(True);before=w.view.camera.lookat.copy();w.view.update_follow(.04);w.view.render()
        points=np.array([w.view.project(p) for p in w.view.robot_bounds_points()])
        assert np.all((points[:,0]>0)&(points[:,0]<w.view.width)&(points[:,1]>0)&(points[:,1]<w.view.height))
        np.testing.assert_array_equal(w.controller.physics.q,q);np.testing.assert_array_equal(w.controller.target,target)
        checks['smooth_follow_frames_robot_without_moving_it']=True
        for _ in range(400):w.view.update_camera(.04)
        distance=w.view.camera.distance;position=w.canvas.rect().center()
        wheel=QWheelEvent(QPointF(position),QPointF(w.canvas.mapToGlobal(position)),QPoint(),QPoint(0,480),Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.ScrollUpdate,False)
        QApplication.sendEvent(w.canvas,wheel)
        assert w.follow_box.isChecked() and w.view.follow_enabled
        assert w.view.camera.distance<distance
        for _ in range(400):w.view.update_camera(.04)
        chosen=w.view.camera.distance
        assert chosen<distance
        for _ in range(100):w.view.update_camera(.04)
        assert abs(w.view.camera.distance-chosen)<1e-5
        checks['mouse_wheel_keeps_follow_and_remembers_distance']=True
        w.canvas.setFocus();QTest.keyPress(w.canvas,Qt.Key.Key_W);w.keyboard_tick(.1);QTest.keyRelease(w.canvas,Qt.Key.Key_W)
        # Moved by hand the view goes on following, from where it was moved to.
        assert w.follow_box.isChecked() and w.view.follow_enabled and np.linalg.norm(w.view._follow_offset)>.05
        offset=w.view.camera.lookat-w.view.follow_center()
        for _ in range(100):w.view.update_camera(.04)
        assert np.allclose(w.view.camera.lookat-w.view.follow_center(),offset,atol=2e-3)
        checks['manual_pan_keeps_follow']=True
        # The view can be turned to look up at the scene from below.
        elevation=w.view.camera.elevation;w.view.orbit(0,-60)
        assert w.view.camera.elevation>30;w.view.camera.elevation=elevation
        checks['view_looks_up_from_below']=True
    finally:
        w.follow_box.setChecked(oldfollow);w.clear_keyboard();w.resize(oldsize);QApplication.processEvents()
        w.canvas.repaint()
        if active:w.timer.start()
    return checks
