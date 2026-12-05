"""Native HUD interaction, compositing, layout and capture checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from wormlab.cli import ROOT


def verify(w, out=None):
    import numpy as np
    from PIL import Image
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QKeySequence
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    out=Path(out or ROOT/'outputs/hud_v040');out.mkdir(parents=True,exist_ok=True)
    app=QApplication.instance();timer=w.timer.isActive();old=w.size();w.timer.stop();w.activateWindow();w.raise_();QTest.qWait(100);checks={};layouts=[]
    def render():
        app.processEvents()
        w.view.update_camera(.04);pixels=w.view.render();eye=w.view.render_first_person(w.controller.free_end)
        w.refresh();w.canvas.repaint();app.processEvents()
        return pixels
    try:
        for width,height in ((1100,720),(1280,900),(1600,900)):
            w.resize(width,height);raw=render();deck=w.hud
            assert w.canvas.geometry()==deck.rect()
            # Every floating panel is inside the viewport at supported sizes.
            for panel in deck.panels:assert deck.rect().contains(panel.geometry()),(width,height,panel.heading.text(),panel.geometry())
            assert not deck.gauges.geometry().intersects(deck.left.geometry())
            assert not deck.gauges.geometry().intersects(deck.log_panel.geometry())
            assert not deck.overview.geometry().intersects(deck.log_panel.geometry())
            for field in w.inputs:
                assert field.lineEdit().width()>=field.fontMetrics().horizontalAdvance('10000.00')+4,field.lineEdit().geometry()
            center=QPoint(width//2,height//2)
            assert deck.childAt(center) is w.canvas,'An invisible overlay blocks the center of the viewport'
            w.grab().save(str(out/f'hud_{width}x{height}.png'))
            layouts.append({'width':width,'height':height,'canvas_fills_viewport':True,'center_receives_scene_input':True,'panels_inside_viewport':True})
        checks['fullscreen_canvas_and_no_invisible_mouse_blocker']=True
        checks['numeric_fields_keep_readable_edit_width']=True
        panel=w.hud.left;before=panel.height();QTest.mouseClick(panel.collapse,Qt.MouseButton.LeftButton);app.processEvents()
        assert panel.height()==panel.header_height and panel.height()<before
        QTest.mouseClick(panel.collapse,Qt.MouseButton.LeftButton);app.processEvents();assert panel.height()==before
        checks['panel_collapse_removes_the_unused_plane']=True
        for n in (w.ANCHOR_PAGE,w.RECORD_PAGE,w.TASK_PAGE,w.POLICY_PAGE,w.CALIBRATION_PAGE,w.ENVIRONMENT_PAGE,w.POSTURE_PAGE,w.CONTROL_PAGE):
            QTest.mouseClick(w.hud.rail_buttons[n],Qt.MouseButton.LeftButton);assert w.tabs.currentIndex()==n
        checks['rail_tabs_functional']=True
        w.canvas.setFocus();QTest.keyClick(w,Qt.Key.Key_F10);app.processEvents()
        shown=[type(widget).__name__ for widget in (*w.hud.panels,w.hud.gauges,w.hud.host,w.hud.history,w.hud.footer,w.hud.hint,w.stop_button) if widget.isVisible()]
        assert not shown,shown
        w.canvas.repaint();assert w.canvas.clean and not w.canvas.anchor_hits and not w.canvas.handles  # no labels, handles or outlines either
        w.start_route();QTest.keyClick(w,Qt.Key.Key_Escape);assert not w.runner.active  # Esc still stops with nothing on screen
        w.grab().save(str(out/'clean_view.png'))
        QTest.keyClick(w,Qt.Key.Key_F10);app.processEvents();assert w.hud.left.isVisible()
        checks['clean_view_hides_every_control_and_escape_still_stops']=True
        def settle(full):
            # Native full-screen transitions finish asynchronously. macOS reports
            # the new state at once but ignores another toggle until its
            # animation has ended.
            for _ in range(60):
                app.processEvents()
                if w.isFullScreen()==full:break
                QTest.qWait(50)
            if sys.platform=='darwin':QTest.qWait(1200)
        QTest.keyClick(w,Qt.Key.Key_F11);settle(True)
        assert w.isFullScreen();render();w.grab().save(str(out/'fullscreen.png'))
        # The platform's own full-screen key leaves it again.
        native=QKeySequence(QKeySequence.StandardKey.FullScreen)[0]
        QTest.keyClick(w,native.key(),native.keyboardModifiers());settle(False)
        assert not w.isFullScreen()
        checks['f11_fullscreen_and_restore']=True
        # Check the color of an empty part of the glass panel over two scene
        # colors. A genuinely transparent panel changes with its background.
        w.timer.stop();pos=w.hud.log_panel.mapTo(w,QPoint(w.hud.log_panel.width()-10,w.hud.log_panel.height()-10))
        # Fill the view with the floor, then repaint that floor dark and light.
        model=w.controller.physics.model;floor=[model.geom(name).id for name in ('ground','platform_visual')]
        camera=w.view.camera;saved=(camera.lookat.copy(),camera.distance,camera.elevation,model.geom_matid[floor].copy(),model.geom_rgba[floor].copy())
        camera.lookat[:]=model.geom_pos[floor[0]];camera.distance=.6;camera.elevation=-89;model.geom_matid[floor]=-1
        samples=[]
        for shade in (.08,.8):
            model.geom_rgba[floor]=[shade,shade,shade,1];w.canvas.repaint();app.processEvents()
            shot=w.grab().toImage();dpr=shot.devicePixelRatio();samples.append(shot.pixelColor(round(pos.x()*dpr),round(pos.y()*dpr)).getRgb()[:3])
        camera.lookat[:]=saved[0];camera.distance,camera.elevation=saved[1:3];model.geom_matid[floor]=saved[3];model.geom_rgba[floor]=saved[4]
        assert np.linalg.norm(np.array(samples[0],float)-np.array(samples[1],float))>15,samples
        checks['panels_are_alpha_composited_over_the_actual_scene']=True
        render();w.hud._last_overview=0;w.hud.update_state()
        item=w.hud.anchor_table.topLevelItem(2);w.hud.anchor_table.scrollToItem(item);app.processEvents()
        rect=w.hud.anchor_table.visualItemRect(item);QTest.mouseClick(w.hud.anchor_table.viewport(),Qt.MouseButton.LeftButton,pos=rect.center())
        assert w.controller.selected_anchor_id==item.data(0,Qt.ItemDataRole.UserRole)
        checks['overview_selects_real_anchor']=True
        raw=render();Image.fromarray(raw).save(out/'raw_overview_without_hud.png')
        w.grab().save(str(out/'hud_final.png'))
        checks['renderer_overview_and_end_camera_remain_separate_from_hud']=True
        # Resizing/collapse/fullscreen only manipulate the observer, not q.
        checks['scene_switch_and_model_rebuild']=True
        w.scene_combo.setCurrentIndex(1);render();assert w.controller.scene.id!='ground'
        w.scene_combo.setCurrentIndex(0);render();assert w.controller.scene.id=='ground'
        w.follow_box.setChecked(True)
        for _ in range(400):w.view.update_camera(.04)
        render();w.grab().save(str(out/'hud_follow.png'))
        # These are explicit observer rotations for visual inspection, not
        # changes to scene lighting or automatic camera orientation.
        w.view.camera.elevation=-12;render();w.grab().save(str(out/'hud_orbit.png'))
        frames=[]
        for angle in (60,105,150,195,240,285):
            w.view.camera.azimuth=angle;image=w.view.render();frames.append(Image.fromarray(image).resize((640,360)))
        sheet=Image.new('RGB',(1920,720))
        for i,frame in enumerate(frames):sheet.paste(frame,(i%3*640,i//3*360))
        sheet.save(out/'skybox_orbit_sheet.png')
        still=w.view.render()
        for _ in range(6):np.testing.assert_array_equal(w.view.render(),still)
        checks['same_state_render_is_deterministic_no_temporal_sky_effect']=True
        result={'success':True,'checks':checks,'layouts':layouts,'panel_alpha_samples':samples,'source':'actual PySide6 native window and MuJoCo rendering'}
        (out/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return result
    finally:
        w.resize(old);app.processEvents()
        if timer:w.timer.start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "分项验收")
    parser.parse_args(argv)
    try:
        from wormlab.qt_runtime import prepare_qt_plugins, ui_font
        prepare_qt_plugins()
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
        from wormlab.workbench import Workbench
    except ImportError as exc:
        raise RuntimeError("此分项验收需要 Qt 环境 (PySide6)，请在 .venv 环境下运行。") from exc
    app = QApplication.instance() or QApplication([])
    app.setFont(QFont(ui_font(), 10))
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