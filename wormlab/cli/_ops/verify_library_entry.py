"""The library page of the window: scenes are listed group by group and opened from there, and another robot is chosen and stood in the scene on show."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

from wormlab.cli import ROOT


def entries(w):
    """The scenes the tree shows, by group title."""
    tree=w.library_tree;found={}
    for i in range(tree.topLevelItemCount()):
        head=tree.topLevelItem(i);found[head.text(0).split("　")[0]]=[head.child(j) for j in range(head.childCount())]
    return found


def verify(w):
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from wormlab import catalog
    from wormlab.scenarios import load_scene

    out=ROOT/"outputs"/"library_entry";out.mkdir(parents=True,exist_ok=True);app=QApplication.instance();checks={}
    w.resize(1600,1000);QTest.mouseClick(w.hud.rail_buttons[w.LIBRARY_PAGE],Qt.MouseButton.LeftButton);app.processEvents()
    assert w.tabs.currentIndex()==w.LIBRARY_PAGE and w.hud.rail.content.itemAt(0).widget() is w.hud.rail_buttons[w.LIBRARY_PAGE]
    def wait(done,seconds=240):
        deadline=time.perf_counter()+seconds
        while not done() and time.perf_counter()<deadline:QTest.qWait(20)
        assert done(),(w.runner.stage,w.runner.failure,w.controller.message)
    shown=entries(w);assert len(shown["内置场景"])==6 and len(shown["示例场景"])>=4 and len(shown["航天器（占位资产）"])==4
    w.library_filter.setText("卫星");assert set(entries(w))<={"航天器（占位资产）","航天器（由模型导入）"} and len(entries(w)["航天器（占位资产）"])==4
    w.library_filter.setText("");checks["scenes_listed_by_group_and_filtered"]=True
    # An example scene is not in the menu at the top; opened from the library it is put on show and added there.
    before=w.scene_combo.count();item=next(item for item in entries(w)["示例场景"] if "tool_holders" in str(item.data(0,Qt.ItemDataRole.UserRole)["path"]))
    w.library_tree.setCurrentItem(item);assert "工具座" in w.library_note.text()
    w.library_open.click();app.processEvents()
    assert w.controller.scene.holders and w.scene_combo.count()==before+1 and w.scene_combo.currentData()==str(item.data(0,Qt.ItemDataRole.UserRole)["path"])
    item=entries(w)["内置场景"][0];w.library_tree.setCurrentItem(item);w.library_open.click();app.processEvents()
    assert w.controller.scene.id=="ground_walk" or w.scene_combo.currentIndex()==0;checks["scene_opened_from_the_library"]=True
    # Another robot: a file put among the robots, read in, chosen, and stood in the scene on show. Plans are made for it as for the first.
    raw=json.loads((ROOT/"config"/"robot.json").read_text(encoding="utf-8"));points=np.asarray(raw["zero_points_mm"],dtype=float)
    steps=np.diff(points,axis=0);steps[[2,4]]*=1.15;raw["zero_points_mm"]=np.vstack((points[0],points[0]+np.cumsum(steps,axis=0))).tolist();raw["name"]="检查用加长样机"
    catalog.ROBOTS.mkdir(parents=True,exist_ok=True);path=catalog.ROBOTS/"_verify_longer.json";path.write_text(json.dumps(raw,ensure_ascii=False),encoding="utf-8")
    try:
        assert w.robot_box.count()==len(catalog.robots())-1;w.library_reload.click();names=[w.robot_box.itemText(i) for i in range(w.robot_box.count())]
        assert "检查用加长样机" in names and w.robot_box.currentIndex()==0
        w.robot_box.setCurrentIndex(names.index("检查用加长样机"));app.processEvents();c=w.controller
        assert c.config.path.resolve()==path.resolve() and not c.physics.penetration() and "1305 mm" in w.robot_note.text(),w.robot_note.text()
        w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"another_robot.png"))
        w.speed.setValue(w.speed.maximum());w.task_text.setText("走到 地面 2");w.task_button.click();wait(lambda:not w.runner.active)
        assert w.runner.stage=="complete" and c.anchor_ids[c.support]=="g1" and not c.physics.penetration(),(w.runner.failure,c.message)
        # Another scene keeps the robot chosen; going back to the first robot stands it as the scene has it.
        w.scene_combo.setCurrentIndex(1);app.processEvents();assert w.controller.config.path.resolve()==path.resolve() and not w.controller.physics.penetration()
        w.scene_combo.setCurrentIndex(0);w.robot_box.setCurrentIndex(0);app.processEvents();c=w.controller
        assert catalog.default_robot(c.config),c.config.path
        assert np.allclose(np.rad2deg(c.backend.q),c.scene.initial_q_deg,atol=1e-3) and c.scene.initial_q_deg==load_scene(w.scene_combo.currentData()).initial_q_deg,(np.rad2deg(c.backend.q).round(3).tolist(),c.scene.initial_q_deg)
        checks["another_robot_chosen_stood_and_driven"]=True
    finally:
        path.unlink(missing_ok=True)
    w.library_reload.click();assert w.robot_box.count()==len(catalog.robots())
    # The place the scene is in and where its light comes from are changed from the environment page, as the scene stands: nothing is begun afresh.
    w.hud.select_tab(w.ENVIRONMENT_PAGE);first=w.controller;own=dict(w.controller.scene.lighting);w.view.render();bright=float(np.asarray(w.view.render())[...,:3].mean())
    assert w.environment_box.currentData()=="ground" and not w.host_mass_field.isEnabled() and w.sun_labels["elevation_deg"].text()=="70°"
    w.sun_sliders["elevation_deg"].setValue(8);w.sun_sliders["azimuth_deg"].setValue(200);app.processEvents()
    told=w.controller.surroundings();low=float(np.asarray(w.view.render())[...,:3].mean())
    assert w.controller is first and abs(told["elevation_deg"]-8)<.01 and abs(told["azimuth_deg"]-200)<.01 and w.sun_labels["azimuth_deg"].text()=="200°" and low<bright-1;w.grab().save(str(out/"dark_light.png"))
    QTest.mouseClick(w.light_reset_button,Qt.MouseButton.LeftButton);app.processEvents()
    assert abs(float(np.asarray(w.view.render())[...,:3].mean())-bright)<.5 and w.sun_sliders["elevation_deg"].value()==70
    w.environment_box.setCurrentIndex(w.environment_box.findData("moon"));app.processEvents();c=w.controller
    assert c is first and c.scene.environment=="moon" and c.environment["gravity_m_s2"]==1.62 and not c.environment["floating_base"] and "月面" in w.environment_text() and w.sun_sliders["elevation_deg"].minimum()==0
    w.grab().save(str(out/"moon.png"))
    w.environment_box.setCurrentIndex(w.environment_box.findData("orbit"));app.processEvents()
    assert c.environment["microgravity"] and c.environment["floating_base"] and w.host_mass_field.isEnabled() and w.sun_sliders["elevation_deg"].minimum()==-90
    # What comes with the program keeps the place its file gives it: the window does not write one into it.
    QTest.mouseClick(w.bind_button,Qt.MouseButton.LeftButton);app.processEvents()
    assert "仅本机保存的场景" in w.logs.toPlainText() and "environment" not in json.loads(Path(w.scene_combo.currentData()).read_text(encoding="utf-8"))
    w.environment_box.setCurrentIndex(w.environment_box.findData("ground"));app.processEvents()
    assert not c.environment["floating_base"] and abs(c.environment["gravity_m_s2"]-9.81)<1e-9 and len([e for e in c.events if e["kind"]=="surroundings_changed"])>=5
    checks["place_and_light_changed_as_the_scene_stands"]=True
    # Switch to the 2.0 STEP arm and open the 3-anchor panel example scene from the library.
    w.hud.select_tab(w.LIBRARY_PAGE)
    panel_item=next(item for item in entries(w)["示例场景"] if "panel_step_walk" in str(item.data(0,Qt.ItemDataRole.UserRole)["path"]))
    w.library_tree.setCurrentItem(panel_item);w.library_open.click();app.processEvents()
    v2_idx=w.robot_box.findText("星坞七自由度尺蠖 2.0（0.47 缩比）")
    assert v2_idx>=0;w.robot_box.setCurrentIndex(v2_idx);app.processEvents();c=w.controller
    assert c.config.cad_model is not None and not c.physics.penetration()
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"robot_v2_panel.png"))
    # Archiving settings persists both the chosen robot model and the open scene, restoring them together.
    from wormlab.settings import LocalState
    archive_file=out/"settings.json";archive_file.unlink(missing_ok=True)
    previous_local=w.local
    try:
        w.local=LocalState(archive_file);w.refresh()
        w.archive_button.click();app.processEvents()
        saved=LocalState(archive_file)
        assert saved.archive["robot"]=="config/robots/worm_2_0_047.json"
        assert saved.archive["scene"]=="scenes/examples/panel_step_walk.json"
        w.scene_combo.setCurrentIndex(0);w.robot_box.setCurrentIndex(0);app.processEvents()
        assert catalog.default_robot(w.controller.config) and w.scene_combo.currentIndex()==0
        w.local=saved;w.restore_local();w.refresh();app.processEvents()
        assert w.controller.config.path.resolve()==(ROOT/"config/robots/worm_2_0_047.json").resolve()
        assert w.robot_box.currentText()=="星坞七自由度尺蠖 2.0（0.47 缩比）"
        assert Path(w.scene_combo.currentData()).resolve()==(ROOT/"scenes/examples/panel_step_walk.json").resolve()
        assert not w.controller.physics.penetration()
        checks["robot_model_archived_and_restored"]=True
    finally:
        w.local=previous_local;archive_file.unlink(missing_ok=True)
    w.scene_combo.setCurrentIndex(0);w.robot_box.setCurrentIndex(0);app.processEvents()
    checks["robot_v2_and_anchor_base_loaded"]=True
    # A spacecraft's STEP model is brought in from the page, listed, and opened with the robot standing on it. Only where there is a model to bring in.
    w.hud.select_tab(w.LIBRARY_PAGE);model=ROOT/"outputs"/"T5整星布局包络.stp";folder=ROOT/"assets"/"imported"/"_verify_import"
    if model.is_file():
        try:
            w.import_model(model,"检查用导入模型","_verify_import");assert w.job.running and w._tools["import"]["button"].text().startswith("停止")
            deadline=time.perf_counter()+900
            while w.job.running and time.perf_counter()<deadline:QTest.qWait(100)
            assert "已导入" in w._tools["import"]["note"].text() and (folder/"manifest.json").is_file(),w.job.lines[-3:]
            item=w.library_tree.currentItem();assert item is not None and item.text(0)=="检查用导入模型" and "占位" in w.library_note.text()
            w.library_open.click();app.processEvents();c=w.controller
            assert c.scene.host and c.scene.meshes and not c.physics.penetration() and c.environment["floating_base"],c.message
            w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"imported_model.png"))
            checks["model_imported_from_the_page_and_opened"]=True
        finally:
            w.scene_combo.setCurrentIndex(0);app.processEvents();index=w.scene_combo.findData(str(folder/"manifest.json"))
            if index>=0:w.scene_combo.removeItem(index)
            shutil.rmtree(folder,ignore_errors=True);w.reload_library()
    else:checks["model_imported_from_the_page_and_opened"]="skipped: no STEP model at outputs/T5整星布局包络.stp"
    QTest.mouseClick(w.hud.rail_buttons[w.LIBRARY_PAGE],Qt.MouseButton.LeftButton);app.processEvents();w.grab().save(str(out/"library_page.png"))
    (out/"result.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf-8")
    return checks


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
    app = QApplication.instance() or QApplication(sys.argv)
    w = Workbench()
    w.show()
    try:
        print(json.dumps(verify(w), ensure_ascii=False, indent=2))
    finally:
        w.close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())