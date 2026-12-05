"""The calibration controls of the window: a bench is opened, an anchor is registered where the lock holds the hand-seated end, the anchors are placed and written out with the space nobody looked at closed, the planner is kept out of that space, and docks once a person has vouched for it."""
from __future__ import annotations

import argparse
import json
import sys
import time

from wormlab.cli import ROOT


def verify(w):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from wormlab.backend.bench import BenchBackend
    from wormlab.intent import EndPose
    from wormlab.kinematics import pose_error, transform
    from wormlab.scenarios import FLIP_B, load_scene

    out=ROOT/"outputs"/"calibration_entry";out.mkdir(parents=True,exist_ok=True);app=QApplication.instance();checks={}
    w.resize(1600,1000);w.activateWindow();w.raise_();QTest.qWait(100)
    w.tabs.setCurrentIndex(w.CALIBRATION_PAGE);w.speed.setValue(w.speed.maximum());app.processEvents()
    w.tabs.currentWidget().ensureWidgetVisible(w.calibration_info);app.processEvents()
    def wait(done,seconds=240):
        deadline=time.perf_counter()+seconds
        while not done() and time.perf_counter()<deadline:QTest.qWait(20)
        assert done(),(w.controller.phase,w.controller.message,w.calibration_info.text())
    names=lambda:[w.anchor_list.item(i).text() for i in range(w.anchor_list.count())]
    assert not w.survey_button.isEnabled() and not w.settle_button.isEnabled() and not w.adopt_button.isEnabled()
    # A bench is opened: the window shows it as it stands, the controller has the drawing, and is told where the anchors are seen.
    w.bench_seed.setValue(0);w.bench_button.click();QTest.qWait(200);c=w.controller;world=w.bench["world"]
    assert isinstance(c.backend,BenchBackend) and sum("[未标定]" in name for name in names())==5 and "[未标定]" not in names()[0] and c.assist_on and w.assist_box.isChecked()
    # The bench has a beam the drawing knows nothing of, and from now on what is learned of the space is kept.
    assert any(item["name"]=="beam" for item in world.obstacles) and not c.scene.obstacles and c.space is not None and not w.vouch_box.isEnabled()
    assert set(c.sightings)=={"r1","r2","r3","r4","r5"} and w.survey_button.isEnabled() and "实验台 0" in w.calibration_info.text()
    assert pose_error(c.physics.scene.anchor("r3").pose,c.scene.anchor("r3").pose)[0]>.005
    checks["bench_opened_with_the_drawing_in_hand"]=True
    # The dock button and the planner will not go to an anchor that is only drawn.
    w.select_anchor("r1");w.transfer();app.processEvents();assert "尚未标定" in w.plan_info.text() and c.phase in ("IDLE","JOGGING")
    checks["docking_to_a_drawn_anchor_is_refused"]=True
    # The end is brought over the anchor and down by hand, the assist drawing it to where the anchor was seen; then the button registers it.
    seen=c.sightings["r1"]
    for goal in ((seen @ transform(position=[0,0,.12])) @ FLIP_B,seen @ FLIP_B):
        for _ in range(1500):
            c.submit(EndPose("mouse",goal));c.step(50)
            if pose_error(c.backend.tcp("B"),goal)[0]<.0012:break
    c.step(300);app.processEvents();assert pose_error(c.backend.tcp("B"),seen @ FLIP_B)[0]<.002,pose_error(c.backend.tcp("B"),seen @ FLIP_B)
    w.grab().save(str(out/"seated_by_hand.png"));w.survey_button.click();app.processEvents();assert c.phase=="TRANSFER" and c.surveying=="r1",(c.phase,w.plan_info.text())
    wait(lambda:c.phase=="IDLE" and c.support=="B");QTest.qWait(200)
    off=pose_error(c.scene.anchor("r1").pose,world.anchor("r1").pose)
    assert c.scene.anchor("r1").surveyed and off[0]<.0006 and "[未标定]" not in names()[1] and "[支撑]" in names()[1] and "已登记" in w.calibration_info.text() and "r1" not in c.sightings
    checks["anchor_registered_where_the_lock_holds_the_end"]={"off_the_world_mm":round(off[0]*1000,3)}
    w.grab().save(str(out/"registered.png"))
    # The anchors are placed and the scene written; it is put in the place of the drawing, and the planner docks on it.
    w.settle_button.click();app.processEvents();written=ROOT/"outputs"/"calibration"/world.id/"scene.json"
    assert w.bench["scene"] is not None and written.is_file() and "1 条测量" in w.calibration_info.text() and w.adopt_button.isEnabled()
    assert [a.surveyed for a in load_scene(written).anchors]==[True,True,False,False,False,False]
    # The scene written is a cautious one: the space nobody looked at is closed, the clearance doubled for the first run.
    kept=load_scene(written);assert len(kept.unseen)>100 and kept.clearance_factor==2 and "没看过的空间按障碍处理" in w.calibration_info.text() and (written.parent/"space.npz").is_file() and w.vouch_box.isEnabled()
    w.grab().save(str(out/"settled.png"));checks["scene_written"]={"path":str(written.relative_to(ROOT)),"unseen_boxes":len(kept.unseen),"clearance_factor":kept.clearance_factor}
    w.adopt_button.click();QTest.qWait(200);c=w.controller
    assert isinstance(c.backend,BenchBackend) and c.support=="A" and c.scene.anchor("r1").surveyed and not c.scene.anchor("r2").surveyed and sum("[未标定]" in name for name in names())==4
    # After one short move by hand little of the space is known: the planner's own way to the anchor leaves it, is refused, and says why.
    assert c.scene.unseen and c.space is None and "只在手动操作时经过或看过的空间里运动" in w.calibration_info.text()
    w.select_anchor("r1");w.go_anchor_editor_button.click();wait(lambda:"没有观测过的空间" in w.plan_info.text() or c.anchor_ids[c.support]=="r1",120)
    assert c.anchor_ids[c.support]=="r0" and c.phase=="IDLE" and "没有观测过的空间" in w.plan_info.text(),w.plan_info.text()
    w.grab().save(str(out/"refused_for_unseen_space.png"));checks["planner_kept_out_of_unseen_space"]=w.plan_info.text()
    # A person who has looked gives their word, and the scene is put in with that space open; the clearance stays doubled.
    w.vouch_box.setChecked(True);w.adopt_button.click();QTest.qWait(200);c=w.controller
    assert not c.scene.unseen and c.scene.clearance_factor==2 and "由人确认放开" in w.calibration_info.text()
    w.select_anchor("r1");w.go_anchor_editor_button.click();wait(lambda:c.anchor_ids[c.support]=="r1" and c.phase=="IDLE",300)
    assert not c.physics.penetration();checks["planner_docks_on_the_calibrated_scene"]=True
    w.select_anchor("r2");w.go_anchor_editor_button.click();QTest.qWait(300);assert c.anchor_ids[c.support]=="r1" and "尚未标定" in w.plan_info.text()
    checks["and_still_refuses_what_was_not_surveyed"]=True
    w.grab().save(str(out/"planner_docked.png"))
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