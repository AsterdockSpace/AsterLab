"""The policy panel of the window: a policy is picked from the list and drives the free end to the selected anchor; a trained checkpoint is loaded and served first."""
from __future__ import annotations

import argparse
import json
import sys
import time

from wormlab.cli import ROOT


def axis_pixels(w):
    """How much of the red axis of the target's handle is on the canvas."""
    import numpy as np
    image=w.canvas.grabFramebuffer();image=image.convertToFormat(image.Format.Format_RGB888)
    data=np.frombuffer(image.constBits(),dtype=np.uint8).reshape(image.height(),image.bytesPerLine())[:,:image.width()*3].reshape(image.height(),image.width(),3).astype(int)
    return int((np.abs(data-np.array((0xf2,0x77,0x70))).sum(axis=2)<40).sum())


def verify(w):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from wormlab.serving import TRAINING, checkpoints

    out=ROOT/"outputs"/"policy_entry";out.mkdir(parents=True,exist_ok=True);app=QApplication.instance();checks={}
    w.resize(1600,1000);w.activateWindow();w.raise_();QTest.qWait(100);c=w.controller
    w.tabs.setCurrentIndex(w.POLICY_PAGE);w.speed.setValue(w.speed.maximum());app.processEvents()
    w.tabs.currentWidget().ensureWidgetVisible(w.policy_info);app.processEvents()
    def wait(done,seconds=240):
        deadline=time.perf_counter()+seconds
        while not done() and time.perf_counter()<deadline:QTest.qWait(20)
        assert done(),(c.phase,c.message,w.policy_info.text())
    names=[w.policy_box.itemText(i) for i in range(w.policy_box.count())];trained=checkpoints()
    assert len(names)==len(trained)+1 and "脚本替身" in names[-1] and [item["name"] for item in trained]==names[:-1]
    checks["list_has_the_checkpoints_and_the_stand_in"]=True
    # The stand-in, picked and started from the panel, docks the free end to the selected anchor.
    w.policy_box.setCurrentIndex(w.policy_box.count()-1);w.canvas.selected_anchor="g1";w.policy_button.click();app.processEvents()
    assert w.runner.active and not w.policy_button.isEnabled() and not w.task_button.isEnabled()
    wait(lambda:c.intent_source=="policy:servo" and c.phase=="JOGGING");app.processEvents()
    assert "策略正在对接" in w.policy_info.text() and "被安全检查拒绝 0 个" in w.policy_info.text()
    # What it means to do next is drawn over the scene, and its picture taken between paints does not cost the target its axes.
    wait(lambda:w.canvas.intent is not None and len(w.canvas.intent["points"])>=2)
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents()
    assert len(w.canvas.handles)==3 and axis_pixels(w)>300,(len(w.canvas.handles),axis_pixels(w))
    w.grab().save(str(out/"policy_running.png"))
    wait(lambda:not w.runner.active);app.processEvents()
    assert w.runner.stage=="complete" and c.anchor_ids[c.support]=="g1" and "并交接支撑" in w.policy_info.text() and w.policy_button.isEnabled() and w.canvas.intent is None
    checks["stand_in_started_from_the_panel_docks"]=True
    # Taken over from the panel, the policy waits and the robot goes where a person sends it; given back, the policy carries on and docks.
    w.reset_scene();c=w.controller;w.canvas.selected_anchor="g1";assert not w.takeover_button.isEnabled()
    w.policy_button.click();wait(lambda:c.phase=="JOGGING" and w.policy_skill.report["actions"]>=5);app.processEvents();assert w.takeover_button.isEnabled()
    w.takeover_button.click();app.processEvents();assert c.takeover and c.takeover_source=="panel" and w.takeover_button.text()=="交还策略"
    QTest.qWait(400);done=w.policy_skill.report["actions"];QTest.qWait(600);assert w.policy_skill.report["actions"]==done and "人工接管中" in w.policy_info.text() and w.canvas.intent is None
    sent=c.physics.tcp(c.free_end).copy();sent[2,3]+=.03;w.apply_pose(sent,live=True,source="panel");wait(lambda:abs(c.physics.tcp(c.free_end)[2,3]-sent[2,3])<.004,30)
    assert c.intent_source=="panel" and w.runner.active
    w.takeover_button.click();app.processEvents();assert not c.takeover and w.takeover_button.text()=="人工接管"
    wait(lambda:not w.runner.active);app.processEvents()
    assert w.runner.stage=="complete" and c.anchor_ids[c.support]=="g1" and w.policy_skill.report["takeover_s"]>0 and not w.takeover_button.isEnabled()
    assert [e["kind"] for e in c.events if e["kind"].startswith("takeover")]==["takeover_started","takeover_ended"]
    checks["taken_over_and_given_back_from_the_panel"]=True
    # Stop takes the robot back from a policy.
    w.reset_scene();c=w.controller;w.canvas.selected_anchor="g1";w.policy_button.click();wait(lambda:c.phase=="JOGGING");w.stop_button.click();app.processEvents()
    assert not w.runner.active and c.phase=="HELD";w.reset_scene();c=w.controller;checks["stop_takes_the_robot_back"]=True
    # The window set out as the trial of a seed is the setting the bench measures in: the support, the one anchor to dock to, where the seed puts it.
    from wormlab.demonstrations import prepare
    w.trial_seed.setValue(101);w.trial_button.click();app.processEvents();c=w.controller
    reference,view,target,_,_=prepare(101,out/".stage"/"reference");view.close()
    assert len(c.scene.anchors)==2 and w.canvas.selected_anchor==target and abs(c.scene.anchor(target).pose-reference.scene.anchor(target).pose).max()<1e-12
    assert abs(c.backend.desired-reference.backend.desired).max()<1e-9 and c.config.raw["camera_mount"]==reference.config.raw["camera_mount"] and c.scene.lighting==reference.scene.lighting
    assert c.picture()[0].shape==reference.picture()[0].shape and "101 号评测布置" in w.policy_info.text()
    w.policy_button.click();wait(lambda:not w.runner.active);app.processEvents()
    assert w.runner.stage=="complete" and c.anchor_ids[c.support]==target and "并交接支撑" in w.policy_info.text()
    w.grab().save(str(out/"trial_docked.png"));checks["window_set_out_as_a_trial_and_docked_in_it"]=True
    if not trained or not TRAINING.is_file():
        checks["trained_checkpoint"]="skipped: no checkpoint under outputs/train or no .venv-train"
    else:
        # A trained checkpoint is loaded in the training environment, then drives; what it does passes the same checks.
        w.trial_seed.setValue(102);w.trial_button.click();app.processEvents();c=w.controller;target=w.canvas.selected_anchor
        w.policy_box.setCurrentIndex(0);w.policy_button.click();app.processEvents()
        assert "正在加载模型" in w.policy_info.text() and not w.policy_button.isEnabled() and w.policy_host.running
        wait(lambda:w.policy_skill is not None and w.runner.skill is w.policy_skill and w.policy_skill.report["queries"]>=1,150);app.processEvents()
        assert w.policy_skill.source.startswith(("policy:act","policy:diffusion","policy:smolvla")),(w.policy_skill.source,w.policy_info.text())
        assert c.picture() is not None
        w.grab().save(str(out/"model_running.png"))
        wait(lambda:not w.runner.active,400);app.processEvents();report=w.policy_skill.report
        assert report["latency_s"] and ("并交接支撑" in w.policy_info.text() or "策略已停止" in w.policy_info.text()) and not c.physics.penetration()
        checks["trained_checkpoint"]={"name":names[0],"docked":c.anchor_ids[c.support]==target,"actions":report["actions"],"refused":report["refused"],"stopped":report["stopped"],"said":w.policy_info.text()}
        w.grab().save(str(out/"model_done.png"))
    w.close();assert not w.policy_host.running;checks["server_ends_with_the_window"]=True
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