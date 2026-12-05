"""Looking back over a recorded episode in the window and labelling it: a demonstration is recorded, opened, stepped through, marked and closed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from wormlab.cli import ROOT


def verify(w):
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from wormlab import library
    from wormlab.demonstrations import record

    out=ROOT/"outputs"/"review_entry";out.mkdir(parents=True,exist_ok=True);app=QApplication.instance();checks={}
    made=record(4,out/"episode");assert made["docked"] and made["valid"];path=Path(made["path"])
    labels=path/"labels.json";labels.unlink(missing_ok=True)
    rows=[json.loads(line) for line in (path/"observations.jsonl").read_text(encoding="utf-8").splitlines()];before=(path/"observations.jsonl").read_bytes()
    w.resize(1600,1000);w.activateWindow();w.raise_();QTest.qWait(100);live=w.controller.scene.id
    w.tabs.setCurrentIndex(w.RECORD_PAGE);app.processEvents()
    assert not w.mark_button.isEnabled() and not w.episode_close.isEnabled()
    # Opened, the episode stands in place of the scene, held at its first sample, every sample in the history.
    w.open_episode(path);app.processEvents();c=w.controller
    assert w.episode is not None and c.backend.passive and c.scene.id==made_scene(path) and len(w._history)==len(rows) and w.paused and w.reviewing and w.shown_instant==0
    assert w.mark_button.isEnabled() and "样本 0 /" in w.episode_info.text() and path.name in w.episode_info.text()
    checks["episode_opened_in_place_of_the_scene"]=True
    # Any sample shows the robot as it was recorded then.
    for index in (0,len(rows)//3,len(rows)-2):
        w.seek(index);app.processEvents()
        assert w.shown_instant==index and np.allclose(c.backend.q,rows[index]["q_rad"]) and c.phase==rows[index]["phase"] and c.support==rows[index]["support"]
        assert np.allclose(c.physics.tcp(c.free_end),rows[index][f"tcp_{c.free_end}_world"],atol=1e-6)
    # The arrow keys step, and nothing can be commanded or recorded meanwhile.
    w.seek(40);w.canvas.setFocus();QTest.keyClick(w.canvas,Qt.Key.Key_Right);app.processEvents()
    stepped=w.shown_instant;w.toggle_pause();app.processEvents()
    assert w.paused and w.episode is not None
    w.toggle_record();app.processEvents();assert w.recorder is None
    checks["samples_shown_as_recorded"]=True;checks["arrow_key_steps"]=stepped==41
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"review.png"))
    # A stretch is marked as a take-over, another as a named segment; the stages cut the whole episode.
    w.seek(40);w.mark_button.click();w.seek(60);w.mark_takeover_button.click()
    w.seek(100);w.mark_button.click();w.seek(80);w.segment_name.setText("靠近");w.segment_button.click();app.processEvents()
    said=library.labels(path)
    assert said["takeover"]==[[40,60]] and said["segments"]==[{"from":80,"to":100,"label":"靠近"}] and "接管段 1 段 · 分段 1 段" in w.episode_info.text()
    w.seek(50);app.processEvents();assert "此处：接管" in w.episode_info.text()
    w.stages_button.click();cut=library.labels(path)["segments"]
    assert cut==library.stages(path) and cut[0]["from"]==0 and cut[-1]["to"]==len(rows)-1
    checks["stretches_marked_and_stages_cut"]=True
    # Tags and discarding, written beside the episode; the recording is not touched.
    w.episode_tags.setText("光照暗，重录");w.episode_tags.editingFinished.emit();w.discard_reason.setText("试标注");w.discard_box.click();app.processEvents()
    said=library.labels(path)
    assert said["tags"]==["光照暗","重录"] and said["discarded"] and said["reason"]=="试标注" and "已废弃" in w.episode_info.text()
    assert library.index(out)[0]["discarded"] and (path/"observations.jsonl").read_bytes()==before
    w.grab().save(str(out/"labelled.png"))
    w.discard_box.click();w.unmark_button.click();app.processEvents();said=library.labels(path)
    assert not said["discarded"] and said["takeover"]==[] and said["segments"]==[];checks["tags_and_discard_written_beside_the_episode"]=True
    # Closed, the scene that was open is back and can be driven again.
    w.episode_close.click();app.processEvents();c=w.controller
    assert w.episode is None and c.scene.id==live and not c.backend.passive and not w.paused and not w.mark_button.isEnabled() and len(w._history)<=1
    w.speed.setValue(w.speed.maximum());w.task_text.setText("走到 地面 2");w.task_button.click()
    deadline=__import__("time").perf_counter()+120
    while w.runner.active and __import__("time").perf_counter()<deadline:QTest.qWait(20)
    assert w.runner.stage=="complete" and c.anchor_ids[c.support]=="g1";checks["scene_back_and_drivable_after_closing"]=True
    (out/"result.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf-8")
    return checks


def made_scene(path):
    return json.loads((Path(path)/"scene.json").read_text(encoding="utf-8"))["id"]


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