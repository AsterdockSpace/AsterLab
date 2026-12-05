"""The data, evaluation and state pages in the window: the tools run from their buttons, and what they leave is shown.

Demonstrations are recorded into a folder of their own, looked at again, set aside and taken back, divided into a set and,
where the training environment is installed, exported. A part of the benchmark and a short trial of the scripted stand-in
are run and their reports shown. The state page shows a request that was turned down.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

from wormlab.cli import ROOT

SHELF = "verify_data_entry"


def verify(w):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from wormlab.intent import EndPose
    from wormlab.serving import TRAINING
    from wormlab.workbench_data import EPISODES

    out=ROOT/"outputs"/"data_entry";out.mkdir(parents=True,exist_ok=True);app=QApplication.instance();checks={}
    shutil.rmtree(EPISODES/SHELF,ignore_errors=True);shutil.rmtree(ROOT/"outputs"/"lerobot"/"verify-0.1",ignore_errors=True)
    w.resize(1700,1050);w.activateWindow();w.raise_();QTest.qWait(200);w.DEMO_SHELF=SHELF
    def wait(done,seconds):
        deadline=time.perf_counter()+seconds
        while not done() and time.perf_counter()<deadline:QTest.qWait(50)
        assert done(),w.job.lines[-3:]
    def shot(name):
        w.refresh();app.processEvents();w.grab().save(str(out/f"{name}.png"))
    note=lambda key:w._tools[key]["note"].text();button=lambda key:w._tools[key]["button"]

    # The planner demonstrates three times, in a process of its own; the window is in hand meanwhile and the other tools wait.
    w.hud.select_tab(w.DATA_PAGE);w.demo_count.setValue(3);w.demo_seed.setValue(w._next_demo());assert w.demo_seed.value()==0
    QTest.mouseClick(button("demos"),Qt.MouseButton.LeftButton);assert w.job.running and button("demos").text().startswith("停止") and not button("benchmark").isEnabled()
    before=w.controller.time;wait(lambda:not w.job.running,600);assert w.controller.time>before
    assert "已录制 3 条" in note("demos") and w.shelf_box.currentText()==SHELF and w.episode_tree.topLevelItemCount()==3 and w.demo_seed.value()==3 and button("benchmark").isEnabled()
    assert all(w.episode_tree.topLevelItem(row).text(1)=="成功" for row in range(3)) and "可用（成功且未弃用）3 条" in w.shelf_note.text()
    checks["planner_demonstrations_are_recorded_from_the_page_and_listed"]=True;shot("demonstrations")
    # One is set aside, which is written beside it and not into it, and taken back.
    w.episode_tree.setCurrentItem(w.episode_tree.topLevelItem(1));path=w._picked_episode();kept=(path/"observations.jsonl").read_bytes()
    QTest.mouseClick(w.episode_discard,Qt.MouseButton.LeftButton);assert w.episode_tree.topLevelItem(1).text(1)=="弃用" and "可用（成功且未弃用）2 条" in w.shelf_note.text() and json.loads((path/"labels.json").read_text(encoding="utf-8"))["discarded"]
    QTest.mouseClick(w.set_button,Qt.MouseButton.LeftButton);assert "不足以划分为三部分" in w.set_note.text()
    QTest.mouseClick(w.episode_discard,Qt.MouseButton.LeftButton);assert w.episode_tree.topLevelItem(1).text(1)=="成功" and (path/"observations.jsonl").read_bytes()==kept
    checks["an_episode_is_set_aside_and_taken_back_without_being_changed"]=True
    # The rest are divided into a set, each episode whole in one part.
    w.set_name.setText("verify");w.set_version.setText("0.1");QTest.mouseClick(w.set_button,Qt.MouseButton.LeftButton)
    manifest=EPISODES/SHELF/"datasets"/"verify-0.1.json";told=json.loads(manifest.read_text(encoding="utf-8"))
    assert sum(told["parts"].values())==3 and len({item["episode"] for item in told["episodes"]})==3 and w.manifest_box.currentText()=="verify-0.1" and "训练" in w.set_note.text()
    checks["a_set_is_divided_and_written_down"]=True;shot("dataset")
    # An episode of the list is looked at again on the page for that.
    w.episode_tree.setCurrentItem(w.episode_tree.topLevelItem(0));QTest.mouseClick(w.episode_review,Qt.MouseButton.LeftButton)
    assert w.episode is not None and w.tabs.currentIndex()==w.RECORD_PAGE;w.close_episode();assert w.episode is None
    checks["an_episode_of_the_list_is_opened_for_review"]=True
    if TRAINING.is_file():
        w.hud.select_tab(w.DATA_PAGE);QTest.mouseClick(button("export"),Qt.MouseButton.LeftButton);wait(lambda:not w.job.running,900)
        assert "已导出" in note("export") and (ROOT/"outputs"/"lerobot"/"verify-0.1"/"export.json").is_file(),note("export")
        checks["the_set_is_exported_with_the_training_environment"]=True
    else:checks["the_set_is_exported_with_the_training_environment"]="skipped: no .venv-train"

    # A recording made in the window says who drove and whether it was done, and is listed among the window's own.
    made=[];w.hud.select_tab(w.RECORD_PAGE);w.refresh();assert not w.record_done.isEnabled()
    w.record_operator.setText("检查员");QTest.mouseClick(w.record_button,Qt.MouseButton.LeftButton);w.refresh();assert w.recorder is not None and w.record_done.isEnabled()
    c=w.controller;up=c.target.copy();up[2,3]+=.02;c.submit(EndPose("keyboard",up,led=True));QTest.qWait(1500)
    QTest.mouseClick(w.record_done,Qt.MouseButton.LeftButton);wait(lambda:w.last_record_path is not None and not w._recordings,60);made.append(Path(w.last_record_path))
    told=json.loads((made[0]/"metadata.json").read_text(encoding="utf-8"));assert told["outcome"]=="success" and told["operator"]=="检查员" and told["samples"]>5,told
    w.hud.select_tab(w.DATA_PAGE);w.fill_shelves(str(EPISODES));assert w.shelf_box.currentText()=="窗口录制片段"
    names=[w.episode_tree.topLevelItem(row).text(0) for row in range(w.episode_tree.topLevelItemCount())];row=names.index(made[0].name)
    assert w.episode_tree.topLevelItem(row).text(1)=="成功" and w.episode_tree.topLevelItem(row).text(3)=="检查员"
    checks["a_recording_says_who_drove_and_whether_it_was_done"]=True
    # A policy's run is recorded from the policy page: it ends with the run and says the policy docked.
    w.hud.select_tab(w.POLICY_PAGE);w.speed.setValue(w.speed.maximum());w.reset_scene();c=w.controller;w.last_record_path=None
    w.policy_box.setCurrentIndex(w.policy_box.findText("脚本替身",Qt.MatchFlag.MatchStartsWith));w.policy_record.setChecked(True);w.select_anchor("g1")
    QTest.mouseClick(w.policy_button,Qt.MouseButton.LeftButton);assert w.recorder is not None and w.runner.active
    wait(lambda:not w.runner.active and w.last_record_path is not None and not w._recordings,300);made.append(Path(w.last_record_path));w.policy_record.setChecked(False)
    told=json.loads((made[1]/"metadata.json").read_text(encoding="utf-8"));assert w.recorder is None and c.anchor_ids[c.support]=="g1" and told["outcome"]=="success" and told["operator"]=="policy:servo",told
    checks["a_policy_run_is_recorded_from_the_policy_page"]=True;w.speed.setValue(1.)
    for path in made:shutil.rmtree(path,ignore_errors=True)

    # A part of the benchmark is run and its report shown.
    w.hud.select_tab(w.EVALUATION_PAGE);w.bench_box.setCurrentIndex(w.bench_box.findData("patrol"));QTest.mouseClick(button("benchmark"),Qt.MouseButton.LeftButton)
    wait(lambda:not w.job.running,900);rows=[[w.bench_tree.topLevelItem(row).text(column) for column in range(4)] for row in range(w.bench_tree.topLevelItemCount())]
    assert len(rows)==3 and all(row[0].startswith("patrol") and row[1]=="通过" for row in rows) and "3 个符合预期" in w.bench_note.text(),(rows,note("benchmark"))
    checks["a_part_of_the_benchmark_is_run_and_shown"]=True;shot("benchmark")
    # The stand-in is tried on two settings, the planner beside it.
    w.eval_policy.setCurrentIndex(w.eval_policy.findText("脚本替身",Qt.MatchFlag.MatchStartsWith));w.eval_first.setValue(100);w.eval_count.setValue(2)
    QTest.mouseClick(button("evaluation"),Qt.MouseButton.LeftButton);wait(lambda:not w.job.running,900)
    rows=[[w.eval_tree.topLevelItem(row).text(column) for column in range(6)] for row in range(w.eval_tree.topLevelItemCount())]
    assert len(rows)==4 and [row[0] for row in rows]==["servo","servo","规划器","规划器"] and all(row[2]=="成功" for row in rows),(rows,note("evaluation"))
    assert "2 / 2 成功" in w.eval_note.text() and "规划器对照" in w.eval_note.text() and "已知目标位姿" in w.eval_note.text()
    checks["a_policy_is_tried_with_the_planner_beside_it"]=True;shot("evaluation")
    assert w.eval_policy.count()>=2 and "训练" in w.model_note.text();checks["trained_models_are_listed"]=w.model_tree.topLevelItemCount()

    # The state page: what one instant is written down as, and a request that was turned down, with why.
    w.hud.select_tab(w.STATE_PAGE);c=w.controller;low=c.target.copy();low[2,3]-=.5
    assert not c.submit(EndPose("keyboard",low));QTest.qWait(600)
    assert "仿真" in w.backend_note.text() and "关节角" in w.observation_note.text() and "键盘与鼠标" in w.device_note.text() and w.stream_tree.topLevelItemCount()==5
    first=[w.intent_tree.topLevelItem(0).text(column) for column in range(4)];assert first[1]=="键盘" and first[3].startswith("拒绝："),first
    checks["the_state_page_shows_the_observation_and_a_request_turned_down"]=True;shot("state")
    (out/"result.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf-8")
    shutil.rmtree(EPISODES/SHELF,ignore_errors=True);shutil.rmtree(ROOT/"outputs"/"lerobot"/"verify-0.1",ignore_errors=True)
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