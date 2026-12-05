"""The task entry of the window: a sentence becomes a task and is carried out with plans from the planner process."""
from __future__ import annotations

import argparse
import json
import sys
import time

from wormlab.cli import ROOT


def verify(w):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from wormlab.skills import Runner

    out=ROOT/"outputs"/"task_entry";out.mkdir(parents=True,exist_ok=True);app=QApplication.instance();checks={}
    w.resize(1600,1000);w.activateWindow();w.raise_();QTest.qWait(100);c=w.controller
    w.tabs.setCurrentIndex(w.TASK_PAGE);app.processEvents()
    def wait(done,seconds=120):
        deadline=time.perf_counter()+seconds
        while not done() and time.perf_counter()<deadline:QTest.qWait(20)
        assert done(),(w.runner.stage,w.runner.failure,c.message)
    # What cannot be understood is turned down, and nothing starts.
    w.task_text.setText("跳个舞");w.task_button.click()
    assert not w.runner.active and "无法识别" in w.plan_info.text() and "无法识别" in w.hud.notice.text() and w.hud.notice.isVisible();checks["unknown_phrase_refused_and_said_over_the_view"]=True
    w.speed.setValue(w.speed.maximum())
    w.task_text.setText("走到 地面 3，然后走到 地面 2");w.task_button.click()
    assert type(w.runner) is Runner and w.runner.active and not w.task_button.isEnabled() and not w.start_button.isEnabled()
    wait(lambda:w.runner.stage=="moving");app.processEvents()
    assert "走到 g2" in w.footer.text() and "对接 g1" in w.footer.text(),w.footer.text()
    w.grab().save(str(out/"task_running.png"));checks["status_line_names_the_skills"]=True
    wait(lambda:not w.runner.active)
    assert w.runner.stage=="complete" and c.anchor_ids[c.support]=="g1" and [o["outcome"] for o in w.runner.skill.outcomes]==["done","done"]
    assert [leg["anchor_id"] for leg in w.runner.completed_legs]==["g1","g2","g1"] and c.intent_source=="skill:dock"
    app.processEvents();assert w.task_button.isEnabled() and "任务完成" in w.footer.text()
    checks["sentence_carried_out_through_the_planner_process"]=True
    # Close observation through the window: the end camera ends up looking at the anchor.
    w.reset_scene();c=w.controller;w.task_text.setText("观察 地面 2");w.task_button.click()
    wait(lambda:not w.runner.active);app.processEvents();w.grab().save(str(out/"task_observed.png"))
    seen=[e for e in c.events if e["kind"]=="observed"]
    assert w.runner.stage=="complete" and len(seen)==1 and seen[0]["offset"]<.15 and seen[0]["blocked_by"] is None and c.intent_source=="skill:observe"
    checks["observation_carried_out_in_the_window"]=True
    # A work part is picked for the free end and brought to bear: the end turns over.
    w.reset_scene();c=w.controller;box=w.tool_boxes["B"];box.setCurrentIndex(box.findData("gripper"));box.activated.emit(box.currentIndex())
    assert c.tools=={"A":None,"B":"gripper"} and "抓手" in w.logs.toPlainText()
    w.task_text.setText("对准 地面 2");w.task_button.click()
    wait(lambda:not w.runner.active);app.processEvents()
    aimed=[e for e in c.events if e["kind"]=="tool_aimed"]
    assert w.runner.stage=="complete" and len(aimed)==1 and abs(aimed[0]["distance_m"]-.05)<.003 and c.backend.tcp("B")[2,2]>.99
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"tool_aimed.png"))
    checks["work_part_fitted_and_aimed_in_the_window"]=True
    box.setCurrentIndex(0);box.activated.emit(0);assert c.tools["B"] is None
    # A part is fetched from a holder, brought to bear and put back, with the plans made in the planner process.
    from wormlab.config import ROOT as root
    from wormlab.scenarios import load_scene
    w.replace_scene(load_scene(root/"scenes"/"examples"/"tool_holders.json"));c=w.controller;w.speed.setValue(w.speed.maximum());app.processEvents()
    w.task_text.setText("从 工具座 1 取作业部，对准 地面 2");w.task_button.click()
    wait(lambda:not w.runner.active,240);app.processEvents()
    assert w.runner.stage=="complete" and c.tools["B"]=="gripper" and c.snapshot()["holders"]["h1"] is None,(w.runner.failure,c.message)
    assert w.tool_boxes["B"].currentData()=="gripper"
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"tool_fetched.png"))
    w.task_text.setText("把作业部放回 工具座 1");w.task_button.click()
    wait(lambda:not w.runner.active,240);app.processEvents()
    assert w.runner.stage=="complete" and c.tools["B"] is None and c.snapshot()["holders"]["h1"]=="gripper",(w.runner.failure,c.message)
    methods=[e["method"] for e in c.events if e["kind"]=="execution_started"];assert methods.count("直线进退")==4
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"tool_stowed.png"))
    checks["part_fetched_and_put_back_through_the_planner_process"]=True
    # The gripper is fetched and a module is grasped, lifted and put back, all through the planner process.
    w.replace_scene(load_scene(root/"scenes"/"examples"/"grasp_module.json"));c=w.controller;w.speed.setValue(w.speed.maximum());app.processEvents()
    w.task_text.setText("从 工具座 1 取抓手，走到 地面 3，抓起 模块 1");w.task_button.click()
    wait(lambda:not w.runner.active,400);app.processEvents()
    assert w.runner.stage=="complete" and c.object_held["B"]=="m1" and c.snapshot()["jaw"]["B"]["state"]=="gripping",(w.runner.failure,c.message)
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"module_grasped.png"))
    w.task_text.setText("放回 模块 1");w.task_button.click()
    wait(lambda:not w.runner.active,240);app.processEvents()
    assert w.runner.stage=="complete" and c.object_status("m1")["seated"] and c.snapshot()["jaw"]["B"]["state"]=="open",(w.runner.failure,c.message)
    checks["module_grasped_and_put_back_in_the_window"]=True
    # The plug is fetched and pushed home into a socket that stands 3 mm from where the scene has it, then drawn out.
    w.replace_scene(load_scene(root/"scenes"/"examples"/"plug_socket.json"));c=w.controller;w.speed.setValue(w.speed.maximum());app.processEvents()
    w.task_text.setText("从 工具座 2 取插拔工具，走到 地面 3，插入 插座 1");w.task_button.click()
    wait(lambda:not w.runner.active,400);app.processEvents()
    pushed=[e for e in c.events if e["kind"]=="plug_inserted"]
    assert w.runner.stage=="complete" and len(pushed)==1 and pushed[0]["latched"] and pushed[0]["yielded_m"]>.0005 and c.snapshot()["sockets"]["s1"]["latched"],(w.runner.failure,c.message)
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"plug_inserted.png"))
    w.task_text.setText("拔出 插座 1");w.task_button.click()
    wait(lambda:not w.runner.active,240);app.processEvents()
    assert w.runner.stage=="complete" and not c.snapshot()["sockets"]["s1"]["latched"],(w.runner.failure,c.message)
    checks["plug_pushed_home_by_feel_and_drawn_out_in_the_window"]=True
    # A solar wing sticks part way; the task turns to helping it, and the robot pushes it past from behind.
    from wormlab.tasks import load_task as task_file
    w.replace_scene(load_scene(root/"scenes"/"examples"/"solar_wing.json"));c=w.controller;w.speed.setValue(w.speed.maximum());app.processEvents()
    w.start_task(task_file(root/"tasks"/"展开太阳翼.json"))
    wait(lambda:any(e["kind"]=="wing_deployed" for e in c.events),500);app.processEvents()
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"wing_assisted.png"))
    wait(lambda:not w.runner.active,400);app.processEvents()
    opened=[e for e in c.events if e["kind"]=="wing_deployed"]
    assert w.runner.stage=="complete" and len(opened)==1 and opened[0]["assisted"] and c.snapshot()["wings"]["w1"]["latched"],(w.runner.failure,c.message)
    assert [o["outcome"] for o in w.runner.skill.outcomes]==["done","done","skipped","done","done"] and "跳过" in w.logs.toPlainText()
    checks["stuck_wing_helped_open_through_the_task_in_the_window"]=True
    w.replace_scene(load_scene(root/"scenes"/"01_ground.json"));w.speed.setValue(w.speed.maximum());app.processEvents()
    # A spacecraft is picked from the scene menu: the environment goes to orbit with its mass, and comes back on leaving.
    before=dict(w.controller.environment);index=next(i for i in range(w.scene_combo.count()) if "leo_flat" in str(w.scene_combo.itemData(i)))
    assert w.scene_combo.count()==len(w._paths) and not before["floating_base"]
    w.scene_combo.setCurrentIndex(index);app.processEvents();c=w.controller
    assert c.scene.id=="leo_flat" and c.environment["floating_base"] and c.environment["microgravity"] and c.environment["host_mass_kg"]==260
    assert w.environment_box.currentData()=="orbit" and w.host_mass_field.value()==260 and w.host_mass_field.isEnabled() and "自由漂浮 260 kg" in w.environment_text()
    w.speed.setValue(w.speed.maximum());w.task_text.setText("走到 a2，观察 a3");w.task_button.click()
    wait(lambda:not w.runner.active,240);app.processEvents()
    assert w.runner.stage=="complete" and c.anchor_ids[c.support]=="a2" and len([e for e in c.events if e["kind"]=="observed"])==1,(w.runner.failure,c.message)
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"spacecraft.png"))
    w.scene_combo.setCurrentIndex(0);app.processEvents()
    assert w.controller.scene.id!="leo_flat" and w.controller.environment==before and w.environment_box.currentData()=="ground" and not w.host_mass_field.isEnabled()
    checks["spacecraft_opened_from_the_scene_menu_in_orbit"]=True
    w.speed.setValue(w.speed.maximum());app.processEvents()
    # A task file with a step to be tried again, stopped once on the way.
    w.reset_scene();task=out/"task.json"
    task.write_text(json.dumps({"schema":"wormlab.task/1","name":"检查","steps":[{"skill":"walk","params":{"to":"g2"},"retries":1}]},ensure_ascii=False),encoding="utf-8")
    from wormlab.tasks import load_task
    w.start_task(load_task(task));c=w.controller
    wait(lambda:c.phase=="MOVING" and c.motion.sweep>.1)
    from wormlab.intent import Stop
    c.submit(Stop("test","注入故障"))
    wait(lambda:not w.runner.active)
    assert w.runner.stage=="complete" and c.anchor_ids[c.support]=="g2" and any(e["kind"]=="skill_retry" for e in c.events)
    assert "重试" in w.logs.toPlainText();checks["retry_after_a_stop_in_the_window"]=True
    w.grab().save(str(out/"task_done.png"))
    # What can be done here is listed from the scene; one picked from the list is carried out, and the list follows what has changed.
    w.reset_scene();c=w.controller;w.select_anchor("g2");app.processEvents();titles=[w.offer_list.item(i).text() for i in range(w.offer_list.count())]
    assert titles[:2]==["按场景路线行走","巡检全部锚点"] and "走到 地面 3" in titles and not any("模块" in title or "太阳翼" in title for title in titles),titles
    w.offer_button.click();assert not w.runner.active and "选中一项任务" in w.hud.notice.text() and w.hud.notice.isVisible()
    w.offer_list.setCurrentRow(titles.index("走到 地面 3"));assert "交接支撑" in w.offer_note.text();w.offer_button.click();assert w.runner.active
    wait(lambda:w.runner.stage=="moving");app.processEvents();assert "▶" in w.task_steps.text() and w.task_steps.isVisible()
    wait(lambda:not w.runner.active);app.processEvents()
    assert w.runner.stage=="complete" and c.anchor_ids[c.support]=="g2" and "已完成" in w.task_steps.text() and "✓" in w.task_steps.text()
    assert "走到 地面 3" not in [w.offer_list.item(i).text() for i in range(w.offer_list.count())]
    checks["one_thing_carried_out_from_the_list_of_what_can_be_done"]=True
    # In a scene with a module the list offers to grasp it, fetching the gripper first; afterwards it offers to put it back.
    w.replace_scene(load_scene(root/"scenes"/"examples"/"grasp_module.json"));c=w.controller;w.speed.setValue(w.speed.maximum());w.refresh();app.processEvents()
    titles=[w.offer_list.item(i).text() for i in range(w.offer_list.count())];assert "抓取 模块 1" in titles and "取抓手（工具座 1）" in titles,titles
    # The card of the thing picked: its steps, what each needs and what counts as done, and whether the first can start. Nothing is on the end yet, so no force is drawn.
    w.offer_list.setCurrentRow(titles.index("抓取 模块 1"));card=w.skill_card.text()
    assert card.startswith("1. ") and "2. " in card and card.count("前置条件：")==card.count("成功判据：")==card.count("失败处置：")>=2 and "夹持力" in card and "满足第 1 步的前置条件" in card,card
    assert not w.force_trace.points and not w.force_trace.mounted
    w.offer_list.itemDoubleClicked.emit(w.offer_list.currentItem())
    wait(lambda:not w.runner.active,400);app.processEvents();titles=[w.offer_list.item(i).text() for i in range(w.offer_list.count())]
    assert w.runner.stage=="complete" and c.object_held["B"]=="m1" and "放回 模块 1" in titles and "抓取 模块 1" not in titles,(w.runner.failure,titles)
    # With the gripper on and the module in it, the force on it has been drawn, and it is not nothing.
    assert w.force_trace.mounted and len(w.force_trace.points)>100 and max(force for _,force in w.force_trace.points)>.1,(len(w.force_trace.points),max((force for _,force in w.force_trace.points),default=None))
    checks["skill_card_and_force_trace_follow_the_thing_picked"]=True
    w.grab().save(str(out/"offers.png"));checks["module_grasped_from_the_list_with_the_gripper_fetched_first"]=True
    w.replace_scene(load_scene(root/"scenes"/"01_ground.json"));w.speed.setValue(w.speed.maximum());app.processEvents()
    # A fault ticked is put into the scene; the walk that meets the failed anchor holds, and goes round it from then on.
    w.reset_scene();w.canvas.selected_anchor=w.controller.scene.start_anchor;w.fault_boxes["anchor_failed"].setChecked(True);w.fault_button.click()
    assert not w.controller.scene.faults and "起始锚点" in w.plan_info.text()
    w.canvas.selected_anchor="g1";w.fault_button.click();c=w.controller;app.processEvents()
    assert c.scene.faults==[{"kind":"anchor_failed","anchor":"g1","after_s":0.}] and "失效" in w.fault_note.text()
    w.fault_boxes["wing_stuck"].setChecked(True);w.fault_button.click();assert "不含太阳翼" in w.plan_info.text() and len(w.controller.scene.faults)==1
    w.fault_boxes["wing_stuck"].setChecked(False);w.fault_boxes["anchor_failed"].setChecked(False);w.fault_button.click();c=w.controller
    assert c.scene.faults==[] and "未注入故障" in w.fault_note.text();checks["faults_put_in_and_taken_out_from_the_page"]=True
    # A template makes its task for the scene on show and starts it. One the scene has nothing for opens a scene where it can be done, and says so over the view.
    w.speed.setValue(w.speed.maximum());w.template_buttons[0].click();assert w.runner.active and w.runner.skill.args["name"]=="巡检"
    wait(lambda:any(e["kind"]=="observed" for e in w.controller.events),300);w.stop_button.click();app.processEvents();assert not w.runner.active
    w.reset_scene();w.template_buttons[1].click();app.processEvents()
    assert not w.runner.active and w.controller.scene.id=="leo_flat" and "请再次点击" in w.hud.notice.text() and w.hud.notice.isVisible(),(w.controller.scene.id,w.hud.notice.text())
    w.grab().save(str(out/"template_opened_a_scene.png"))
    w.template_buttons[1].click();assert w.runner.active and w.runner.skill.args["name"]=="模块更换";w.stop_button.click();app.processEvents()
    w.scene_combo.setCurrentIndex(0);app.processEvents()
    checks["template_started_from_the_page_or_a_scene_for_it_opened"]=True
    w.tabs.currentWidget().ensureWidgetVisible(w.fault_note);app.processEvents();w.grab().save(str(out/"task_page.png"))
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