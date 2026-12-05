"""The docking assist and the gamepad in the window: a scripted pad lowers the free end onto an anchor, docks it, and stops a task."""
from __future__ import annotations

import argparse
import json
import sys
import time

from wormlab.cli import ROOT


def verify(w):
    import numpy as np
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from wormcontrol.input.fake import FakeBackend
    from wormcontrol.input.xinput import BUTTON_NAMES, PadState
    from wormlab.gamepad import Gamepad

    out=ROOT/"outputs"/"assist_entry";out.mkdir(parents=True,exist_ok=True);app=QApplication.instance();checks={}
    w.resize(1600,1000);w.activateWindow();w.raise_();QTest.qWait(100);c=w.controller
    w.tabs.setCurrentIndex(w.CONTROL_PAGE);w.speed.setValue(w.speed.maximum());app.processEvents()
    def wait(done,seconds=180):
        deadline=time.perf_counter()+seconds
        while not done() and time.perf_counter()<deadline:QTest.qWait(20)
        assert done(),(c.phase,c.message,c.alignment())
    # The switch turns the assist on in the controller, and a new scene keeps it.
    assert not c.assist_on and w.eye.alignment is None
    w.assist_box.setChecked(True);assert c.assist_on and c.events[-1]["kind"]=="assist_changed"
    w.reset_scene();c=w.controller;assert c.assist_on;checks["switch_turns_the_assist_on"]=True
    # A pad that is not there is said to be so; one that is there drives the end.
    pad=FakeBackend();w.gamepad=Gamepad(backend=pad);w.gamepad_box.setChecked(True);QTest.qWait(100)
    assert w.gamepad_box.isChecked() and "未连接" in w.gamepad_box.text()
    station=c.scene.anchor(c.scene.route[0]);start=c.target.copy()
    pad.push(PadState(right_y=-1.));wait(lambda:c.alignment() is not None and c.alignment()["height_m"]<.1)
    assert "场景坐标" in w.gamepad_box.text() and c.intent_source=="gamepad" and c.assist_anchor==station.id
    app.processEvents();mark=w.eye.alignment
    assert mark is not None and station.id in mark["text"] and "偏" in mark["text"] and mark["pixel"] is not None
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"assist_descending.png"))
    checks["pad_lowers_the_end_and_the_error_is_shown_on_the_end_camera"]=True
    # Pressed straight down from where it hung, the end arrives on the mating pose; the dock button hands over.
    wait(lambda:c.phase=="IDLE" and c.alignment() is not None and c.alignment()["height_m"]<.002,240)
    assert c.alignment()["across_m"]<.002 and not [e for e in c.events if e["kind"]=="hold"]
    pad.push(PadState(buttons=BUTTON_NAMES["a"]));wait(lambda:c.anchor_ids[c.support]==station.id and c.phase=="IDLE")
    pad.push(PadState());assert c.intent_source=="gamepad" and w.eye.alignment is None;checks["dock_button_hands_over"]=True
    w.view.update_camera(.04);w.refresh();w.canvas.repaint();app.processEvents();w.grab().save(str(out/"assist_docked.png"))
    # The pad turns the assist off and on, and the switch follows.
    pad.push(PadState(buttons=BUTTON_NAMES["x"]));wait(lambda:not c.assist_on);pad.push(PadState());QTest.qWait(60)
    assert not w.assist_box.isChecked();w.assist_box.setChecked(True);assert c.assist_on;checks["pad_and_switch_agree_on_the_assist"]=True
    # While a task runs the sticks are not listened to, and Back held down stops it.
    w.task_text.setText("走到 地面 4");w.task_button.click();wait(lambda:c.phase=="MOVING" and c.motion.sweep>.05)
    before=c.intents.get(("gamepad","EndTwist",True),0);pad.push(PadState(left_y=1.));QTest.qWait(300)
    assert c.intents.get(("gamepad","EndTwist",True),0)==before and c.phase=="MOVING" and w.runner.active
    pad.push(PadState(buttons=BUTTON_NAMES["back"],left_y=1.));wait(lambda:c.phase=="HELD",10)
    assert not w.runner.active and c.intents["gamepad","Stop",True]>=1;pad.push(PadState());checks["back_held_stops_a_running_task"]=True
    # A policy drives through a task; the trigger held takes over with the sticks, and let go gives the robot back to the policy.
    from wormlab.tasks import Task
    w.reset_scene();c=w.controller;assert c.picture() is not None and c.picture()[1]["active_end"]==c.free_end
    w.start_task(Task(name="策略对接",steps=[{"skill":"follow_policy","params":{"policy":"local:servo","anchor":"g1","privileged":True}}]))
    wait(lambda:c.intent_source=="policy:servo" and c.phase=="JOGGING")
    taken=c.intents.get(("gamepad","EndTwist",True),0);pad.push(PadState(right_trigger=255,left_x=1.));wait(lambda:c.takeover and c.intents.get(("gamepad","EndTwist",True),0)>taken+3,20)
    assert w.runner.active and w.runner.stage=="takeover" and c.snapshot()["takeover"] and c.intent_source=="gamepad"
    pad.push(PadState());wait(lambda:not c.takeover,10);wait(lambda:not w.runner.active,240)
    assert w.runner.stage=="complete" and c.anchor_ids[c.support]=="g1" and c.intent_source=="policy:servo"
    assert [e["kind"] for e in c.events if "takeover" in e["kind"]]==["takeover_started","takeover_ended"];checks["trigger_held_takes_over_from_a_policy"]=True
    # By hand in the window, keys and the dragged handle: the target is the controller's alone, so on the way into an anchor and out of it
    # it goes one way and never jumps back. With the assist and without it.
    w.gamepad_box.setChecked(False);w.speed.setValue(1.)
    for assisted in (True,False):
        w.reset_scene();c=w.controller;w.assist_box.setChecked(assisted);station=c.scene.anchor(c.scene.route[0]);seat=station.mate(c.free_end)[:3,3];axis=station.pose[:3,2]
        height=lambda pose:float((pose[:3,3]-seat) @ axis);trace=[];since=len(c.events)

        def held(key,done,seconds=120):
            """Hold Shift and a key until something is so, noting where the target stands all the while."""
            deadline=time.perf_counter()+seconds;trace.clear()
            while not done() and time.perf_counter()<deadline:
                w._keys={key};w._key_modifiers=Qt.KeyboardModifier.ShiftModifier;QTest.qWait(15);trace.append(height(c.target))
            w.clear_keyboard();assert done(),(assisted,c.phase,c.message,height(c.backend.tcp(c.free_end)))
        back=lambda way:max((way*(a-b) for a,b in zip(trace,trace[1:])),default=0.)
        tcp=lambda:c.backend.tcp(c.free_end)
        held(Qt.Key.Key_E,lambda:c.phase=="IDLE" and height(tcp())<.001);assert back(-1)<1e-4,(assisted,"in",back(-1))
        held(Qt.Key.Key_Q,lambda:height(tcp())>.11);assert back(1)<1e-4,(assisted,"out",back(1))
        # The handle, dragged at once to the anchor and held there: the target leads the end down to it and stays.
        wait(lambda:c.phase=="IDLE",20);asked=c.target.copy();asked[:3,3]=seat+(asked[:3,3]-seat-height(asked)*axis);trace.clear()
        w.canvas.drag={"pose":c.target.copy(),"pixel":np.zeros(2),"axis":None};w.pose_edited(asked)
        deadline=time.perf_counter()+120
        while not (c.phase=="IDLE" and height(tcp())<.001) and time.perf_counter()<deadline:
            QTest.qWait(15);trace.append(height(c.target))
        w.canvas.drag=None;assert c.phase=="IDLE" and height(tcp())<.001 and back(-1)<1e-4,(assisted,"drag",c.message,height(tcp()),back(-1))
        assert not [e for e in c.events[since:] if e["kind"] in ("hold","jog_blocked")],(assisted,c.message)
        checks["keys_and_handle_lead_in_and_out_without_the_target_jumping"+("" if assisted else "_without_the_assist")]=True
    # The end display: the joint under the pointer is marked on the arm; the box of the free end, clicked, hands the support over to it,
    # and while its lock works the box says what stage it is at and how far the ring has turned. The end is seated from the check above.
    gauges=w.hud.gauges;free=c.free_end;held=c.support;station=c.scene.anchor(c.scene.route[0])
    def point_at(place):
        app.sendEvent(gauges,QMouseEvent(QEvent.Type.MouseMove,place,QPointF(gauges.mapToGlobal(place.toPoint())),Qt.MouseButton.NoButton,Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier));app.processEvents()
    point_at(gauges.joint_rect(2).center());assert w.canvas.joint==2
    w.canvas.repaint();app.processEvents();w.grab().save(str(out/"joint_marked_on_the_arm.png"))
    point_at(gauges.end_rect(free).center());assert w.canvas.joint is None and gauges._end==free
    QTest.mouseClick(gauges,Qt.MouseButton.LeftButton,pos=gauges.end_rect(held).center().toPoint());assert c.phase!="TRANSFER" and "已是支撑端" in w.hud.notice.text()
    QTest.mouseClick(gauges,Qt.MouseButton.LeftButton,pos=gauges.end_rect(free).center().toPoint());assert c.phase=="TRANSFER",c.message
    seen=set();shares=[];deadline=time.perf_counter()+240;w.speed.setValue(w.speed.maximum())
    while c.phase=="TRANSFER" and time.perf_counter()<deadline:
        for end in "AB":
            state,line,share=gauges.end_status(end)
            if share is not None:
                seen.add(state);assert "N·m" in line
                if end==free and state=="夹紧中":shares.append(share)
        QTest.qWait(15)
    assert c.phase=="IDLE" and c.support==free and c.anchor_ids[free]==station.id and {"夹紧中","承载确认","松开中"}<=seen,(seen,c.message)
    assert len(shares)>5 and shares[-1]>shares[0]+.2 and gauges.end_status(free)==("已锚定",station.name,None)
    w.refresh();app.processEvents();w.grab().save(str(out/"support_switched_from_the_end_display.png"))
    checks["end_display_switches_support_and_shows_the_lock_at_work"]=True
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