"""Take the pictures of the operating manual from the window itself.

Each picture is the window in a state the manual describes, brought about the way a person would: a page opened, a
task started, a policy handed the robot. Run it again after the window changes and the pictures follow.

    ./.venv/bin/python tools/build_manual_figures.py

The pictures go to docs/images/操作手册/. What the view draws over the scene (names, handles, marks) is not in a
plain grab of the window, so each picture is put together from two taken at the same instant: the window, and the
view with what it draws over itself.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from wormlab.cli import ROOT
from wormlab.i18n import tr

OUT = ROOT / "docs" / "images" / "操作手册"
WIDTH = 1600


def pixels(image):
    import numpy as np
    from PySide6.QtGui import QImage

    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)[:, :image.width(), :3].copy()


def picture(w):
    """The window as it is seen: a grab of it, with what the view draws over the scene put in where no panel covers it."""
    import numpy as np
    from PIL import Image
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication, QWidget

    app=QApplication.instance();running=w.timer.isActive();w.timer.stop()
    try:
        w.refresh();w.hud.update_state();w.canvas.repaint();app.processEvents()
        ratio=w.devicePixelRatioF();whole=pixels(w.grab().toImage());view=pixels(w.canvas.grabFramebuffer())
        origin=w.canvas.mapTo(w,QPoint(0,0));x=round(origin.x()*ratio);y=round(origin.y()*ratio);h=min(view.shape[0],whole.shape[0]-y);wide=min(view.shape[1],whole.shape[1]-x)
        free=np.ones((h,wide),dtype=bool)
        for child in w.hud.children():
            if isinstance(child,QWidget) and child.isVisible() and child is not w.canvas:
                at=child.mapTo(w,QPoint(0,0));left=round(at.x()*ratio)-x;top=round(at.y()*ratio)-y
                free[max(top,0):max(top+round(child.height()*ratio),0),max(left,0):max(left+round(child.width()*ratio),0)]=False
        part=whole[y:y+h,x:x+wide];drawn=free&(np.abs(part.astype(int)-view[:h,:wide].astype(int)).max(axis=2)>6);part[drawn]=view[:h,:wide][drawn]
        if w.eye.isVisible():
            # The end camera's picture is drawn by the view too, in the place its panel leaves for it.
            rect=w.eye.image_rect();at=w.canvas.mapFromGlobal(w.eye.mapToGlobal(QPoint(0,0)));left=round((at.x()+rect.x())*ratio);top=round((at.y()+rect.y())*ratio);right=left+round(rect.width()*ratio);bottom=top+round(rect.height()*ratio)
            part[top:bottom,left:right]=view[top:bottom,left:right]
        for cutout in w.hud.gpu_cutout_widgets():
            if not cutout.isVisible():continue
            region=w.hud._canvas_clip(cutout)
            if region.isEmpty():continue
            left=max(0,round(region.left()*ratio));top=max(0,round(region.top()*ratio))
            right=min(wide,round((region.left()+region.width())*ratio));bottom=min(h,round((region.top()+region.height())*ratio))
            if right>left and bottom>top:part[top:bottom,left:right]=view[top:bottom,left:right]
        return Image.fromarray(whole)
    finally:
        if running:w.timer.start()


def keep(image,name,box=None,marks=()):
    """Save a picture, a part of it if a box is given (in shares of its width and height), with numbered marks if any."""
    from PIL import Image, ImageDraw, ImageFont

    wide,high=image.size
    if box is not None:image=image.crop((int(box[0]*wide),int(box[1]*high),int(box[2]*wide),int(box[3]*high)))
    scale=min(1.,WIDTH/image.width);image=image.resize((round(image.width*scale),round(image.height*scale)),Image.LANCZOS)
    if marks:
        draw=ImageDraw.Draw(image);font=ImageFont.load_default(size=22)
        for number,(px,py) in enumerate(marks,1):
            cx=px*image.width;cy=py*image.height;draw.ellipse((cx-17,cy-17,cx+17,cy+17),fill=(255,176,64),outline=(20,24,30),width=2)
            draw.text((cx,cy),str(number),fill=(20,24,30),font=font,anchor="mm")
    OUT.mkdir(parents=True,exist_ok=True);image.convert("RGB").save(OUT/f"{name}.jpg",quality=88);print("wrote",name)


def wait(done,seconds=300):
    from PySide6.QtTest import QTest

    deadline=time.perf_counter()+seconds
    while not done() and time.perf_counter()<deadline:QTest.qWait(30)
    if not done():raise RuntimeError("the state the picture is of was not reached")


def middle(widget,w):
    """The middle of a widget's top edge, in shares of the window."""
    from PySide6.QtCore import QPoint

    at=widget.mapTo(w,QPoint(0,0));return ((at.x()+min(widget.width()/2,60))/w.width(),(at.y()+14)/w.height())


def page(w,number,scroll=0.):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    w.hud.select_tab(number);QApplication.instance().processEvents();bar=w.tabs.widget(number).verticalScrollBar();bar.setValue(round(bar.maximum()*scroll));QTest.qWait(150)


PAGE=(0,0,.56,1)   # the left half of the window: the rail, the page and the scene beside it


def build(w,only=None):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from wormlab.intent import EndPose
    from wormlab.scenarios import load_scene

    app=QApplication.instance();w.resize(1700,1040);w.activateWindow();QTest.qWait(600);hud=w.hud
    view=lambda:Image.fromarray(pixels(w.canvas.grabFramebuffer()))

    def scene(name):
        w.replace_scene(load_scene(ROOT/"scenes"/name));w.speed.setValue(1.);QTest.qWait(300)

    def ground():
        w.scene_combo.setCurrentIndex(0);w.change_scene(0);w.speed.setValue(1.);QTest.qWait(300)

    def frozen():
        """The view alone, at an instant."""
        w.timer.stop();frame=view();w.timer.start();return frame

    def pages():
        # The whole window, its parts numbered; then the pages that need nothing done first.
        page(w,w.CONTROL_PAGE)
        keep(picture(w),"overview",marks=[middle(hud.top,w),middle(hud.rail,w),middle(hud.left,w),(.55,.45),middle(hud.telemetry,w),middle(hud.overview,w),middle(hud.log_panel,w),middle(hud.gauges,w),middle(hud.eye_panel,w)])
        page(w,w.LIBRARY_PAGE);keep(picture(w),"library",PAGE)
        page(w,w.ENVIRONMENT_PAGE);keep(picture(w),"environment_top",PAGE);page(w,w.ENVIRONMENT_PAGE,1.);keep(picture(w),"environment_bottom",PAGE)
        page(w,w.POSTURE_PAGE);keep(picture(w),"posture",PAGE)
        page(w,w.ANCHOR_PAGE);keep(picture(w),"anchors",PAGE)
        page(w,w.CONTROL_PAGE);keep(picture(w),"control",PAGE)

    def channel():
        # Led by hand into the channel of an anchor, the assist on: the end camera shows how far off the line the end is.
        page(w,w.CONTROL_PAGE);c=w.controller;w.assist_box.setChecked(True);station=c.scene.anchor(c.scene.route[0]);low=station.mate(c.free_end).copy();low[:3,3]+=.045*station.pose[:3,2];w.speed.setValue(4.)
        for _ in range(600):
            c.submit(EndPose("keyboard",low,led=True));QTest.qWait(20)
            if c.phase=="IDLE" and np.linalg.norm(c.backend.tcp(c.free_end)[:3,3]-low[:3,3])<.002:break
        keep(picture(w),"channel");w.assist_box.setChecked(False)

    def gauges():
        # The end display while the lock works, the pointer over a joint.
        page(w,w.CONTROL_PAGE);c=w.controller;w.select_anchor(c.scene.route[0]);w.go_to_anchor();w.speed.setValue(w.speed.maximum())
        wait(lambda:c.phase=="TRANSFER" and c.backend.clamps[c.transfer]["state"]=="clamping" and c.backend.clamps[c.transfer]["travel_rad"]>.5)
        hud.gauges._hover=3;w.canvas.joint=3;keep(picture(w),"gauges",(.22,.3,.86,1.))
        hud.gauges._hover=None;w.canvas.joint=None;wait(lambda:c.phase=="IDLE")

    def tasks():
        # A thing picked from the list with its card, then under way, then the force it met.
        scene("examples/grasp_module.json");page(w,w.TASK_PAGE);w.refresh()
        titles=[w.offer_list.item(i).text() for i in range(w.offer_list.count())];w.offer_list.setCurrentRow(next(i for i,title in enumerate(titles) if title.startswith("抓取")))
        keep(picture(w),"tasks",PAGE);page(w,w.TASK_PAGE,.42);keep(picture(w),"tasks_card",PAGE)
        w.speed.setValue(w.speed.maximum());w.run_offer();c=w.controller;wait(lambda:c.tools[c.free_end]=="gripper" and w.runner.active and c.phase=="MOVING",400)
        page(w,w.TASK_PAGE,.18);keep(picture(w),"tasks_running");wait(lambda:not w.runner.active,600)
        page(w,w.TASK_PAGE,.5);keep(picture(w),"tasks_force",PAGE)

    def wing():
        # The solar wing: let go and caught at its sticking place, pushed from behind, open and latched.
        scene("examples/solar_wing.json");c=w.controller;page(w,w.TASK_PAGE);w.speed.setValue(w.speed.maximum());w.run_template("assist_deployment");name=c.scene.wings[0]["id"]
        # Nearer, and on the wing.
        w.view.camera.lookat[:]=np.asarray(c.scene.wings[0]["hinge"],dtype=float)[:3,3]+[-.25,0,.05];w.view.camera.distance=2.1
        if not w.runner.active:raise RuntimeError("the wing task did not start: "+w.plan_info.text())
        wait(lambda:c.wing_status(name)["released"] and c.wing_status(name)["angle_deg"]>30 and hud.notice.isVisible() and "卡滞" in hud.notice.text(),900);QTest.qWait(200)
        frames=[frozen()];keep(picture(w),"wing_notice");w.speed.setValue(2.)
        wait(lambda:c.wing_status(name)["angle_deg"]>42,900);frames.append(frozen());w.speed.setValue(w.speed.maximum())
        wait(lambda:c.wing_status(name)["latched"],900);QTest.qWait(300);frames.append(frozen());wait(lambda:not w.runner.active,900)
        cut=[frame.crop((frame.width*3//10,frame.height//6,frame.width*7//10,frame.height*5//6)) for frame in frames];strip=Image.new("RGB",(sum(part.width for part in cut),cut[0].height))
        for index,part in enumerate(cut):strip.paste(part,(sum(done.width for done in cut[:index]),0))
        keep(strip,"wing")

    def policy():
        # A policy at work: the dots are where its coming actions would take the free end.
        c=w.controller;page(w,w.POLICY_PAGE);w.policy_box.setCurrentIndex(w.policy_box.findText("脚本替身",Qt.MatchFlag.MatchStartsWith));w.select_anchor(c.scene.route[0]);w.speed.setValue(1.)
        w.start_policy();wait(lambda:w.policy_skill is not None and len(w.policy_skill.intended["points"])>4 and c.phase=="JOGGING",60);QTest.qWait(1500)
        keep(picture(w),"policy");w.stop_all();w.reset_scene()

    def calibration():
        # The bench, with what is not yet surveyed.
        page(w,w.CALIBRATION_PAGE);w.open_bench();QTest.qWait(500);keep(picture(w),"calibration",PAGE);w.assist_box.setChecked(False)

    def record():
        # Recording, and looking at an episode again.
        page(w,w.RECORD_PAGE);w.record_operator.setText("操作员甲");w.last_record_path=None;w.start_record();c=w.controller;up=c.target.copy();up[2,3]+=.03
        for _ in range(60):
            c.submit(EndPose("keyboard",up,led=True));QTest.qWait(30)
        keep(picture(w),"record",PAGE);w.end_record(outcome="success");wait(lambda:w.last_record_path is not None and not w._recordings,60);made=Path(w.last_record_path)
        w.open_episode(made);w.seek(12);QTest.qWait(200);page(w,w.RECORD_PAGE,.6);keep(picture(w),"review");w.close_episode();w.record_operator.setText("");shutil.rmtree(made,ignore_errors=True)

    def data():
        # Data, evaluation, state.
        page(w,w.DATA_PAGE);w.fill_shelves();keep(picture(w),"data_top",PAGE);page(w,w.DATA_PAGE,1.);keep(picture(w),"data_bottom",PAGE)
        page(w,w.EVALUATION_PAGE);keep(picture(w),"evaluation_top",PAGE);page(w,w.EVALUATION_PAGE,1.);keep(picture(w),"evaluation_bottom",PAGE)
        c=w.controller;low=c.target.copy();low[2,3]-=.5;c.submit(EndPose("keyboard",low));page(w,w.STATE_PAGE);QTest.qWait(600);keep(picture(w),"state_top",PAGE);page(w,w.STATE_PAGE,1.);QTest.qWait(400);keep(picture(w),"state_bottom",PAGE)

    def lighting():
        # The places there are, and the light of one of them from two sides, side by side.
        page(w,w.ENVIRONMENT_PAGE);shots=[]
        for place,sun,name in (("ground",None,"地面实验室"),("orbit",None,"在轨"),("moon",None,"月面"),("moon",(250,10),"月面 · 高度角 10°")):
            w.environment_box.setCurrentIndex(w.environment_box.findData(place));QTest.qWait(300)
            if sun:w.sun_sliders["azimuth_deg"].setValue(sun[0]);w.sun_sliders["elevation_deg"].setValue(sun[1])
            QTest.qWait(400);shots.append((name,frozen()))
        w.environment_box.setCurrentIndex(w.environment_box.findData("ground"))
        half=(shots[0][1].width//2,shots[0][1].height//2);sheet=Image.new("RGB",(half[0]*2,half[1]*2));face=next((font for font in map(Path,("/System/Library/Fonts/Hiragino Sans GB.ttc","/System/Library/Fonts/STHeiti Medium.ttc","C:/Windows/Fonts/msyh.ttc")) if font.is_file()),Path("none"))
        font=ImageFont.truetype(str(face),44) if face.is_file() else ImageFont.load_default(size=40)
        for index,(name,frame) in enumerate(shots):
            tile=frame.resize(half);ImageDraw.Draw(tile).text((40,half[1]-90),name,fill=(255,224,150),font=font);sheet.paste(tile,((index%2)*half[0],(index//2)*half[1]))
        keep(sheet,"lighting")

    for part in (pages,channel,gauges,tasks,wing,policy,calibration,record,data,lighting):
        if not only or part.__name__ in only:
            ground();part()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "生成操作手册配图")
    parser.add_argument("--only", nargs="*", help=tr("只截这几组：pages channel gauges tasks wing policy calibration record data lighting"))
    args = parser.parse_args(argv)
    try:
        from wormlab.qt_runtime import prepare_qt_plugins
        prepare_qt_plugins()
        from PySide6.QtWidgets import QApplication
        from wormlab.workbench import Workbench
    except ImportError as exc:
        raise RuntimeError("build_manual_figures 需要 Qt 环境 (PySide6)，请在 .venv 环境下运行。") from exc
    app = QApplication.instance() or QApplication(sys.argv)
    w = Workbench()
    w.show()
    try:
        build(w, args.only)
    finally:
        w.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())