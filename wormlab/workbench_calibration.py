"""Calibrating a bench from the window.

A bench whose anchors stand off the drawing is opened in place of the
scene. What is shown is the bench as it stands; what the controller works
on is the drawing. A person brings the free end to each anchor by hand, as
in any scene, and presses the button that registers the anchor where the
lock holds the end. When the round is done the anchors are placed where the
measurements agree best, the scene that comes of it is written out, and it
can be put in the place of the drawing so that the planner walks the bench.

On the way the controller keeps what is learned of the space itself: where
the robot's body has been and what the range sensor in its free end looked
through. The scene written is closed to the robot everywhere else, and asks
for twice the clearance until the robot has been run in it.

Pressing the buttons is the person's say-so. Looking over the anchors one
by one, changing or dropping them, is not here yet.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QCheckBox,QHBoxLayout,QLabel,QSpinBox

from . import calibration,space
from .backend.bench import BenchBackend
from .config import ROOT
from .i18n import N_,tr
from .intent import Refused,Survey


class Surveying:
    """The calibrating part of the window. It is mixed into the window and uses its panels, its controller and its view."""

    def build_calibration_controls(self,layout):
        self.section(layout,tr("实验台锚点标定"))
        row=QHBoxLayout();row.addWidget(QLabel(tr("实验台编号")));self.bench_seed=QSpinBox();self.bench_seed.setRange(0,9999);row.addWidget(self.bench_seed)
        self.bench_button=self.button(tr("打开实验台"),self.open_bench);row.addWidget(self.bench_button);layout.addLayout(row)
        self.bench_button.setToolTip(tr("以矩形场景为图纸生成实验台：除起始锚点外，各锚点的实际位置按编号偏离图纸，上方另有一根图纸未标注的横梁。\n画面显示实验台的实际状态；控制器仅掌握图纸，未标定的锚点不可自动对接。"))
        self.survey_button=self.button(tr("登记活动端所在锚点"),self.survey_here,"primary");layout.addWidget(self.survey_button)
        self.survey_button.setToolTip(tr("手动将活动端置入锚座后点击：依次夹紧、确认承载、松开原支撑，并以锁紧处的实测位置登记该锚点位姿。\n启用对接辅助时，手动目标被引导至已观测到的锚点位置。"))
        self.settle_button=self.button(tr("解算锚点位置并生成场景"),self.settle_bench);layout.addWidget(self.settle_button)
        self.settle_button.setToolTip(tr("依据各次支撑交接的测量结果做平差，确定各锚点位置并生成标定场景。\n手动操作期间机械臂未经过、末端测距亦未覆盖的空间，在标定场景中一律视为障碍；首次运行的安全间隙加倍。"))
        self.adopt_button=self.button(tr("载入标定场景"),self.adopt_calibrated);layout.addWidget(self.adopt_button)
        self.vouch_box=QCheckBox(tr("已人工确认未观测区域无障碍"));layout.addWidget(self.vouch_box)
        self.vouch_box.setToolTip(tr("未勾选：载入的场景中，手动操作期间未经过且未观测的空间均视为障碍，规划器仅在已观测空间内运动。\n勾选：表示已由人工确认上述空间内无障碍，载入的场景解除该限制；首次运行的间隙加倍仍然保留。"))
        self.calibration_info=QLabel(tr("打开实验台后，手动将活动端移至各锚点并逐一登记；返回起始锚点完成闭环后，解算锚点位置。"));self.calibration_info.setWordWrap(True);self.calibration_info.setObjectName("subtitle")
        self.calibration_info.setMinimumHeight(self.calibration_info.fontMetrics().lineSpacing()*5+6);layout.addWidget(self.calibration_info)
        # The bench that is open, if one is: its drawing, the world as it stands, and the scene calibrated from it once there is one.
        self.bench=None;self._bench_seen=0

    def _on_bench(self):
        if self.bench is not None and not isinstance(self.controller.backend,BenchBackend):self.bench=None
        return self.bench

    def _stand(self,scene):
        """Put the robot on the open bench, believing a scene."""
        c=calibration.stand(scene,self.bench["world"]);c.config.vmax=self.controller.config.vmax;c.assist_on=True
        self.leave_review();self._history.clear();self._held=False;self.episode=None
        bench=self.bench;self.install(c);self.bench=bench;self._bench_seen=0;self.assist_box.setChecked(True)

    def open_bench(self):
        """Open a bench whose anchors stand off the drawing, the robot on its first anchor with only the drawing to go by."""
        try:
            if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
            seed=self.bench_seed.value();drawing,world,_=calibration.bench(seed=seed,beam=True)
            self.bench={"drawing":drawing,"world":world,"seed":seed,"scene":None,"rng":np.random.default_rng(seed)};self._stand(drawing)
            # From here on what the hand-driven robot learns of the space round it is kept.
            self.controller.watch_space(space.around(drawing,self.controller.config))
            self.calibration_info.setText(tr("实验台 {seed} 已打开：{left} 个锚点未标定。对接辅助已启用，手动目标将被引导至已观测到的锚点位置。",seed=seed,left=sum(not a.surveyed for a in drawing.anchors)));self.log(f"标定：打开实验台 {seed}")
        except Exception as exc:self.error(exc)

    def survey_here(self):
        """Register the anchor the free end has been seated in: the one selected if it is not surveyed, else the nearest that is not."""
        try:
            if self._on_bench() is None:raise Refused(N_("请先打开实验台"))
            chosen=self.canvas.selected_anchor
            if chosen is None or self.controller.scene.anchor(chosen).surveyed:chosen=None
            self.controller.submit(Survey("panel",chosen)).require();self._plan=None;self.refresh()
        except Exception as exc:self.error(exc)

    def settle_bench(self):
        """Place the anchors where the handovers so far agree best and write the scene that comes of it."""
        try:
            if self._on_bench() is None:raise Refused(N_("请先打开实验台"))
            if self._busy or self.occupied or self.controller.phase not in ("IDLE","HELD"):raise Refused(N_("当前动作执行中，请待其完成"))
            bench=self.bench;drawing=bench["drawing"];edges=calibration.measurements(self.controller.events)
            if not edges:raise Refused(N_("尚无支撑交接的测量数据"))
            grid=self.controller.space;found=calibration.adjust(drawing.start_anchor,drawing.anchor(drawing.start_anchor).pose,edges);scene=calibration.calibrated(drawing,found["poses"],grid,self.controller.config)
            out=ROOT/"outputs"/"calibration"/bench["world"].id;out.mkdir(parents=True,exist_ok=True);scene.save(out/"scene.json");bench["scene"]=scene
            if grid is not None:grid.save(out/"space.npz")
            closing=found["closing"];worst=max(row["position_mm"] for row in calibration.compare(found["poses"],bench["world"]).values())
            left=sum(not a.surveyed for a in scene.anchors);located=len(found['poses'])-1
            placed=tr("{edges} 条测量，{located} 个锚点已定位，{left} 个尚未到达",edges=len(edges),located=located,left=left) if left else tr("{edges} 条测量，{located} 个锚点已定位",edges=len(edges),located=located)
            lines=[tr("{placed}；闭环差 {closing:.2f} mm。",placed=placed,closing=1000*max(row['position_m'] for row in closing)) if closing else tr("{placed}；尚未闭环。",placed=placed),
                   tr("与实验台实际位置最大差 {worst:.2f} mm（该真值仅仿真可得）。",worst=worst)]
            if grid is not None:
                lines.append(tr("未观测空间按障碍处理（{unseen} 块），首次运行间隙加倍；测距发现 {beyond} 处图纸外的障碍。",unseen=len(scene.unseen),beyond=sum(bool(item.get('found')) for item in scene.obstacles))
                             if any(item.get("found") for item in scene.obstacles) else tr("未观测空间按障碍处理（{unseen} 块），首次运行间隙加倍。",unseen=len(scene.unseen)))
            self.calibration_info.setText("\n".join(lines+[tr("已写到 {path}",path=(out/'scene.json').relative_to(ROOT))]))
            self.log("标定：已解算并生成场景");self.refresh()
        except Exception as exc:self.error(exc)

    def adopt_calibrated(self):
        """Put the calibrated scene in the place of the drawing on the open bench, the robot back on its first anchor."""
        try:
            if self._on_bench() is None or self.bench["scene"] is None:raise Refused(N_("请先解算锚点位置并生成场景"))
            if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
            scene=self.bench["scene"];opened=self.vouch_box.isChecked() and bool(scene.unseen)
            self._stand(calibration.vouched(scene) if opened else scene);left=sum(not a.surveyed for a in self.controller.scene.anchors)
            said=tr("已载入标定场景，机器人回到起始锚点。还有 {left} 个锚点未标定，路线经过它们时仍会被拒绝。",left=left) if left else tr("已载入标定场景，机器人回到起始锚点。可使用“运行路线”由规划器执行路线。")
            self.calibration_info.setText(said+("\n"+tr("未观测空间已经人工确认，限制已解除。") if opened else "\n"+tr("规划器仅在手动操作期间经过或观测过的空间内运动；规划被拒绝时，请重新打开实验台，扩大经过与观测的范围后再次解算。") if scene.unseen else ""))
            self.log("标定：载入标定场景，未观测空间经人工确认后解除限制" if opened else "标定：载入标定场景")
        except Exception as exc:self.error(exc)

    def calibration_tick(self):
        """While a bench is open: keep the controller told where the anchors it has only a drawing of are seen, and say how the round is going."""
        on=self._on_bench() is not None;c=self.controller;free=not self._busy and not self.occupied
        self.survey_button.setEnabled(on and free and c.phase in ("IDLE","JOGGING") and any(not a.surveyed for a in c.scene.anchors))
        self.settle_button.setEnabled(on and free and c.phase in ("IDLE","HELD"));self.adopt_button.setEnabled(on and free and self.bench["scene"] is not None)
        self.bench_button.setEnabled(free and self.episode is None);self.bench_seed.setEnabled(free);self.vouch_box.setEnabled(on and free and self.bench["scene"] is not None)
        if len(c.events)<self._bench_seen:self._bench_seen=0
        fresh=c.events[self._bench_seen:];self._bench_seen=len(c.events)
        for event in fresh:
            # In any scene: a handover that found its anchor well off where the scene has it says so.
            if event["kind"]=="anchor_off_scene":
                name=c.scene.anchor(event['anchor_id']).name;off=event['position_m']*1000;angle=np.rad2deg(event['angle_rad'])
                self.log(f"标定：{name} 实测位置与场景相差 {off:.1f} mm / {angle:.1f}°，建议重新标定");self.calibration_info.setText(tr("{name} 实测位置与场景相差 {off:.1f} mm / {angle:.1f}°，建议重新标定。",name=name,off=off,angle=angle))
        if not on:return
        # After every handover the robot is reckoned from another anchor: what was seen before is looked for again.
        calibration.look(c,self.bench["world"],self.bench["rng"],again=any(event["kind"] in ("support_transferred","reset") for event in fresh))
        for event in fresh:
            if event["kind"]=="anchor_surveyed":
                left=sum(not a.surveyed for a in c.scene.anchors)
                self.calibration_info.setText(tr("已登记 {name}：离图纸 {off:.1f} mm / {angle:.1f}°。{rest}",name=c.scene.anchor(event['anchor_id']).name,off=event['off_drawing_m']*1000,angle=np.rad2deg(event['off_drawing_rad']),
                                                 rest=tr("还有 {left} 个锚点未标定。",left=left) if left else tr("全部锚点已登记；返回起始锚点对接一次以完成闭环，然后解算锚点位置。")))
                self.sync_lists()
