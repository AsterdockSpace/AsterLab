"""Motions that are planned and carried out for the operator.

One planned move, a handover, a route along the anchors, picking the board up
and turning the host back. Plans are made in the planner process; what comes
back is submitted to the controller as an intent. Skills and their scheduling
belong here.
"""
from __future__ import annotations

import json
import re
import time

import numpy as np
from PySide6.QtCore import QPointF,Qt
from PySide6.QtGui import QColor,QPainter,QPen,QPolygonF
from PySide6.QtWidgets import QBoxLayout,QCheckBox,QComboBox,QHBoxLayout,QLabel,QLineEdit,QListWidget,QListWidgetItem,QSpinBox,QWidget

from .intent import PutDown,Refused,Resume,Stop,Trajectory,Transfer
from .planner_process import PlannerProcess
from .config import ROOT
from .demonstrations import prepare
from .routes import RouteRunner,navigation_route
from .scenarios import SceneSpec
from .serving import Host,PATIENCE_S,checkpoints
from .skills import Runner,make
from .surfaces import ANCHOR_STAND_HEIGHT_M
from .templates import TEMPLATES,offers,where_to
from . import catalog,i18n,tooling
from .i18n import N_,tr
from .scenarios import load_scene
from .tasks import Task,decompose,load_task


def make_title(step):
    """One step of a task as it is logged: what the skill it asks for calls itself."""
    return make(step["skill"],step["params"]).describe()


class ForceTrace(QWidget):
    """The force on the work part over the last half minute, as a line."""
    SPAN_S=30.

    def __init__(self):
        super().__init__();self.setMinimumHeight(78);self.points=[];self.mounted=False

    def note(self,when,force):
        """Take a reading: the time and the force in newtons, or None when no work part is mounted."""
        if self.points and when<self.points[-1][0]:self.points=[]
        self.mounted=force is not None
        if force is not None and (not self.points or when-self.points[-1][0]>=.05):
            self.points.append((float(when),force))
            while self.points and when-self.points[0][0]>self.SPAN_S:self.points.pop(0)
        if self.isVisible():self.update()

    def paintEvent(self,_event):
        painter=QPainter(self);painter.setRenderHint(QPainter.RenderHint.Antialiasing);w,h=self.width(),self.height()
        painter.setPen(QPen(QColor(120,150,165,90),1));painter.drawRect(0,0,w-1,h-1);painter.setPen(QColor("#9fb3bd"))
        if not self.points:
            painter.drawText(self.rect().adjusted(6,0,-6,0),Qt.AlignmentFlag.AlignCenter|Qt.TextFlag.TextWordWrap,tr("活动端安装作业部后显示其接触力") if not self.mounted else tr("暂无读数"));painter.end();return
        latest=self.points[-1][0];peak=max(force for _,force in self.points);top=max(1.,peak*1.2)
        place=lambda when,force:QPointF(w-1-(latest-when)/self.SPAN_S*(w-2),h-3-force/top*(h-20))
        painter.setPen(QPen(QColor("#5fd0c5"),1.6));painter.drawPolyline(QPolygonF([place(when,force) for when,force in self.points]))
        now=self.points[-1][1]
        painter.setPen(QColor("#9fb3bd"));painter.drawText(6,14,tr("当前 {force:.1f} N　近 30 s 峰值 {peak:.1f} N",force=now,peak=peak) if self.mounted else tr("当前 {force:.1f} N　近 30 s 峰值 {peak:.1f} N　（作业部已卸下）",force=now,peak=peak))
        painter.end()


class TaskDriving:
    """The task-driving part of the window. It is mixed into the window and uses its panels, its controller and its view."""

    def _init_tasks(self):
        self.runner=RouteRunner(self.controller)
        # A plan being computed, the one last found, and what marks a result as still wanted.
        self._busy=False;self._plan=None;self._token=0;self._route_job=False
        self._checking_execution=False
        self._planning_revision=0
        self._last_planning_stats={}
        # The task last made from a sentence typed in: its name is the operator's own words, shown as typed.
        self._sentence=None

    def _start_planner(self):
        self._planner=PlannerProcess(self)
        self._planner.result.connect(self.plan_finished)
        self._planner.progress.connect(self.plan_progress)

    def cancel_worker(self):
        self._token+=1
        self._busy=False
        self._planner.cancel()

    def start_plan(self,route=False):
        if self._busy:
            self.error("规划计算进行中")
            return
        try:
            if self.controller.phase=="JOGGING":self.controller.submit(Stop("panel","切换完整规划"));self.controller.submit(Resume("panel")).require()  # i18n: keep
            self.controller.require_idle();self._live_pending=None
            self._route_job=route;self._token+=1;self._busy=True;self._plan=None
            self._last_planning_stats={};self.planning_metrics.setText(tr('当前规划 -s\n{counts}',counts=self.planning_counts({})))
            self._checking_execution=False
            self._planning_revision=self.controller.revision
            self._planner.submit(self.controller, self._token, orientation=route or self.orientation.isChecked(), auto_execute=route,
                                 host_turn=self.runner.job.get("host_turn_rad") if route else None,
                                 lock=self.runner.job.get("lock") if route else None,line=bool(route and self.runner.job.get("line")),onward=self.runner.job.get("onward") if route else None,pace=self.runner.job.get("pace",1.) if route else 1.)
            self.plan_info.setText(tr("后台计算逆解与碰撞路径…\n{counts}",counts=self.planning_counts({})));self.refresh()
        except Exception as exc:
            self.cancel_worker()
            self.error(exc)
            if route:self.runner.reject(exc)

    @staticmethod
    def motion_text(motion):
        """How far a planned motion turns the joints, sweeps and turns the base: in Chinese, as it is logged; shown through tr."""
        turned,swept,base=np.rad2deg(sum(motion['rotation_rad'])),motion['sweep_m'],motion.get('host_turn_rad')
        if base is None:return N_(f"转角 {turned:.0f}° · 扫掠 {swept:.2f} m")
        base=np.rad2deg(np.linalg.norm(base))
        return N_(f"转角 {turned:.0f}° · 扫掠 {swept:.2f} m · 基座偏转 {base:.2f}°")

    @staticmethod
    def planning_counts(stats):
        def value(key):return f"{stats[key]:,}" if key in stats else "-"
        return tr("逆解 {ik} 次 · 优化初值 {starts} 组 · 残差计算 {residuals} 次\n正运动学 {fk} 次 · 碰撞位姿 {collisions} 次 · RRT 扩展 {rrt} 次",
                  ik=value('ik_calls'),starts=value('optimizer_attempts'),residuals=value('residual_evaluations'),fk=value('fk_calls'),collisions=value('collision_checks'),rrt=value('rrt_extensions'))

    def plan_progress(self,stats,token):
        if token!=self._token or not self._busy:return
        self._last_planning_stats=stats.copy()
        self.plan_info.setText(tr("正在规划 · {elapsed:.2f}s\n{counts}",elapsed=stats['elapsed_s'],counts=self.planning_counts(stats)))
        self.planning_metrics.setText(tr("当前规划 {elapsed:.2f}s\n{counts}",elapsed=stats['elapsed_s'],counts=self.planning_counts(stats)))

    def plan_finished(self,result,token):
        if token!=self._token:return
        self.leave_review()
        self._busy=False
        if self._planning_revision!=self.controller.revision:
            result=Refused(N_("规划期间场景或支撑状态已变更，请重新规划"))
        if self._checking_execution:
            self._checking_execution=False
            try:
                if isinstance(result,Exception):raise result
                self._start_verified_execution(result)
                self._plan=None
                self.plan_info.setText(tr("执行前碰撞复检通过，已开始执行。"))
            except Exception as exc:self.error(exc)
            self.refresh()
            return
        if isinstance(result,Exception):
            self.error(result)
            self.planning_metrics.setText(tr('规划已终止\n{counts}',counts=self.planning_counts(self._last_planning_stats)))
            if self.runner.active:self.runner.reject(result)
        elif result.success:
            stats=result.diagnostics.get('computations',{})
            self._last_planning_stats=stats.copy()
            self.plan_info.setText(tr("{method} · {elapsed:.2f}s 规划\n预计运动 {duration:.2f}s · {motion}\n{counts}",method=tr(result.method),elapsed=result.elapsed_s,duration=result.trajectory.duration,
                                      motion=tr(self.motion_text(result.diagnostics['motion'])),counts=self.planning_counts(stats)))
            self.plan_info.setToolTip(tr("连续续解成功 {successes:,} 次；续解迭代 {iterations:,} 次；回退完整求解 {fallbacks:,} 次；解析梯度 {jacobians:,} 次。\n优化器 nfev {nfev:,}；关节边 {edges:,}；精确位姿缓存命中 {pose_hits:,}；关节边缓存命中 {edge_hits:,}。\n碰撞位姿只计实际执行的碰撞查询；缓存仅复用同一场景快照的完全相同输入。逆解 {ik_s:.2f}s（包含候选碰撞），碰撞 {collision_s:.2f}s，模型创建 {build_s:.2f}s；耗时有嵌套，不能相加。",
                                         successes=stats.get('local_ik_successes',0),iterations=stats.get('local_ik_iterations',0),fallbacks=stats.get('local_ik_fallbacks',0),jacobians=stats.get('analytic_jacobians',0),
                                         nfev=stats.get('solver_nfev',0),edges=stats.get('edge_checks',0),pose_hits=stats.get('collision_cache_hits',0),edge_hits=stats.get('edge_cache_hits',0),
                                         ik_s=stats.get('ik_seconds',0),collision_s=stats.get('collision_seconds',0),build_s=stats.get('model_build_seconds',0)))
            self.planning_metrics.setText(tr("最近规划 {elapsed:.2f}s\n{counts}",elapsed=result.elapsed_s,counts=self.planning_counts(stats)));self.planning_metrics.setToolTip(self.plan_info.toolTip())
            self.log(f"规划通过：{result.method} · 计划{self.motion_text(result.diagnostics['motion'])}")
            if self._route_job:
                try:self.runner.accept(result,execute=lambda plan:self._start_verified_execution(plan,self.runner.source,self.runner.job.get("guard")))
                except Refused as exc:self.runner.reject(exc);self.error(exc)
            else:self._plan=result
        else:
            self.error(result.message)
            self.plan_info.setText(tr(result.message)+'\n'+self.planning_counts(result.diagnostics.get('computations',{})))
            self.planning_metrics.setText(tr('最近规划未通过 · {elapsed:.2f}s\n{counts}',elapsed=result.elapsed_s,counts=self.planning_counts(result.diagnostics.get('computations',{}))))
            if self._route_job:self.runner.reject(result.message)
        self.refresh()

    def execute_plan(self):
        if self._busy:return
        try:
            if self._plan is None:raise Refused(N_("请先完成规划"))
            self.controller._check_execution_start(self._plan)
            self._token+=1
            self._busy=True
            self._checking_execution=True
            self._planning_revision=self.controller.revision
            self._planner.submit(self.controller,self._token,checked_plan=self._plan)
            self.plan_info.setText(tr("正在后台复检执行路径…"))
            self.refresh()
        except Exception as exc:
            self.cancel_worker()
            self.error(exc)
            self.refresh()

    def _start_verified_execution(self,result,source="panel",guard=None):
        self.controller.submit(Trajectory(source,result,checked=True,guard=guard)).require()

    def transfer(self):
        try:
            if self.runner.waiting:self.runner.stop()
            self.controller.submit(Transfer("panel",self.canvas.selected_anchor)).require();self._plan=None;self.refresh()
        except Exception as exc:self.error(exc)

    def switch_support(self,end):
        """From the end display: hand the support over to the end pointed at, by locking it to the anchor it is seated on."""
        c=self.controller
        if c.phase=="TRANSFER":self.hud.notify("支撑交接进行中，请待其完成后再操作。")
        elif c.support==end:self.hud.notify(f"{end} 端已是支撑端。点击另一端可将支撑切换到该端。")
        else:
            try:
                if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止。"))
                if self.runner.waiting:self.runner.stop()
                c.submit(Transfer("panel",None)).require();self._plan=None;self.refresh()
            except Exception as exc:self.error(exc)

    def go_to_anchor(self):
        try:
            if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
            if self.controller.phase=="JOGGING":self.controller.submit(Stop("panel","切换锚点导航"));self.controller.submit(Resume("panel")).require()  # i18n: keep
            self.controller.require_idle()
            route=navigation_route(self.controller.scene,self.controller.anchor_ids[self.controller.support],self.canvas.selected_anchor)
            if not route:
                self.log("所选锚点即当前支撑点");return
            self.runner.stop();self._live_pending=None;self.object_mode.setCurrentIndex(0)
            self.runner=RouteRunner(self.controller,loop=False,route=route);self.runner.start()
            self.log("前往所选锚点："+" → ".join(self.controller.scene.anchor(a).name for a in route)+"；逐段验证可达性与碰撞")
            self.advance_route();self.refresh()
        except Exception as exc:self.error(exc)

    def restore_host(self):
        try:
            if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
            if self.controller.phase=="JOGGING":self.controller.submit(Stop("panel","切换基座回正"));self.controller.submit(Resume("panel")).require()  # i18n: keep
            self.controller.require_idle()
            self.runner.stop();self._live_pending=None;self.object_mode.setCurrentIndex(0)
            self.runner=RouteRunner(self.controller,loop=False,restore=True);self.runner.start()
            self.log(f"回正基座：当前偏转 {np.rad2deg(np.linalg.norm(self.controller.host_turn_wanted())):.2f}°，机械臂原地做回环动作逐步抵消")
            self.advance_route();self.refresh()
        except Exception as exc:self.error(exc)

    def tool_chosen(self,end):
        """Fit the work part picked for an end, or take it off."""
        try:
            self.controller.mount_tool(end,self.tool_boxes[end].currentData());self._plan=None
            self.log(self.controller.message)
        except Exception as exc:self.error(exc)
        self.refresh()

    def start_task(self,task):
        """Hand the robot to a task: a list of skills carried out in order, with what was laid down for failures."""
        try:
            if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
            if self.controller.phase=="JOGGING":self.controller.submit(Stop("panel","切换任务执行"));self.controller.submit(Resume("panel")).require()  # i18n: keep
            self.controller.require_idle()
            self.runner.stop();self._live_pending=None;self.object_mode.setCurrentIndex(0)
            self.runner=Runner(self.controller,task);self.runner.start()
            self.log("执行任务："+" → ".join(make_title(step) for step in task.steps))
            self.advance_route();self.refresh()
        except Exception as exc:self.error(exc)

    def run_sentence(self):
        try:
            text=self.task_text.text().strip()
            if not text:raise Refused(N_("请输入指令，例如：走到 地面 3"))
            task=Task(name=text,steps=decompose(text,self.controller.scene));self._sentence=task;self.start_task(task)
        except Exception as exc:self.error(exc)

    #: The task templates as the window offers them: what each is called, and what it does.
    TEMPLATE_BUTTONS=(("patrol",N_("巡检"),N_("依次行走至各锚点附近，以末端相机抵近观察；无法观察的锚点跳过，最后返回起点。")),
                      ("replace_module",N_("模块更换"),N_("取下故障模块并置于空槽位，再将备用模块装入原位。场景须包含模块、槽位及存放抓手的工具座。")),
                      ("assist_deployment",N_("太阳翼辅助展开"),N_("释放太阳翼；发生卡滞时，由活动端自背面将其推过卡滞点。场景须包含太阳翼及存放插拔工具的工具座。")))
    #: The faults the window can put into a scene: what each is called, and what happens.
    FAULT_BOXES=(("anchor_failed",N_("所选锚点失效"),N_("所选锚点无法承载：对接后的承载确认阶段方可发现，后续路线将绕开该锚点。")),
                 ("wing_stuck",N_("太阳翼展开至 35° 卡滞"),N_("第一副太阳翼展开至 35° 卡滞，推力矩超过 0.6 N·m 后方可继续展开。")),
                 ("module_fault",N_("模块故障"),N_("首个位于槽位内的模块报告故障，“模块更换”任务将其更换。")),
                 ("cell_damage",N_("所选锚点旁电池片损伤"),N_("在所选锚点旁的表面设置一处损伤标记；巡检时相机观察到后记入事件。")),
                 ("module_damage",N_("关键模块表面损伤"),N_("在关键模块测点处设置表面损伤标记；执行巡检探伤时相机观察到后记入事件。")))
    #: What the scripted stand-in is called in the list of policies, and in the log when it drives.
    STAND_IN=N_("脚本替身（非模型，已知目标位姿，仅用于链路验证）")

    def build_task_page(self,layout):
        """The task page, in the order it is used: what can be done here, the three templates, a sentence, and what is set up by hand."""
        self.section(layout,tr("可执行任务"))
        self.offer_list=QListWidget();self.offer_list.setMinimumHeight(150);self.offer_list.setMaximumHeight(230);layout.addWidget(self.offer_list)
        self.offer_list.currentRowChanged.connect(self.offer_chosen);self.offer_list.itemDoubleClicked.connect(lambda *_:self.run_offer())
        self.offer_note=QLabel(tr("选中条目查看说明；双击或点击下方按钮执行。列表随场景、所选锚点及末端所持物品更新。"));self.offer_note.setWordWrap(True);self.offer_note.setObjectName("subtitle");layout.addWidget(self.offer_note)
        self.offer_button=self.button(tr("执行所选任务"),self.run_offer,"primary");layout.addWidget(self.offer_button)
        self.task_steps=QLabel();self.task_steps.setWordWrap(True);self.task_steps.setObjectName("subtitle");self.task_steps.hide();layout.addWidget(self.task_steps)
        self.section(layout,tr("技能卡"))
        self.skill_card=QLabel(tr("选中上方任一任务后，此处列出其步骤及每一步的前置条件、成功判据与失败处置。"));self.skill_card.setWordWrap(True);self.skill_card.setObjectName("subtitle");layout.addWidget(self.skill_card)
        self.section(layout,tr("作业部接触力（近 30 s）"))
        self.force_trace=ForceTrace();layout.addWidget(self.force_trace)
        self.force_trace.setToolTip(tr("活动端作业部所受的接触力，用于监视抓取、插拔与推动太阳翼的过程。插拔与推动动作依据该力进行柔顺、停止或中止。"))
        self._offers=[];self._offer_key=None;self._suited={}
        self.section(layout,tr("任务模板"))
        row=self._template_row=QHBoxLayout();self.template_buttons=[]
        for name,title,tip in self.TEMPLATE_BUTTONS:
            button=self.button(tr(title),lambda _checked=False,name=name:self.run_template(name));button.setToolTip(tr("{tip}\n当前场景无法执行时，点击后切换至可执行该任务的场景。",tip=tr(tip)));row.addWidget(button);self.template_buttons.append(button)
        layout.addLayout(row);self.fit_templates()
        self.section(layout,tr("文本指令"))
        self.task_text=QLineEdit();self.task_text.returnPressed.connect(self.run_sentence);layout.addWidget(self.task_text)
        self.task_text.setToolTip(tr("按固定规则将一句指令拆分为若干步骤并依次执行，各步以逗号或“然后”分隔。\n可识别的表述：走到 / 对接 / 观察 / 对准某锚点；从某工具座取作业部、将作业部放回某工具座；抓取或放回某物体；插入或拔出某插座；展开或辅助展开某太阳翼；取牌、展示、回正、演示。\n锚点、工具座与物体使用其在场景中的名称。此功能为接入语言模型前的占位实现，仅识别上述表述。"))
        row=QHBoxLayout();self.task_button=self.button(tr("执行指令"),self.run_sentence);row.addWidget(self.task_button);self.task_file_button=self.button(tr("打开任务文件…"),self.open_task);row.addWidget(self.task_file_button);layout.addLayout(row)
        self.section(layout,tr("作业部直接换装（不经工具座）"))
        row=QHBoxLayout();self.tool_boxes={}
        for end in "AB":
            box=QComboBox();box.addItem(tr("{end} 端：无",end=end),None)
            for name in tooling.names():box.addItem(tr("{end} 端：{tool}",end=end,tool=tr(tooling.catalogue()['tools'][name]['title'])),name)
            box.setToolTip(tr("作业部安装于末端背面法兰，朝向与对接接口相反，不影响对接与行走。\n此处为直接换装，不模拟在工具座上的取放。尺寸与质量为占位值。"))
            box.activated.connect(lambda _index,end=end:self.tool_chosen(end));row.addWidget(box);self.tool_boxes[end]=box
        layout.addLayout(row)
        self.section(layout,tr("故障注入"))
        self.fault_boxes={}
        for kind,title,tip in self.FAULT_BOXES:
            box=QCheckBox(tr(title));box.setToolTip(tr(tip));layout.addWidget(box);self.fault_boxes[kind]=box
        self.fault_button=self.button(tr("注入所选故障并复位场景"),self.apply_faults);layout.addWidget(self.fault_button)
        self.fault_button.setToolTip(tr("将勾选的故障注入当前场景并复位。机器人事先不知晓故障，执行到相应步骤时方才暴露。\n取消全部勾选后再次点击，恢复为无故障场景。"))
        self.fault_note=QLabel(tr("当前场景未注入故障。"));self.fault_note.setWordWrap(True);self.fault_note.setObjectName("subtitle");layout.addWidget(self.fault_note)

    #: How wide the template buttons may be together and still stand in a row on the narrowest panel.
    TEMPLATE_ROW_PX=256

    def fit_templates(self):
        """The template buttons in a row where their names fit across the page, else one above another."""
        across=sum(button.sizeHint().width() for button in self.template_buttons)
        self._template_row.setDirection(QBoxLayout.Direction.LeftToRight if across<=self.TEMPLATE_ROW_PX else QBoxLayout.Direction.TopToBottom)

    def fill_offers(self):
        """List what can be done in the scene as it stands. Read again only when something it depends on has changed."""
        c=self.controller;seen=c.snapshot();plugged=tuple(sorted(name for name,state in seen["sockets"].items() if state["latched"]));opened=tuple(sorted(name for name,state in seen["wings"].items() if state["latched"]))
        chosen=getattr(getattr(self,"canvas",None),"selected_anchor",None);standing=c.anchor_ids[c.support]
        key=(id(c),c.scene.id,len(c.scene.anchors),tuple(c.scene.route),tuple(c.tools.items()),tuple(c.object_held.items()),chosen,standing,plugged,opened,c.environment["floating_base"],i18n.current())
        if key==self._offer_key:return
        picked=self.offer_list.currentRow();self._offer_key=key;self.fit_templates();kept=self._offers[picked]["title"] if 0<=picked<len(self._offers) else None
        self._offers=offers(c.scene,c.tools,c.object_held,chosen,standing,c.environment["floating_base"],plugged,opened)
        self.offer_list.blockSignals(True);self.offer_list.clear()
        for item in self._offers:
            row=QListWidgetItem(tr(item["title"]));row.setToolTip(tr(item["tip"]));self.offer_list.addItem(row)
        self.offer_list.blockSignals(False)
        self.offer_list.setCurrentRow(next((i for i,item in enumerate(self._offers) if item["title"]==kept),-1))
        self.offer_chosen(self.offer_list.currentRow())
        anchor=c.scene.anchors[min(2,len(c.scene.anchors)-1)].name
        # The example is a sentence the parser reads, so it stays in Chinese.
        self.task_text.setPlaceholderText(tr("例：{example}",example=f"走到 {anchor}，然后观察 {c.scene.anchors[0].name}"))  # i18n: keep

    def offer_chosen(self,row):
        self.offer_note.setText(tr(self._offers[row]["tip"]) if 0<=row<len(self._offers) else tr("选中条目查看说明；双击或点击下方按钮执行。列表随场景、所选锚点及末端所持物品更新。"))
        self.skill_card.setText(self.card(self._offers[row]["task"]["steps"]) if 0<=row<len(self._offers) else tr("选中上方任一任务后，此处列出其步骤及每一步的前置条件、成功判据与失败处置。"))

    def card(self,steps):
        """The steps of a task as cards: for each, what has to be so before it starts, what counts as done, and what happens if it is not. And whether the first can start as things stand."""
        after={"retry":tr("重试该步骤"),"skip":tr("跳过该步骤并继续"),"stop":tr("停止")};lines=[]
        for number,step in enumerate(steps,1):
            made=make(step["skill"],step.get("params"));failure=step.get("on_failure")
            lines.append(f"{number}. {self.named(tr(made.describe()))}");lines.append(tr("　前置条件：{needs}",needs=tr(made.needs) if made.needs else tr("无")));lines.append(tr("　成功判据：{proves}",proves=tr(made.proves) if made.proves else tr("动作执行完毕")))
            if failure is None:action=tr("停止并报告原因")
            elif failure.get("steps"):
                action=tr({"retry":"先执行 {steps}，随后重试该步骤","skip":"先执行 {steps}，随后跳过该步骤并继续","stop":"先执行 {steps}，随后停止"}[failure.get("then","stop")],
                          steps=tr("、").join(self.named(tr(make_title(inner))) for inner in failure["steps"]))
            else:action=after[failure.get("then","stop")]
            lines.append(tr("　失败处置：重试 {retries} 次，仍失败则{action}",retries=step['retries'],action=action) if step.get("retries") else tr("　失败处置：{action}",action=action))
        try:
            make(steps[0]["skill"],steps[0].get("params")).ready(self.controller);lines.append(tr("当前状态满足第 1 步的前置条件。"))
        except Refused as why:lines.append(tr("当前状态不满足第 1 步的前置条件：{why}",why=tr(why)))
        return "\n".join(lines)

    def note_recovery(self,event):
        """Say over the view when a step has failed and what is done about it begins: why it failed, and what is tried in its place."""
        if event["kind"]=="skill_failed" and not event.get("recovery"):self._step_failure=[event["reason"],False]
        elif event["kind"]=="skill_started" and getattr(self,"_step_failure",None):
            # What is done about a failure is a list of steps of its own; the first skill of that list is what is named.
            self._step_failure[1]=self._step_failure[1] or bool(event.get("recovery"))
            if self._step_failure[1] and event["skill"]!="task":
                reason,step=self._step_failure[0],self.named(make_title(event));self._step_failure=None
                self.hud.notify(f"步骤未完成：{reason}。\n转入失败处置：{step}。",12);self.log(f"步骤未完成：{reason}。转入失败处置：{step}。".replace("\n",""))
            elif not self._step_failure[1]:self._step_failure=None

    def named(self,text):
        """A line that names things of the scene by their numbers, with what they are called on screen put in their place."""
        scene=self.controller.scene;called={station.id:station.name for station in scene.anchors}
        for kind in (scene.holders,scene.objects,scene.slots,scene.sockets,scene.wings,scene.inspections):called.update({item["id"]:item.get("name",item["id"]) for item in kind})
        return re.sub(r"(?<![0-9A-Za-z_])("+"|".join(re.escape(key) for key in sorted(called,key=len,reverse=True))+r")(?![0-9A-Za-z_])",lambda found:called[found.group(1)],text) if called else text

    def force_tick(self):
        """Note the force on the free end's work part, for the trace on the task page."""
        c=self.controller;force=c.backend.tool_force(c.free_end)
        self.force_trace.note(c.time,None if force is None else float(np.linalg.norm(force)))

    def run_offer(self):
        """Carry out the thing picked from the list."""
        try:
            row=self.offer_list.currentRow()
            if not 0<=row<len(self._offers):raise Refused(N_("请先在列表中选中一项任务"))
            self.start_task(Task(**self._offers[row]["task"]))
        except Exception as exc:self.error(exc)

    def show_steps(self):
        """Under the list: the steps of the task in hand or last carried out, and how far it has come."""
        task=self.runner.skill
        if not isinstance(task,Task) or self.runner.stage=="stopped":
            self.task_steps.hide();return
        # Gone through for rounds, the list shows the round in hand.
        ended={entry["step"]:entry["outcome"] for entry in task.outcomes if entry.get("cycle",0)==task.cycle};lines=[]
        for i,step in enumerate(task.steps):
            mark="✓" if ended.get(i)=="done" else tr("跳过") if ended.get(i)=="skipped" else "✗" if self.runner.stage=="failed" and i==task.index else "▶" if self.runner.active and i==task.index else "·"
            lines.append(f"{mark}  {self.named(tr(make_title(step)))}")
        head={"complete":tr("已完成"),"failed":tr("未完成：{failure}",failure=tr(str(self.runner.failure)))}.get(self.runner.stage,tr("待下一步（Enter 继续，Shift+Enter 单步）") if self.runner.waiting and not self.runner.paused else tr("执行中（Esc 停止，空格暂停）"))
        # A task made from a sentence typed in is called by that sentence, which is shown as it was typed.
        name=task.args.get('name');name=(name if task is self._sentence else tr(name)) if name else None;rounds=dict(cycle=task.cycle+1,repeat=task.repeat)
        if name:title=tr("{name}（第 {cycle}/{repeat} 轮）",name=name,**rounds) if task.repeat>1 else name
        else:title=tr("任务（第 {cycle}/{repeat} 轮）",**rounds) if task.repeat>1 else tr("任务")
        self.task_steps.setText(f"{title} —— {head}\n"+"\n".join(lines));self.task_steps.show()

    def run_template(self,name):
        """Carry out a template in the scene on show. Where it cannot be done here, open a scene where it can, and say so."""
        try:
            try:task=Task(**TEMPLATES[name](self.controller.scene))
            except Refused as why:
                if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
                title=next(title for key,title,_ in self.TEMPLATE_BUTTONS if key==name)
                if name not in self._suited:
                    # Looked for once: the first scene of the library in which the template can be made.
                    paths=[entry["path"] for group in catalog.scenes() for entry in group["entries"]]
                    self._suited[name]=next((path for path in paths if where_to([load_scene(path)],name) is not None),None)
                path=self._suited[name]
                if path is None:raise Refused(N_(f"当前场景无法执行“{title}”：{why}；场景库中亦无可执行该任务的场景")) from None
                index=self.scene_combo.findData(str(path))
                if index<0:
                    self.scene_combo.blockSignals(True);self.scene_combo.addItem(load_scene(path).name,str(path));self.scene_combo.blockSignals(False);index=self.scene_combo.count()-1
                self.scene_combo.setCurrentIndex(index)
                self.hud.notify(f"原场景无法执行“{title}”：{why}。\n已切换至场景“{self.controller.scene.name}”，请再次点击“{title}”。",12);return
            self.start_task(task)
        except Exception as exc:self.error(exc)

    def apply_faults(self):
        """Put the faults ticked into the scene and start it afresh. None ticked takes them out again."""
        try:
            if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
            scene=self.controller.scene;chosen=[kind for kind,box in self.fault_boxes.items() if box.isChecked()];faults=[];said=[]
            anchor=scene.anchor(self.canvas.selected_anchor)
            for kind in chosen:
                if kind=="anchor_failed":
                    if anchor.id==scene.start_anchor:raise Refused(N_("起始锚点为机器人当前支撑点，不可设为失效；请先选中其他锚点"))
                    faults.append({"kind":kind,"anchor":anchor.id});said.append(N_(f"{anchor.name} 失效"))
                elif kind=="wing_stuck":
                    if not scene.wings:raise Refused(N_("当前场景不含太阳翼"))
                    wing=scene.wings[0].get('name',scene.wings[0]['id'])
                    faults.append({"kind":kind,"wing":scene.wings[0]["id"],"at_deg":35.,"torque_nm":.6});said.append(N_(f"{wing} 展开至 35° 卡滞"))
                elif kind=="module_fault":
                    seated=[item for item in scene.objects if item.get("slot")]
                    if not seated:raise Refused(N_("当前场景不含位于槽位内的模块"))
                    module=seated[0].get('name',seated[0]['id'])
                    faults.append({"kind":kind,"object":seated[0]["id"]});said.append(N_(f"{module} 故障"))
                elif kind=="module_damage":
                    if not scene.inspections:raise Refused(N_("当前场景不含关键模块测点"))
                    for target in scene.inspections[:2]:
                        faults.append({"kind":"cell_damage","id":f"flaw_{target['id']}","point":target["point"],"normal":target["normal"]})
                    modules="、".join(t["name"] for t in scene.inspections[:2]);said.append(N_(f"{modules} 表面损伤"))
                else:
                    pose=anchor.pose;point=pose[:3,3]-ANCHOR_STAND_HEIGHT_M*pose[:3,2]+.15*pose[:3,0]
                    faults.append({"kind":kind,"point":point.tolist(),"normal":pose[:3,2].tolist()});said.append(N_(f"{anchor.name} 旁电池片损伤"))
            # Read afresh with the faults in it, so that they are checked and take effect as in a scene file.
            data=scene.to_dict();data["faults"]=faults;self.replace_scene(SceneSpec.from_dict(data),preserve_view=True)
            self.fault_note.setText(tr("已注入：{faults}。",faults=tr("；").join(tr(one) for one in said)) if said else tr("当前场景未注入故障。"))
            self.log("故障注入："+"；".join(said) if said else "故障注入：已清除");self.refresh()
        except Exception as exc:self.error(exc)

    def build_policy_controls(self,layout):
        """The controls for having a policy drive: which one, and the button that hands it the robot."""
        self.section(layout,tr("策略执行"))
        self.policy_box=QComboBox();self.policy_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon);self.policy_box.setMinimumContentsLength(12);layout.addWidget(self.policy_box)
        self.policy_box.setToolTip(tr("检查点取自 outputs/train/，选中后在训练环境中加载为策略服务。\n脚本替身非学习所得，已知目标位姿，仅用于链路验证。"))
        row=QHBoxLayout();self.policy_button=self.button(tr("由策略对接所选锚点"),self.start_policy,"primary");row.addWidget(self.policy_button)
        self.policy_refresh=self.button(tr("刷新列表"),self.list_policies);row.addWidget(self.policy_refresh);layout.addLayout(row)
        row=QHBoxLayout();row.addWidget(QLabel(tr("评测布置编号")));self.trial_seed=QSpinBox();self.trial_seed.setRange(0,99999);self.trial_seed.setValue(100);row.addWidget(self.trial_seed)
        self.trial_button=self.button(tr("载入评测布置"),self.stage_trial);row.addWidget(self.trial_button);layout.addLayout(row)
        self.policy_record=QCheckBox(tr("执行时同步录制"));layout.addWidget(self.policy_record);self._policy_recording=False
        self.policy_record.setToolTip(tr("自策略开始执行录制至对接完成或停止；对接成功记为成功，否则记为失败，人工接管区间在片段中标出。\n片段列于“数据”页的“窗口录制片段”，可回看、标注并用于训练。"))
        self.takeover_button=self.button(tr("人工接管"),self.toggle_takeover);layout.addWidget(self.takeover_button)
        self.takeover_button.setToolTip(tr("策略执行期间点击：策略暂停，改由鼠标、键盘或手柄操控；再次点击交还策略。\n接管区间在录制片段中标出。按住手柄 RT 等同接管，松开即交还。"))
        self.trial_button.setToolTip(tr("载入评测与自动示范所用的布置：仅含支撑锚点与一个目标锚点，\n目标的位置与朝向、起始姿态、光照、相机安装偏差均由编号决定。\n模型仅在此类布置上训练；其他场景的图像与训练分布不一致。\n载入后沿用窗口的“对接辅助”开关：启用时策略给出的目标同样向对接轴收敛。"))
        self.policy_info=QLabel(tr("选择策略并在场景中选定锚点后，点击“由策略对接所选锚点”。策略持续操控至对接完成、超时或被安全检查中止；每个动作均经安全检查。执行期间可按住手柄 RT 接管，按 Esc 停止。"));self.policy_info.setWordWrap(True);self.policy_info.setObjectName("subtitle");self.policy_info.setMinimumHeight(self.policy_info.fontMetrics().lineSpacing()*6+6);layout.addWidget(self.policy_info)
        # The server of the trained policy picked, the request waiting for it to load, and the skill a policy is driving through.
        self.policy_host=Host();self._policy_wait=None;self.policy_skill=None
        self.list_policies()

    def list_policies(self):
        """What there is to choose from: the trained checkpoints on disk, then the scripted stand-in."""
        chosen=self.policy_box.currentData();self.policy_box.clear()
        for found in checkpoints():self.policy_box.addItem(found["name"],{"checkpoint":str(found["path"])})
        self.policy_box.addItem(tr(self.STAND_IN),{"policy":"local:servo","privileged":True})
        index=self.policy_box.findData(chosen)
        if index>=0:self.policy_box.setCurrentIndex(index)

    def start_policy(self):
        """Hand the robot to the policy picked, to dock the free end to the anchor selected. A trained one is loaded first, which takes a while."""
        try:
            if self._busy or self.occupied or self._policy_wait:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
            picked=self.policy_box.currentData();anchor=self.canvas.selected_anchor;self.policy_skill=None
            if "checkpoint" in picked:
                address=self.policy_host.start(picked["checkpoint"])
                self._policy_wait={"params":{"policy":address,"anchor":anchor},"since":time.perf_counter(),"name":self.policy_box.currentText()}
                self.policy_info.setText(tr("正在加载模型：{name}",name=self.policy_box.currentText()));self.refresh()
            else:self.follow({"policy":picked["policy"],"anchor":anchor,"privileged":bool(picked.get("privileged"))},self.STAND_IN)
        except Exception as exc:self.error(exc)

    def toggle_takeover(self):
        """Take the robot over from the policy that drives it, or give it back."""
        c=self.controller
        if self.policy_skill is None or self.runner.skill is not self.policy_skill or not self.runner.active:return
        c.set_takeover(not c.takeover,"panel")
        if c.takeover:
            # Start from where the robot is, not from where the policy last sent it.
            self._live_pending=None;self.show_pose(c.physics.tcp(c.free_end))
        self.log("人工接管，策略已暂停" if c.takeover else "交还策略");self.refresh()

    def stage_trial(self):
        """Set the window out as the trial of a seed, as demonstrations are recorded in and policies are measured in: the one anchor to dock to where the seed puts it, the light and the camera mount as it varies them."""
        try:
            if self._busy or self.occupied or self._policy_wait:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
            seed=self.trial_seed.value();c,view,target,_,_=prepare(seed,ROOT/"outputs"/"policy_entry"/".stage"/f"{seed}");view.close()
            c.config.vmax=self.controller.config.vmax;c.assist_on=self.controller.assist_on
            self.leave_review();self._history.clear();self._held=False;self.episode=None;self.policy_skill=None
            self.install(c);self.canvas.selected_anchor=target
            self.policy_info.setText(tr("已载入 {seed} 号评测布置，目标锚点为 {name}。",seed=seed,name=c.scene.anchor(target).name));self.log(f"评测布置：种子 {seed}");self.refresh()
        except Exception as exc:self.error(exc)

    def follow(self,params,name):
        try:
            if self.controller.phase=="JOGGING":self.controller.submit(Stop("panel","切换策略执行"));self.controller.submit(Resume("panel")).require()  # i18n: keep
            self.controller.require_idle()
            self._live_pending=None;self.object_mode.setCurrentIndex(0)
            skill=make("follow_policy",params);self.runner=Runner(self.controller,skill);self.runner.start();self.policy_skill=skill
            if self.policy_record.isChecked() and self.recorder is None and self.episode is None:
                self.start_record(operator=skill.source);self._policy_recording=True
            self.log(f"策略执行：{name} → {self.controller.scene.anchor(params['anchor']).name}")
            self.advance_route();self.refresh()
        except Exception as exc:self.error(exc)

    def policy_tick(self):
        """Start the policy once its model has loaded, and say how it is doing while it drives."""
        waiting=self._policy_wait
        if waiting:
            try:
                if self.policy_host.ready():
                    self._policy_wait=None;self.follow(waiting["params"],waiting["name"])
                elif time.perf_counter()-waiting["since"]>PATIENCE_S:
                    self.policy_host.stop();raise Refused(N_(f"模型未在 {PATIENCE_S:.0f} 秒内完成加载"))
            except Exception as exc:
                self._policy_wait=None;self.policy_info.setText(tr("模型加载失败"));self.error(exc);self.refresh()
            return
        skill=self.policy_skill
        driving=skill is not None and self.runner.skill is skill and self.runner.active
        if self._policy_recording and not driving:
            # What was recorded of the policy ends with its run, and says whether it docked.
            self._policy_recording=False
            if self.recorder is not None:self.end_record(outcome="success" if skill is not None and self.runner.skill is skill and self.runner.stage=="complete" else "failure")
        # A takeover made from the panel ends with the run it was made in.
        if not driving and self.controller.takeover and self.controller.takeover_source=="panel":self.controller.set_takeover(False,"panel")
        if self.takeover_button.isEnabled()!=driving:self.takeover_button.setEnabled(driving)
        label=tr("交还策略") if driving and self.controller.takeover else tr("人工接管")
        if self.takeover_button.text()!=label:self.takeover_button.setText(label)
        if skill is None or self.runner.skill is not skill:
            self.canvas.intent=None;return
        report=skill.report;took=report["latency_s"];c=self.controller;active=self.runner.active
        # What it has in mind is drawn over the scene while it drives, and taken away when it stops.
        self.canvas.intent=skill.intended if active and not c.takeover else None
        anchor=skill.args["anchor"];name=c.scene.anchor(anchor).name;ahead=len(skill.intended["points"])-1
        if c.takeover:first=tr("人工接管中，策略已暂停。点击“交还策略”或松开手柄 RT 后恢复执行。")
        elif active:
            status=c.docking_status(anchor)
            first=tr("策略正在对接 {name}：位置偏差 {position:.0f} mm，姿态偏差 {orientation:.0f}°。",name=name,position=status['position_error_m']*1000,orientation=np.rad2deg(status['orientation_error_rad']))
            first+="\n"+(tr("本批动作 {chunk} 个，剩余 {ahead} 个，执行完毕后请求锁紧。画面中的橙色圆点为待执行动作对应的活动端位置。",chunk=report['chunk'],ahead=max(ahead,0)) if skill.intended["clamp"]
                         else tr("本批动作 {chunk} 个，剩余 {ahead} 个。画面中的橙色圆点为待执行动作对应的活动端位置。",chunk=report['chunk'],ahead=max(ahead,0)))
        elif self.runner.failure is None:first=tr("策略已完成对接 {name} 并交接支撑。",name=name)
        else:reason=str(self.runner.failure).split("：")[0];first=tr("策略已停止：{reason}。",reason=tr(reason))
        latency=tr("，平均响应 {ms:.0f} ms",ms=1000*sum(took)/len(took)) if took else ""
        takeover=tr("；人工接管 {seconds:.0f} s",seconds=report['takeover_s']) if report["takeover_s"] else ""
        counts=tr("已执行动作 {actions} 个，被安全检查拒绝 {refused} 个；策略查询 {queries} 次{latency}{takeover}。",actions=report['actions'],refused=report['refused'],queries=report['queries'],latency=latency,takeover=takeover)
        self.policy_info.setText(first+"\n"+counts)

    def open_task(self):
        from PySide6.QtWidgets import QFileDialog
        path,_=QFileDialog.getOpenFileName(self,tr("打开任务文件"),str(ROOT/"tasks"),tr("任务 (*.json)"))
        if not path:return
        try:self.start_task(load_task(path))
        except Exception as exc:self.error(exc)

    def toggle_prop(self):
        try:
            if self.controller.prop_held:self.controller.submit(PutDown("panel")).require()
            else:
                if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
                self.runner.stop();self._live_pending=None;self.object_mode.setCurrentIndex(0)
                self.runner=RouteRunner(self.controller,loop=False,grasp_only=True);self.runner.start();self.advance_route()
            self.refresh()
        except Exception as exc:self.error(exc)

    def start_route(self):
        if self._busy:return
        if self.runner.active:
            if self.runner.waiting and not self.runner.paused:
                self.runner.resume();self.clear_keyboard();self._accumulator=0;self._last_wall=time.perf_counter()
                self.advance_route();self.refresh()
            return
        recording=self.recorder is not None
        self.reset_scene();self.object_mode.setCurrentIndex(0)
        try:
            self.runner=RouteRunner(self.controller,loop=self.loop_box.isChecked());self.runner.start()
            if recording:self.start_record()
            self.advance_route()
        except Exception as exc:self.error(exc)

    def step_route(self):
        if not self.runner.active:
            self.start_route()
            if not self.runner.active:return
        self.runner.step();self.clear_keyboard();self._accumulator=0;self._last_wall=time.perf_counter()
        self.advance_route();self.refresh()

    def advance_route(self):
        if self.runner.needs_plan and not self._busy:
            job=self.runner.request()
            if job:
                self.canvas.selected_anchor=self.controller.selected_anchor_id;self.show_pose(self.controller.target);self.start_plan(route=True)
            elif self.runner.stage=='transfer' and self.runner.job and self.runner.job['kind']=='handoff_existing':
                self.plan_info.setText(tr('活动端已在目标锚点，直接验证交接\n跳过退出与重新插入；未启动逆解和路径规划。'))
                self.planning_metrics.setText(tr('本段已到位：直接验证支撑交接\n逆解 0 次 · 优化 0 次 · 路径规划 0 次'))
                self.log('返程复用已到位末端：直接验证支撑交接')
