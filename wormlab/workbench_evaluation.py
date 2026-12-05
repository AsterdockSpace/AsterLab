"""Measuring how well the robot does, the same way every time.

Two measures, each a tool run from here: the benchmark, a fixed set of
spacecraft, tasks and faults carried out with nobody at the controls; and the
trial of a policy on settings it has not seen, with the planner beside it on
the same ones. What is measured, and the kinds of trial, are laid down in
``benchmark`` and ``evaluation`` and are not chosen here. The trained models
there are to try are listed from where training leaves them.
"""
from __future__ import annotations

import json
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QCheckBox,QComboBox,QHBoxLayout,QLabel,QSpinBox,QTreeWidget,QTreeWidgetItem

from . import evaluation
from .benchmark import CASES
from .config import ROOT
from .i18n import N_,tr
from .intent import Refused
from .serving import PATIENCE_S,TRAINING,checkpoints

#: The cases of the benchmark by what they begin with, as the page words them.
GROUPS=((None,N_("全部用例")),("walk",N_("行走")),("patrol",N_("巡检")),("replace_module",N_("模块更换")),("deploy",N_("太阳翼辅助展开")))
REPORTS=ROOT/"outputs"


class Evaluating:
    """The measuring part of the window. It is mixed into the window and uses its tool buttons and the policies it has listed."""

    def build_evaluation_page(self,layout):
        self.section(layout,tr("评测基准"))
        said=QLabel(tr("共 {count} 个用例：在占位卫星资产上部署机器人，注入用例指定的故障，按任务模板无人值守执行。结束时卫星须处于静止方为通过；其中一个用例的预期结果为停止并报告原因。",count=len(CASES)))
        said.setWordWrap(True);said.setObjectName("subtitle");layout.addWidget(said)
        self.bench_box=QComboBox()
        for prefix,words in GROUPS:self.bench_box.addItem(tr("{group}（{count} 个）",group=tr(words),count=sum(prefix is None or case[0].startswith(prefix) for case in CASES)),prefix)
        layout.addWidget(self.bench_box)
        self.tool_controls(layout,"benchmark",N_("运行评测基准"),self.start_benchmark,N_("在独立进程中运行，三个用例并行；全部用例约需十余分钟。报告输出至 outputs/benchmark/report.md。"))
        self.bench_tree=QTreeWidget();self.bench_tree.setHeaderLabels([tr("用例"),tr("结果"),tr("仿真用时"),tr("执行内容")]);self.bench_tree.setRootIsDecorated(False);self.bench_tree.setMinimumHeight(150)
        self.bench_tree.setColumnWidth(0,150);self.bench_tree.setColumnWidth(1,44);self.bench_tree.setColumnWidth(2,60);layout.addWidget(self.bench_tree)
        self.bench_note=QLabel();self.bench_note.setWordWrap(True);self.bench_note.setObjectName("subtitle");layout.addWidget(self.bench_note)

        self.section(layout,tr("策略评测"))
        said=QLabel(tr("在策略未见过的布置上执行“对接指定锚点”任务，并由规划器在相同布置上执行以作对照。每次尝试记录：是否成功、请求锁紧时相对对接位姿的偏差、用时、被安全检查拒绝的动作数、人工接管次数、策略响应延迟。"))
        said.setWordWrap(True);said.setObjectName("subtitle");layout.addWidget(said)
        self.eval_policy=QComboBox();self.eval_policy.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon);self.eval_policy.setMinimumContentsLength(12);self.eval_policy.setToolTip(tr("模型取自 outputs/train/，评测前在训练环境中加载。\n脚本替身非学习所得，已知目标位姿，仅用于链路验证。"));layout.addWidget(self.eval_policy)
        self.eval_category=QComboBox()
        for key,told in evaluation.CATEGORIES.items():self.eval_category.addItem(tr(told["about"]),key)
        self.eval_category.setToolTip(tr("测试类别。类别预先确定，不随模型结果调整。"));layout.addWidget(self.eval_category)
        row=QHBoxLayout();self.eval_first=QSpinBox();self.eval_first.setRange(0,99999);self.eval_first.setValue(100);self.eval_first.setPrefix(tr("起始布置 "));self.eval_first.setSuffix(tr(" 号"));row.addWidget(self.eval_first)
        self.eval_count=QSpinBox();self.eval_count.setRange(1,200);self.eval_count.setValue(4);self.eval_count.setPrefix(tr("数量 "));self.eval_count.setSuffix(tr(" 个"));row.addWidget(self.eval_count);layout.addLayout(row)
        self.eval_first.setToolTip(tr("布置由编号决定。自动示范默认自 0 号起录制，评测应使用训练未使用的编号。"))
        self.eval_assist=QCheckBox(tr("执行时启用对接辅助"));self.eval_assist.setToolTip(tr("启用对接辅助时，结果包含辅助的作用，不可视为策略独立完成。"));layout.addWidget(self.eval_assist)
        self.eval_record=QCheckBox(tr("录制策略的每次尝试"));self.eval_record.setToolTip(tr("片段存入片段库 rollouts，可回看、标注并用于训练。"));layout.addWidget(self.eval_record)
        self.tool_controls(layout,"evaluation",N_("开始评测"),self.start_evaluation,N_("在独立进程中运行。报告输出至 outputs/evaluation/。"))
        self.eval_tree=QTreeWidget();self.eval_tree.setHeaderLabels([tr("执行方"),tr("布置"),tr("结果"),tr("用时"),tr("对接偏差"),tr("拒绝数")]);self.eval_tree.setRootIsDecorated(False);self.eval_tree.setMinimumHeight(150)
        for column,width in enumerate((92,40,40,48,74)):self.eval_tree.setColumnWidth(column,width)
        layout.addWidget(self.eval_tree)
        self.eval_note=QLabel();self.eval_note.setWordWrap(True);self.eval_note.setObjectName("subtitle");layout.addWidget(self.eval_note)

        self.section(layout,tr("已训练模型"))
        self.model_tree=QTreeWidget();self.model_tree.setHeaderLabels([tr("训练批次"),tr("模型类型"),tr("训练步数")]);self.model_tree.setRootIsDecorated(False);self.model_tree.setMaximumHeight(120)
        self.model_tree.setColumnWidth(0,170);self.model_tree.setColumnWidth(1,60);layout.addWidget(self.model_tree)
        self.model_note=QLabel();self.model_note.setWordWrap(True);self.model_note.setObjectName("subtitle");self.model_note.setTextInteractionFlags(self.model_note.textInteractionFlags()|self.model_note.textInteractionFlags().TextSelectableByMouse);layout.addWidget(self.model_note)
        self.model_reload=self.button(tr("重新读取模型列表"),self.fill_models);layout.addWidget(self.model_reload)
        layout.addStretch();self._eval_wait=None;self._eval_timer=QTimer(self);self._eval_timer.setInterval(500);self._eval_timer.timeout.connect(self._eval_ready)
        self.fill_models();self.show_benchmark();self.show_evaluation()

    def fill_models(self):
        """List the trained models, and offer them, the stand-in and the planner alone to the trial."""
        found=checkpoints();self.model_tree.clear();chosen=self.eval_policy.currentData();self.eval_policy.clear()
        for model in found:
            self.model_tree.addTopLevelItem(QTreeWidgetItem([model["run"],model["kind"],"-" if model["steps"] is None else str(model["steps"])]))
            self.eval_policy.addItem(model["name"],{"checkpoint":str(model["path"])})
        self.eval_policy.addItem(tr("脚本替身（非模型，已知目标位姿，仅用于链路验证）"),{"policy":"local:servo","privileged":True})
        self.eval_policy.addItem(tr("仅规划器（无策略）"),{})
        index=self.eval_policy.findData(chosen)
        if index>=0:self.eval_policy.setCurrentIndex(index)
        self.model_note.setText(tr("{listed}训练不在本窗口内进行，使用独立环境 .venv-train（PyTorch 与 LeRobot），{installed}\n步骤：在“数据”页导出数据集；在终端使用 .venv-train/bin/lerobot-train 训练，输出目录设为 outputs/train/<名称>，完整命令见 docs/2.0接口规范.md（检索 lerobot-train）；训练完成后点击下方按钮，新模型即列于此处与“策略”页。",
                                   listed=tr("共 {count} 个检查点，取自 outputs/train/。",count=len(found)) if found else tr("outputs/train/ 下暂无已训练模型。"),
                                   installed=tr("本机已安装。") if TRAINING.is_file() else tr("本机尚未安装，安装方法见 requirements-train.txt。")))

    def start_benchmark(self):
        only=self.bench_box.currentData();self.bench_tree.clear();self.bench_note.setText("")

        def done(ok,lines):
            self.show_benchmark();return None if not self.bench_tree.topLevelItemCount() else tr("运行完成。") if ok else tr("运行完成，部分用例未按预期结束，详见下表。") if any("符合预期" in line for line in lines) else None
        self.run_tool("benchmark","run_benchmark.py",["--only",only] if only else [],done)

    def show_benchmark(self):
        """Show the report the benchmark last wrote."""
        self.bench_tree.clear();file=REPORTS/"benchmark"/"report.json"
        if not file.is_file():
            self.bench_note.setText(tr("尚未运行。"));return
        report=json.loads(file.read_text(encoding="utf-8"));rows=report["cases"]
        for row in rows:
            did=tr("、").join(row.get("steps") or [])+("" if row.get("success") else tr("；停下：{failure}",failure=tr(str(row.get("failure")))[:60]))+(tr("；恢复 {retries} 次",retries=row['retries']) if row.get("retries") else "")+("" if row.get("at_rest",True) else tr("；结束时卫星未静止"))
            item=QTreeWidgetItem([row["case"],tr("通过") if row["passed"] else tr("未过"),f"{row.get('sim_seconds',0):.0f} s",did]);item.setToolTip(0,row["case"]);item.setToolTip(3,did);self.bench_tree.addTopLevelItem(item)
        self.bench_note.setText(tr("上次运行 {count} 个用例，{passed} 个符合预期（{when}）。报告列出 {placeholders} 项占位数据，结果仅用于对比与回归。",
                                   count=len(rows),passed=sum(row['passed'] for row in rows),when=time.strftime('%m-%d %H:%M',time.localtime(file.stat().st_mtime)),placeholders=len(report.get('placeholders') or [])))

    def start_evaluation(self):
        picked=self.eval_policy.currentData() or {}
        if "checkpoint" in picked:
            # A trained model has to be stood up before it can be asked. The one the policy page stood up is the same one.
            address=self.policy_host.start(picked["checkpoint"]);self._eval_wait={"address":address,"since":time.perf_counter()}
            self._tools["evaluation"]["note"].setText(tr("正在加载模型，请稍候…"));self._tools["evaluation"]["button"].setEnabled(False);self._eval_timer.start();return
        self._evaluate(picked.get("policy"),bool(picked.get("privileged")))

    def _eval_ready(self):
        """A model being stood up for a trial: start the trial once it answers, give up when it takes too long."""
        wait=self._eval_wait
        try:
            if wait is None:self._eval_timer.stop();return
            if self.policy_host.ready():
                self._eval_wait=None;self._eval_timer.stop();self._evaluate(wait["address"],False)
            elif time.perf_counter()-wait["since"]>PATIENCE_S:raise Refused(N_(f"模型未在 {PATIENCE_S:.0f} 秒内完成加载"))
        except Exception as exc:
            self._eval_wait=None;self._eval_timer.stop();self._tools["evaluation"]["note"].setText(tr(str(exc)));self.refresh_tools();self.error(exc)

    def _evaluate(self,policy,privileged):
        first=self.eval_first.value();args=["--seeds",f"{first}-{first+self.eval_count.value()-1}","--category",self.eval_category.currentData()]
        if policy:args+=["--policy",policy]
        if privileged:args.append("--privileged")
        if self.eval_assist.isChecked() and policy:args.append("--assist")
        if self.eval_record.isChecked() and policy:args+=["--record","outputs/episodes/rollouts"]
        started=time.time();self.eval_tree.clear();self.eval_note.setText("")

        def done(ok,lines):
            self.show_evaluation(since=started)
            if self.eval_record.isChecked() and policy and hasattr(self,"fill_shelves"):self.fill_shelves()
            return tr("评测完成，结果见下表。") if ok and self.eval_tree.topLevelItemCount() else None
        self.run_tool("evaluation","evaluate_policy.py",args,done)

    def show_evaluation(self,since=0.):
        """Show the newest report of a trial, if there is one written since the time given."""
        self.eval_tree.clear();folder=REPORTS/"evaluation"
        files=sorted((file for file in folder.glob("policy_*.json") if file.stat().st_mtime>=since-1),key=lambda file:file.stat().st_mtime) if folder.is_dir() else []
        if not files:
            self.eval_note.setText(tr("尚未评测。") if not since else tr("本次评测未生成报告。"));return
        report=json.loads(files[-1].read_text(encoding="utf-8"))
        for row in report["attempts"]+report.get("baseline_attempts",[]):
            who=tr("规划器") if row["driver"]==evaluation.PLANNER else row["driver"].removeprefix("policy:")
            off="-" if row["position_error_mm"] is None else f"{row['position_error_mm']:.1f} mm / {row['orientation_error_deg']:.1f}°"
            item=QTreeWidgetItem([who,str(row["seed"]),tr("成功") if row["success"] else tr("失败"),f"{row['sim_seconds']:.0f} s",off,str(row["refused"])])
            if not row["success"]:item.setToolTip(2,tr(str(row.get("failure"))))
            self.eval_tree.addTopLevelItem(item)

        def line(who,told):
            late="" if not told.get("latency_ms") else tr("，平均响应延迟 {latency:.0f} ms",latency=told['latency_ms']['mean'])
            return (tr("{who}：{succeeded} / {attempts} 成功",who=who,succeeded=told['succeeded'],attempts=told['attempts'])+(tr("，成功时平均 {seconds:.0f} s",seconds=told['mean_sim_seconds_when_succeeded']) if told["succeeded"] else "")
                    +tr("，被拒绝动作 {refused} 个，人工接管 {takeovers} 次{late}。",refused=told['refused'],takeovers=told['takeovers'],late=late))
        policy=report["policy"];alone=policy==evaluation.PLANNER
        self.eval_note.setText(tr("{category}，布置 {first}–{last} 号（{when}）。",category=tr(report['category']['about']),first=report['seeds'][0],last=report['seeds'][-1],when=time.strftime('%m-%d %H:%M',time.localtime(files[-1].stat().st_mtime)))+"\n"
                               +line(tr("规划器") if alone else tr("策略 {policy}",policy=str(policy).removeprefix("local:")),report["summary"])+("" if not report.get("baseline") else "\n"+line(tr("规划器对照"),report["baseline"]))
                               +("\n"+tr("执行时启用了对接辅助，结果包含辅助的作用。") if report.get("assist") else "")+("\n"+tr("该策略已知目标位姿，并非依据图像执行。") if report.get("privileged") else ""))
