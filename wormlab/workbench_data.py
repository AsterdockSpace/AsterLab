"""From recordings to something a model can be trained on.

What is recorded is kept as episodes in folders under ``outputs/episodes``.
This page has the planner demonstrate a task many times over, lists what a
folder holds, lets an episode be looked at again or set aside, divides the
rest into parts for training, validation and testing, and writes them out in
the form the training framework reads. Each of these is what ``library`` and
the tools ``generate_demos``, ``dataset`` and ``export_lerobot`` do; the page
only asks for them.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox,QHBoxLayout,QLabel,QLineEdit,QSpinBox,QTreeWidget,QTreeWidgetItem

from . import library
from .config import ROOT
from .i18n import N_,tr
from .intent import Refused
from .serving import TRAINING

EPISODES=ROOT/"outputs"/"episodes"
#: The ways a set is divided, as the page words them.
DIVIDING=(("episode",N_("按片段随机划分")),("target",N_("按目标位置划分（测试集位置不出现在训练集）")),("scene",N_("按场景划分（测试集场景不出现在训练集）")))
OUTCOMES={"success":N_("成功"),"failure":N_("失败"),"unlabelled":N_("未判定"),None:N_("未判定")}


def shelves():
    """The folders of episodes there are, each with what it is called: what was recorded in the window, which lies in ``outputs/episodes`` itself, and every folder under it that holds at least one episode."""
    if not EPISODES.is_dir():return []
    own=[(EPISODES,tr("窗口录制片段"))] if next(EPISODES.glob("*/observations.jsonl"),None) is not None else []
    return own+[(folder,folder.name) for folder in sorted(EPISODES.iterdir()) if folder.is_dir() and not (folder/"observations.jsonl").is_file() and next(folder.rglob("observations.jsonl"),None) is not None]


class DataKeeping:
    """The data part of the window. It is mixed into the window and uses its tool buttons and its way of looking at an episode again."""

    def build_data_page(self,layout):
        self.section(layout,tr("规划器自动示范"))
        said=QLabel(tr("规划器在随机化布置中重复执行同一任务（A 端支撑，B 端对接指定锚点），每次录为一条片段。随机化项：锚点位置、起始姿态、光照、相机安装偏差。\n数据由规划器生成，用于预训练与数据工具验证，不代表人工示范。"))
        said.setWordWrap(True);said.setObjectName("subtitle");layout.addWidget(said)
        row=QHBoxLayout();self.demo_count=QSpinBox();self.demo_count.setRange(1,500);self.demo_count.setValue(4);self.demo_count.setPrefix(tr("数量 "));self.demo_count.setSuffix(tr(" 条"));row.addWidget(self.demo_count)
        self.demo_seed=QSpinBox();self.demo_seed.setRange(0,99999);self.demo_seed.setPrefix(tr("起始编号 "));self.demo_seed.setSuffix(tr(" 号"));row.addWidget(self.demo_seed);layout.addLayout(row)
        self.demo_seed.setToolTip(tr("每条示范的布置由其编号决定，同一编号对应同一布置。重复录制已有编号将覆盖原片段。"))
        self.demo_support=QComboBox();self.demo_support.addItem(tr("A 端支撑，B 端对接"),"A");self.demo_support.addItem(tr("B 端支撑，A 端对接"),"B");layout.addWidget(self.demo_support)
        self.tool_controls(layout,"demos",N_("开始自动示范"),self.start_demos,N_("在独立进程中录制，窗口可正常使用。片段存入片段库 dock_demos；起始编号默认接续已有片段。"))

        self.section(layout,tr("片段库"))
        self.shelf_box=QComboBox();self.shelf_box.setToolTip(tr("outputs/episodes 下的每个文件夹为一个片段库。"));self.shelf_box.currentIndexChanged.connect(lambda *_:self.fill_episodes());layout.addWidget(self.shelf_box)
        self.episode_tree=QTreeWidget();self.episode_tree.setHeaderLabels([tr("片段"),tr("结果"),tr("样本"),tr("操作者")]);self.episode_tree.setRootIsDecorated(False);self.episode_tree.setMinimumHeight(170)
        self.episode_tree.setColumnWidth(0,150);self.episode_tree.setColumnWidth(1,48);self.episode_tree.setColumnWidth(2,44)
        self.episode_tree.itemDoubleClicked.connect(lambda *_:self.review_listed());layout.addWidget(self.episode_tree)
        self.shelf_note=QLabel();self.shelf_note.setWordWrap(True);self.shelf_note.setObjectName("subtitle");layout.addWidget(self.shelf_note)
        row=QHBoxLayout();self.shelf_reload=self.button(tr("重建索引"),lambda:self.fill_episodes(count=True));row.addWidget(self.shelf_reload)
        self.shelf_reload.setToolTip(tr("逐条读取该片段库中的片段并重写索引 index.json。片段较多时需数秒。"))
        self.episode_review=self.button(tr("回看所选片段"),self.review_listed);row.addWidget(self.episode_review);layout.addLayout(row)
        self.episode_discard=self.button(tr("弃用 / 恢复所选片段"),self.discard_listed);layout.addWidget(self.episode_discard)
        self.episode_discard.setToolTip(tr("弃用的片段不纳入数据集。片段本身不删除、不修改，仅在其 labels.json 中记录；再次点击可恢复。"))

        self.section(layout,tr("构建数据集"))
        row=QHBoxLayout();self.set_name=QLineEdit("dock");self.set_name.setPlaceholderText(tr("名称"));row.addWidget(self.set_name,2)
        self.set_version=QLineEdit("0.1");self.set_version.setPlaceholderText(tr("版本"));row.addWidget(self.set_version,1);layout.addLayout(row)
        self.set_by=QComboBox()
        for key,words in DIVIDING:self.set_by.addItem(tr(words),key)
        layout.addWidget(self.set_by)
        self.set_button=self.button(tr("划分并生成数据集清单"),self.build_set,"primary");layout.addWidget(self.set_button)
        self.set_button.setToolTip(tr("选取该片段库中结果为成功且未弃用的片段，按 8 : 1 : 1 划分为训练、验证、测试三部分。片段整条归入其中一部分，不拆分。\n内容变更时须更换版本号：同一名称与版本仅对应一份内容。"))
        self.set_note=QLabel();self.set_note.setWordWrap(True);self.set_note.setObjectName("subtitle");layout.addWidget(self.set_note)

        self.section(layout,tr("导出训练数据"))
        self.manifest_box=QComboBox();self.manifest_box.setToolTip(tr("上方生成的数据集清单。"));layout.addWidget(self.manifest_box)
        self.tool_controls(layout,"export",N_("导出为 LeRobot 数据集"),self.start_export,N_("使用训练环境 .venv-train 中的 LeRobot 写出并回读校验，输出至 outputs/lerobot/。"))
        layout.addStretch();self.fill_shelves();self.demo_seed.setValue(self._next_demo())

    #: The folder of episodes the planner's demonstrations go into.
    DEMO_SHELF="dock_demos"

    def _next_demo(self):
        """The first setting not yet demonstrated: one past the highest number recorded."""
        taken=[int(folder.name.rsplit("_",1)[-1]) for folder in (EPISODES/self.DEMO_SHELF).glob("*_[0-9]*") if folder.name.rsplit("_",1)[-1].isdigit()]
        return max(taken,default=-1)+1

    def build_record_controls(self,layout):
        """On the recording page: who is driving, and ending a recording with whether it was done. Only a recording said to have been done goes into a dataset."""
        self.record_operator=QLineEdit();self.record_operator.setPlaceholderText(tr("操作者（可选，写入片段元数据）"));layout.addWidget(self.record_operator)
        row=QHBoxLayout();self.record_done=self.button(tr("结束并标记为成功"),lambda:self.end_record(outcome="success"));row.addWidget(self.record_done)
        self.record_failed=self.button(tr("结束并标记为失败"),lambda:self.end_record(outcome="failure"));row.addWidget(self.record_failed);layout.addLayout(row)
        for button in (self.record_done,self.record_failed):button.setToolTip(tr("结束录制并在片段中记录结果。仅标记为成功的片段可纳入数据集；使用上方按钮结束时，结果记为未判定。\n片段列于“数据”页的“窗口录制片段”。"))

    def fill_shelves(self,keep=None):
        """List the folders of episodes, keeping the one shown if it is still there."""
        keep=keep or self.shelf_box.currentData();self.shelf_box.blockSignals(True);self.shelf_box.clear()
        for folder,called in shelves():self.shelf_box.addItem(called,str(folder))
        index=self.shelf_box.findData(keep);self.shelf_box.setCurrentIndex(max(index,0) if self.shelf_box.count() else -1);self.shelf_box.blockSignals(False)
        self.fill_episodes()

    def _listed(self,count=False):
        """The episodes of the folder shown: from its list if it has one, counted afresh if not or if asked."""
        folder=self.shelf_box.currentData()
        if folder is None:return None,[]
        folder=Path(folder);listing=folder/"index.json"
        # What the window recorded lies beside the other folders, not in one of its own: only the episodes directly in it are its.
        if folder==EPISODES:return folder,[library.describe(file.parent,folder) for file in sorted(folder.glob("*/observations.jsonl")) if (file.parent/"metadata.json").is_file()]
        if count or not listing.is_file():return folder,library.index(folder)
        return folder,json.loads(listing.read_text(encoding="utf-8"))["episodes"]

    def fill_episodes(self,count=False):
        self.episode_tree.clear();self.manifest_box.clear()
        try:folder,entries=self._listed(count)
        except Exception as exc:
            self.shelf_note.setText(tr("片段库读取失败：{exc}",exc=tr(str(exc))));return
        if folder is None:
            self.shelf_note.setText(tr("暂无片段。请在“录制”页录制，或使用上方按钮进行自动示范。"));return
        for entry in entries:
            item=QTreeWidgetItem([Path(entry["episode"]).name,tr("弃用") if entry["discarded"] else tr(OUTCOMES.get(entry["outcome"],str(entry["outcome"]))),str(entry["samples"]),str(entry["operator"] or "")])
            item.setData(0,Qt.ItemDataRole.UserRole,str(folder/entry["episode"]));item.setToolTip(0,str(entry["task"] or ""));self.episode_tree.addTopLevelItem(item)
        told=library.summarise(entries);usable=len(library.select(entries,outcome="success")) if entries else 0
        counts=dict(episodes=told['episodes'],samples=told['samples'],minutes=told['hours']*60,usable=usable,discarded=told['discarded'],takeover=told['takeover_samples'])
        self.shelf_note.setText(tr("共 {episodes} 条、{samples} 个样本，时长 {minutes:.1f} 分钟；可用（成功且未弃用）{usable} 条，弃用 {discarded} 条。人工接管样本 {takeover} 个。",**counts) if told["takeover_samples"]
                                else tr("共 {episodes} 条、{samples} 个样本，时长 {minutes:.1f} 分钟；可用（成功且未弃用）{usable} 条，弃用 {discarded} 条。",**counts))
        for manifest in sorted((folder/"datasets").glob("*.json")) if (folder/"datasets").is_dir() else []:self.manifest_box.addItem(manifest.stem,str(manifest))
        self.manifest_box.setCurrentIndex(self.manifest_box.count()-1)

    def _picked_episode(self):
        item=self.episode_tree.currentItem()
        if item is None:raise Refused(N_("请先在片段库中选中一条片段"))
        return Path(item.data(0,Qt.ItemDataRole.UserRole))

    def review_listed(self):
        """Look at the episode picked again, on the page where recordings are looked at."""
        try:
            path=self._picked_episode()
            if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
            self.open_episode(path)
            if self.episode is not None:self.hud.select_tab(self.RECORD_PAGE)
        except Exception as exc:self.error(exc)

    def discard_listed(self):
        try:
            path=self._picked_episode();name=path.name;now=library.labels(path)["discarded"]
            library.label(path,discard=not now,reason=None if now else "于窗口中弃用");self.fill_episodes(count=True)  # i18n: keep
            found=self.episode_tree.findItems(name,Qt.MatchFlag.MatchExactly,0)
            if found:self.episode_tree.setCurrentItem(found[0])
            self.log(f"恢复片段：{name}" if now else f"弃用片段：{name}")
        except Exception as exc:self.error(exc)

    def start_demos(self):
        count=self.demo_count.value();args=["--count",count,"--first-seed",self.demo_seed.value(),"--out",f"outputs/episodes/{self.DEMO_SHELF}"]
        if self.demo_support.currentData()=="B":args+=["--support","B"]

        def done(ok,lines):
            recorded=sum("样本" in line and "种子" in line for line in lines);docked=sum("对接成功" in line for line in lines)
            self.fill_shelves(str(EPISODES/self.DEMO_SHELF));self.demo_seed.setValue(self._next_demo())
            told=dict(recorded=recorded,docked=docked,shelf=self.DEMO_SHELF)
            return tr("已录制 {recorded} 条，其中对接成功 {docked} 条，存入片段库 {shelf}。",**told) if ok else tr("已录制 {recorded} 条，其中对接成功 {docked} 条，存入片段库 {shelf}。（已中途停止）",**told)
        self.run_tool("demos","generate_demos.py",args,done)

    def build_set(self):
        """Divide the usable episodes of the folder shown into three parts and write the set down."""
        try:
            folder,entries=self._listed(count=True);name=self.set_name.text().strip();version=self.set_version.text().strip()
            if folder is None:raise Refused(N_("暂无片段库"))
            if not name or not version or any(mark in name+version for mark in "/\\ "):raise Refused(N_("请填写数据集名称与版本，不得包含空格与斜杠"))
            chosen=library.select(entries,outcome="success") if entries else []
            if len(chosen)<3:raise Refused(N_(f"可用片段仅 {len(chosen)} 条，不足以划分为三部分；请先增加录制数量"))
            parts=library.split(chosen,by=self.set_by.currentData());file=library.build(folder,name,version,chosen,parts,note="于窗口中划分："+dict(DIVIDING)[self.set_by.currentData()])  # i18n: keep
            self.fill_episodes();self.manifest_box.setCurrentIndex(self.manifest_box.findData(str(file)))
            self.set_note.setText(tr("{name}：训练 {train} 条，验证 {val} 条，测试 {test} 条。清单在 {path}",name=file.name,train=len(parts['train']),val=len(parts['val']),test=len(parts['test']),path=file.relative_to(ROOT)))
            self.log("已写出数据集清单："+file.name)
        except Exception as exc:
            self.set_note.setText(tr(str(exc)));self.error(exc)

    def start_export(self):
        manifest=self.manifest_box.currentData()
        if manifest is None:raise Refused(N_("暂无数据集清单，请先划分并生成清单"))
        if not TRAINING.is_file():raise Refused(N_("未安装训练环境 .venv-train，无法导出 LeRobot 数据集；安装方法见 requirements-train.txt"))

        def done(ok,lines):
            return tr("已导出到 outputs/lerobot/{name}/，并已回读校验。",name=Path(manifest).stem) if ok else None
        self.run_tool("export","export_lerobot.py",[Path(manifest).relative_to(ROOT)],done,python=TRAINING)
