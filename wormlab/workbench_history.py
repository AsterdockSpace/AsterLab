"""Holding the simulation and looking back over it.

The simulation can be paused, by pausing a demonstration or by holding a
manual motion. While it is paused the last stretch can be looked back over,
stepped through and played forward again. Looking back changes only what is
shown: the present is kept aside and put back on leaving.

A recorded episode is looked back over the same way. It is opened in place
of the scene, its samples become the history, and while it is open what is
seen can be said about it: where a take-over was, where one part of the
task ends and the next begins, that it is to be discarded. What is said is
written beside the episode; the recording is not altered.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import time

import numpy as np
from PySide6.QtWidgets import QCheckBox,QFileDialog,QHBoxLayout,QLabel,QLineEdit

from . import library
from .backend import ReplayBackend
from .config import ROOT
from .controller import Controller
from .i18n import N_,tr
from .intent import Refused


class TimeControl:
    """The pausing and reviewing part of the window. It is mixed into the window and uses its panels, its controller and its view."""

    # How far back the paused simulation can be looked at, and how finely.
    HISTORY_S=900
    HISTORY_STEP_S=.1
    # Holding an arrow key runs through the history: after a moment's hold at
    # the first rate, in simulated seconds a second, doubling with each second held.
    SCRUB_HOLD_S=.25
    SCRUB_RATE=5
    SCRUB_RATE_MAX=80

    def _init_history(self):
        # Instants of the last stretch of simulation, oldest first, and the present while a past one is being shown.
        self._history=deque(maxlen=round(self.HISTORY_S/self.HISTORY_STEP_S)+1);self._present=None
        # The simulation time reached while the history is being played forward from a past instant.
        self._replay=None
        # An arrow key held to run through the history: which way, for how long, and the part of an instant not yet moved.
        self._scrub=None
        # Paused by hand while no demonstration runs, so that a manual motion can be held and looked back over.
        self._held=False
        # The recorded episode being looked back over, if one is open: where it is, the sample a stretch is marked from, and the scene to go back to.
        self.episode=None

    def build_review_controls(self,layout):
        """The controls for looking back over a recorded episode and saying something about it, added to the recording page."""
        self.section(layout,tr("回看与标注"))
        row=QHBoxLayout();self.episode_button=self.button(tr("打开片段…"),self.choose_episode);row.addWidget(self.episode_button)
        self.episode_close=self.button(tr("结束回看"),self.close_episode);row.addWidget(self.episode_close);layout.addLayout(row)
        self.episode_info=QLabel(tr("打开片段后，←/→ 逐样本移动，空格回放。"));self.episode_info.setWordWrap(True);self.episode_info.setObjectName("subtitle");layout.addWidget(self.episode_info)
        row=QHBoxLayout();self.mark_button=self.button(tr("设为区间起点"),self.mark_sample);row.addWidget(self.mark_button)
        self.mark_takeover_button=self.button(tr("标记为人工接管段"),self.mark_takeover);row.addWidget(self.mark_takeover_button);layout.addLayout(row)
        row=QHBoxLayout();self.segment_name=QLineEdit();self.segment_name.setPlaceholderText(tr("分段名称，例如：接近"));row.addWidget(self.segment_name,1)
        self.segment_button=self.button(tr("标记为分段"),self.mark_segment);row.addWidget(self.segment_button);layout.addLayout(row)
        row=QHBoxLayout();self.stages_button=self.button(tr("按阶段自动分段"),self.cut_by_stages);row.addWidget(self.stages_button)
        self.unmark_button=self.button(tr("清除全部区间标记"),self.clear_marks);row.addWidget(self.unmark_button);layout.addLayout(row)
        self.episode_tags=QLineEdit();self.episode_tags.setPlaceholderText(tr("标签，逗号分隔"));self.episode_tags.editingFinished.connect(self.tags_edited);layout.addWidget(self.episode_tags)
        self.discard_box=QCheckBox(tr("废弃该片段"));self.discard_box.clicked.connect(self.discard_edited);layout.addWidget(self.discard_box)
        self.discard_reason=QLineEdit();self.discard_reason.setPlaceholderText(tr("废弃原因"));self.discard_reason.editingFinished.connect(self.discard_edited);layout.addWidget(self.discard_reason)
        self.refresh_review()

    def choose_episode(self):
        folder=ROOT/"outputs"/"episodes";path=QFileDialog.getExistingDirectory(self,tr("打开片段"),str(folder if folder.is_dir() else ROOT/"outputs"))
        if path:
            try:self.open_episode(path)
            except Exception as exc:self.error(exc)

    def open_episode(self,path):
        """Open a recorded episode in place of the scene: its samples become the history, held at the first."""
        path=Path(path)
        if not (path/"observations.jsonl").is_file() or not (path/"scene.json").is_file():raise Refused(N_("所选目录不是片段：缺少 observations.jsonl 或 scene.json"))
        backend=ReplayBackend.open(path)
        if len(backend.rows)>self._history.maxlen:raise Refused(N_("片段共 {rows} 个样本，超出单次可回看的上限 {maxlen} 个").format(rows=len(backend.rows),maxlen=self._history.maxlen))
        back=self.episode["back"] if self.episode else self.controller.scene.clone()
        self.leave_review();self._history.clear();self._held=False
        replacement=Controller(backend.physics.config,backend.scene,backend=backend);self.install(replacement)
        layout=tuple(a.id for a in replacement.scene.anchors)
        for index in range(len(backend.rows)):
            replacement.show_sample(index);self._history.append({**replacement.capture(),"layout":layout})
        self.episode={"path":path,"samples":len(backend.rows),"mark":0,"back":back,"said":library.labels(path)}
        self._held=True;self.review(0);self.show_labels();self.log(f"回看片段：{path.name}，{len(backend.rows)} 个样本")

    def close_episode(self):
        """Go back to the scene that was open before the episode."""
        if self.episode is None:return
        back=self.episode["back"];self.replace_scene(back);self.log("已结束回看");self.refresh_review()

    def show_labels(self):
        said=self.episode["said"]=library.labels(self.episode["path"])
        self.discard_box.setChecked(said["discarded"]);self.discard_reason.setText(said["reason"] or "");self.episode_tags.setText("，".join(said["tags"]))
        self.refresh_review()

    def refresh_review(self):
        """Say where in the episode the window is and what has been said about it."""
        opened=self.episode is not None
        for widget in (self.episode_close,self.mark_button,self.mark_takeover_button,self.segment_button,self.segment_name,self.stages_button,self.unmark_button,self.episode_tags,self.discard_box,self.discard_reason):widget.setEnabled(opened)
        if not opened:
            self.episode_info.setText(tr("打开片段后，←/→ 逐样本移动，空格回放。"));return
        said=self.episode["said"];shown=self.shown_instant
        inside=lambda first,last:first<=shown<=last
        here=[item["label"] for item in said["segments"] if inside(item["from"],item["to"])]+([tr("接管")] if any(inside(*pair) for pair in said["takeover"]) else [])
        at=dict(name=self.episode['path'].name,shown=shown,last=self.episode['samples']-1,mark=self.episode['mark'],here=tr("、").join(here),takeover=len(said['takeover']),segments=len(said['segments']))
        self.episode_info.setText((tr("{name} · 样本 {shown} / {last} · 起点 {mark} · 此处：{here}",**at) if here else tr("{name} · 样本 {shown} / {last} · 起点 {mark}",**at))+"\n"
                                  +(tr("接管段 {takeover} 段 · 分段 {segments} 段 · 已废弃",**at) if said["discarded"] else tr("接管段 {takeover} 段 · 分段 {segments} 段",**at)))

    def _say(self,**what):
        """Write something about the open episode beside it."""
        try:library.label(self.episode["path"],**what)
        except Exception as exc:self.error(exc)
        self.show_labels()

    def mark_sample(self):
        self.episode["mark"]=self.shown_instant;self.refresh_review()

    def _stretch(self):
        return sorted((self.episode["mark"],self.shown_instant))

    def mark_takeover(self):
        self._say(takeover=sorted(library.labels(self.episode["path"])["takeover"]+[self._stretch()]))

    def mark_segment(self):
        name=self.segment_name.text().strip()
        if not name:return self.error(Refused("请先填写分段名称"))
        first,last=self._stretch();kept=library.labels(self.episode["path"])["segments"]
        self._say(segments=sorted(kept+[{"from":first,"to":last,"label":name}],key=lambda item:item["from"]))

    def cut_by_stages(self):
        self._say(segments=library.stages(self.episode["path"]))

    def clear_marks(self):
        self._say(takeover=[],segments=[])

    def tags_edited(self):
        if self.episode is not None:self._say(tags=[tag.strip() for tag in self.episode_tags.text().replace("，",",").split(",") if tag.strip()])

    def discard_edited(self):
        if self.episode is not None:self._say(discard=self.discard_box.isChecked(),reason=self.discard_reason.text().strip() or None)

    def review_tick(self,elapsed):
        """Run through the history while an arrow key is held, or play it forward."""
        if self._scrub and self.paused:self.advance_scrub(elapsed)
        elif self.replaying:self.advance_replay(elapsed)

    def record_history(self):
        """Keep the instant just simulated, one every tenth of a second, for the last fifteen minutes."""
        c=self.controller;now=float(c.physics.data.time);layout=tuple(a.id for a in c.scene.anchors)
        # A reset takes time back, and an edited scene is not the scene the old instants were of.
        if self._history and (now<self._history[-1]["time"] or layout!=self._history[-1]["layout"]):self._history.clear()
        if not self._history or now-self._history[-1]["time"]>=self.HISTORY_STEP_S-1e-9:
            self._history.append({**c.capture(),"layout":layout})

    @property
    def reviewing(self):
        return self._present is not None

    def review(self,index):
        """Show a past instant while the demonstration is paused. Only what is shown changes: the present is kept aside and put back on leaving."""
        if not self.paused or not self._history:return
        if self._present is None:self._present=self.controller.capture()
        index=int(np.clip(index,0,len(self._history)-1))
        self.controller.restore(self._history[index])
        # The history stands still while paused: the path is gathered once, on entering.
        points=self.canvas.trail[0] if self.canvas.trail else np.array([instant["tip"] for instant in self._history])
        self.canvas.trail=(points,index)
        self.canvas.selected_anchor=self.controller.selected_anchor_id;self.show_pose(self.controller.target);self.refresh();self.refresh_review()

    def leave_review(self):
        self._replay=None
        if self._present is None:return
        self.controller.restore(self._present);self._present=None;self.canvas.trail=None
        self.canvas.selected_anchor=self.controller.selected_anchor_id;self.show_pose(self.controller.target);self.refresh();self.refresh_review()

    def seek(self,index):
        """Show the instant at this place in the history; its end is the present. A playback under way carries on from there."""
        if index>=len(self._history)-1:return self.leave_review()
        self.review(index)
        if self.replaying and self.reviewing:self._replay=self._history[self.canvas.trail[1]]["time"]

    @property
    def replaying(self):
        return self._replay is not None

    def toggle_replay(self):
        """Play the history forward from the instant shown to the present, at the playback rate, or hold it. Still only looking."""
        self._replay=None if self.replaying or not self.reviewing else float(self.controller.physics.data.time)
        self.refresh()

    def advance_replay(self,elapsed):
        self._replay+=elapsed*self.speed.value();index=self.canvas.trail[1];last=len(self._history)-1
        while index<last and self._history[index+1]["time"]<=self._replay:index+=1
        if index>=last:self.leave_review()
        elif index!=self.canvas.trail[1]:self.review(index)

    @property
    def shown_instant(self):
        return self.canvas.trail[1] if self.reviewing else len(self._history)-1

    def advance_scrub(self,elapsed):
        """Run back or forward through the history for as long as the arrow key is held, faster the longer it is."""
        scrub=self._scrub;scrub[1]+=elapsed;held=scrub[1]-self.SCRUB_HOLD_S
        if held<0:return
        scrub[2]+=elapsed*min(self.SCRUB_RATE*2**held,self.SCRUB_RATE_MAX)/self.HISTORY_STEP_S
        whole=int(scrub[2]);scrub[2]-=whole
        if whole:self.seek(max(self.shown_instant+scrub[0]*whole,0))

    @property
    def paused(self):
        return self.runner.paused or self._held

    @property
    def occupied(self):
        """A demonstration runs, or the simulation is held: nothing is to be commanded by hand meanwhile."""
        return (self.runner.active and (not self.runner.waiting or self.runner.paused)) or self._held

    @property
    def pausable(self):
        """There is a demonstration or a motion to hold, one held to carry on with, or a history to look back over at rest."""
        return self.paused or self.runner.active or self.controller.phase in ("MOVING","TRANSFER","JOGGING") or len(self._history)>1

    def toggle_pause(self):
        """Hold the simulation, or carry on from the present: a demonstration keeps its route, a manual motion its trajectory."""
        if not self.pausable or self.episode is not None:return
        self.leave_review()
        if self.runner.active:self.runner.toggle_pause()
        else:self._held=not self._held;self._live_pending=None
        self.clear_keyboard();self._accumulator=0;self._last_wall=time.perf_counter()
        self.log("已暂停；空格继续" if self.paused else "继续运行")
        self.refresh()
