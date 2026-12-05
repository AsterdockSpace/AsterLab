"""The window's buttons for the project's tools.

A page that wants a tool run puts a button for it here. The button starts the
tool and, while it runs, stops it; under it one line says how it is going.
See ``jobs`` for why they run one at a time and in a process of their own.
"""
from __future__ import annotations

from PySide6.QtWidgets import QLabel

from .jobs import Job


class ToolRunning:
    """The tool-running part of the window. It is mixed into the window and uses its buttons and its way of saying what went wrong."""

    def _init_jobs(self):
        self.job=Job(self);self.job.said.connect(self._tool_said);self.job.ended.connect(self._tool_ended)
        # For each tool the window can run: its button, the line under it, what the button reads, how it is started, and what is done when it ends.
        self._tools={}

    def tool_controls(self,layout,key,text,start,tip=""):
        """A button that runs a tool and the line that says how it is going. ``start`` gathers what the tool is to be told and calls ``run_tool``."""
        button=self.button(text,lambda:self.toggle_tool(key),"primary");button.setToolTip(tip);layout.addWidget(button)
        note=QLabel();note.setWordWrap(True);note.setObjectName("subtitle");layout.addWidget(note)
        self._tools[key]={"button":button,"note":note,"text":text,"start":start,"done":None}
        return button,note

    def toggle_tool(self,key):
        try:
            if self.job.running and self.job.key==key:
                self.job.stop();return
            self._tools[key]["start"]()
        except Exception as exc:self.error(exc)

    def run_tool(self,key,script,args,done,python=None):
        """Start a tool. ``done(ok, lines)`` is called when it ends, with what it printed, and may return the line to leave under the button."""
        self.job.start(key,script,args,python);entry=self._tools[key];entry["done"]=done;entry["note"].setText("已启动，首条输出前请稍候…");self.refresh_tools()

    def _tool_said(self,line):
        self._tools[self.job.key]["note"].setText(line.strip()[:160])

    def _tool_ended(self,ok):
        entry=self._tools[self.job.key];said=None
        try:said=entry["done"](ok,list(self.job.lines)) if entry["done"] else None
        except Exception as exc:
            said="结果读取失败："+str(exc)
        entry["note"].setText(said or ("完成。" if ok else "未完成："+(self.job.lines[-1].strip()[:140] if self.job.lines else "工具已被停止")))
        self.refresh_tools()

    def refresh_tools(self):
        """Each button reads what it would do now; while a tool runs the others wait."""
        for key,entry in self._tools.items():
            mine=self.job.running and self.job.key==key
            entry["button"].setText("停止："+entry["text"] if mine else entry["text"]);entry["button"].setEnabled(mine or not self.job.running)
