"""Running one of the project's tools from the window.

Recording demonstrations, running the benchmark, evaluating a policy,
exporting a dataset and importing a model each take minutes and are tools
under ``tools/``, run from a command line. The window runs the same tools, in
a process of their own, so that it stays in hand while they work, and what
they do in the window is what they do from the command line. One runs at a
time: they are heavy, and several write to the same folders.
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QObject,QProcess,QProcessEnvironment,Signal

from .config import ROOT
from .intent import Refused


class Job(QObject):
    """One tool running in a process of its own. Says each line the tool prints, and how it ended."""
    said=Signal(str)
    ended=Signal(bool)

    def __init__(self,parent=None):
        super().__init__(parent);self.process=None;self.key=None;self.lines=[];self._rest=""

    @property
    def running(self):
        return self.process is not None and self.process.state()!=QProcess.ProcessState.NotRunning

    def start(self,key,script,args=(),python=None):
        """Run ``tools/<script>`` with the arguments given, by this program's Python unless another is named."""
        if self.running:raise Refused("另一工具正在运行，请待其结束或先将其停止")
        if not (ROOT/"tools"/script).is_file():raise Refused("工具不存在："+script)
        process=QProcess(self);environment=QProcessEnvironment.systemEnvironment();environment.insert("PYTHONUNBUFFERED","1");environment.insert("PYTHONIOENCODING","utf-8")
        # Tools speak Chinese to the window, which reads their output and translates what it shows.
        environment.insert("WORMLAB_LANG","zh")
        process.setProcessEnvironment(environment);process.setWorkingDirectory(str(ROOT));process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.readyReadStandardOutput.connect(self._read);process.finished.connect(self._finished);process.errorOccurred.connect(self._failed)
        self.process=process;self.key=key;self.lines=[];self._rest=""
        process.start(str(python or sys.executable),[str(ROOT/"tools"/script),*[str(value) for value in args]])

    def stop(self):
        """Stop the tool. What it had written so far stays where it wrote it."""
        if self.running:
            self.process.kill();self.process.waitForFinished(3000)

    def _read(self):
        text=self._rest+bytes(self.process.readAllStandardOutput()).decode("utf-8","replace");*whole,self._rest=text.split("\n")
        for line in whole:
            line=line.rstrip("\r")
            if line.strip():
                self.lines.append(line);self.said.emit(line)

    def _finished(self,code,status):
        self._read()
        if self._rest.strip():
            self.lines.append(self._rest);self.said.emit(self._rest)
        self._rest="";self.ended.emit(status==QProcess.ExitStatus.NormalExit and code==0)

    def _failed(self,error):
        # A tool that could not be started never finishes: say so here.
        if error==QProcess.ProcessError.FailedToStart:
            self.lines.append("工具启动失败："+self.process.errorString());self.ended.emit(False)
