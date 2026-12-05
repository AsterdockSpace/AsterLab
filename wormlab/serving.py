"""The trained policies there are to choose from, and standing one up to be asked.

A policy trained with LeRobot is a checkpoint on disk. To drive the robot
it has to be served, by ``tools/lerobot_policy_server.py`` in the training
environment. Here the checkpoints are found and listed, and one is stood up
as a server in a process of its own and taken down again, so that whoever
wants a model to drive needs only to pick it.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from .config import ROOT
from .exporting import checkpoint_contract, checkpoint_renames
from .intent import Refused

TRAINING = ROOT / ".venv-train" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
RUNS=ROOT/"outputs"/"train"
#: How long a model is given to load before it is given up on, s.
PATIENCE_S=120.


def checkpoints(runs=RUNS):
    """The trained policies on disk, newest run first: for each its name, where it is, what kind of model it is and how long it was trained."""
    found=[]
    for config in sorted(Path(runs).glob("*/checkpoints/*/pretrained_model/config.json"),key=lambda file:file.stat().st_mtime,reverse=True):
        model=config.parent;step=model.parent;run=step.parent.parent
        # "last" points at the newest numbered step and would list it twice.
        if step.is_symlink():continue
        try:
            parsed=json.loads(config.read_text(encoding="utf-8"))
            kind=parsed.get("type","?")
        except (OSError,ValueError):continue
        # Skip checkpoints whose features fit no export contract, the present one or the one before it.
        if isinstance(parsed.get("input_features"),dict):
            try:checkpoint_contract(parsed,checkpoint_renames(model))
            except ValueError:continue
        steps=int(step.name) if step.name.isdigit() else None
        found.append({"name":f"{run.name} · {kind}"+(f" · {steps} 步" if steps is not None else f" · {step.name}"),"run":run.name,"kind":kind,"steps":steps,"path":model})
    return found


@contextmanager
def served(path,options=(),log="policy_server.log",patience_s=PATIENCE_S):
    """A checkpoint stood up for the length of a ``with``: its address while it lasts, taken down after. Refused if it has not loaded within ``patience_s``."""
    host=Host();started=time.perf_counter()
    try:
        host.start(path,options,log)
        while not host.ready():
            if time.perf_counter()-started>patience_s:raise Refused(f"模型 {patience_s:.0f} 秒内没有加载起来")
            time.sleep(1.)
        yield host
    finally:
        host.stop()


class Host:
    """One trained policy served from a process of its own."""

    def __init__(self):
        self.process=None;self.address=None;self.path=None;self.log=None

    @property
    def running(self):
        return self.process is not None and self.process.poll() is None

    def start(self,path,options=(),log="policy_server.log"):
        """Stand a checkpoint up. It takes a while to load: ask ``ready`` until it is. ``options`` go to the server as they are (``--steps 8``); ``log`` names its log in ``outputs/serving``."""
        path=Path(path)
        if self.running and self.path==path:return self.address
        self.stop()
        if not TRAINING.is_file():raise Refused("没有训练环境 .venv-train，不能加载模型；安装方法见 requirements-train.txt")
        if not (path/"config.json").is_file():raise Refused("这不是一个检查点："+str(path))
        with socket.socket() as probe:
            probe.bind(("127.0.0.1",0));port=probe.getsockname()[1]
        folder=ROOT/"outputs"/"serving";folder.mkdir(parents=True,exist_ok=True);self.log=folder/log
        self.process=subprocess.Popen([str(TRAINING),str(ROOT/"tools"/"lerobot_policy_server.py"),str(path),"--port",str(port),*map(str,options)],stdout=self.log.open("w",encoding="utf-8"),stderr=subprocess.STDOUT,
                                      cwd=str(ROOT),env={**__import__("os").environ,"HF_HUB_OFFLINE":"1"})
        self.address=f"http://127.0.0.1:{port}";self.path=path
        return self.address

    def ready(self):
        """Whether the policy answers yet. Refused, with what it said, if its process has ended instead."""
        if self.process is None:return False
        if self.process.poll() is not None:
            said=self.log.read_text(encoding="utf-8",errors="replace").strip().splitlines()[-1:] if self.log and self.log.is_file() else []
            self.process=None;raise Refused("模型没有加载起来："+(said[0] if said else "进程已退出"))
        try:
            with urllib.request.urlopen(self.address+"/info",timeout=.3) as reply:return reply.status==200
        except (urllib.error.URLError,OSError):return False

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:self.process.kill()
        self.process=None;self.address=None;self.path=None
