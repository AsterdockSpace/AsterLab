"""Keep CPU planning and the independent trajectory check off the Qt thread."""
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from threading import Event

import numpy as np
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from .config import ROOT, RobotConfig
from .kinematics import IKResult
from .planning import PlanResult, Trajectory, execution_path_is_clear, plan, restore
from .posture import Weights
from .scenarios import SceneSpec


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _encode(value):
    return (json.dumps(value, default=_json_default, allow_nan=False) + "\n").encode("ascii")


def _decode_result(values):
    if values["target"] is not None:
        values["target"] = np.asarray(values["target"], dtype=float)
    if values["ik"] is not None:
        values["ik"]["q"] = np.asarray(values["ik"]["q"], dtype=float)
        values["ik"] = IKResult(**values["ik"])
    if values["trajectory"] is not None:
        values["trajectory"] = Trajectory(**{
            name: np.asarray(value, dtype=float) for name, value in values["trajectory"].items()
        })
    return PlanResult(**values)


class PlannerProcess(QObject):
    result = Signal(object, int)
    progress = Signal(object, int)

    def __init__(self, parent):
        super().__init__(parent)
        self._token = None
        self._pending = None
        self._buffer = b""
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(ROOT))
        self.process.setProgram(sys.executable)
        self.process.setArguments(["-m", "wormlab.planner_process"])
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONUTF8", "1")
        environment.insert("OPENBLAS_NUM_THREADS", "1")
        self.process.setProcessEnvironment(environment)
        self.process.started.connect(self._send)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.readyReadStandardError.connect(self.process.readAllStandardError)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self.process.start()

    def submit(self, controller, token, *, orientation=True, auto_execute=False, checked_plan=None, host_turn=None, lock=None, line=False, onward=None, pace=1.):
        request = {
            "token": token,
            "config_path": str(controller.config.path.resolve()),
            "config_sha256": controller.config.sha256,
            "velocity_limit_rad_s": controller.config.vmax,
            "q": controller.physics.q,
            "support": controller.support,
            "anchor": controller.anchor,
            "scene": controller.scene.to_dict(),
            "target": controller.target,
            "orientation": orientation,
            "payload": controller._prop_offset,
            "host_mass_kg": controller.floating_host_mass,
            "host_offset_rad": controller.host_offset(),
            "posture_weights": asdict(controller.posture_weights),
            # Set when the request is for a loop that turns the host back, not for a way to the target.
            "host_turn_rad": host_turn,
            # A joint to be kept where it is, by index, and whether the move is to be a straight one.
            "lock": lock,
            "line": line,
            "onward": onward,
            "pace": pace,
            "verify": auto_execute or checked_plan is not None,
            "plan": None if checked_plan is None else asdict(checked_plan),
        }
        self._pending = _encode(request)
        self._token = token
        if self.process.state() == QProcess.ProcessState.NotRunning:
            self.process.start()
        else:
            self._send()

    def _send(self):
        if self._pending is not None and self.process.state() == QProcess.ProcessState.Running:
            data, self._pending = self._pending, None
            if self.process.write(data) < 0:
                self._fail("无法向规划进程发送请求")

    def _read(self):
        self._buffer += bytes(self.process.readAllStandardOutput())
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            try:
                message = json.loads(line)
                token = message["token"]
                if token != self._token:
                    continue
                if "progress" in message:
                    self.progress.emit(message["progress"], token)
                    continue
                result = RuntimeError(message["error"]) if "error" in message else _decode_result(message["result"])
            except (KeyError, TypeError, ValueError) as exc:
                self._fail(f"规划进程返回的数据无效：{exc}")
                continue
            self._token = None
            self.result.emit(result, token)

    def _fail(self, reason):
        token, self._token = self._token, None
        self._pending = None
        if token is not None:
            self.result.emit(RuntimeError(reason), token)

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._fail("无法启动规划进程：" + self.process.errorString())

    def _finished(self):
        self._read()
        self._buffer = b""
        self._fail("规划进程意外退出，请重新发起规划")

    def cancel(self):
        token, self._token = self._token, None
        self._pending = None
        if token is not None and self.process.state() == QProcess.ProcessState.Running:
            self.process.write(_encode({"cancel": token}))

    def close(self):
        self.cancel()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.closeWriteChannel()
            if not self.process.waitForFinished(1000):
                self.process.kill()
                self.process.waitForFinished(1000)


def _run_worker():
    def send(message):
        sys.stdout.buffer.write(_encode(message))
        sys.stdout.buffer.flush()

    def solve(request, cancel):
        token = request["token"]
        try:
            if cancel.is_set():
                return
            config = RobotConfig(Path(request["config_path"]))
            if config.sha256 != request["config_sha256"]:
                raise ValueError("机器人配置已变更，请重新载入场景")
            config.vmax = float(request["velocity_limit_rad_s"])
            scene = SceneSpec.from_dict(request["scene"])
            anchor = np.asarray(request["anchor"], dtype=float)
            payload = request["payload"]
            progress = lambda stats: send({"token": token, "progress": stats})
            if request["plan"] is not None:
                result = _decode_result(request["plan"])
            elif request["host_turn_rad"] is not None:
                result = restore(config, request["q"], request["host_turn_rad"], request["support"], anchor,
                                 host_mass_kg=request["host_mass_kg"], scene=scene, payload=payload, cancel=cancel, progress=progress)
            else:
                result = plan(config, request["q"], request["target"], request["support"], anchor,
                              orientation=request["orientation"], scene=scene, payload=payload, cancel=cancel,
                              host_mass_kg=request["host_mass_kg"], host_offset=request["host_offset_rad"],
                              weights=Weights(**request["posture_weights"]), lock=request["lock"], line=request["line"], onward=request["onward"], pace=request["pace"],
                              progress=progress)
            if result.success and request["verify"]:
                if not execution_path_is_clear(config, result, anchor, scene, payload, cancel=cancel):
                    raise ValueError("执行前轨迹复检失败")
            send({"token": token, "result": asdict(result)})
        except Exception as exc:
            send({"token": token, "error": str(exc)})

    active_token = None
    cancel = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            for line in sys.stdin.buffer:
                request = json.loads(line)
                if "cancel" in request:
                    if request["cancel"] == active_token:
                        cancel.set()
                    continue
                cancel.set()
                cancel = Event()
                active_token = request["token"]
                executor.submit(solve, request, cancel)
        finally:
            cancel.set()


if __name__ == "__main__":
    _run_worker()
