"""3D 仿真场景状态与相机（界面层；不碰总线、不发运动指令）。

``Sim3DModel`` 只做三件事：把 ``SessionSnapshot`` 里的七轴逻辑角喂给
:class:`wormcontrol.sim3d.kinematics.TwistArm`，保存 TCP/轨迹，以及给 HUD 提供
相位/速度/抓手/告警文本。OpenGL 和软件线框两个渲染器共用这一份状态。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from PySide6.QtGui import QMatrix4x4, QVector3D, QVector4D

from wormcontrol.sim3d.geometry import Sim3DGeometry
from wormcontrol.sim3d.kinematics import ArmPose, TwistArm
from wormcontrol.sim3d.math3d import Vec3, v_dist

_TRAIL_LIMIT = 300
_TRAIL_MIN_STEP_MM = 2.0

_MODE_TEXT = {
    "idle": "空闲",
    "velocity": "速度",
    "lock": "保持",
    "position": "到位",
    "released": "松开",
    "disabled": "失能",
    "unknown": "未知",
}


@dataclass
class AnchorState:
    """一个抓手电机（L0/L8）的显示状态。"""

    name: str
    online: bool = False
    label: str = "—"
    state: str = "unknown"
    """``clamped`` / ``released`` / ``moving`` / ``failed`` / ``unknown`` / ``offline``。"""


class Sim3DModel:
    """3D 页的只读数据模型。"""

    def __init__(self) -> None:
        self.geometry: Optional[Sim3DGeometry] = None
        self.arm: Optional[TwistArm] = None
        self.anchor_names: tuple[str, ...] = ("L0", "L8")
        self.angles: dict[str, float] = {}
        self.pose: Optional[ArmPose] = None
        self.phase: Any = ""
        self.connected = False
        self.warnings: tuple[str, ...] = ()
        self.active_axes: tuple[str, ...] = ()
        self.speed_scale = 1.0
        self.joint_states: dict[str, str] = {}
        self.anchors: tuple[AnchorState, ...] = ()
        self.trail: list[Vec3] = []
        self.last_update = 0.0
        self.raw_angles: dict[str, float] = {}
        """最近一次**实测**位置（鑫械技约 3 Hz，只用于对照/诊断）。"""
        self._target_positions: dict[str, float] = {}
        self._speeds: dict[str, float] = {}
        self._corrections: dict[str, float] = {}
        self._last_display_time = 0.0
        self.fps = 0.0
        """实际绘制帧率（每秒算一次；只用于 HUD/诊断，不参与控制）。"""
        self.gamepad_connected = False
        self.gamepad_text = ""
        self._fps_count = 0
        self._fps_mark = 0.0

    # ------------------------------------------------------------------
    def set_geometry(self, geometry: Sim3DGeometry) -> None:
        self.geometry = geometry
        self.arm = geometry.build_arm()
        # 先留空：第一帧实测快照直接对齐，避免从 0° 慢慢“爬”到真实角度。
        self.angles = {}
        self.raw_angles = {}
        self._target_positions.clear()
        self._speeds.clear()
        self._corrections.clear()
        self._last_display_time = 0.0
        self.joint_states = {name: "ok" for name in self.arm.joints}
        self.pose = self.arm.zero_pose()
        self.trail.clear()
        self.last_update = time.monotonic()

    def set_anchor_names(self, names: Sequence[str]) -> None:
        self.anchor_names = tuple(str(name) for name in names if str(name).strip())

    def set_gamepad_state(self, connected: bool, text: str = "") -> None:
        """HUD 用：手柄是否连接。只影响显示，不影响动作。"""
        self.gamepad_connected = bool(connected)
        self.gamepad_text = str(text or "")

    def note_frame(self) -> None:
        """每次真正绘制一帧调用；用于算实际 FPS。"""
        now = time.monotonic()
        self._fps_count += 1
        if self._fps_mark <= 0.0:
            self._fps_mark = now
            return
        elapsed = now - self._fps_mark
        if elapsed >= 1.0:
            self.fps = self._fps_count / elapsed
            self._fps_count = 0
            self._fps_mark = now

    def clear(self) -> None:
        self.connected = False
        self.phase = ""
        self.pose = None
        self.joint_states = {name: "offline" for name in self.angles}
        self.anchors = ()
        self.trail.clear()
        self._target_positions.clear()
        self._speeds.clear()
        self._corrections.clear()
        self._last_display_time = 0.0

    @property
    def center(self) -> Vec3:
        if self.arm is not None:
            return self.arm.center
        return (0.0, 0.0, 450.0)

    @property
    def span(self) -> float:
        if self.arm is not None:
            return self.arm.span
        return 900.0

    @property
    def last_tcp(self) -> Optional[Vec3]:
        return self.pose.tcp if self.pose is not None else None

    # ------------------------------------------------------------------
    def update(
        self,
        snapshot: Any,
        *,
        active_axes: Sequence[str] = (),
        speed_scale: float = 1.0,
        now: Optional[float] = None,
    ) -> None:
        """吃一帧 ``SessionSnapshot``；坏/缺的数据不抛异常。

        显示姿态用**反馈速度**在两次实测位置之间外推（鑫械技的位置只在
        0x92 回包里更新，点动时约 3 Hz；速度/电流在 0xA2/0x9C 里更新得更勤）。
        这是**纯显示**平滑：``angles`` 是显示值，``raw_angles`` 保留实测值；
        录制/控制/就绪检查仍用会话里的原始快照，不看这里。
        """
        if self.arm is None:
            return
        try:
            now_value = time.monotonic() if now is None else float(now)
        except (TypeError, ValueError):
            now_value = time.monotonic()
        if self._last_display_time <= 0.0:
            dt = 0.0
        else:
            dt = now_value - self._last_display_time
            if dt < 0.0:
                dt = 0.0
            dt = min(dt, 0.05)
        self._last_display_time = now_value

        self.connected = bool(getattr(snapshot, "connected", False))
        self.phase = getattr(snapshot, "phase", "")
        self.warnings = tuple(getattr(snapshot, "warnings", ()) or ())
        self.active_axes = tuple(str(name) for name in active_axes)
        try:
            self.speed_scale = float(speed_scale)
        except (TypeError, ValueError):
            self.speed_scale = 1.0

        joint_states: dict[str, str] = {}
        for name in self.arm.joints:
            item = None
            try:
                item = snapshot.axis(name)
            except Exception:
                item = None

            raw = self.raw_angles.get(name, self.angles.get(name, 0.0))
            speed = 0.0
            if item is not None:
                position = getattr(item, "position", None)
                if position is not None:
                    try:
                        candidate = float(position)
                    except (TypeError, ValueError):
                        candidate = raw
                    if math.isfinite(candidate):
                        raw = candidate
                velocity = getattr(item, "speed", None)
                if velocity is not None:
                    try:
                        candidate_speed = float(velocity)
                    except (TypeError, ValueError):
                        candidate_speed = 0.0
                    if math.isfinite(candidate_speed):
                        speed = max(-1000.0, min(1000.0, candidate_speed))

            previous_target = self._target_positions.get(name)
            new_target = previous_target is None or abs(raw - previous_target) > 1e-4
            if new_target:
                self._target_positions[name] = raw

            if name not in self.angles:
                # 第一次看到这根轴：直接对齐实测位置，不从 0 外推。
                self.angles[name] = raw
                self._corrections[name] = 0.0
            else:
                display = self.angles[name] + speed * dt
                if new_target:
                    error = raw - display
                    if abs(error) > 45.0:
                        # 页面刚切回来/位置大跳：直接对齐，别慢慢漂。
                        display = raw
                        self._corrections[name] = 0.0
                    else:
                        self._corrections[name] = error
                correction = self._corrections.get(name, 0.0)
                if correction:
                    step = correction * 0.35
                    display += step
                    self._corrections[name] = correction - step
                self.angles[name] = display
            self.raw_angles[name] = raw
            self._speeds[name] = speed

            if item is None:
                joint_states[name] = "offline"
            elif not bool(getattr(item, "online", False)):
                joint_states[name] = "offline"
            elif tuple(getattr(item, "errors", ()) or ()):
                joint_states[name] = "error"
            elif bool(getattr(item, "at_limit", False)):
                joint_states[name] = "limit"
            else:
                joint_states[name] = "ok"
        self.joint_states = joint_states

        try:
            self.pose = self.arm.pose(self.angles)
        except Exception:
            self.pose = self.arm.zero_pose()
        self._append_trail()
        self.anchors = self._read_anchors(snapshot)
        self.last_update = now_value

    def _append_trail(self) -> None:
        if self.pose is None:
            return
        tcp = self.pose.tcp
        if not self.trail:
            self.trail.append(tcp)
            return
        if v_dist(self.trail[-1], tcp) >= _TRAIL_MIN_STEP_MM:
            self.trail.append(tcp)
            if len(self.trail) > _TRAIL_LIMIT:
                del self.trail[: len(self.trail) - _TRAIL_LIMIT]

    def _read_anchors(self, snapshot: Any) -> tuple[AnchorState, ...]:
        result: list[AnchorState] = []
        for name in self.anchor_names:
            item = None
            try:
                item = snapshot.axis(name)
            except Exception:
                item = None
            if item is None:
                result.append(AnchorState(name=name, online=False, label="未配置", state="offline"))
                continue
            online = bool(getattr(item, "online", False))
            if not online:
                result.append(AnchorState(name=name, online=False, label="离线", state="offline"))
                continue
            clamp = getattr(item, "clamp", None)
            if clamp is not None:
                label = str(getattr(clamp, "describe", lambda: "—")())
                active = bool(getattr(clamp, "active", False))
                clamped = bool(getattr(clamp, "clamped", False))
                phase = str(getattr(clamp, "phase", "") or "")
                if active:
                    state = "moving"
                elif clamped:
                    state = "clamped"
                elif phase in ("failed", "cancelled"):
                    state = "failed"
                else:
                    state = "released"
            else:
                mode = str(getattr(item, "mode", "unknown") or "unknown")
                if mode in ("lock", "position"):
                    label = "夹紧"
                    state = "clamped"
                elif mode in ("released", "disabled"):
                    label = "松开"
                    state = "released"
                else:
                    label = _MODE_TEXT.get(mode, mode)
                    state = "unknown"
            result.append(
                AnchorState(name=name, online=True, label=label, state=state)
            )
        return tuple(result)


class SimCamera:
    """围绕一个目标点的轨道相机（mm / 度）。"""

    def __init__(self) -> None:
        self.target = QVector3D(50.0, 0.0, 450.0)
        self.yaw = -55.0
        self.pitch = 16.0
        self.distance = 2200.0
        self.fov = 45.0
        self.near = 1.0
        self.far = 20000.0
        self.min_distance = 250.0
        self.max_distance = 20000.0

    def reset(self, center: Sequence[float], span: float) -> None:
        self.target = QVector3D(float(center[0]), float(center[1]), float(center[2]))
        span = max(200.0, float(span))
        self.distance = min(self.max_distance, max(900.0, span * 2.4))
        self.yaw = -55.0
        self.pitch = 16.0

    def eye(self) -> QVector3D:
        yaw = math.radians(self.yaw)
        pitch = math.radians(self.pitch)
        horizontal = math.cos(pitch) * self.distance
        return self.target + QVector3D(
            horizontal * math.cos(yaw),
            horizontal * math.sin(yaw),
            math.sin(pitch) * self.distance,
        )

    def view_matrix(self) -> QMatrix4x4:
        view = QMatrix4x4()
        view.lookAt(self.eye(), self.target, QVector3D(0.0, 0.0, 1.0))
        return view

    def projection_matrix(self, aspect: float) -> QMatrix4x4:
        aspect = max(0.05, float(aspect))
        projection = QMatrix4x4()
        projection.perspective(self.fov, aspect, self.near, self.far)
        return projection

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw = (self.yaw + float(dx) * 0.4) % 360.0
        self.pitch = max(-80.0, min(85.0, self.pitch - float(dy) * 0.3))

    def zoom(self, delta: float) -> None:
        factor = math.exp(-float(delta) / 1200.0)
        self.distance = max(
            self.min_distance, min(self.max_distance, self.distance * factor)
        )

    def project(
        self, point: Sequence[float], width: float, height: float
    ) -> Optional[tuple[float, float, float]]:
        """世界点 → 屏幕 (x, y, depth)；在相机后面返回 None。"""
        if width <= 1.0 or height <= 1.0:
            return None
        mvp = self.projection_matrix(width / height) * self.view_matrix()
        # PySide6 的 QMatrix4x4 * QVector4D 在部分版本会报 Shiboken 语法错误，
        # 用 map()（等价于 M·v）最稳。
        clip = mvp.map(
            QVector4D(float(point[0]), float(point[1]), float(point[2]), 1.0)
        )
        w = float(clip.w())
        if w <= 1e-6:
            return None
        ndc_x = float(clip.x()) / w
        ndc_y = float(clip.y()) / w
        return (
            (ndc_x + 1.0) * 0.5 * width,
            (1.0 - ndc_y) * 0.5 * height,
            float(clip.z()) / w,
        )


__all__ = ["AnchorState", "Sim3DModel", "SimCamera"]
