"""OpenGL 3.3 Core 的 3D 视图。

实现的取舍
----------

- 只用 ``QOpenGLWidget`` + PySide6 自带的 ``QOpenGLShaderProgram`` / ``QOpenGLBuffer``，
  **不引入 numpy / Qt3D / Qt Quick 3D / Addons**；
- 7 段杆和关节用共享的 VBO + 每帧模型矩阵，不重建顶点；
- HUD 用 QPainter 画在同一块 QOpenGLWidget 上（Qt 支持在 ``paintGL`` 结束后用
  QPainter），这样不用额外的透明覆盖层，也不会挡住鼠标事件（事件由外层壳处理）；
- 着色器/上下文失败时发 ``failed`` 信号，外层壳自动切回软件线框视图。
"""

from __future__ import annotations

import math
from array import array
from typing import Optional

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QMatrix4x4,
    QPainter,
    QSurfaceFormat,
    QVector3D,
    QVector4D,
)
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from wormcontrol.sim3d.math3d import Mat3

from .sim3d_draw import (
    ANCHOR,
    ERROR,
    MUTED,
    OK,
    SEGMENT_COLORS,
    WARN,
    anchor_color,
    draw_hud,
    draw_joint_labels,
    joint_state_color,
)
from .sim3d_scene import Sim3DModel, SimCamera
from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile

_GL_COLOR_BUFFER_BIT = 0x00004000
_GL_DEPTH_BUFFER_BIT = 0x00000100
_GL_DEPTH_TEST = 0x0B71
_GL_BLEND = 0x0BE2
_GL_SRC_ALPHA = 0x0302
_GL_ONE_MINUS_SRC_ALPHA = 0x0303
_GL_TRIANGLES = 0x0004
_GL_LINES = 0x0001
_GL_LINE_STRIP = 0x0003
_GL_FLOAT = 0x1406
_GL_MULTISAMPLE = 0x809D


_SOLID_VS = """#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
uniform mat4 u_mvp;
uniform mat4 u_model;
out vec3 v_normal;
out vec3 v_world;
void main() {
    vec4 world = u_model * vec4(a_pos, 1.0);
    v_world = world.xyz;
    v_normal = normalize(mat3(u_model) * a_normal);
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

_SOLID_FS = """#version 330 core
in vec3 v_normal;
in vec3 v_world;
uniform vec3 u_color;
uniform vec3 u_light_dir;
uniform float u_alpha;
out vec4 fragColor;
void main() {
    vec3 n = normalize(v_normal);
    float diff = max(dot(n, normalize(u_light_dir)), 0.0);
    float rim = pow(1.0 - max(dot(n, vec3(0.0, 0.0, 1.0)), 0.0), 2.0) * 0.18;
    vec3 color = u_color * (0.38 + 0.62 * diff) + vec3(0.10, 0.16, 0.20) * rim;
    fragColor = vec4(color, u_alpha);
}
"""

_LINE_VS = """#version 330 core
layout(location = 0) in vec3 a_pos;
uniform mat4 u_mvp;
void main() {
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

_LINE_FS = """#version 330 core
uniform vec4 u_color;
out vec4 fragColor;
void main() {
    fragColor = u_color;
}
"""


def surface_format() -> QSurfaceFormat:
    """3D 页要的 OpenGL 上下文：3.3 Core。

    macOS 上只有格式相同的上下文才能共享纹理。窗口合成用的上下文按默认格式建，所以
    :func:`wormcontrol.app.create_app` 在建 QApplication 之前把这个格式设成默认格式；
    否则 3D 页画好的画面交不到窗口上，屏幕上是黑底和一块倒置的窗口残影。
    """
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(0)
    fmt.setSamples(0)
    return fmt


def _unit_cube() -> array:
    """z 从 0 到 1、x/y 从 -0.5 到 0.5 的立方体，36 个顶点（位置 + 法线）。"""
    values = array("f")
    faces = (
        (((-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)), (0.0, 0.0, -1.0)),
        (((-0.5, -0.5, 1.0), (-0.5, 0.5, 1.0), (0.5, 0.5, 1.0), (0.5, -0.5, 1.0)), (0.0, 0.0, 1.0)),
        (((-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, -0.5, 1.0), (-0.5, -0.5, 1.0)), (0.0, -1.0, 0.0)),
        (((-0.5, 0.5, 0.0), (-0.5, 0.5, 1.0), (0.5, 0.5, 1.0), (0.5, 0.5, 0.0)), (0.0, 1.0, 0.0)),
        (((-0.5, -0.5, 0.0), (-0.5, 0.5, 0.0), (-0.5, 0.5, 1.0), (-0.5, -0.5, 1.0)), (-1.0, 0.0, 0.0)),
        (((0.5, -0.5, 0.0), (0.5, -0.5, 1.0), (0.5, 0.5, 1.0), (0.5, 0.5, 0.0)), (1.0, 0.0, 0.0)),
    )
    for corners, normal in faces:
        for index in (0, 1, 2, 0, 2, 3):
            x, y, z = corners[index]
            values.extend((x, y, z, normal[0], normal[1], normal[2]))
    return values


def _unit_sphere(stacks: int = 10, slices: int = 14) -> array:
    """半径 1 的 UV 球，非索引三角形（位置 + 法线，法线=位置）。"""
    values = array("f")

    def point(stack: int, slice_index: int) -> tuple[float, float, float]:
        phi = math.pi * stack / stacks
        theta = 2.0 * math.pi * slice_index / slices
        x = math.sin(phi) * math.cos(theta)
        y = math.sin(phi) * math.sin(theta)
        z = math.cos(phi)
        return (x, y, z)

    for stack in range(stacks):
        for slice_index in range(slices):
            p00 = point(stack, slice_index)
            p01 = point(stack, slice_index + 1)
            p10 = point(stack + 1, slice_index)
            p11 = point(stack + 1, slice_index + 1)
            for vertex in (p00, p10, p11, p00, p11, p01):
                values.extend((vertex[0], vertex[1], vertex[2], vertex[0], vertex[1], vertex[2]))
    return values


def _grid_lines(low: float = -600.0, high: float = 1200.0, step: float = 150.0) -> array:
    values = array("f")
    value = low
    while value <= high:
        values.extend((value, low, 0.0, value, high, 0.0))
        values.extend((low, value, 0.0, high, value, 0.0))
        value += step
    return values


def _axis_lines() -> array:
    return array(
        "f",
        (
            0.0, 0.0, 0.0, 250.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 250.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 300.0,
        ),
    )


def _matrix(translation, rotation: Mat3, scale) -> QMatrix4x4:
    """构造 ``M = [R·S | T]``（行主序），局部点 → 世界。"""
    rows: list[float] = []
    for row in range(3):
        rows.extend(
            (
                rotation[row][0] * scale[0],
                rotation[row][1] * scale[1],
                rotation[row][2] * scale[2],
                translation[row],
            )
        )
    rows.extend((0.0, 0.0, 0.0, 1.0))
    return QMatrix4x4(*rows)


def _qcolor_vector(color: QColor) -> QVector3D:
    return QVector3D(color.redF(), color.greenF(), color.blueF())


class GlSim3DView(QOpenGLWidget):
    """OpenGL 主视图；失败时发 ``failed``。"""

    failed = Signal(str)

    def __init__(
        self,
        model: Sim3DModel,
        camera: SimCamera,
        profile: Optional[UiProfile] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.model = model
        self.camera = camera
        self.profile = profile or DESKTOP_PROFILE
        self.mode_text = "OpenGL 3.3"
        self.note = ""
        self.frame_count = 0
        self._gl = None
        self._ok = False
        self._solid_program = None
        self._line_program = None
        self._solid_uniforms: dict[str, int] = {}
        self._line_uniforms: dict[str, int] = {}
        self._cube_vao = None
        self._cube_vbo = None
        self._sphere_vao = None
        self._sphere_vbo = None
        self._grid_vao = None
        self._grid_vbo = None
        self._axis_vao = None
        self._axis_vbo = None
        self._trail_vao = None
        self._trail_vbo = None
        self._cube_count = 36
        self._sphere_count = 0
        self._grid_count = 0
        self._axis_count = 6

        self.setFormat(surface_format())
        self.setMinimumSize(320, 240)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    # ------------------------------------------------------------------
    def initializeGL(self) -> None:  # noqa: N802
        try:
            context = self.context()
            if context is None or not context.isValid():
                raise RuntimeError("拿不到有效的 OpenGL 上下文")
            self._gl = context.functions()
            self._gl.glClearColor(0.04, 0.07, 0.10, 1.0)
            self._gl.glEnable(_GL_DEPTH_TEST)
            self._gl.glEnable(_GL_BLEND)
            self._gl.glBlendFunc(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA)
            self._gl.glEnable(_GL_MULTISAMPLE)
            self._solid_program = self._build_program(_SOLID_VS, _SOLID_FS)
            self._line_program = self._build_program(_LINE_VS, _LINE_FS)
            # PySide6 的 QString 重载在部分版本不可用（只接受 bytes）；统一用
            # uniformLocation 的 int 重载，既稳又快。
            self._solid_uniforms = {
                name: self._solid_program.uniformLocation(name)
                for name in ("u_mvp", "u_model", "u_light_dir", "u_color", "u_alpha")
            }
            self._line_uniforms = {
                name: self._line_program.uniformLocation(name)
                for name in ("u_mvp", "u_color")
            }
            self._make_geometry()
            self._ok = True
        except Exception as exc:
            self._ok = False
            self._error = str(exc)
            self.failed.emit(str(exc))

    def resizeGL(self, width: int, height: int) -> None:  # noqa: N802
        if self._gl is not None:
            self._gl.glViewport(0, 0, int(width), int(height))

    def paintGL(self) -> None:  # noqa: N802
        self.frame_count += 1
        self.model.note_frame()
        if not self._ok or self._gl is None:
            return
        gl = self._gl
        gl.glClear(_GL_COLOR_BUFFER_BIT | _GL_DEPTH_BUFFER_BIT)
        width = max(1, self.width())
        height = max(1, self.height())
        aspect = width / height
        view = self.camera.view_matrix()
        projection = self.camera.projection_matrix(aspect)
        vp = projection * view
        try:
            self._draw_grid(vp)
            self._draw_axes(vp)
            self._draw_trail(vp)
            self._draw_arm(vp)
        finally:
            gl.glDisable(_GL_DEPTH_TEST)
            painter = QPainter(self)
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                rect = QRectF(self.rect())
                draw_joint_labels(painter, rect, self.model, self.camera, self.profile)
                draw_hud(
                    painter,
                    rect,
                    self.model,
                    self.camera,
                    self.profile,
                    mode_text=self.mode_text,
                    note=self.note,
                )
            finally:
                painter.end()
            gl.glEnable(_GL_DEPTH_TEST)

    # ------------------------------------------------------------------
    # 资源
    # ------------------------------------------------------------------
    def _build_program(self, vertex_source: str, fragment_source: str) -> QOpenGLShaderProgram:
        program = QOpenGLShaderProgram()
        if not program.addShaderFromSourceCode(
            QOpenGLShader.ShaderTypeBit.Vertex, vertex_source
        ):
            raise RuntimeError(f"顶点着色器编译失败：{program.log()}")
        if not program.addShaderFromSourceCode(
            QOpenGLShader.ShaderTypeBit.Fragment, fragment_source
        ):
            raise RuntimeError(f"片元着色器编译失败：{program.log()}")
        if not program.link():
            raise RuntimeError(f"着色器链接失败：{program.log()}")
        return program

    def _make_buffer(self, data: array, *, stride: int, usage) -> tuple:
        vao = QOpenGLVertexArrayObject()
        if not vao.create():
            raise RuntimeError("创建 VAO 失败")
        vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        if not vbo.create():
            raise RuntimeError("创建 VBO 失败")
        vbo.setUsagePattern(usage)
        vbo.bind()
        payload = data.tobytes()
        vbo.allocate(payload, len(payload))
        program = self._solid_program if stride == 6 else self._line_program
        if program is None:
            raise RuntimeError("着色器未就绪")
        program.bind()
        vao.bind()
        program.enableAttributeArray(0)
        program.setAttributeBuffer(0, _GL_FLOAT, 0, 3, stride * 4)
        if stride == 6:
            program.enableAttributeArray(1)
            program.setAttributeBuffer(1, _GL_FLOAT, 3 * 4, 3, stride * 4)
        vao.release()
        program.release()
        vbo.release()
        return vao, vbo

    def _make_geometry(self) -> None:
        cube = _unit_cube()
        self._cube_vao, self._cube_vbo = self._make_buffer(
            cube, stride=6, usage=QOpenGLBuffer.UsagePattern.StaticDraw
        )
        self._cube_count = len(cube) // 6

        sphere = _unit_sphere()
        self._sphere_vao, self._sphere_vbo = self._make_buffer(
            sphere, stride=6, usage=QOpenGLBuffer.UsagePattern.StaticDraw
        )
        self._sphere_count = len(sphere) // 6

        grid = _grid_lines()
        self._grid_vao, self._grid_vbo = self._make_buffer(
            grid, stride=3, usage=QOpenGLBuffer.UsagePattern.StaticDraw
        )
        self._grid_count = len(grid) // 3

        axes = _axis_lines()
        self._axis_vao, self._axis_vbo = self._make_buffer(
            axes, stride=3, usage=QOpenGLBuffer.UsagePattern.StaticDraw
        )
        self._axis_count = len(axes) // 3

        self._trail_vao = QOpenGLVertexArrayObject()
        if not self._trail_vao.create():
            raise RuntimeError("创建轨迹 VAO 失败")
        self._trail_vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        if not self._trail_vbo.create():
            raise RuntimeError("创建轨迹 VBO 失败")
        self._trail_vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
        self._line_program.bind()
        self._trail_vao.bind()
        self._trail_vbo.bind()
        self._line_program.enableAttributeArray(0)
        self._line_program.setAttributeBuffer(0, _GL_FLOAT, 0, 3, 3 * 4)
        self._trail_vao.release()
        self._trail_vbo.release()
        self._line_program.release()

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------
    def _draw_solid(self, vao, count: int, model: QMatrix4x4, color: QColor) -> None:
        program = self._solid_program
        if program is None or vao is None:
            return
        program.bind()
        program.setUniformValue(self._solid_uniforms["u_mvp"], self._vp * model)
        program.setUniformValue(self._solid_uniforms["u_model"], model)
        program.setUniformValue(
            self._solid_uniforms["u_light_dir"], QVector3D(0.35, 0.55, 1.0)
        )
        program.setUniformValue(self._solid_uniforms["u_color"], _qcolor_vector(color))
        program.setUniformValue(self._solid_uniforms["u_alpha"], 1.0)
        vao.bind()
        self._gl.glDrawArrays(_GL_TRIANGLES, 0, int(count))
        vao.release()
        program.release()

    def _draw_grid(self, vp: QMatrix4x4) -> None:
        program = self._line_program
        if program is None or self._grid_vao is None:
            return
        program.bind()
        program.setUniformValue(self._line_uniforms["u_mvp"], vp)
        program.setUniformValue(
            self._line_uniforms["u_color"], QVector4D(0.30, 0.45, 0.55, 0.42)
        )
        self._gl.glLineWidth(1.0)
        self._grid_vao.bind()
        self._gl.glDrawArrays(_GL_LINES, 0, int(self._grid_count))
        self._grid_vao.release()
        program.release()

    def _draw_axes(self, vp: QMatrix4x4) -> None:
        program = self._line_program
        if program is None or self._axis_vao is None:
            return
        program.bind()
        program.setUniformValue(self._line_uniforms["u_mvp"], vp)
        self._gl.glLineWidth(2.0)
        self._axis_vao.bind()
        for index, color in enumerate(
            (
                QVector4D(0.94, 0.33, 0.31, 0.95),
                QVector4D(0.51, 0.78, 0.52, 0.95),
                QVector4D(0.31, 0.76, 0.97, 0.95),
            )
        ):
            program.setUniformValue(self._line_uniforms["u_color"], color)
            self._gl.glDrawArrays(_GL_LINES, index * 2, 2)
        self._axis_vao.release()
        program.release()

    def _draw_trail(self, vp: QMatrix4x4) -> None:
        trail = self.model.trail
        if len(trail) < 2 or self._trail_vao is None or self._trail_vbo is None:
            return
        values = array("f")
        for point in trail:
            values.extend((point[0], point[1], point[2]))
        payload = values.tobytes()
        program = self._line_program
        if program is None:
            return
        program.bind()
        program.setUniformValue(self._line_uniforms["u_mvp"], vp)
        program.setUniformValue(
            self._line_uniforms["u_color"], QVector4D(1.0, 0.84, 0.31, 0.55)
        )
        self._gl.glLineWidth(2.0)
        self._trail_vao.bind()
        self._trail_vbo.bind()
        self._trail_vbo.allocate(payload, len(payload))
        self._gl.glDrawArrays(_GL_LINE_STRIP, 0, len(values) // 3)
        self._trail_vbo.release()
        self._trail_vao.release()
        program.release()

    def _draw_arm(self, vp: QMatrix4x4) -> None:
        pose = self.model.pose
        if pose is None or self.model.geometry is None:
            return
        self._vp = vp
        width = float(self.model.geometry.segment_width_mm)
        radius = float(self.model.geometry.joint_radius_mm)
        for index in range(7):
            name = self.model.arm.joints[index] if self.model.arm is not None else f"J{index + 1}"
            color = self._segment_color(name, index)
            model = _matrix(
                pose.points[index],
                pose.frames[index],
                (width, width, pose.lengths[index]),
            )
            self._draw_solid(self._cube_vao, self._cube_count, model, color)
        identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        for index, point in enumerate(pose.points):
            if index == 0 or index == 7:
                color = self._end_color(index)
                size = radius * 1.15
            else:
                name = self.model.arm.joints[index - 1] if self.model.arm is not None else f"J{index}"
                color = joint_state_color(self.model, name)
                size = radius
            model = _matrix(point, identity, (size, size, size))
            self._draw_solid(self._sphere_vao, self._sphere_count, model, color)
        self._draw_grippers(pose)

    def _draw_grippers(self, pose) -> None:
        anchors = self.model.anchors
        if not anchors:
            return
        width = float(self.model.geometry.segment_width_mm)
        radius = float(self.model.geometry.joint_radius_mm)
        for index, anchor in zip((0, 7), anchors):
            if index == 0:
                point = pose.points[0]
                frame = pose.frames[0]
                direction_sign = 1.0
            else:
                point = pose.points[-1]
                frame = pose.frames[-1]
                direction_sign = 1.0
            x_axis = (frame[0][0], frame[1][0], frame[2][0])
            z_axis = (frame[0][2], frame[1][2], frame[2][2])
            open_extra = 8.0 if anchor.state == "released" else 0.0
            color = anchor_color(anchor.state)
            for side in (-1.0, 1.0):
                offset = side * (radius + 5.0 + open_extra)
                translation = (
                    point[0] + x_axis[0] * offset + z_axis[0] * 8.0 * direction_sign,
                    point[1] + x_axis[1] * offset + z_axis[1] * 8.0 * direction_sign,
                    point[2] + x_axis[2] * offset + z_axis[2] * 8.0 * direction_sign,
                )
                model = _matrix(
                    translation,
                    ((x_axis[0], frame[0][1], z_axis[0]),
                     (x_axis[1], frame[1][1], z_axis[1]),
                     (x_axis[2], frame[2][1], z_axis[2])),
                    (9.0, 9.0, max(22.0, width * 0.9)),
                )
                self._draw_solid(self._cube_vao, self._cube_count, model, color)

    def _segment_color(self, name: str, index: int) -> QColor:
        if name in self.model.active_axes:
            return QColor(255, 213, 79)
        state = self.model.joint_states.get(name, "ok")
        if state == "error":
            return QColor(239, 83, 80)
        if state == "offline":
            return QColor(120, 130, 138)
        if state == "limit":
            return QColor(255, 183, 77)
        return SEGMENT_COLORS[index % len(SEGMENT_COLORS)]

    def _end_color(self, index: int) -> QColor:
        anchors = self.model.anchors
        if index == 0 and anchors:
            return anchor_color(anchors[0].state)
        if index == 7 and anchors:
            return anchor_color(anchors[-1].state)
        return ANCHOR


__all__ = ["GlSim3DView"]
