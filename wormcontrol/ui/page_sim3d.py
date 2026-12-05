"""3D 仿真页：满页 3D 画布 + 一个不可见的点动控制器。

为什么点动控制器是一个隐藏的 :class:`JogPage`
----------------------------------------------

3D 页要求“页面占满、只用手柄”，所以不能把九张点动卡片摆出来；但手柄的点动/
保持/松手/锚点/调速逻辑已经在 ``JogPage`` 里，而且和会话安全语义绑得很紧。
直接复用这个控件（只是不显示、不进布局）比复制一套安全逻辑安全得多：
3D 页的每个手柄动作最终仍走 ``JogPage`` 的同一个方法。

页面只发 ``status``/``error`` 信号，不直接碰总线；3D 视图只读快照。
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from wormcontrol.sim3d.geometry import load_geometry
from wormcontrol.ui.page_jog import JogPage
from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile
from wormcontrol.ui.widgets.sim3d_view import Sim3DView


class SimPage(QWidget):
    """3D 仿真页（仅仿真模式可见）。"""

    status = Signal(str)
    error = Signal(str)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        profile: Optional[UiProfile] = None,
    ) -> None:
        super().__init__(parent)
        self.profile = profile or DESKTOP_PROFILE
        self.view = Sim3DView(profile=self.profile)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.view, 1)

        # 不可见的点动控制器：不进布局，只提供安全语义与手柄动作入口。
        self.jog = JogPage(self, profile=self.profile)
        self.jog.hide()
        self.jog.status.connect(self.status)
        self.jog.error.connect(self._on_jog_error)
        self.view.status.connect(self.status)

        self._session = None
        self._geometry_warning = ""
        self._missing_joint_note = ""
        self._jog_tick = 0
        self._reload_geometry()

    # ------------------------------------------------------------------
    def bind_session(self, session: object | None) -> None:
        """连接/断开时由主窗调用；``None`` 表示断开。"""
        self._session = session
        self.jog.bind_session(session)  # type: ignore[arg-type]
        self._jog_tick = 0
        if session is None:
            self.view.set_session(None)
            self._update_note(None)
            return
        self._reload_geometry()
        self.view.set_session(session)
        self._update_note(session)
        if self._missing_joint_note:
            self.status.emit(self._missing_joint_note)

    def reload_geometry(self) -> None:
        """重新读 ``sim3d.json``（设置页改轴名/手改几何后调用）。"""
        self._reload_geometry()
        if self._session is not None:
            self.view.set_session(self._session)
        self._update_note(self._session)
        if self._geometry_warning:
            self.status.emit(self._geometry_warning)

    def _reload_geometry(self) -> None:
        geometry, warning = load_geometry()
        self._geometry_warning = warning
        self.view.set_geometry(geometry, warning)

    def _update_note(self, session: object | None) -> None:
        """把“几何配置错误”和“模型关节不在轴表里”合成一条 HUD 提示。"""
        missing: list[str] = []
        try:
            geometry = self.view.model.geometry
            if session is not None and geometry is not None:
                names = {axis.name for axis in session.config.axes}  # type: ignore[attr-defined]
                missing = [name for name in geometry.joints if name not in names]
        except Exception:
            missing = []
        self._missing_joint_note = (
            "3D 模型关节不在轴表里：" + "、".join(missing) if missing else ""
        )
        note = "；".join(
            text
            for text in (self._geometry_warning, self._missing_joint_note)
            if text
        )
        self.view.set_note(note)

    # ------------------------------------------------------------------
    def update_snapshot(self, snapshot: object) -> None:
        """主窗每拍调用（仅当前页、已连接仿真时）。"""
        if self._session is None:
            return
        # 隐藏的点动卡片不在屏幕上，不需要 50 Hz 刷；每秒 16 次足够维持
        # 限位/离线/夹紧状态与 _jogging 的清理，也省下一批 QLabel.setText。
        self._jog_tick += 1
        if self._jog_tick % 3 == 0:
            self.jog.update_snapshot(snapshot)  # type: ignore[arg-type]
        self.view.set_snapshot(
            snapshot,
            active_axes=self.jog.active_axes,
            speed_scale=self.jog.speed_scale,
        )

    def force_end_hold(self) -> None:
        """切页/失焦/断开：静默复位隐藏点动控制器。"""
        self.jog.force_end_hold()
        self.view.clear_active()

    @property
    def active_axes(self) -> tuple[str, ...]:
        return self.jog.active_axes

    @property
    def speed_scale(self) -> float:
        return self.jog.speed_scale

    @property
    def last_tcp(self):
        return self.view.last_tcp

    @property
    def render_mode(self) -> str:
        return self.view.render_mode

    # ------------------------------------------------------------------
    def _on_jog_error(self, text: str) -> None:
        # 3D 页不弹模态：主窗会把它变成状态栏 + 红色告警条，并先做全轴保持。
        self.error.emit(str(text))


__all__ = ["SimPage"]
