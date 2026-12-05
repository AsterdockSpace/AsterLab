"""点动页：九张卡片 + 全局安全按钮 + 手柄提示。

页面本身不直接发帧：所有动作都调 ``RigSession``（主窗注入），异常统一往上抛给
主窗的状态栏/弹窗处理。

触屏档的两条布局规则：

1. **安全按钮不滚**：全轴保持、全部松手、速度控制固定在滚动区外；
2. **卡片区可滚、按宽度换列**：1280 宽两列，窄屏一列。
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from wormcontrol.hub.session import AxisSnapshot, Phase, RigSession, SessionSnapshot
from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile, grid_columns
from wormcontrol.ui.touch import make_scroll_area
from wormcontrol.ui.widgets.axis_card import AxisCard
from wormcontrol.ui.widgets.flow_layout import FlowLayout
from wormcontrol.ui.widgets.hold_button import HoldButton

_GAMEPAD_HINT = (
    "手柄（Xbox）：左/右摇杆 = J1–J4，方向键 = J5–J7 与 锚点 L0，LB/RB = 锚点 L8 反向/正向，"
    "A 全轴保持，B 松开摇杆停，LT/RT 速度倍率，Back 长按 0.8 秒 = 急停。"
)
_TOUCH_HINT = "按住滑条点动 · 松手立刻回锁 · 急停在顶部右侧"
_RELEASE_HOLD_MS = 1500
"""「全部松手」必须按住这么久才生效（会掉臂，防误触）。"""


class JogPage(QWidget):
    """逐轴点动。"""

    status = Signal(str)
    """给主窗状态栏的一句话。"""

    error = Signal(str)
    """需要弹窗的错误。"""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        profile: Optional[UiProfile] = None,
    ) -> None:
        super().__init__(parent)
        self.profile = profile or DESKTOP_PROFILE
        self._session: Optional[RigSession] = None
        self._cards: dict[str, AxisCard] = {}
        self._jogging: dict[str, float] = {}
        self._columns = 0
        self._release_active = False
        self._speed_scale = 1.0
        # 锚点扭矩夹紧：记录上次阶段，完成/失败只提示一次
        self._clamp_phase: dict[str, str] = {}

        root = QVBoxLayout(self)
        margin = int(self.profile.margin)
        root.setContentsMargins(margin, margin, margin, margin)
        root.setSpacing(self.profile.spacing)

        root.addWidget(self._build_header())

        self._grid_host = QWidget()
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(max(6, self.profile.spacing))
        self.card_scroll = make_scroll_area(
            self._grid_host,
            touch=self.profile.touch,
            object_name="jogCardScroll",
        )
        self.card_scroll.setMinimumHeight(120)
        root.addWidget(self.card_scroll, stretch=1)

        self._empty_label = QLabel("还没有配置轴：请到「设置」页检查 config.json")
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setStyleSheet("color:#666;")
        root.addWidget(self._empty_label)

    # ------------------------------------------------------------------
    def _build_header(self) -> QWidget:
        host = QWidget()
        if self.profile.touch:
            gap = max(8, self.profile.spacing)
            bar = FlowLayout(host, margin=0, h_spacing=gap, v_spacing=gap)
        else:
            bar = QHBoxLayout(host)
            bar.setContentsMargins(0, 0, 0, 0)
            bar.setSpacing(8)

        self.hold_all_btn = QPushButton("全轴保持")
        self.hold_all_btn.setToolTip("全部刹停并保持当前位置（安全态）")
        self.hold_all_btn.clicked.connect(self._on_hold_all)
        bar.addWidget(self.hold_all_btn)

        self.release_all_btn = HoldButton(
            "全部松手（按住 1.5s）",
            hold_ms=_RELEASE_HOLD_MS,
            hold_text="全部松手",
        )
        self.release_all_btn.setToolTip(
            "松力矩让整条臂可以手掰。\n**会掉臂**：先扶住，按住按钮不放 1.5 秒才生效；一松开立刻回锁。"
        )
        self.release_all_btn.setStyleSheet("color:#b00020;")
        self.release_all_btn.held.connect(self._release_all_fire)
        self.release_all_btn.released.connect(self._on_release_all_released)
        bar.addWidget(self.release_all_btn)

        self.speed_scale_label = QLabel("1.00×")
        if self.profile.touch:
            self.speed_dec_btn = QPushButton("−")
            self.speed_dec_btn.setFixedWidth(52)
            self.speed_dec_btn.clicked.connect(lambda: self.adjust_speed_scale(-0.1))
            bar.addWidget(self.speed_dec_btn)
            label = QLabel("速度倍率")
            bar.addWidget(label)
            self.speed_scale_label.setMinimumWidth(64)
            self.speed_scale_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            bar.addWidget(self.speed_scale_label)
            self.speed_inc_btn = QPushButton("+")
            self.speed_inc_btn.setFixedWidth(52)
            self.speed_inc_btn.clicked.connect(lambda: self.adjust_speed_scale(0.1))
            bar.addWidget(self.speed_inc_btn)
        else:
            bar.addSpacing(16)
            bar.addWidget(QLabel("速度倍率"))
            self.speed_scale_label.setMinimumWidth(56)
            bar.addWidget(self.speed_scale_label)

        self.hint_label = QLabel(
            _TOUCH_HINT if self.profile.touch else _GAMEPAD_HINT
        )
        self.hint_label.setStyleSheet("color:#555;")
        self.hint_label.setWordWrap(True)
        if isinstance(bar, QHBoxLayout):
            bar.addStretch(1)
            bar.addWidget(self.hint_label, 2)
        else:
            # 触屏上门宽度有限：一行提示会挤成三行，改用"?"按钮看完整说明
            self.hint_label.setVisible(False)
            self.help_btn = QPushButton("?")
            self.help_btn.setFixedWidth(52)
            self.help_btn.setToolTip("操作说明")
            self.help_btn.clicked.connect(self._on_help)
            bar.addWidget(self.help_btn)
        return host

    # ------------------------------------------------------------------
    def bind_session(self, session: Optional[RigSession]) -> None:
        """（重新）绑定会话并重建卡片；``None`` 表示断开。"""
        self._session = session
        self._release_active = False
        self.release_all_btn.cancel_hold(notify=False)
        self._rebuild()

    @property
    def active_axes(self) -> tuple[str, ...]:
        """当前正在下发 ``jog`` 的轴（3D 页 HUD 高亮用）。"""
        return tuple(self._jogging)

    @property
    def speed_scale(self) -> float:
        """当前点动速度倍率（3D 页 HUD 显示用）。"""
        return float(self._speed_scale)

    def _clear_grid(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                # 摘下来的旧卡片要交给 Qt 销毁。只摘不删的话它成了没有父级的顶层控件，
                # 一直活到进程退出，退出清理时会被释放两次而崩溃。
                widget.setParent(None)
                widget.deleteLater()
        self._cards.clear()
        self._columns = 0

    def _rebuild(self) -> None:
        self._clear_grid()
        session = self._session
        if session is None:
            self._empty_label.show()
            return
        axes = session.config.axes
        if not axes:
            self._empty_label.show()
            return
        self._empty_label.hide()
        for axis in axes:
            card = AxisCard(axis, profile=self.profile)
            card.jog_changed.connect(self._on_jog)
            card.jog_released.connect(self._on_jog_release)
            card.hold_requested.connect(self._on_hold)
            card.release_requested.connect(self._on_release_one)
            card.fault_clear_requested.connect(self._on_clear_fault)
            card.anchor_requested.connect(self._on_anchor)
            card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            self._cards[axis.name] = card
        self._apply_columns(force=True)

    def _apply_columns(self, *, force: bool = False) -> None:
        if not self._cards:
            return
        width = self.card_scroll.viewport().width()
        if width < 200:
            width = self.width()
        columns = grid_columns(self.profile, width)
        if not force and columns == self._columns:
            return
        self._columns = columns
        while self._grid.count():
            self._grid.takeAt(0)
        for index, card in enumerate(self._cards.values()):
            row, col = divmod(index, columns)
            self._grid.addWidget(card, row, col)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_columns()

    # ------------------------------------------------------------------
    def update_snapshot(self, snapshot: SessionSnapshot) -> None:
        """主窗定时调用：刷新所有卡片。"""
        for item in snapshot.axes:
            card = self._cards.get(item.name)
            if card is not None:
                card.update_snapshot(item)
        # 扭矩夹紧：只在完成/失败的那一刻往状态栏写一句（不弹模态框）
        for item in snapshot.axes:
            status = item.clamp
            if status is None:
                self._clamp_phase.pop(item.name, None)
                continue
            previous = self._clamp_phase.get(item.name)
            self._clamp_phase[item.name] = status.phase
            if previous != status.phase and (
                status.clamped or status.phase in ("failed", "cancelled")
            ):
                self.status.emit(f"{item.name}：{status.describe()}")
        connected = snapshot.connected
        releasing = snapshot.phase is Phase.STRESS_RELEASE
        for card in self._cards.values():
            card.set_enabled_controls(
                connected
                and snapshot.phase is not Phase.ESTOP
                and not releasing
            )
        # 回放/示教中不让动锚点（误按会打断流程）；夹紧进行中只禁用「夹紧」。
        allow_anchor = connected and snapshot.phase not in (
            Phase.ESTOP,
            Phase.STRESS_RELEASE,
            Phase.PLAYBACK,
            Phase.TEACH,
        )
        for card in self._cards.values():
            card.set_anchor_enabled(allow_anchor)
        self.hold_all_btn.setEnabled(connected)
        self.release_all_btn.setEnabled(connected and not releasing)
        if self.profile.touch and hasattr(self, "speed_dec_btn"):
            self.speed_dec_btn.setEnabled(connected)
            self.speed_inc_btn.setEnabled(connected)
        if not connected:
            for card in self._cards.values():
                card.reset_jog()
            self._jogging.clear()
            self._clamp_phase.clear()
            self._release_active = False
            self.release_all_btn.cancel_hold(notify=False)

    # ------------------------------------------------------------------
    # 供手柄/快捷键调用的公开动作
    # ------------------------------------------------------------------
    def hold_all(self) -> None:
        self._on_hold_all()

    def jog(self, axis: str, dps: float) -> None:
        self._on_jog(axis, dps)

    def jog_stop(self, axis: str) -> None:
        self._on_jog_release(axis)

    def release_axis(self, axis: str) -> None:
        self._on_release_one(axis)

    def anchor(self, axis: str, clamp: bool) -> None:
        self._on_anchor(axis, clamp)

    def clear_fault_all(self) -> None:
        session = self._session
        if session is None:
            return
        for name in self._cards:
            try:
                session.runtime(name).clear_fault()
            except Exception:
                continue
        self.status.emit("已向所有轴发送清故障/复位")

    def adjust_speed_scale(self, delta: float) -> None:
        """手柄 LT/RT 或触屏 −/+ 调全局点动倍率（0.25×–3.0×）。"""
        self._speed_scale = max(0.25, min(3.0, self._speed_scale + float(delta)))
        self.speed_scale_label.setText(f"{self._speed_scale:.2f}×")
        self.status.emit(f"点动速度倍率：{self._speed_scale:.2f}×")

    def force_end_hold(self) -> None:
        """失焦/急停：静默结束按住状态（保持帧由 session 统一发）。"""
        self._release_active = False
        self.release_all_btn.cancel_hold(notify=False)
        for card in self._cards.values():
            card.force_end_hold()
        self._jogging.clear()

    def _on_help(self) -> None:
        self._on_hold_all()
        QMessageBox.information(self, "操作说明", _GAMEPAD_HINT + "\n\n" + _TOUCH_HINT)

    def _session_or_none(self) -> Optional[RigSession]:
        if self._session is None or not self._session.is_connected:
            self.error.emit("还没连接总线：请先在顶栏选适配器连接，或勾「仿真模式」。")
            return None
        return self._session

    def _on_jog(self, name: str, dps: float) -> None:
        session = self._session
        if session is None:
            return
        try:
            result = session.jog_axis(name, dps * self._speed_scale)
        except Exception as exc:
            self.error.emit(str(exc))
            return
        if result.sent:
            self._jogging[name] = abs(dps)
        elif result.clamped:
            self.status.emit(f"{name}：{result.reason}")
        elif result.reason and not result.sent:
            self.status.emit(f"{name}：{result.reason}")

    def _on_jog_release(self, name: str) -> None:
        session = self._session
        self._jogging.pop(name, None)
        if session is not None and session.is_connected:
            try:
                session.hold_axis(name)
            except Exception:
                pass

    def _on_hold(self, name: str) -> None:
        session = self._session
        if session is None:
            return
        session.hold_axis(name)
        self.status.emit(f"{name} 已保持")

    def _on_release_one(self, name: str) -> None:
        session = self._session_or_none()
        if session is None:
            return
        try:
            ok = session.release_axis(name)
        except Exception as exc:
            self.error.emit(f"{name} 松手失败：{exc}")
            return
        if ok:
            self.status.emit(f"{name} 已松手——扶稳，掰完点「保持」或松手回锁")
        else:
            self.error.emit(f"{name} 松手失败（驱动异常），请重试或断电")

    def _on_clear_fault(self, name: str) -> None:
        session = self._session
        if session is None:
            return
        try:
            session.runtime(name).clear_fault()
        except Exception as exc:
            self.error.emit(f"{name} 清故障失败：{exc}")
            return
        self.status.emit(f"{name} 已发送清故障/复位")

    def _on_anchor(self, name: str, want_clamp: bool) -> None:
        """锚点按钮 → 会话统一入口（位置式/扭矩式都在 session.move_anchor 里分派）。"""
        session = self._session_or_none()
        if session is None:
            return
        try:
            ok, message = session.move_anchor(name, want_clamp)
        except Exception as exc:
            self.error.emit(f"{name} 锚点动作失败：{exc}")
            return
        if ok:
            self.status.emit(message)
        elif any(
            key in message
            for key in ("正在", "回放", "示教", "放松", "急停中")
        ):
            # 这些是“现在不能动”的拒绝，不是配置错误：只写状态栏，
            # 别弹模态框（模态会触发全轴保持，反而把正在跑的回放/夹紧打断）。
            self.status.emit(message)
        else:
            self.error.emit(message)

    def _on_hold_all(self) -> None:
        session = self._session
        if session is None:
            return
        self._release_active = False
        self.release_all_btn.cancel_hold(notify=False)
        for card in self._cards.values():
            card.reset_jog()
        session.stop_jog()
        self.status.emit("全轴已保持")

    def _release_all_fire(self) -> None:
        session = self._session_or_none()
        if session is None:
            return
        try:
            failed = session.release_all_for_teach()
        except Exception as exc:
            try:
                session.leave_teach()
            except Exception:
                pass
            self.error.emit(f"全部松手失败，已回锁：{exc}")
            return
        if failed:
            try:
                session.leave_teach()
            except Exception:
                pass
            self.error.emit("部分轴松手失败，已回锁：" + "、".join(failed))
            return
        self._release_active = True
        self.status.emit("全轴已松手（会掉臂！）——**松开按钮即回锁**")

    def _on_release_all_released(self) -> None:
        """松开按钮：如果刚才真的松过手，立刻回锁。"""
        was_active = self._release_active
        self._release_active = False
        if not was_active:
            return
        session = self._session
        if session is None or not session.is_connected:
            return
        session.leave_teach()
        for card in self._cards.values():
            card.reset_jog()
        self.status.emit("全轴已回锁到当前位置")


__all__ = ["JogPage"]
