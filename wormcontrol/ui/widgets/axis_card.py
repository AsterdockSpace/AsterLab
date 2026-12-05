"""单轴卡片：一个关节/锚点的全部操作与状态，压在一张卡里。

为什么是"卡片"而不是第二代那种"一行"
--------------------------------------

七轴臂 + 两锚点，用户在看屏幕的时候**想知道的是"这一轴现在在哪、烫不烫、能不能动"**，
而不是一列列的表格。卡片把"读数 + 点动 + 安全按钮"放在同一处，扫一眼就知道谁离线、
谁报错、谁在松手。

卡片**不发 CAN、不碰总线**：所有操作都通过信号交给主窗（再由主窗调 ``RigSession``）。
这样它可以单独在离屏测试里构造与断言。
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from wormcontrol.hub.session import AxisSnapshot
from wormcontrol.models import AxisConfig
from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile
from wormcontrol.ui.widgets.flow_layout import FlowLayout
from wormcontrol.ui.widgets.hold_button import HoldButton
from wormcontrol.ui.widgets.jog_slider import JOG_SLIDER_MAX, JoystickSlider

_ROLE_TEXT = {"joint": "关节", "anchor": "锚点"}
_MODE_TEXT = {
    "idle": "空闲",
    "velocity": "速度",
    "lock": "保持",
    "position": "到位",
    "released": "已松手",
    "disabled": "失能",
    "unknown": "未知",
}

_LIMIT_WARN_STYLE = "color:#b26a00;"
_ERROR_STYLE = "color:#b00020;"
_OK_STYLE = "color:#0a6b2d;"


def _fmt(value: Optional[float], digits: int = 1, unit: str = "") -> str:
    if value is None:
        return "—"
    return f"{value:+.{digits}f}{unit}"


class AxisCard(QFrame):
    """一轴一张卡。"""

    jog_changed = Signal(str, float)
    """(轴名, 逻辑角速度 °/s)；0 表示松杆。"""

    jog_released = Signal(str)
    """摇杆回中 → 请求保持。"""

    hold_requested = Signal(str)
    release_requested = Signal(str)
    fault_clear_requested = Signal(str)
    anchor_requested = Signal(str, bool)
    """(锚点轴名, True=夹紧 / False=松开)。"""

    def __init__(
        self,
        config: AxisConfig,
        parent: Optional[QWidget] = None,
        *,
        profile: Optional[UiProfile] = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self.profile = profile or DESKTOP_PROFILE
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setObjectName(f"axis_card_{config.name}")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(4)

        # ---- 第一行：身份 + 读数 ----
        head = QHBoxLayout()
        head.setSpacing(6)
        self.name_label = QLabel(config.name)
        self.name_label.setStyleSheet("font-weight:600;font-size:14px;")
        head.addWidget(self.name_label)

        self.role_label = QLabel(_ROLE_TEXT.get(config.role, config.role))
        self.role_label.setStyleSheet("color:#555;")
        head.addWidget(self.role_label)

        if config.desc:
            self.desc_label = QLabel(config.desc)
            self.desc_label.setStyleSheet("color:#666;")
            head.addWidget(self.desc_label)
        else:
            self.desc_label = QLabel("")
            head.addWidget(self.desc_label)

        head.addStretch(1)
        self.pos_label = QLabel("—")
        self.pos_label.setStyleSheet("font-size:16px;font-weight:600;")
        self.pos_label.setMinimumWidth(90)
        self.pos_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(self.pos_label)

        self.speed_label = QLabel("—")
        self.speed_label.setMinimumWidth(78)
        self.speed_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(self.speed_label)
        root.addLayout(head)

        # ---- 第二行：状态 ----
        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.online_label = QLabel("离线")
        self.online_label.setStyleSheet(_ERROR_STYLE)
        status_row.addWidget(self.online_label)

        self.mode_label = QLabel("—")
        self.mode_label.setStyleSheet("color:#555;")
        status_row.addWidget(self.mode_label)

        self.temp_label = QLabel("温度 —")
        status_row.addWidget(self.temp_label)

        self.current_label = QLabel("电流 —")
        status_row.addWidget(self.current_label)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet(_ERROR_STYLE)
        self.error_label.setWordWrap(True)
        status_row.addWidget(self.error_label, stretch=1)
        root.addLayout(status_row)

        # ---- 锚点扭矩夹紧状态（关节不显示）----
        self.clamp_label: Optional[QLabel] = None
        self._clamp_active = False
        if config.is_anchor:
            self.clamp_label = QLabel("夹紧：—")
            self.clamp_label.setStyleSheet("color:#555;")
            self.clamp_label.setWordWrap(True)
            root.addWidget(self.clamp_label)

        # ---- 第三行：操作 ----
        ops: QLayout
        if self.profile.touch:
            gap = max(8, self.profile.spacing)
            ops = FlowLayout(h_spacing=gap, v_spacing=gap)
        else:
            ops = QHBoxLayout()
            ops.setSpacing(6)

        def add_op(widget: QWidget, stretch: int = 0) -> None:
            if isinstance(ops, QHBoxLayout):
                ops.addWidget(widget, stretch)
            else:
                ops.addWidget(widget)

        add_op(QLabel("←反"))
        self.jog_slider = JoystickSlider()
        self.jog_slider.setMinimumWidth(150 if not self.profile.touch else 220)
        self.jog_slider.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self.jog_slider.setToolTip(
            "按住往右正转、往左反转；松手立刻回中并锁定当前角度。\n"
            "满行程速度见右边输入框（逻辑角 °/s）。"
        )
        self.jog_slider.deflected.connect(self._on_slider)
        self.jog_slider.sprung.connect(self._on_slider_released)
        add_op(self.jog_slider, 1 if not self.profile.touch else 0)
        add_op(QLabel("正→"))

        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.1, 120.0)
        self.speed_spin.setDecimals(1)
        self.speed_spin.setSingleStep(0.5)
        self.speed_spin.setValue(float(config.jog_speed(5.0)))
        self.speed_spin.setSuffix(" °/s")
        self.speed_spin.setFixedWidth(92 if not self.profile.touch else 112)
        self.speed_spin.setToolTip("这一轴点动的满行程速度（逻辑角）")
        add_op(self.speed_spin)

        self.hold_btn = QPushButton("保持")
        self.hold_btn.setToolTip("刹停并保持当前位置（安全态）")
        self.hold_btn.clicked.connect(lambda: self.hold_requested.emit(self._config.name))
        add_op(self.hold_btn)

        self.release_btn = HoldButton("按住松手", hold_ms=0)
        self.release_btn.setStyleSheet(_ERROR_STYLE)
        self.release_btn.setToolTip(
            "**按住**才松力矩，可以用手掰动；**一松开按钮立刻回锁到当前位置**。\n"
            "重力负载的臂会掉下来，请先扶住再按。"
        )
        # 必须是按下/松开语义，不能是 click：重力臂松力矩期间人一撒手按钮，
        # 轴就该立刻回锁。HoldButton 还处理触摸取消/失焦，避免"松了但没人管"。
        self.release_btn.held.connect(
            lambda: self.release_requested.emit(self._config.name)
        )
        self.release_btn.released.connect(
            lambda: self.hold_requested.emit(self._config.name)
        )
        add_op(self.release_btn)

        self.fault_btn = QPushButton("清故障")
        self.fault_btn.clicked.connect(
            lambda: self.fault_clear_requested.emit(self._config.name)
        )
        add_op(self.fault_btn)

        if config.is_anchor:
            self.clamp_btn = QPushButton("夹紧")
            self.clamp_btn.clicked.connect(
                lambda: self.anchor_requested.emit(self._config.name, True)
            )
            add_op(self.clamp_btn)
            self.unclamp_btn = QPushButton("松开")
            self.unclamp_btn.clicked.connect(
                lambda: self.anchor_requested.emit(self._config.name, False)
            )
            add_op(self.unclamp_btn)
        root.addLayout(ops)

    # ------------------------------------------------------------------
    @property
    def axis_name(self) -> str:
        return self._config.name

    def jog_speed(self) -> float:
        return float(self.speed_spin.value())

    def _on_slider(self, value: int) -> None:
        dps = self.jog_speed() * float(value) / float(JOG_SLIDER_MAX)
        self.jog_changed.emit(self._config.name, dps)

    def _on_slider_released(self) -> None:
        self.jog_released.emit(self._config.name)

    # ------------------------------------------------------------------
    def update_snapshot(self, snapshot: AxisSnapshot) -> None:
        """刷新读数（主窗定时调用）。"""
        self.pos_label.setText(_fmt(snapshot.position, 2, "°"))
        self.speed_label.setText(_fmt(snapshot.speed, 1, "°/s"))

        if snapshot.online:
            self.online_label.setText("在线")
            self.online_label.setStyleSheet(_OK_STYLE)
        else:
            self.online_label.setText("离线")
            self.online_label.setStyleSheet(_ERROR_STYLE)

        self.mode_label.setText(_MODE_TEXT.get(snapshot.mode, snapshot.mode))
        self.temp_label.setText(
            "温度 —" if snapshot.temp is None else f"温度 {snapshot.temp:.0f}℃"
        )
        if snapshot.iq is not None:
            self.current_label.setText(f"电流 {snapshot.iq:.2f}A")
        elif snapshot.torque is not None:
            # 达妙反馈的是力矩（N·m），别再写成“电流”
            self.current_label.setText(f"扭矩 {snapshot.torque:.2f}N·m")
        else:
            self.current_label.setText("电流 —")
        if self._config.t_max is not None:
            self.current_label.setToolTip(
                f"力矩量程 t_max = {self._config.t_max:g} N·m（config）；"
                "若与厂家助手读数不一致，先核对 t_max 与单位"
            )
        else:
            self.current_label.setToolTip("")

        if snapshot.errors:
            self.error_label.setText("；".join(snapshot.errors))
            self.error_label.setStyleSheet(_ERROR_STYLE)
        elif snapshot.at_limit:
            self.error_label.setText("已到软限位")
            self.error_label.setStyleSheet(_LIMIT_WARN_STYLE)
        else:
            self.error_label.setText("")

        self._update_clamp(snapshot)

        # 松手按钮始终用危险色；已松手/失能时保持红色，避免以为它还锁着
        self.release_btn.setStyleSheet(_ERROR_STYLE)

    def _update_clamp(self, snapshot: AxisSnapshot) -> None:
        """锚点夹紧状态行 + 「夹紧」按钮文字/可用性。"""
        if self.clamp_label is None:
            return
        status = snapshot.clamp
        if status is None:
            self._clamp_active = False
            self.clamp_label.setText("夹紧：—")
            self.clamp_label.setStyleSheet("color:#555;")
            self.clamp_btn.setText("夹紧")
            return
        self._clamp_active = status.active
        self.clamp_label.setText(status.describe())
        if status.active:
            self.clamp_label.setStyleSheet(_LIMIT_WARN_STYLE)
        elif status.clamped:
            self.clamp_label.setStyleSheet(_OK_STYLE)
        elif status.phase in ("failed", "cancelled"):
            self.clamp_label.setStyleSheet(_ERROR_STYLE)
        else:
            self.clamp_label.setStyleSheet("color:#555;")
        self.clamp_btn.setText("夹紧中…" if status.active else "夹紧")

    def reset_jog(self) -> None:
        """急停/断开时静默回中（不发 sprung），并复位按住式按钮。"""
        self.jog_slider.reset_center()
        self.release_btn.cancel_hold(notify=False)
        self._clamp_active = False
        if self.clamp_label is not None:
            self.clamp_label.setText("夹紧：—")
            self.clamp_label.setStyleSheet("color:#555;")
            self.clamp_btn.setText("夹紧")

    def force_end_hold(self) -> None:
        """外部（失焦/急停）要求立刻结束按住；不发新的运动指令。"""
        self.jog_slider.reset_center()
        self.release_btn.cancel_hold(notify=False)

    def set_enabled_controls(self, enabled: bool) -> None:
        """未连接时把危险按钮置灰（急停按钮在主窗，永远可点）。"""
        if not enabled:
            self.release_btn.cancel_hold(notify=False)
        for widget in (
            self.jog_slider,
            self.hold_btn,
            self.release_btn,
            self.fault_btn,
            self.speed_spin,
        ):
            widget.setEnabled(enabled)
        if self._config.is_anchor:
            self.set_anchor_enabled(enabled)

    def set_anchor_enabled(self, enabled: bool) -> None:
        """单独控制锚点按钮（回放/示教中要置灰，避免误触发）。

        夹紧动作进行中：`夹紧` 置灰、`松开` 仍可用（用来中止）。
        """
        if not self._config.is_anchor:
            return
        self.clamp_btn.setEnabled(enabled and not self._clamp_active)
        self.unclamp_btn.setEnabled(enabled)


__all__ = ["AxisCard"]
