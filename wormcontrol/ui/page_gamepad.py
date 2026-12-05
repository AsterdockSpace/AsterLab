"""手柄设置页：一张“动作 × 页面”的绑定表。

设计口径（用户明确要求）：

- **行是动作**：J1 / J2 / …，以及“全轴保持 / 清故障 / 记录点 / 播放 …”；
- **列是页面**：点动、录制、示教、回放、空闲；某个功能在某页不可用就置灰；
- **点格子再动手柄**：动摇杆或按按键/扳机，程序自动判断输入类型；
- **电机轴**有正/反两个格子：

  - 摇杆轴 = 模拟量，正方向固定“右 / 上”，反方向自动取反；
  - 按键 / 扳机 = 固定速度，两个方向各绑一个输入（扳机过阈值算按下）。

这一页会暂停手柄动作（按 A 只是学习绑定），但 **Back 长按急停仍然有效**。
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from wormcontrol import paths
from wormcontrol.config import AppConfig
from wormcontrol.input.mapping import (
    BUTTON_INPUTS,
    HOLD_ACTIONS,
    STICK_SLOTS,
    XINPUT_PRESET,
    Mapping,
    action_allowed,
    load_mapping,
    save_mapping,
)
from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile
from wormcontrol.ui.touch import enable_touch_scrolling
from wormcontrol.ui.widgets.xbox_pad import XboxPadWidget

_MODE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("jog", "点动"),
    ("record", "录制"),
    ("teach", "示教"),
    ("playback", "回放"),
    ("idle", "空闲/其它"),
)
"""表头列：点动必须是第二列（用户口径），后面才是其它页面。"""

_COL_ACTION = 0
_COL_JOG = 1
_COL_SPEED = 1 + len(_MODE_COLUMNS)

_MODE_LABELS: dict[str, str] = {
    "record": "录制页",
    "jog": "点动页",
    "teach": "示教模式",
    "idle": "空闲/其它",
    "playback": "回放中",
}

_INPUT_LABELS: dict[str, str] = {
    "left_stick": "左摇杆",
    "right_stick": "右摇杆",
    "left_x": "左摇杆 →（右为正）",
    "left_y": "左摇杆 ↑（上为正）",
    "right_x": "右摇杆 →（右为正）",
    "right_y": "右摇杆 ↑（上为正）",
    "a": "A",
    "b": "B",
    "x": "X",
    "y": "Y",
    "lb": "LB",
    "rb": "RB",
    "start": "Start",
    "back": "Back",
    "dpad_up": "D-pad ↑",
    "dpad_down": "D-pad ↓",
    "dpad_left": "D-pad ←",
    "dpad_right": "D-pad →",
    "lt": "LT 扳机",
    "rt": "RT 扳机",
}

_ACTION_LABELS: dict[str, str] = {
    "record_point": "记录当前姿态",
    "delete_point": "删除选中点",
    "play": "播放",
    "stop_playback": "停止回放",
    "hold_all": "全轴保持",
    "step_prev": "上一个点",
    "step_next": "下一个点",
    "switch_page": "切换页面",
    "clear_fault": "清除故障",
    "anchor_clamp": "锚点夹紧",
    "anchor_release": "锚点松开",
    "teach_release": "松当前关节",
    "teach_all": "全部松手",
    "speed_down": "点动减速",
    "speed_up": "点动加速",
    "jog_stop": "停止点动",
}

_ACTION_HINTS: dict[str, str] = {
    "record_point": "按一下记一个点",
    "delete_point": "按一下删当前点",
    "play": "按一下开始播放",
    "stop_playback": "按一下停止",
    "hold_all": "按一下全轴保持",
    "step_prev": "按一下走到上一点",
    "step_next": "按一下走到下一点",
    "switch_page": "按一下切页面",
    "clear_fault": "按一下清故障",
    "anchor_clamp": "按一下夹紧",
    "anchor_release": "按一下松开",
    "teach_release": "按住松，松开回锁 · 会掉臂",
    "teach_all": "按住 1.5 秒松全部 · 会掉臂",
    "speed_down": "按住重复减速",
    "speed_up": "按住重复加速",
    "jog_stop": "按住停，摇杆无效",
}

_DANGER_ACTIONS = HOLD_ACTIONS


def _input_label(name: str) -> str:
    return _INPUT_LABELS.get(name, name)


def _binding_input_label(binding: object) -> str:
    """轴的正方向标签；勾了反向就把“右/上为正”改成相反方向。"""
    name = str(getattr(binding, "positive", "") or "")
    text = _input_label(name)
    if name in STICK_SLOTS and bool(getattr(binding, "invert", False)):
        text = text.replace("右为正", "左为正").replace("上为正", "下为正")
    return text


class BindingCell(QWidget):
    """表格里的一个绑定格子：点主按钮学习，点 × 清除。"""

    learn_requested = Signal()
    clear_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        self.main = QPushButton("未绑定")
        self.main.setCursor(Qt.CursorShape.PointingHandCursor)
        self.main.setMinimumHeight(27)
        self.main.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.main.clicked.connect(lambda: self.learn_requested.emit())
        row.addWidget(self.main, 1)
        self.clear_btn = QToolButton()
        self.clear_btn.setText("×")
        self.clear_btn.setFixedSize(20, 24)
        self.clear_btn.setToolTip("清除这个绑定")
        self.clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_btn.clicked.connect(lambda: self.clear_requested.emit())
        row.addWidget(self.clear_btn)
        self._bound = False
        self._auto = False
        self._apply_style()

    def set_binding(
        self,
        text: str,
        *,
        bound: bool = False,
        warning: bool = False,
        danger: bool = False,
        auto: bool = False,
        enabled: bool = True,
    ) -> None:
        self._bound = bool(bound)
        self._auto = bool(auto)
        self.main.setText(str(text))
        self.main.setEnabled(bool(enabled) and not auto)
        self.main.setCursor(
            Qt.CursorShape.ArrowCursor
            if auto or not enabled
            else Qt.CursorShape.PointingHandCursor
        )
        self.clear_btn.setVisible(self._bound and not auto and enabled)
        self._warning = bool(warning)
        self._danger = bool(danger)
        self._apply_style()

    def _apply_style(self) -> None:
        if self._auto:
            style = (
                "QPushButton { text-align:left; padding:2px 6px; color:#777;"
                "background:#f5f5f5; border:1px dashed #cfcfcf; border-radius:4px; }"
            )
        elif self._bound and self._danger:
            style = (
                "QPushButton { text-align:left; padding:2px 6px; color:#b00020;"
                "background:#fff1f0; border:1px solid #ef9a9a; border-radius:4px; }"
                "QPushButton:hover { background:#ffe3e0; }"
            )
        elif self._bound:
            style = (
                "QPushButton { text-align:left; padding:2px 6px; color:#0d47a1;"
                "background:#e3f2fd; border:1px solid #90caf9; border-radius:4px; }"
                "QPushButton:hover { background:#d3eafd; }"
            )
        elif getattr(self, "_warning", False):
            style = (
                "QPushButton { text-align:left; padding:2px 6px; color:#8a5a00;"
                "background:#fff3e0; border:1px solid #ffb74d; border-radius:4px; }"
                "QPushButton:hover { background:#ffe8c7; }"
            )
        else:
            style = (
                "QPushButton { text-align:left; padding:2px 6px; color:#555;"
                "background:#fafafa; border:1px dashed #cfcfcf; border-radius:4px; }"
                "QPushButton:hover { background:#eef5fb; border:1px solid #90caf9; }"
            )
        self.main.setStyleSheet(style)


class GamepadPage(QWidget):
    """手柄设置页：动作 × 页面，点格子学习输入。"""

    status = Signal(str)
    error = Signal(str)

    _TICK_MS = 50
    _LEARN_TIMEOUT_S = 10.0
    _STICK_THRESHOLD = 0.65

    def __init__(
        self,
        config: AppConfig,
        parent: Optional[QWidget] = None,
        *,
        profile: Optional[UiProfile] = None,
        mapping_path: Optional[Path] = None,
    ) -> None:
        super().__init__(parent)
        self.profile = profile or DESKTOP_PROFILE
        self._config = config
        # 关节在前、锚点在后：用户找 J1/J2 时不用先跨过 L0
        self._axis_order = [axis.name for axis in config.axes if not axis.is_anchor]
        self._axis_order += [axis.name for axis in config.axes if axis.is_anchor]
        self._mapping_path = (
            Path(mapping_path) if mapping_path is not None else paths.gamepad_path()
        )

        self._saved = load_mapping(self._mapping_path)
        self._draft = self._clone(self._saved)
        self._bridge = None
        self._loading = False
        self._learning: Optional[dict[str, object]] = None
        self._learning_prev = None
        self._learning_until = 0.0
        self._selected_control = ""
        self._axis_rows: dict[str, int] = {}
        self._action_rows: dict[str, int] = {}

        root = QVBoxLayout(self)
        margin = int(self.profile.margin)
        root.setContentsMargins(margin, margin, margin, margin)
        root.setSpacing(self.profile.spacing)

        header = self._build_header()
        top_panel = self._build_top_panel()
        table = self._build_table()
        footer = self._build_footer()
        if self.profile.touch:
            # 掌机档：说明/手柄图收在左栏，表格拿整列高度（原来表格只剩 2 行）。
            left = QWidget()
            left.setObjectName("gamepadSidePanel")
            left.setFixedWidth(int(self.profile.side_panel_width))
            left_layout = QVBoxLayout(left)
            left_layout.setContentsMargins(0, 0, 0, 0)
            left_layout.setSpacing(self.profile.spacing)
            left_layout.addWidget(header)
            left_layout.addWidget(top_panel)
            left_layout.addStretch(1)

            body = QHBoxLayout()
            body.setSpacing(self.profile.spacing)
            body.addWidget(left)
            right = QVBoxLayout()
            right.setContentsMargins(0, 0, 0, 0)
            right.setSpacing(self.profile.spacing)
            right.addWidget(table, 1)
            right.addWidget(footer)
            body.addLayout(right, 1)
            root.addLayout(body, 1)
        else:
            root.addWidget(header)
            root.addWidget(top_panel)
            root.addWidget(table, 1)
            root.addWidget(footer)

        # 重建表格用成员定时器：页面销毁时它会跟着销毁，不会在 deleteLater 之后
        # 回调到一个已经析构的 Qt 对象。
        self._rebuild_timer = QTimer(self)
        self._rebuild_timer.setSingleShot(True)
        self._rebuild_timer.timeout.connect(self._rebuild_table)
        self._refresh_all()
        self._timer = QTimer(self)
        self._timer.setInterval(self._TICK_MS)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    # ------------------------------------------------------------------
    # 组装
    # ------------------------------------------------------------------
    def _build_header(self) -> QWidget:
        host = QWidget()
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self.connection_dot = QLabel("●")
        self.connection_dot.setStyleSheet("color:#9e9e9e;font-size:14pt;")
        row.addWidget(self.connection_dot)

        self.connection_label = QLabel("手柄未连接")
        self.connection_label.setStyleSheet("font-weight:600;")
        self.connection_label.setWordWrap(True)
        row.addWidget(self.connection_label)

        hint = QLabel(
            "点格子 → 动摇杆/按手柄键；摇杆是模拟量，按键/扳机是固定速度。"
            "Back 长按急停固定不可改；这一页会暂停其它手柄动作。"
        )
        hint.setStyleSheet("color:#666;")
        hint.setWordWrap(True)
        if self.profile.touch:
            # 掌机档这一行只有 300px 宽：长句会撑成五六行，改成只看「?」
            hint.setVisible(False)
        row.addWidget(hint, 1)

        help_btn = QPushButton("?")
        help_btn.setFixedWidth(44)
        help_btn.setToolTip("手柄设置说明")
        help_btn.clicked.connect(self._on_help)
        row.addWidget(help_btn)
        return host

    def _build_top_panel(self) -> QWidget:
        host = QFrame()
        host.setObjectName("gamepadTopPanel")
        host.setStyleSheet(
            "#gamepadTopPanel { background:#f7f9fb; border:1px solid #e0e6ec;"
            " border-radius:6px; }"
        )
        if self.profile.touch:
            # 左栏里竖着放：手柄图在上、说明在下
            row: QHBoxLayout | QVBoxLayout = QVBoxLayout(host)
            row.setContentsMargins(8, 6, 8, 6)
            row.setSpacing(6)
        else:
            row = QHBoxLayout(host)
            row.setContentsMargins(8, 6, 8, 6)
            row.setSpacing(10)

        pad_panel = QWidget()
        if self.profile.touch:
            pad_panel.setMinimumWidth(0)
        else:
            pad_panel.setMinimumWidth(290)
            pad_panel.setMaximumWidth(350)
        pad_layout = QVBoxLayout(pad_panel)
        pad_layout.setContentsMargins(0, 0, 0, 0)
        pad_layout.setSpacing(2)
        self.pad = XboxPadWidget(compact=True)
        self.pad.setMinimumHeight(155)
        self.pad.control_clicked.connect(self._on_control_clicked)
        pad_layout.addWidget(self.pad, 1)
        self.pad_caption = QLabel("插上手柄后，摇杆会动、按键会亮。")
        self.pad_caption.setStyleSheet("color:#666;")
        self.pad_caption.setWordWrap(True)
        pad_layout.addWidget(self.pad_caption)
        row.addWidget(pad_panel, 0)

        info = QWidget()
        info_layout = QVBoxLayout(info)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(4)
        self.learn_title = QLabel("点表格里的格子开始学习")
        self.learn_title.setStyleSheet("font-weight:700;font-size:12pt;color:#0d47a1;")
        self.learn_title.setWordWrap(True)
        info_layout.addWidget(self.learn_title)

        self.learn_detail = QLabel(
            "先点「＋/－」或页面格子，然后动摇杆或按手柄键。\n"
            "摇杆轴会自动带上反方向；按键/扳机需要再设一个反方向。"
        )
        self.learn_detail.setStyleSheet("color:#444;")
        self.learn_detail.setWordWrap(True)
        info_layout.addWidget(self.learn_detail, 1)

        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.cancel_learn_btn = QPushButton("取消学习")
        self.cancel_learn_btn.setVisible(False)
        self.cancel_learn_btn.clicked.connect(lambda: self._cancel_learning())
        actions.addWidget(self.cancel_learn_btn)
        actions.addStretch(1)
        info_layout.addLayout(actions)

        self.legend_label = QLabel(
            "图例：蓝=已绑定；橙=缺反方向；红=会松力矩的功能。"
            " 摇杆固定右/上为正，反了勾轴左边的「反向」。"
        )
        self.legend_label.setStyleSheet("color:#777;font-size:8pt;")
        self.legend_label.setWordWrap(True)
        info_layout.addWidget(self.legend_label)
        if self.profile.touch:
            row.addWidget(info)
        else:
            row.addWidget(info, 1)
        return host

    def _build_table(self) -> QWidget:
        self.binding_table = QTableWidget(0, _COL_SPEED + 1)
        self.binding_table.setObjectName("gamepadBindingTable")
        headers = ["动作"] + [label for _mode, label in _MODE_COLUMNS] + ["速度"]
        self.binding_table.setHorizontalHeaderLabels(headers)
        self.binding_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        # 不选行：格子里已经有按钮，选中高亮会把灰色格子染成一块深蓝，反而像“可用”
        self.binding_table.setSelectionMode(
            QAbstractItemView.SelectionMode.NoSelection
        )
        self.binding_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.binding_table.setAlternatingRowColors(True)
        self.binding_table.setShowGrid(False)
        self.binding_table.verticalHeader().setVisible(False)
        header = self.binding_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        if self.profile.touch:
            # 左栏拿走 300px 后，表格只剩 840 左右：固定列宽 + 最后一列吃掉余量，
            # 四个页面列各 88px（「未绑定」+ × 刚好放得下），避免横向滚动条。
            header.setMinimumSectionSize(88)
            self.binding_table.setColumnWidth(_COL_ACTION, 140)
            self.binding_table.setColumnWidth(_COL_JOG, 210)
            self.binding_table.setColumnWidth(_COL_SPEED, 100)
            for index in range(2, _COL_SPEED):
                header.setSectionResizeMode(index, QHeaderView.ResizeMode.Interactive)
                self.binding_table.setColumnWidth(index, 88)
            header.setStretchLastSection(True)
            self.binding_table.setStyleSheet(
                "#gamepadBindingTable QPushButton { min-width: 66px;"
                " padding: 2px 4px; font-size: 10pt; }"
            )
        else:
            self.binding_table.setColumnWidth(_COL_ACTION, 170)
            self.binding_table.setColumnWidth(_COL_JOG, 300)
            self.binding_table.setColumnWidth(_COL_SPEED, 105)
            for index in range(2, 6):
                header.setSectionResizeMode(index, QHeaderView.ResizeMode.Stretch)
        self.binding_table.setMinimumHeight(180)
        enable_touch_scrolling(self.binding_table, touch=self.profile.touch)
        return self.binding_table

    def _build_footer(self) -> QWidget:
        host = QWidget()
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self.dirty_label = QLabel("")
        self.dirty_label.setStyleSheet("color:#b26a00;font-weight:600;")
        row.addWidget(self.dirty_label, 1)

        self.reload_btn = QPushButton("重新读取")
        self.reload_btn.setToolTip("丢掉未保存的修改，重新读 gamepad.json")
        self.reload_btn.clicked.connect(self._on_reload)
        row.addWidget(self.reload_btn)

        self.default_btn = QPushButton("恢复默认")
        self.default_btn.setToolTip("恢复 Xbox 标准布局（不会立刻写盘）")
        self.default_btn.clicked.connect(self._on_default)
        row.addWidget(self.default_btn)

        self.save_btn = QPushButton("保存并生效")
        self.save_btn.setStyleSheet(
            "background:#2e7d32;color:white;font-weight:700;padding:6px 16px;"
        )
        self.save_btn.clicked.connect(self._on_save)
        row.addWidget(self.save_btn)
        return host

    # ------------------------------------------------------------------
    # 显示 / 隐藏
    # ------------------------------------------------------------------
    def showEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        timer = getattr(self, "_timer", None)
        if timer is not None:
            timer.start()
        super().showEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        # 切走页面时把学习状态收掉，免得在别的页面按键被这里悄悄学走
        self._cancel_learning(notify=False)
        timer = getattr(self, "_timer", None)
        if timer is not None:
            timer.stop()
        super().hideEvent(event)

    # ------------------------------------------------------------------
    # 外部接线
    # ------------------------------------------------------------------
    def bind_gamepad(self, bridge: object) -> None:
        self._bridge = bridge
        self._on_tick()

    @property
    def mapping(self) -> Mapping:
        return self._draft

    @property
    def dirty(self) -> bool:
        return self._draft != self._saved

    # ------------------------------------------------------------------
    # 刷新
    # ------------------------------------------------------------------
    @staticmethod
    def _clone(mapping: Mapping) -> Mapping:
        return Mapping.from_json(mapping.to_json())

    def _refresh_all(self) -> None:
        self._cancel_learning(notify=False)
        self._loading = True
        try:
            self._rebuild_table()
            self._refresh_dirty()
            self._update_learn_banner()
        finally:
            self._loading = False

    def _schedule_rebuild(self) -> None:
        self._rebuild_timer.start(0)

    def _rebuild_table(self) -> None:
        scroll = self.binding_table.verticalScrollBar().value()
        self._loading = True
        try:
            self.binding_table.setRowCount(0)
            self._axis_rows.clear()
            self._action_rows.clear()
            row = 0

            def add_group(title: str) -> None:
                nonlocal row
                self.binding_table.insertRow(row)
                item = QTableWidgetItem(title)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                item.setBackground(QColor("#eef2f7"))
                item.setForeground(QColor("#37474f"))
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                self.binding_table.setItem(row, 0, item)
                self.binding_table.setSpan(row, 0, 1, _COL_SPEED + 1)
                self.binding_table.setRowHeight(row, 28 if self.profile.touch else 24)
                row += 1

            add_group("电机轴（点动页）")
            for axis in self._axis_order:
                self._add_axis_row(row, axis)
                self._axis_rows[axis] = row
                row += 1

            anchor_rows = self._anchor_rows()
            if anchor_rows:
                add_group("锚点（点动页）")
                for action, label in anchor_rows:
                    self._add_action_row(row, action, label)
                    self._action_rows[action] = row
                    row += 1

            for title, items in self._action_groups():
                visible = [
                    (action, label)
                    for action, label in items
                    if any(action_allowed(mode, action) for mode, _ in _MODE_COLUMNS)
                ]
                if not visible:
                    continue
                add_group(title)
                for action, label in visible:
                    self._add_action_row(row, action, label)
                    self._action_rows[action] = row
                    row += 1

            self.binding_table.verticalScrollBar().setValue(scroll)
        finally:
            self._loading = False
        self._refresh_dirty()

    def _anchor_rows(self) -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = []
        for axis in self._axis_order:
            config = next((item for item in self._config.axes if item.name == axis), None)
            if config is None or not config.is_anchor:
                continue
            rows.append((f"anchor_clamp:{axis}", f"锚点 {axis} 夹紧"))
            rows.append((f"anchor_release:{axis}", f"锚点 {axis} 松开"))
        return rows

    def _action_groups(self) -> list[tuple[str, list[tuple[str, str]]]]:
        return [
            (
                "点动页",
                [
                    ("clear_fault", _ACTION_LABELS["clear_fault"]),
                    ("jog_stop", _ACTION_LABELS["jog_stop"]),
                    ("speed_down", _ACTION_LABELS["speed_down"]),
                    ("speed_up", _ACTION_LABELS["speed_up"]),
                ],
            ),
            (
                "录制 / 回放",
                [
                    ("record_point", _ACTION_LABELS["record_point"]),
                    ("delete_point", _ACTION_LABELS["delete_point"]),
                    ("play", _ACTION_LABELS["play"]),
                    ("stop_playback", _ACTION_LABELS["stop_playback"]),
                    ("step_prev", _ACTION_LABELS["step_prev"]),
                    ("step_next", _ACTION_LABELS["step_next"]),
                ],
            ),
            (
                "示教",
                [
                    ("teach_release", _ACTION_LABELS["teach_release"]),
                    ("teach_all", _ACTION_LABELS["teach_all"]),
                ],
            ),
            (
                "安全 / 通用",
                [
                    ("hold_all", _ACTION_LABELS["hold_all"]),
                    ("switch_page", _ACTION_LABELS["switch_page"]),
                ],
            ),
        ]

    def _add_axis_row(self, row: int, axis: str) -> None:
        self.binding_table.insertRow(row)
        binding = self._draft.axis_binding(axis)
        is_anchor = any(item.name == axis and item.is_anchor for item in self._config.axes)
        role = "锚点" if is_anchor else "关节"
        kind = "模拟量" if binding is not None and binding.analog else "按键/扳机"
        if binding is None:
            kind = "未绑定"

        name = QLabel(axis)
        name.setStyleSheet("font-weight:700;font-size:10pt;")
        sub = QLabel(f"{role} · {kind}")
        sub.setStyleSheet("color:#777;font-size:8pt;")
        invert = QCheckBox("反向")
        invert.setToolTip("勾上后这根轴的正负反过来")
        invert.setEnabled(binding is not None)
        if binding is not None:
            invert.setChecked(bool(binding.invert))
        invert.toggled.connect(
            lambda checked, a=axis: self._on_axis_invert(a, checked)
        )

        action_host = QWidget()
        if self.profile.touch:
            # 两行：J1 / 「反向」在上，「关节 · 模拟量」在下（窄列也放得下）
            box = QVBoxLayout(action_host)
            box.setContentsMargins(4, 2, 4, 2)
            box.setSpacing(0)
            top_line = QHBoxLayout()
            top_line.setSpacing(4)
            top_line.addWidget(name)
            top_line.addStretch(1)
            top_line.addWidget(invert)
            box.addLayout(top_line)
            box.addWidget(sub)
        else:
            action_line = QHBoxLayout(action_host)
            action_line.setContentsMargins(4, 2, 4, 2)
            action_line.setSpacing(4)
            action_line.addWidget(name)
            action_line.addWidget(sub, 1)
            action_line.addWidget(invert)
        self.binding_table.setCellWidget(row, 0, action_host)

        jog_host = QWidget()
        jog_line = QHBoxLayout(jog_host)
        jog_line.setContentsMargins(3, 2, 3, 2)
        jog_line.setSpacing(4)
        pos_cell = BindingCell()
        neg_cell = BindingCell()
        pos_text = "＋ 未绑定"
        pos_bound = False
        if binding is not None and binding.positive:
            pos_text = "＋ " + _binding_input_label(binding)
            pos_bound = True
        pos_cell.set_binding(pos_text, bound=pos_bound)
        pos_cell.learn_requested.connect(
            lambda a=axis: self._start_learn_axis(a, "positive")
        )
        pos_cell.clear_requested.connect(lambda a=axis: self._clear_axis(a, "positive"))

        neg_text = "－ 未绑定"
        neg_bound = False
        neg_auto = False
        neg_warning = False
        if binding is not None and binding.analog:
            neg_text = "－ 自动反向"
            neg_auto = True
            neg_bound = True
        elif binding is not None and binding.negative:
            neg_text = "－ " + _input_label(binding.negative)
            neg_bound = True
        elif binding is not None and binding.positive:
            neg_text = "－ 缺反向"
            neg_warning = True
        neg_cell.set_binding(
            neg_text,
            bound=neg_bound,
            warning=neg_warning,
            auto=neg_auto,
            enabled=bool(binding is not None) and not neg_auto,
        )
        neg_cell.learn_requested.connect(
            lambda a=axis: self._start_learn_axis(a, "negative")
        )
        neg_cell.clear_requested.connect(lambda a=axis: self._clear_axis(a, "negative"))
        jog_line.addWidget(pos_cell, 1)
        jog_line.addWidget(neg_cell, 1)
        self.binding_table.setCellWidget(row, _COL_JOG, jog_host)

        for column in range(2, 6):
            self._gray_cell(row, column)

        speed = QDoubleSpinBox()
        speed.setRange(0.1, 60.0)
        speed.setDecimals(1)
        speed.setSingleStep(0.5)
        speed.setSuffix(" °/s")
        speed.setValue(binding.speed_deg_s if binding is not None else 8.0)
        speed.setEnabled(binding is not None)
        speed.setToolTip("摇杆满杆 / 按键固定的速度；最终仍会被限位与轴限速夹住")
        speed.valueChanged.connect(
            lambda value, a=axis: self._on_axis_speed(a, float(value))
        )
        self.binding_table.setCellWidget(row, _COL_SPEED, speed)
        self.binding_table.setRowHeight(row, 58 if self.profile.touch else 48)

    def _add_action_row(self, row: int, action: str, label: str) -> None:
        self.binding_table.insertRow(row)
        hint = _ACTION_HINTS.get(action, "")
        action_host = QWidget()
        line = QVBoxLayout(action_host)
        line.setContentsMargins(4, 2, 4, 2)
        line.setSpacing(0)
        name = QLabel(label)
        name.setStyleSheet(
            "font-weight:600;color:#b00020;"
            if action in _DANGER_ACTIONS
            else "font-weight:600;"
        )
        line.addWidget(name)
        if hint:
            sub = QLabel(hint)
            sub.setStyleSheet("color:#777;font-size:8pt;")
            line.addWidget(sub)
        self.binding_table.setCellWidget(row, 0, action_host)

        available = [
            mode for mode, _label in _MODE_COLUMNS if action_allowed(mode, action)
        ]
        for column, (mode, _label) in enumerate(_MODE_COLUMNS, start=1):
            if mode not in available:
                self._gray_cell(row, column)
                continue
            bound = self._draft.button_for(mode, action)
            cell = BindingCell()
            cell.set_binding(
                _input_label(bound) if bound else "未绑定",
                bound=bool(bound),
                danger=action in _DANGER_ACTIONS,
            )
            cell.learn_requested.connect(
                lambda m=mode, a=action: self._start_learn_action(m, a)
            )
            cell.clear_requested.connect(
                lambda m=mode, a=action: self._clear_action(m, a)
            )
            self.binding_table.setCellWidget(row, column, cell)

        self._gray_cell(row, _COL_SPEED)
        self.binding_table.setRowHeight(row, 54 if self.profile.touch else 38)

    def _gray_cell(self, row: int, column: int) -> None:
        item = QTableWidgetItem("—")
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setBackground(QColor("#f7f7f7"))
        item.setForeground(QColor("#bdbdbd"))
        self.binding_table.setItem(row, column, item)

    def _refresh_dirty(self) -> None:
        missing = [
            axis
            for axis, binding in self._draft.axis_bindings.items()
            if binding.positive and not binding.analog and not binding.negative
        ]
        is_dirty = self.dirty
        text = "● 有未保存的修改" if is_dirty else "已保存，与 gamepad.json 一致"
        if missing:
            text += f" · {len(missing)} 根轴缺反方向（{ '、'.join(missing[:3]) }"
            if len(missing) > 3:
                text += "…"
            text += "）"
        self.dirty_label.setText(text)
        self.dirty_label.setStyleSheet(
            "color:#b26a00;font-weight:600;" if is_dirty or missing else "color:#2e7d32;"
        )
        self.save_btn.setEnabled(is_dirty)

    # ------------------------------------------------------------------
    # 学习
    # ------------------------------------------------------------------
    def _connected_state(self) -> bool:
        bridge = self._bridge
        if bridge is None:
            return False
        return bool(getattr(bridge, "last_state", None) is not None)

    def _start_learn_axis(self, axis: str, direction: str) -> None:
        if not self._connected_state():
            self.status.emit("手柄未连接：先插上 Xbox 手柄，再点格子学习。")
            return
        binding = self._draft.axis_binding(axis)
        if direction == "negative" and (binding is None or binding.analog):
            self.status.emit("这根轴的正方向是摇杆，反方向已经自动取反，不用单独设。")
            return
        self._begin_learning(
            {
                "kind": "axis",
                "axis": axis,
                "direction": direction,
                "positive": binding.positive if binding is not None else "",
            }
        )

    def _start_learn_action(self, mode: str, action: str) -> None:
        if not self._connected_state():
            self.status.emit("手柄未连接：先插上 Xbox 手柄，再点格子学习。")
            return
        self._begin_learning(
            {
                "kind": "action",
                "mode": mode,
                "action": action,
            }
        )

    def _begin_learning(self, payload: dict[str, object]) -> None:
        self._cancel_learning(notify=False)
        self._learning = dict(payload)
        self._learning_prev = (
            self._bridge.last_state if self._bridge is not None else None
        )
        self._learning_until = time.monotonic() + self._LEARN_TIMEOUT_S
        self.cancel_learn_btn.setVisible(True)
        self._update_learn_banner()

    def _cancel_learning(self, *, notify: bool = True) -> None:
        if self._learning is None:
            return
        self._learning = None
        self._learning_prev = None
        self._learning_until = 0.0
        self.cancel_learn_btn.setVisible(False)
        self._update_learn_banner()
        if notify:
            self.status.emit("已取消学习")

    def _update_learn_banner(self) -> None:
        learning = self._learning
        if learning is None:
            self.learn_title.setText("点表格里的格子开始学习")
            self.learn_detail.setText(
                "先点「＋/－」或页面格子，然后动摇杆或按手柄键。\n"
                "摇杆轴会自动带上反方向；按键/扳机需要再设一个反方向。"
            )
            return
        if learning.get("kind") == "axis":
            axis = str(learning.get("axis", ""))
            direction = str(learning.get("direction", "positive"))
            if direction == "positive":
                self.learn_title.setText(f"正在学习：{axis} 正方向")
                self.learn_detail.setText(
                    "请把摇杆往正方向推到底，或按一个键/扳机。\n"
                    "摇杆（模拟量）会自动把反方向设为同一根轴；"
                    "按键/扳机还会再让你设反方向。"
                )
            else:
                positive = _input_label(str(learning.get("positive", "")))
                self.learn_title.setText(f"正在学习：{axis} 反方向")
                self.learn_detail.setText(
                    f"正方向已记：{positive}。现在按另一个键/扳机作为反方向。\n"
                    "反方向不能用摇杆，也不能和正方向同一个键。"
                )
        else:
            mode = str(learning.get("mode", "jog"))
            action = str(learning.get("action", ""))
            label = self._action_label(action)
            self.learn_title.setText(f"正在学习：{_MODE_LABELS.get(mode, mode)} · {label}")
            self.learn_detail.setText(
                "请按一个键/扳机（这个功能不能用摇杆）。\n"
                "Back 固定为长按急停，不能绑。"
            )

    def _poll_learning(self, state: object) -> None:
        learning = self._learning
        if learning is None:
            return
        if time.monotonic() > self._learning_until:
            if learning.get("kind") == "axis" and learning.get("direction") == "negative":
                self.status.emit("反方向学习超时：正方向已保存，反方向还空着，可以再点 － 格子补。")
            else:
                self.status.emit("学习超时：没有读到输入，已取消。")
            self._cancel_learning(notify=False)
            self._schedule_rebuild()
            return
        if state is None:
            self._learning_prev = None
            return
        previous = self._learning_prev
        self._learning_prev = state
        if previous is None:
            # 学习开始那一拍只建基线，避免把正按着的键当成新按下
            return

        try:
            back_down = bool(state.pressed("back"))
            back_was = bool(previous.pressed("back"))
        except Exception:
            back_down = back_was = False
        if back_down and not back_was:
            self.status.emit("Back 固定为长按急停，不能绑别的功能。")
            self._cancel_learning(notify=False)
            return

        stick = self._new_stick(state, previous)
        if stick:
            self._on_learn_stick(stick)
            return

        for name in BUTTON_INPUTS:
            try:
                down = self._input_down(state, name)
                was = self._input_down(previous, name)
            except Exception:
                continue
            if down and not was:
                self._on_learn_button(name)
                return

    def _new_stick(self, state: object, previous: object) -> str:
        best = ""
        best_value = self._STICK_THRESHOLD
        for slot in STICK_SLOTS:
            try:
                current = abs(float(getattr(state, slot, 0.0)))
                before = abs(float(getattr(previous, slot, 0.0)))
            except (TypeError, ValueError):
                continue
            if current >= best_value and before < self._STICK_THRESHOLD:
                best = slot
                best_value = current
        return best

    def _input_down(self, state: object, name: str) -> bool:
        if name in ("lt", "rt"):
            return float(state.trigger(name)) >= 0.5  # type: ignore[attr-defined]
        return bool(state.pressed(name))  # type: ignore[attr-defined]

    def _on_learn_stick(self, slot: str) -> None:
        learning = self._learning
        if learning is None:
            return
        if learning.get("kind") != "axis":
            self.status.emit("这个功能只能绑按键/扳机；摇杆只用于电机轴。")
            self._cancel_learning(notify=False)
            return
        if learning.get("direction") != "positive":
            self.status.emit("反方向请按键/扳机；摇杆只用于正方向。")
            return
        axis = str(learning.get("axis", ""))
        owner = self._axis_input_owner(slot, exclude=axis)
        if owner:
            self.status.emit(f"{_input_label(slot)} 已经绑给 {owner}，先清掉那根轴。")
            return
        if self._draft.action_for("jog", slot):
            self.status.emit(f"{_input_label(slot)} 在点动页已经绑了功能，先清掉。")
            return
        old = self._draft.axis_binding(axis)
        speed = old.speed_deg_s if old is not None else 8.0
        invert = old.invert if old is not None else False
        self._draft = self._draft.with_axis_binding(
            axis,
            positive=slot,
            negative=slot,
            invert=invert,
            speed_deg_s=speed,
        )
        self._cancel_learning(notify=False)
        self._schedule_rebuild()
        self._refresh_dirty()
        self.status.emit(
            f"{axis} 已绑 {_input_label(slot)}（模拟量，右/上为正；反方向自动取反）"
        )

    def _on_learn_button(self, input_name: str) -> None:
        learning = self._learning
        if learning is None:
            return
        if learning.get("kind") == "axis":
            self._learn_axis_button(learning, input_name)
            return

        mode = str(learning.get("mode", "jog"))
        action = str(learning.get("action", ""))
        owner = self._axis_input_owner(input_name)
        notes: list[str] = []
        if mode == "jog" and owner:
            # 同一页里一个输入只能干一件事：新功能接管，轴绑定让位
            used_axis = owner
            self._release_input_from_axis(owner, input_name)
            notes.append(f"{used_axis} 的轴绑定已让位")
        old_action = self._draft.action_for(mode, input_name)
        self._draft = self._draft.with_button(mode, input_name, action)
        self._cancel_learning(notify=False)
        self._schedule_rebuild()
        self._refresh_dirty()
        if old_action and old_action != action:
            notes.append(
                f"原来绑的是「{self._action_label(old_action)}」"
            )
        extra = f"（{'；'.join(notes)}）" if notes else ""
        self.status.emit(
            f"已把「{self._action_label(action)}」绑到 {_input_label(input_name)}"
            f"（{_MODE_LABELS.get(mode, mode)}）{extra}"
        )

    def _learn_axis_button(
        self, learning: dict[str, object], input_name: str
    ) -> None:
        axis = str(learning.get("axis", ""))
        direction = str(learning.get("direction", "positive"))
        positive = str(learning.get("positive", ""))
        if direction == "negative" and input_name == positive:
            self.status.emit("反方向不能和正方向是同一个键。")
            return
        owner = self._axis_input_owner(input_name, exclude=axis)
        if owner:
            self.status.emit(
                f"{_input_label(input_name)} 已经绑给 {owner}，先清掉那根轴。"
            )
            return
        existing_action = self._draft.action_for("jog", input_name)
        notes: list[str] = []
        if existing_action:
            # 同一页里一个输入只能干一件事：轴接管，原功能让位
            self._draft = self._draft.clear_action("jog", existing_action)
            notes.append(
                f"原来绑的是「{self._action_label(existing_action)}」"
            )

        old = self._draft.axis_binding(axis)
        speed = old.speed_deg_s if old is not None else 8.0
        invert = old.invert if old is not None else False

        if direction == "positive":
            if input_name in STICK_SLOTS:
                self._draft = self._draft.with_axis_binding(
                    axis,
                    positive=input_name,
                    negative=input_name,
                    invert=invert,
                    speed_deg_s=speed,
                )
                self._cancel_learning(notify=False)
                self._schedule_rebuild()
                self._refresh_dirty()
                extra = f"（{'；'.join(notes)}）" if notes else ""
                self.status.emit(
                    f"{axis} 已绑 {_input_label(input_name)}（模拟量，反方向自动取反）{extra}"
                )
                return

            self._draft = self._draft.with_axis_binding(
                axis,
                positive=input_name,
                negative="",
                invert=invert,
                speed_deg_s=speed,
            )
            learning["direction"] = "negative"
            learning["positive"] = input_name
            self._learning_until = time.monotonic() + self._LEARN_TIMEOUT_S
            self._update_learn_banner()
            self._schedule_rebuild()
            self._refresh_dirty()
            extra = f"（{'；'.join(notes)}）" if notes else ""
            self.status.emit(
                f"{axis} 正方向已记 {_input_label(input_name)}；现在按反方向的键/扳机。{extra}"
            )
            return

        # 反方向
        self._draft = self._draft.with_axis_binding(
            axis,
            positive=positive or (old.positive if old is not None else ""),
            negative=input_name,
            invert=invert,
            speed_deg_s=speed,
        )
        self._cancel_learning(notify=False)
        self._schedule_rebuild()
        self._refresh_dirty()
        extra = f"（{'；'.join(notes)}）" if notes else ""
        self.status.emit(
            f"{axis} 已绑：正 {_input_label(positive)} / 反 {_input_label(input_name)}{extra}"
        )

    def _axis_input_owner(self, input_name: str, *, exclude: str = "") -> str:
        for axis, binding in self._draft.axis_bindings.items():
            if axis == exclude:
                continue
            if input_name in binding.inputs():
                return axis
        return ""

    def _release_input_from_axis(self, axis: str, input_name: str) -> None:
        """把一个输入从某根轴上摘掉（只摘对应方向，别误伤另一头）。"""
        binding = self._draft.axis_binding(axis)
        if binding is None:
            return
        if binding.analog or binding.positive == input_name:
            self._draft = self._draft.clear_axis_binding(axis)
            return
        if binding.negative == input_name:
            self._draft = self._draft.with_axis_binding(
                axis,
                positive=binding.positive,
                negative="",
                invert=binding.invert,
                speed_deg_s=binding.speed_deg_s,
            )

    # ------------------------------------------------------------------
    # 清除 / 速度 / 反向
    # ------------------------------------------------------------------
    def _clear_axis(self, axis: str, direction: str) -> None:
        binding = self._draft.axis_binding(axis)
        if binding is None:
            return
        if direction == "positive" or binding.analog:
            self._draft = self._draft.clear_axis_binding(axis)
        else:
            self._draft = self._draft.with_axis_binding(
                axis,
                positive=binding.positive,
                negative="",
                invert=binding.invert,
                speed_deg_s=binding.speed_deg_s,
            )
        self._schedule_rebuild()
        self._refresh_dirty()
        self.status.emit(f"{axis} 的绑定已清除")

    def _clear_action(self, mode: str, action: str) -> None:
        self._draft = self._draft.clear_action(mode, action)
        self._schedule_rebuild()
        self._refresh_dirty()
        self.status.emit(
            f"「{self._action_label(action)}」在 {_MODE_LABELS.get(mode, mode)} 的绑定已清除"
        )

    def _on_axis_invert(self, axis: str, checked: bool) -> None:
        if self._loading:
            return
        binding = self._draft.axis_binding(axis)
        if binding is None:
            return
        self._draft = self._draft.with_axis_binding(
            axis,
            positive=binding.positive,
            negative=binding.negative,
            invert=bool(checked),
            speed_deg_s=binding.speed_deg_s,
        )
        self._refresh_dirty()
        self._schedule_rebuild()
        self.status.emit(f"{axis} 已{'反向' if checked else '恢复正向'}")

    def _on_axis_speed(self, axis: str, value: float) -> None:
        if self._loading:
            return
        binding = self._draft.axis_binding(axis)
        if binding is None:
            return
        self._draft = self._draft.with_axis_binding(
            axis,
            positive=binding.positive,
            negative=binding.negative,
            invert=binding.invert,
            speed_deg_s=float(value),
        )
        self._refresh_dirty()

    # ------------------------------------------------------------------
    # 手柄图点击
    # ------------------------------------------------------------------
    def _on_control_clicked(self, name: str) -> None:
        self._selected_control = name
        self.pad.set_highlight(name)
        inputs: list[str]
        if name == "left_stick":
            inputs = ["left_x", "left_y"]
        elif name == "right_stick":
            inputs = ["right_x", "right_y"]
        else:
            inputs = [name]

        axis_hits = []
        action_hits = []
        for axis, binding in self._draft.axis_bindings.items():
            if any(item in binding.inputs() for item in inputs):
                axis_hits.append(axis)
        for mode, _mode_label in _MODE_COLUMNS:
            for action in self._action_rows:
                if not action_allowed(mode, action):
                    continue
                bound = self._draft.button_for(mode, action)
                if bound in inputs:
                    action_hits.append(
                        f"{_MODE_LABELS.get(mode, mode)}·{self._action_label(action)}"
                    )

        if axis_hits:
            row = self._axis_rows.get(axis_hits[0])
            if row is not None:
                self.binding_table.scrollTo(
                    self.binding_table.model().index(row, _COL_JOG),
                    QAbstractItemView.ScrollHint.PositionAtCenter,
                )
            text = "、".join(axis_hits[:4])
            self.learn_title.setText(f"{_input_label(name)} 当前绑给：{text}")
            self.learn_detail.setText(
                "要改就点表里对应轴的「＋/－」格子；点 × 清除。"
            )
            self.pad.set_caption(f"{_input_label(name)} → {text}")
        elif action_hits:
            self.learn_title.setText(f"{_input_label(name)} 当前绑给：")
            self.learn_detail.setText("、".join(action_hits[:6]) + "\n要改就点表里对应格子。")
            self.pad.set_caption(f"{_input_label(name)} → {action_hits[0]}")
        else:
            self.learn_title.setText(f"{_input_label(name)}：未绑定")
            self.learn_detail.setText("点表里任意一个格子，然后按/推这个输入来学习。")
            self.pad.set_caption(f"{_input_label(name)} → 未绑定")
        self.status.emit(self.learn_title.text())

    # ------------------------------------------------------------------
    # 实时状态
    # ------------------------------------------------------------------
    def _on_tick(self) -> None:
        bridge = self._bridge
        state = bridge.last_state if bridge is not None else None
        self.pad.set_state(state)
        self._update_connection(bridge, state)
        self._poll_learning(state)

    def _update_connection(self, bridge: object, state: object) -> None:
        if bridge is None:
            self.connection_dot.setStyleSheet("color:#9e9e9e;font-size:14pt;")
            self.connection_label.setText("手柄模块不可用（仍可编辑并保存映射）")
            return
        connected = bool(getattr(bridge, "connected", False))
        if state is not None and connected:
            self.connection_dot.setStyleSheet("color:#2e7d32;font-size:14pt;")
            self.connection_label.setText("手柄已连接 · 实时预览中")
        else:
            self.connection_dot.setStyleSheet("color:#c62828;font-size:14pt;")
            error = str(getattr(bridge, "error_text", "") or "")
            self.connection_label.setText(
                "手柄未连接：插上 Xbox 手柄" + (f"（{error}）" if error else "")
            )

    # ------------------------------------------------------------------
    # 保存 / 恢复
    # ------------------------------------------------------------------
    def _on_save(self) -> None:
        if not self.dirty:
            self.status.emit("没有修改，不用保存。")
            return
        try:
            target = save_mapping(self._draft, self._mapping_path)
        except Exception as exc:
            self.error.emit(f"写 gamepad.json 失败：{exc}")
            return
        self._saved = self._clone(self._draft)
        self._refresh_dirty()
        bridge = self._bridge
        if bridge is not None:
            try:
                bridge.apply_mapping(self._draft)
            except Exception as exc:
                self.status.emit(f"已写盘，但运行期生效失败（重启程序后生效）：{exc}")
                return
        self.status.emit(f"手柄映射已保存并生效：{target}")

    def _on_reload(self) -> None:
        if self.dirty:
            answer = QMessageBox.question(
                self,
                "重新读取",
                "还没有保存的修改会丢掉，继续吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._saved = load_mapping(self._mapping_path)
        self._draft = self._clone(self._saved)
        self._refresh_all()
        if self._bridge is not None:
            try:
                self._bridge.apply_mapping(self._draft)
            except Exception as exc:
                self.status.emit(f"已重新读取，但运行期应用失败：{exc}")
                return
        self.status.emit(f"已重新读取并应用：{self._mapping_path}")

    def _on_default(self) -> None:
        answer = QMessageBox.question(
            self,
            "恢复默认",
            "恢复 Xbox 标准布局？\n当前草稿会被替换（还没写盘，保存后才生效）。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._draft = self._clone(XINPUT_PRESET)
        self._refresh_all()
        self.status.emit("已恢复默认布局，点「保存并生效」才会写盘。")

    def _action_label(self, action: str) -> str:
        if action.startswith("anchor_clamp:"):
            return f"锚点夹紧（{action.split(':', 1)[1]}）"
        if action.startswith("anchor_release:"):
            return f"锚点松开（{action.split(':', 1)[1]}）"
        if action in ("anchor_clamp", "anchor_release"):
            slot = "rb" if action == "anchor_clamp" else "lb"
            binding = self._draft.anchors.get(slot)
            axis = binding.axis if binding is not None else ""
            base = _ACTION_LABELS.get(action, action)
            return f"{base}（{axis}）" if axis else base
        return _ACTION_LABELS.get(action, action)

    def _on_help(self) -> None:
        QMessageBox.information(
            self,
            "手柄设置",
            "这张表：行是动作，列是页面。点一个格子，然后动手柄来学习。\n\n"
            "· 点动/录制/示教/回放/空闲：某个功能在某页不可用就会置灰。\n"
            "· 电机轴有正/反两个格子：摇杆轴是模拟量（右/上为正，反方向自动）；\n"
            "  按键/扳机是固定速度，两个方向各绑一个输入。扳机过 50% 算按下。\n"
            "· 蓝=已绑定；橙=缺反方向；红=会松力矩的功能。\n"
            "· Back 固定为长按 0.8 秒急停，不能改。\n"
            "· 这一页会暂停其它手柄动作，但 Back 长按急停仍然有效。\n"
            "· 改完点「保存并生效」，运行中的手柄立刻换新表。",
        )


__all__ = ["BindingCell", "GamepadPage"]
