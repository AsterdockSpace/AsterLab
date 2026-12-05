"""设置页：轴表一览 + 锚点学习 + 总线参数（第一版）。

第一版只做**最要紧的三件事**（其余留到 P4/P7 再做，避免一上来就写一大堆没人用的
表单）：

1. 看清楚每一轴是什么（角色 / 厂商 / ID / 软限位 / 点动速度）——**只读展示**，
   改这些请直接编辑 ``config.json``（文件就在程序目录里，路径在本页可以打开）。
2. **锚点学习**：把当前位置记成"夹紧位 / 松开位"，写回 ``config.json``。
   没有这一步，锚点就只能在点动页手动掰，就绪检查也没法判断"夹紧了没有"。
3. 总线参数一览（周期频率 / 每拍帧数 / 节流），并在丢帧时提示降档。

为什么不在这里做完整编辑器：轴表改动会牵涉 ID 冲突校验、驱动重建、限位标定，
放在"设置页随手改"很容易把一台能用的机器改成不能用的。第一版让用户**看得见、
改得明白**（编辑 JSON + 校验），比给一堆半吊子控件安全。
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from wormcontrol import config as config_module
from wormcontrol import paths
from wormcontrol.config import AppConfig, ClampSettings
from wormcontrol.hub.session import RigSession
from wormcontrol.shortcut import ShortcutError, create_touch_shortcut
from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile
from wormcontrol.ui.touch import enable_touch_scrolling, open_touch_keyboard
from wormcontrol.ui.widgets.flow_layout import FlowLayout

_ROLE_TEXT = {"joint": "关节", "anchor": "锚点"}


class SettingsPage(QWidget):
    """配置与标定。"""

    status = Signal(str)
    error = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        parent: Optional[QWidget] = None,
        *,
        profile: Optional[UiProfile] = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._session: Optional[RigSession] = None
        self.profile = profile or DESKTOP_PROFILE

        root = QVBoxLayout(self)
        margin = int(self.profile.margin)
        root.setContentsMargins(margin, margin, margin, margin)
        root.setSpacing(self.profile.spacing)

        # ---- 路径 / 工具 ----
        path_host, path_row = self._new_row()
        path_text = f"配置文件：{config.path or paths.config_path()}"
        self.path_label = QLabel(path_text)
        self.path_label.setStyleSheet("color:#555;")
        self.path_label.setWordWrap(self.profile.touch)
        if self.profile.touch:
            # 左栏只有 300 宽：整条路径放不下，中间省略（悬停/长按看完整路径）。
            # 它单独占一行、不进 FlowLayout——长文本在 FlowLayout 里会压住后面的按钮。
            self.path_label.setWordWrap(False)
            width = max(120, int(self.profile.side_panel_width) - 24)
            self.path_label.setText(
                self.path_label.fontMetrics().elidedText(
                    path_text, Qt.TextElideMode.ElideMiddle, width
                )
            )
            self.path_label.setMaximumWidth(width)
            self.path_label.setToolTip(path_text)
        else:
            self._row_add(path_row, self.path_label, 1)
        self.open_dir_btn = QPushButton("打开程序目录")
        self.open_dir_btn.clicked.connect(self._on_open_dir)
        self._row_add(path_row, self.open_dir_btn)
        self.copy_cfg_btn = QPushButton("复制配置内容")
        self.copy_cfg_btn.clicked.connect(self._on_copy_config)
        self._row_add(path_row, self.copy_cfg_btn)
        self.shortcut_btn = QPushButton(
            "创建触屏快捷方式" if self.profile.touch else "创建桌面触屏快捷方式"
        )
        self.shortcut_btn.setToolTip(
            "在桌面创建 wormControl 触屏版快捷方式，双击直接以 --touch 启动"
        )
        self.shortcut_btn.clicked.connect(self._on_make_shortcut)
        self._row_add(path_row, self.shortcut_btn)
        self.keyboard_btn = QPushButton("⌨ 键盘")
        self.keyboard_btn.clicked.connect(self._on_keyboard)
        if self.profile.touch:
            self._row_add(path_row, self.keyboard_btn)
        if not self.profile.touch:
            self._row_stretch(path_row)

        self.mode_label = QLabel(
            f"触屏模式：{'开' if self.profile.touch else '关'}"
            f"（config: ui.touch={self._config.ui.touch}，改完重启生效）"
        )
        self.mode_label.setStyleSheet("color:#666;")
        self.mode_label.setWordWrap(True)

        # ---- 总线参数 ----
        bus = config.bus
        self.bus_label = QLabel(
            f"总线：{bus.bitrate // 1000} kbps　周期 {bus.tick_hz:g} Hz　"
            f"每拍最多 {bus.max_tx_per_tick} 帧　帧间隔 {bus.tx_min_interval_s * 1000:.1f} ms"
        )
        self.bus_label.setStyleSheet("color:#333;")
        self.bus_label.setWordWrap(True)
        self.motion_label = QLabel(
            f"运动：默认点动 {config.motion.jog_deg_s:g}°/s　"
            f"回放 {config.motion.playback_stream_hz:g} Hz　"
            f"锁定方式 {config.motion.hold_strategy}　"
            f"松手超时 {config.motion.max_release_s:g}s"
        )
        self.motion_label.setStyleSheet("color:#333;")
        self.motion_label.setWordWrap(True)

        # ---- 轴表 ----
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["轴", "角色", "厂商", "ID", "描述", "软限位 °", "点动 °/s"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        if self.profile.touch:
            # 「角色」列要放得下"锚点（夹紧 200.9°，松开 139.6°）"，其余列均分剩下的；
            # 窗口再窄就横向滑，别把厂商/ID 挤成省略号。
            self.table.horizontalHeader().setSectionResizeMode(
                1, QHeaderView.ResizeMode.ResizeToContents
            )
            self.table.horizontalHeader().setMinimumSectionSize(70)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._update_selection)
        if self.profile.touch:
            self.table.verticalHeader().setDefaultSectionSize(self.profile.list_row_height)
            self.table.verticalHeader().setVisible(False)
        enable_touch_scrolling(self.table, touch=self.profile.touch)

        # ---- 锚点学习 ----
        anchor_host, anchor_row = self._new_row()
        self.anchor_hint = QLabel("选中一个锚点轴，把当前位置记成夹紧位/松开位：")
        self.anchor_hint.setWordWrap(True)
        self._row_add(anchor_row, self.anchor_hint, 1)
        self.learn_clamp_btn = QPushButton("记录为夹紧位")
        self.learn_clamp_btn.clicked.connect(lambda: self._learn_anchor(clamp=True))
        self._row_add(anchor_row, self.learn_clamp_btn)
        self.learn_release_btn = QPushButton("记录为松开位")
        self.learn_release_btn.clicked.connect(lambda: self._learn_anchor(clamp=False))
        self._row_add(anchor_row, self.learn_release_btn)

        # ---- 夹紧方式（每轴单独选；阈值/速度是下面那组全局参数） ----
        self._row_add(anchor_row, QLabel("夹紧方式："))
        self.clamp_style_combo = QComboBox()
        self.clamp_style_combo.addItem("位置（走固定夹紧位）", "position")
        self.clamp_style_combo.addItem("扭矩（按 N·m 停 + 回缩）", "torque")
        self.clamp_style_combo.setToolTip(
            "位置：原来的两态夹紧，走到学习好的夹紧位。\n"
            "扭矩：快走→慢爬→到停止扭矩停→回缩到保持区间；"
            "参数用下面的全局夹紧参数。"
        )
        self._row_add(anchor_row, self.clamp_style_combo)
        self.clamp_style_hint = QLabel("")
        self.clamp_style_hint.setStyleSheet("color:#666;")
        self.clamp_style_hint.setWordWrap(True)
        self._row_add(anchor_row, self.clamp_style_hint, 1)
        if not self.profile.touch:
            self._row_stretch(anchor_row)

        # ---- 全局扭矩夹紧参数 ----
        self.clamp_host = self._build_clamp_controls()
        self.clamp_action_row, clamp_row = self._new_row()
        self.clamp_hint = QLabel(
            "全局夹紧参数（两个扭矩式锚点共用）：停止/回缩上限/回缩下限/安全上限 N·m；"
            "速度 °/s；行程从学习松开位算。"
        )
        self.clamp_hint.setStyleSheet("color:#666;")
        self.clamp_hint.setWordWrap(True)
        self._row_add(clamp_row, self.clamp_hint, 1)
        self.save_clamp_btn = QPushButton("保存夹紧参数")
        self.save_clamp_btn.setToolTip(
            "保存全局夹紧参数，并把当前选中锚点的「夹紧方式」一起写回 config.json。"
        )
        self.save_clamp_btn.clicked.connect(self._save_clamp)
        self._row_add(clamp_row, self.save_clamp_btn)

        self.tip_label = QLabel(
            "改轴表（增删轴 / 改 ID / 软限位 / 方向）请直接编辑程序目录里的 config.json，"
            "改完重启程序即可。方向与零点填错会撞机，务必先用「点动」验证正方向。"
        )
        self.tip_label.setWordWrap(True)
        self.tip_label.setStyleSheet("color:#666;")

        if self.profile.touch:
            # 掌机档：说明/工具收在左栏，轴表单独占右列（9 轴一屏能看全）。
            left = QWidget()
            left.setObjectName("settingsSidePanel")
            left.setFixedWidth(int(self.profile.side_panel_width))
            left_layout = QVBoxLayout(left)
            left_layout.setContentsMargins(0, 0, 0, 0)
            left_layout.setSpacing(self.profile.spacing)
            left_layout.addWidget(self.path_label)
            left_layout.addWidget(path_host)
            left_layout.addWidget(self.mode_label)
            left_layout.addWidget(self.bus_label)
            left_layout.addWidget(self.motion_label)
            left_layout.addWidget(anchor_host)
            left_layout.addStretch(1)
            left_layout.addWidget(self.tip_label)

            right = QWidget()
            right_layout = QVBoxLayout(right)
            right_layout.setContentsMargins(0, 0, 0, 0)
            right_layout.setSpacing(self.profile.spacing)
            right_layout.addWidget(self.table, stretch=1)
            # 掌机档：全局夹紧参数放右列（左栏 300 宽放不下 9 个输入框）
            right_layout.addWidget(self.clamp_host)
            right_layout.addWidget(self.clamp_action_row)

            body = QHBoxLayout()
            body.setSpacing(self.profile.spacing)
            body.addWidget(left)
            body.addWidget(right, stretch=1)
            root.addLayout(body, stretch=1)
        else:
            root.addWidget(path_host)
            root.addWidget(self.mode_label)
            root.addWidget(self.bus_label)
            root.addWidget(self.motion_label)
            root.addWidget(self.table, stretch=1)
            root.addWidget(anchor_host)
            root.addWidget(self.clamp_host)
            root.addWidget(self.clamp_action_row)
            root.addWidget(self.tip_label)

        self._populate()
        self._update_selection()

    # ------------------------------------------------------------------
    def _new_row(self) -> tuple[QWidget, object]:
        host = QWidget()
        if self.profile.touch:
            gap = max(8, self.profile.spacing)
            layout: object = FlowLayout(host, margin=0, h_spacing=gap, v_spacing=gap)
        else:
            layout = QHBoxLayout(host)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(8)
        return host, layout

    @staticmethod
    def _row_add(layout: object, widget: QWidget, stretch: int = 0) -> None:
        if isinstance(layout, QHBoxLayout):
            layout.addWidget(widget, stretch)
        else:
            layout.addWidget(widget)  # type: ignore[attr-defined]

    @staticmethod
    def _row_stretch(layout: object) -> None:
        if isinstance(layout, QHBoxLayout):
            layout.addStretch(1)

    # ------------------------------------------------------------------
    # 全局夹紧参数
    # ------------------------------------------------------------------
    def _clamp_spin(
        self,
        low: float,
        high: float,
        value: float,
        suffix: str,
        *,
        step: float = 0.1,
        decimals: int = 1,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(float(value))
        spin.setSuffix(suffix)
        spin.setFixedWidth(100 if not self.profile.touch else 118)
        return spin

    def _build_clamp_controls(self) -> QWidget:
        cfg = self._config.clamp
        self.stop_spin = self._clamp_spin(0.1, 20.0, cfg.torque_stop_nm, " N·m")
        self.hi_spin = self._clamp_spin(0.1, 19.0, cfg.torque_hold_hi_nm, " N·m")
        self.lo_spin = self._clamp_spin(0.1, 18.0, cfg.torque_hold_lo_nm, " N·m")
        self.abort_spin = self._clamp_spin(0.5, 30.0, cfg.torque_abort_nm, " N·m")
        self.fast_spin = self._clamp_spin(0.1, 60.0, cfg.fast_speed_deg_s, " °/s", step=0.5)
        self.slow_spin = self._clamp_spin(0.1, 30.0, cfg.slow_speed_deg_s, " °/s", step=0.5)
        self.free_spin = self._clamp_spin(1.0, 360.0, cfg.free_travel_deg, " °", step=1.0)
        self.max_spin = self._clamp_spin(1.0, 720.0, cfg.max_travel_deg, " °", step=1.0)
        self.timeout_spin = self._clamp_spin(
            1.0, 600.0, cfg.timeout_s, " s", step=5.0, decimals=0
        )
        pairs = [
            ("停止", self.stop_spin),
            ("回缩上限", self.hi_spin),
            ("回缩下限", self.lo_spin),
            ("安全上限", self.abort_spin),
            ("快走速度", self.fast_spin),
            ("慢爬速度", self.slow_spin),
            ("自由行程", self.free_spin),
            ("最大行程", self.max_spin),
            ("超时", self.timeout_spin),
        ]
        host = QWidget()
        if self.profile.touch:
            layout: object = FlowLayout(host, margin=0, h_spacing=8, v_spacing=8)
            for text, spin in pairs:
                cell = QWidget()
                row = QHBoxLayout(cell)
                row.setContentsMargins(0, 0, 0, 0)
                row.setSpacing(4)
                row.addWidget(QLabel(text))
                row.addWidget(spin)
                self._row_add(layout, cell)
        else:
            grid = QGridLayout(host)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(4)
            for index, (text, spin) in enumerate(pairs):
                row_index, column = divmod(index, 3)
                grid.addWidget(QLabel(text), row_index, column * 2)
                grid.addWidget(spin, row_index, column * 2 + 1)
        return host

    def _save_clamp(self) -> None:
        """保存全局夹紧参数 + 当前选中锚点的夹紧方式。"""
        try:
            clamp = ClampSettings(
                torque_stop_nm=float(self.stop_spin.value()),
                torque_hold_hi_nm=float(self.hi_spin.value()),
                torque_hold_lo_nm=float(self.lo_spin.value()),
                torque_abort_nm=float(self.abort_spin.value()),
                fast_speed_deg_s=float(self.fast_spin.value()),
                slow_speed_deg_s=float(self.slow_spin.value()),
                free_travel_deg=float(self.free_spin.value()),
                max_travel_deg=float(self.max_spin.value()),
                timeout_s=float(self.timeout_spin.value()),
            )
        except ValueError as exc:
            self.error.emit(f"夹紧参数不合法：{exc}")
            return

        fresh = self._fresh_config()
        if fresh is None:
            return
        name = self._selected_axis_name()
        selected = None
        if name is not None:
            selected = next((a for a in fresh.axes if a.name == name), None)
        style = str(self.clamp_style_combo.currentData() or "position")
        new_axes = list(fresh.axes)
        if selected is not None and selected.is_anchor and selected.anchor is not None:
            if style not in ("position", "torque"):
                self.error.emit(f"夹紧方式非法：{style!r}")
                return
            if style == "torque":
                if selected.vendor != "damiao" or selected.t_max is None:
                    self.error.emit(
                        f"{selected.name} 不是达妙（没有 t_max），不能选扭矩夹紧。"
                    )
                    return
                if clamp.torque_abort_nm >= float(selected.t_max):
                    self.error.emit(
                        f"安全上限 {clamp.torque_abort_nm:.1f} N·m 必须小于 "
                        f"{selected.name} 的 t_max {float(selected.t_max):.1f} N·m。"
                    )
                    return
            new_axes = [
                replace(
                    axis,
                    anchor=replace(axis.anchor, clamp_style=style),
                )
                if axis.name == selected.name
                else axis
                for axis in new_axes
            ]

        new_config = replace(fresh, clamp=clamp, axes=tuple(new_axes))
        try:
            path = config_module.save_app_config(new_config)
        except OSError as exc:
            self.error.emit(f"写配置失败：{exc}")
            return
        self._config = new_config
        if self._session is not None:
            self._session.apply_config(new_config)
        self._populate()
        if name is not None:
            self._select_axis(name)
        self._update_selection()
        self.status.emit(f"夹紧参数已保存 → {path}")

    def _on_keyboard(self) -> None:
        ok, message = open_touch_keyboard()
        self.status.emit(message)

    def _on_make_shortcut(self) -> None:
        try:
            lnk = create_touch_shortcut()
        except ShortcutError as exc:
            self.error.emit(str(exc))
            return
        except Exception as exc:
            self.error.emit(f"创建快捷方式失败：{exc}")
            return
        self.status.emit(f"已创建桌面快捷方式：{lnk}")

    # ------------------------------------------------------------------
    def bind_session(self, session: Optional[RigSession]) -> None:
        self._session = session
        self._update_selection()

    def apply_config(self, config: AppConfig) -> None:
        """别处（释放应力页）保存配置后同步一份，避免下次保存覆盖别人的改动。"""
        self._config = config
        self._populate()
        self._update_selection()

    def _populate(self) -> None:
        self.table.setRowCount(len(self._config.axes))
        for row, axis in enumerate(self._config.axes):
            limit_text = (
                "不限"
                if axis.limit_deg is None
                else f"{min(axis.limit_deg):.0f} ~ {max(axis.limit_deg):.0f}"
            )
            anchor = axis.anchor
            role_text = _ROLE_TEXT.get(axis.role, axis.role)
            if axis.is_anchor and anchor is not None:
                style = "扭矩" if anchor.clamp_style == "torque" else "位置"
                learned = [f"{style}夹紧"]
                if anchor.clamp_deg is not None:
                    learned.append(f"夹紧 {anchor.clamp_deg:.1f}°")
                if anchor.release_deg is not None:
                    learned.append(f"松开 {anchor.release_deg:.1f}°")
                role_text += "（" + "，".join(learned) + "）"
            values = [
                axis.name,
                role_text,
                axis.vendor,
                f"{axis.motor_id}" + (f" / mst {axis.mst_id}" if axis.mst_id else ""),
                axis.desc or "—",
                limit_text,
                f"{axis.jog_speed(self._config.motion.jog_deg_s):g}",
            ]
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, axis.name)
                self.table.setItem(row, column, item)

    def _selected_axis_name(self) -> Optional[str]:
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        return None if item is None else str(item.text())

    def _select_axis(self, name: str) -> None:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.text() == name:
                self.table.selectRow(row)
                return

    def _update_selection(self) -> None:
        name = self._selected_axis_name()
        axis = None
        if name is not None:
            axis = next((a for a in self._config.axes if a.name == name), None)
        is_anchor = axis is not None and axis.is_anchor
        can_learn = is_anchor and self._session is not None and self._session.is_connected
        self.learn_clamp_btn.setEnabled(bool(can_learn))
        self.learn_release_btn.setEnabled(bool(can_learn))
        self.clamp_style_combo.setEnabled(bool(is_anchor))
        if not is_anchor:
            self.clamp_style_combo.setCurrentIndex(0)
            self.clamp_style_hint.setText("选中锚点后可改夹紧方式")
            self.anchor_hint.setText(
                "选中一个锚点轴（L0 / L8），把当前位置记成夹紧位/松开位："
            )
            return

        assert axis is not None and axis.anchor is not None
        style = axis.anchor.clamp_style
        self.clamp_style_combo.setCurrentIndex(1 if style == "torque" else 0)
        if axis.vendor != "damiao" or axis.t_max is None:
            self.clamp_style_hint.setText(
                f"t_max 未配置：{name} 只能用位置夹紧"
            )
        else:
            warn = ""
            if self.abort_spin.value() >= float(axis.t_max):
                warn = "　⚠ 当前安全上限 ≥ t_max"
            self.clamp_style_hint.setText(
                f"t_max = {float(axis.t_max):g} N·m；"
                f"安全上限必须小于它{warn}"
            )
        if self._session is None or not self._session.is_connected:
            self.anchor_hint.setText(f"{name}：先连接总线，才能读当前位置")
        else:
            self.anchor_hint.setText(
                f"{name}：先把锚点手动摆到想要的位置，再点下面两个按钮之一"
            )

    def _fresh_config(self) -> Optional[AppConfig]:
        """保存前重新读盘，避免拿启动时的旧副本覆盖别人刚保存的改动。"""
        config_path = self._config.path or paths.config_path()
        try:
            return config_module.load_app_config(config_path)
        except config_module.ConfigError as exc:
            self.error.emit(f"保存前重新读取配置失败：{exc}")
            return None

    # ------------------------------------------------------------------
    def _learn_anchor(self, *, clamp: bool) -> None:
        name = self._selected_axis_name()
        session = self._session
        if name is None or session is None or not session.is_connected:
            self.error.emit("先连接总线，再学习锚点位置。")
            return
        runtime = session.runtimes.get(name)
        if runtime is None:
            self.error.emit(f"{name} 不在运行中的轴表里。")
            return
        position = runtime.logical_position()
        if position is None:
            self.error.emit(f"{name} 没有位置反馈，等 1 秒再试。")
            return
        # 保存前重新读盘：释放应力页也会写 config.json，拿启动时那份旧副本
        # 直接覆盖会把别人刚保存的顺序抹掉。
        fresh = self._fresh_config()
        if fresh is None:
            return
        axis = next((a for a in fresh.axes if a.name == name), None)
        if axis is None:
            self.error.emit(f"{name} 不在磁盘上的配置里：请重启程序或重新选择。")
            return
        anchor = axis.anchor
        if anchor is None:
            self.error.emit(f"{name} 不是锚点轴（config 里 role 不是 anchor）。")
            return
        # 用 replace 而不是重新构造：以后 AnchorConfig 再加字段时不会在这里悄悄丢。
        updated_anchor = replace(
            anchor,
            clamp_deg=float(position) if clamp else anchor.clamp_deg,
            release_deg=anchor.release_deg if clamp else float(position),
        )
        new_axes = [
            a.with_overrides(anchor=updated_anchor) if a.name == name else a
            for a in fresh.axes
        ]
        new_config = config_module.with_axes(fresh, new_axes)
        try:
            path = config_module.save_app_config(new_config)
        except OSError as exc:
            self.error.emit(f"写配置失败：{exc}")
            return
        self._config = new_config
        if self._session is not None:
            # 热更新（不重建驱动）：软限位/点动速度/锚点夹紧位这类改动不需要重连。
            self._session.apply_config(new_config)
        self._populate()
        self._select_axis(name)
        self._update_selection()
        self.status.emit(
            f"{name}：已记录{'夹紧' if clamp else '松开'}位 = {position:.1f}° → {path}"
        )

    # ------------------------------------------------------------------
    def _on_open_dir(self) -> None:
        folder = paths.config_dir()
        try:
            if sys.platform.startswith("win"):
                subprocess.Popen(["explorer", str(folder)])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
            self.status.emit(f"已打开：{folder}")
        except Exception as exc:
            self.error.emit(f"打不开目录：{exc}（路径：{folder}）")

    def _on_copy_config(self) -> None:
        path = self._config.path or paths.config_path()
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            self.error.emit(f"读不到配置文件：{exc}")
            return
        QGuiApplication.clipboard().setText(text)
        self.status.emit("配置内容已复制到剪贴板")


__all__ = ["SettingsPage"]
