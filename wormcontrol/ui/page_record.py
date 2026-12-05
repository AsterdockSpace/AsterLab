"""录制页：点位列表 + 备注 + 增删改排 + 存盘/草稿 + 单步走位。

回放（平滑规划/逐步/循环）在 :mod:`wormcontrol.record.player` 落地后接进本页
（见 docs/PLAN.md P5）；本文件先把"录制—编辑—保存—走位"这条主干做通，
因为**每个点位要能写备注**是用户的第一诉求。

页面不直接发 CAN：走位/记录都调 ``RigSession``。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from wormcontrol import paths
from wormcontrol.hub.session import Phase, RigSession, SessionSnapshot
from wormcontrol.record.document import (
    ProgramDocument,
    ProgramError,
    Waypoint,
    clear_draft,
    default_program_path,
    export_csv,
    list_programs,
    load_draft,
    load_program,
    save_draft,
    summarize,
)
from wormcontrol.record.player import (
    PathPlayer,
    PlaybackMode,
    PlaybackOptions,
    PlaybackProgress,
    build_path,
)
from wormcontrol.teach import probe as teach_probe
from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile
from wormcontrol.ui.touch import enable_touch_scrolling, make_scroll_area
from wormcontrol.ui.widgets.flow_layout import FlowLayout
from wormcontrol.ui.widgets.hold_button import HoldButton
from wormcontrol.ui.widgets.note_dialog import ask_note

_DRAFT_INTERVAL_MS = 5000
_TEACH_ALL_HOLD_MS = 1500
"""「全部松手」确认之后还要再按住这么久才真正生效。"""

_PLAN_WARN_POINTS = 500
"""超过这么多点，规划会开始明显占时间（冒烟实测 200 点约 5 ms，重采样点数是线性的）。"""


class RecordPage(QWidget):
    """录制与点位编辑。"""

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
        self._session: Optional[RigSession] = None
        self._doc = ProgramDocument(path=default_program_path())
        self._undo: list[ProgramDocument] = []
        self._redo: list[ProgramDocument] = []
        self._dirty = False
        self._last_snapshot: Optional[SessionSnapshot] = None
        self._player: Optional[PathPlayer] = None
        self._pending_progress: Optional[PlaybackProgress] = None
        self._pending_finish: Optional[str] = None
        self._probe_before: Optional[dict[str, float]] = None
        self._teach_all_active = False
        self._teach_all_armed = False
        self._teach_all_confirmed = False
        self._stress_disabled = False
        self.action_tabs: Optional[QTabWidget] = None

        root = QVBoxLayout(self)
        margin = int(self.profile.margin)
        root.setContentsMargins(margin, margin, margin, margin)
        root.setSpacing(self.profile.spacing)

        # ---- 标题行 ----
        title_row = QHBoxLayout()
        title_row.setSpacing(max(6, self.profile.spacing - 2))
        title_row.addWidget(QLabel("程序:"))
        self.title_edit = QLabel("(未命名)")
        self.title_edit.setStyleSheet("font-weight:600;")
        title_row.addWidget(self.title_edit)
        self.path_label = QLabel("")
        self.path_label.setStyleSheet("color:#666;")
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        title_row.addWidget(self.path_label, stretch=1)
        self.summary_label = QLabel("")
        title_row.addWidget(self.summary_label)
        root.addLayout(title_row)

        # ---- 列表 ----
        self.list = QListWidget()
        self.list.setObjectName("recordList")
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setAlternatingRowColors(True)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        enable_touch_scrolling(self.list, touch=self.profile.touch)
        self.list.itemDoubleClicked.connect(lambda _item: self._on_edit_note())
        self.list.currentRowChanged.connect(lambda _row: self._update_selection_info())
        self.list.setMinimumHeight(120)
        # 加到哪儿由下面的布局决定：桌面档直接竖排；触屏档列表在左、操作区在右

        self.selection_info = QLabel("")
        self.selection_info.setStyleSheet("color:#444;")
        self.selection_info.setWordWrap(True)
        if self.profile.touch:
            self.selection_info.setMaximumHeight(52)

        # ---- 编辑按钮 ----
        self._edit_host, edit_row = self._new_row()
        self.record_btn = QPushButton("记录当前姿态")
        self.record_btn.setToolTip("把当前七轴姿态存成一个点（会弹出备注输入框）")
        self.record_btn.clicked.connect(self._on_record)
        self._row_add(edit_row, self.record_btn)

        self.note_btn = QPushButton("改备注")
        self.note_btn.clicked.connect(self._on_edit_note)
        self._row_add(edit_row, self.note_btn)

        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.05, 3.0)
        self.speed_spin.setSingleStep(0.05)
        self.speed_spin.setDecimals(2)
        self.speed_spin.setValue(1.0)
        self.speed_spin.setPrefix("段限速 ")
        self.speed_spin.setSuffix("×")
        self.speed_spin.setToolTip("走到选中这一点的速度倍率（1.0 = 用该轴默认上限）")
        self.speed_spin.setFixedWidth(130 if not self.profile.touch else 150)
        self.speed_spin.valueChanged.connect(self._on_speed_scale_changed)
        self._row_add(edit_row, self.speed_spin)

        self.safe_check = QCheckBox("安全位")
        self.safe_check.setToolTip("标记为安全位：收工/断电前用「回安全位」把臂放到支撑位置")
        self.safe_check.toggled.connect(self._on_safe_toggled)
        self._row_add(edit_row, self.safe_check)

        for text, slot, tip in (
            ("上移", lambda: self._on_move(-1), "把选中点上移一行"),
            ("下移", lambda: self._on_move(1), "把选中点下移一行"),
            ("复制", self._on_duplicate, "复制选中点（插在它后面）"),
            ("删除", self._on_delete, "删除选中点（可 Ctrl+Z 撤销）"),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            self._row_add(edit_row, button)
        if not self.profile.touch:
            self._row_stretch(edit_row)

        # ---- 执行按钮 ----
        self._run_host, run_row = self._new_row()
        self.goto_btn = QPushButton("移动到选中点")
        self.goto_btn.setToolTip("以默认速度走到选中点的姿态（简单直线，不走平滑规划）")
        self.goto_btn.clicked.connect(self._on_goto)
        self._row_add(run_row, self.goto_btn)

        self.hold_btn = QPushButton("全轴保持")
        self.hold_btn.clicked.connect(self._on_hold)
        self._row_add(run_row, self.hold_btn)

        self.copy_pose_btn = QPushButton("读当前姿态")
        self.copy_pose_btn.clicked.connect(self._on_show_live)
        self._row_add(run_row, self.copy_pose_btn)

        self.live_label = QLabel("")
        self.live_label.setStyleSheet("color:#555;")
        self.live_label.setWordWrap(True)
        if not self.profile.touch:
            self._row_stretch(run_row)
        self._row_add(run_row, self.live_label, 2)

        # ---- 文件按钮 ----
        self._file_host, file_row = self._new_row()
        for text, slot in (
            ("新建", self._on_new),
            ("打开…", self._on_open),
            ("保存", self._on_save),
            ("另存为…", self._on_save_as),
            ("导出 CSV…", self._on_export_csv),
            ("撤销", self._on_undo),
            ("重做", self._on_redo),
        ):
            button = QPushButton(text)
            button.clicked.connect(slot)
            self._row_add(file_row, button)

        # 草稿恢复做成按钮，不做启动弹窗：
        # 弹窗会在别人没准备的时候打断他（自动化里还会直接卡死），
        # 按钮则"有草稿才亮"，用户想恢复的时候自己点。
        self.restore_draft_btn = QPushButton("恢复草稿")
        self.restore_draft_btn.setToolTip(
            "上次关程序前没保存的改动（编辑过程中每 5 秒自动存一份草稿）"
        )
        self.restore_draft_btn.clicked.connect(self.offer_draft_recovery)
        self._row_add(file_row, self.restore_draft_btn)
        if not self.profile.touch:
            self._row_stretch(file_row)

        self.count_label = QLabel("")
        self._row_add(file_row, self.count_label)

        self._playback_box = self._build_playback_group()
        self._teach_box = self._build_teach_group()

        if self.profile.touch:
            self.action_tabs = QTabWidget()
            self.action_tabs.setObjectName("recordActionTabs")
            # 右侧操作栏只有 300 多像素宽：把标签自己的最小宽度压掉，
            # 否则全局触屏样式里的 tab_min_width(140) 会把四个标签撑出栏外。
            self.action_tabs.setStyleSheet(
                "QTabBar::tab { min-width: 0px; padding: 4px 10px; }"
            )
            points_content = QWidget()
            points_layout = QVBoxLayout(points_content)
            points_layout.setContentsMargins(0, 8, 0, 0)
            points_layout.setSpacing(self.profile.spacing)
            points_layout.addWidget(self._edit_host)
            points_layout.addWidget(self._run_host)
            self.action_tabs.addTab(
                make_scroll_area(
                    points_content,
                    touch=True,
                    object_name="recordActionScroll",
                ),
                "点位",
            )
            self.action_tabs.addTab(
                make_scroll_area(
                    self._playback_box,
                    touch=True,
                    object_name="recordActionScroll",
                ),
                "回放",
            )
            # 示教标签页里是"按住松手/全部松手"这类安全按钮：不放进滚动区。
            # 内容只有一列（窄栏折几行），高度固定，不需要滚动。
            self.action_tabs.addTab(self._teach_box, "示教")
            file_content = QWidget()
            file_layout = QVBoxLayout(file_content)
            file_layout.setContentsMargins(0, 8, 0, 0)
            file_layout.setSpacing(self.profile.spacing)
            file_layout.addWidget(self._file_host)
            self.action_tabs.addTab(
                make_scroll_area(
                    file_content,
                    touch=True,
                    object_name="recordActionScroll",
                ),
                "文件",
            )
            self.action_tabs.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )

            # 触屏档：列表在左、操作区在右。纵向省下原来底部那 170–200px，
            # 列表从 3 行变成 9–10 行；操作按钮也不再挤在小框里。
            side_width = max(240, int(self.profile.record_action_width))
            self.action_tabs.setMinimumWidth(max(228, side_width - 12))
            side = QWidget()
            side.setObjectName("recordSidePanel")
            side.setFixedWidth(side_width)
            side_layout = QVBoxLayout(side)
            side_layout.setContentsMargins(0, 0, 0, 0)
            side_layout.addWidget(self.action_tabs)

            left = QVBoxLayout()
            left.setContentsMargins(0, 0, 0, 0)
            left.setSpacing(self.profile.spacing)
            left.addWidget(self.list, stretch=1)
            left.addWidget(self.selection_info)

            body = QHBoxLayout()
            body.setSpacing(self.profile.spacing)
            body.addLayout(left, stretch=1)
            body.addWidget(side)
            root.addLayout(body, stretch=1)
        else:
            root.addWidget(self.list, stretch=1)
            root.addWidget(self.selection_info)
            root.addWidget(self._edit_host)
            root.addWidget(self._run_host)
            root.addWidget(self._file_host)
            root.addWidget(self._playback_box)
            root.addWidget(self._teach_box)

        self._draft_timer = QTimer(self)
        self._draft_timer.setInterval(_DRAFT_INTERVAL_MS)
        self._draft_timer.timeout.connect(self._autosave_draft)
        self._draft_timer.start()

        self._refresh_draft_button()
        self._refresh_list()

    # ------------------------------------------------------------------
    def _new_row(self) -> tuple[QWidget, QLayout]:
        """桌面档一行按钮；触屏档可换行。"""
        host = QWidget()
        if self.profile.touch:
            gap = max(8, self.profile.spacing)
            layout: QLayout = FlowLayout(host, margin=0, h_spacing=gap, v_spacing=gap)
        else:
            box = QHBoxLayout(host)
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(6)
            layout = box
        return host, layout

    @staticmethod
    def _row_add(layout: QLayout, widget: QWidget, stretch: int = 0) -> None:
        if isinstance(layout, QHBoxLayout):
            layout.addWidget(widget, stretch)
        else:
            layout.addWidget(widget)

    def _row_stretch(self, layout: QLayout) -> None:
        if isinstance(layout, QHBoxLayout):
            layout.addStretch(1)

    def _new_box(self, title: str) -> tuple[QWidget, QLayout]:
        """桌面档带标题的 QGroupBox；触屏档用标签页标题，内容可换行。"""
        if self.profile.touch:
            host = QWidget()
            gap = max(8, self.profile.spacing)
            layout: QLayout = FlowLayout(host, margin=0, h_spacing=gap, v_spacing=gap)
            return host, layout
        box = QGroupBox(title)
        row = QHBoxLayout(box)
        return box, row

    # ------------------------------------------------------------------
    # 绑定 / 刷新
    # ------------------------------------------------------------------
    def bind_session(self, session: Optional[RigSession]) -> None:
        self._session = session
        # 重连/急停/断开后必须重新确认"全部松手"，不能让上一次的确认跨会话生效
        self._teach_all_confirmed = False
        self._teach_all_active = False
        self._teach_all_armed = False
        self._stress_disabled = False
        self.teach_all_btn.cancel_hold(notify=False)
        self.teach_release_btn.cancel_hold(notify=False)
        connected = session is not None and session.is_connected
        self._set_controls_enabled(connected)
        self._refresh_teach_axes()
        if not connected and self._player is not None:
            self._stop_playback("已断开，播放中止")
        self._reset_playback_ui()
        self.teach_release_btn.setEnabled(connected)
        self.teach_all_btn.setEnabled(connected)
        self.probe_btn.setEnabled(connected)
        self.safe_home_btn.setEnabled(connected)

    def update_snapshot(self, snapshot: SessionSnapshot) -> None:
        self._last_snapshot = snapshot
        pose = snapshot.pose()
        if pose:
            self.live_label.setText(
                "当前：" + " ".join(f"{k}:{v:.1f}°" for k, v in sorted(pose.items()))
            )
        else:
            self.live_label.setText("当前：无读数")
        releasing = snapshot.phase is Phase.STRESS_RELEASE
        if releasing and not self._stress_disabled:
            # 释放应力期间禁止记录/走位/示教/播放：这段时间有轴在短暂松力矩。
            self._stress_disabled = True
            self._set_controls_enabled(False)
            self.teach_release_btn.setEnabled(False)
            self.teach_all_btn.setEnabled(False)
            self.probe_btn.setEnabled(False)
            self.safe_home_btn.setEnabled(False)
            self.play_btn.setEnabled(False)
        elif not releasing and self._stress_disabled:
            self._stress_disabled = False
            connected = snapshot.connected
            self._set_controls_enabled(connected)
            self.teach_release_btn.setEnabled(connected)
            self.teach_all_btn.setEnabled(connected)
            self.probe_btn.setEnabled(connected)
            self.safe_home_btn.setEnabled(connected)
            self.play_btn.setEnabled(connected and not self.playing)

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.record_btn.setEnabled(enabled)
        self.goto_btn.setEnabled(enabled)
        self.hold_btn.setEnabled(enabled)

    # ------------------------------------------------------------------
    # 列表
    # ------------------------------------------------------------------
    def _refresh_list(self, select: Optional[int] = None) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for index, waypoint in enumerate(self._doc.waypoints):
            note = waypoint.note or "（无备注）"
            flags = []
            if waypoint.safe:
                flags.append("安全位")
            if abs(waypoint.speed_scale - 1.0) > 1e-9:
                flags.append(f"{waypoint.speed_scale:.2f}×")
            suffix = f"　[{', '.join(flags)}]" if flags else ""
            item = QListWidgetItem(f"#{index + 1}　{note}{suffix}")
            item.setToolTip(waypoint.angles_text(limit=20))
            self.list.addItem(item)
        self.list.blockSignals(False)
        if select is not None and 0 <= select < self.list.count():
            self.list.setCurrentRow(select)
        elif self.list.count():
            self.list.setCurrentRow(self.list.count() - 1)
        self.title_edit.setText(self._doc.title or "(未命名)")
        self.path_label.setText(str(self._doc.path or "(未保存)"))
        self.summary_label.setText(summarize(self._doc))
        self.count_label.setText(f"{len(self._doc)} 点" + ("　*未保存" if self._dirty else ""))
        self._update_selection_info()

    def _current_row(self) -> int:
        return self.list.currentRow()

    def _update_selection_info(self) -> None:
        row = self._current_row()
        if not 0 <= row < len(self._doc.waypoints):
            self.selection_info.setText("")
            return
        waypoint = self._doc.waypoints[row]
        self.selection_info.setText(
            f"#{row + 1}　{waypoint.angles_text(limit=20)}"
        )
        self.speed_spin.blockSignals(True)
        self.speed_spin.setValue(waypoint.speed_scale)
        self.speed_spin.blockSignals(False)
        self.safe_check.blockSignals(True)
        self.safe_check.setChecked(waypoint.safe)
        self.safe_check.blockSignals(False)

    # ------------------------------------------------------------------
    # 撤销
    # ------------------------------------------------------------------
    def _snapshot_for_undo(self) -> None:
        self._undo.append(_clone(self._doc))
        if len(self._undo) > 100:
            self._undo.pop(0)
        self._redo.clear()

    def _on_undo(self) -> None:
        if not self._undo:
            self.status.emit("没有可撤销的操作")
            return
        self._redo.append(_clone(self._doc))
        self._doc = self._undo.pop()
        self._dirty = True
        self._refresh_list()
        self.status.emit("已撤销")

    def _on_redo(self) -> None:
        if not self._redo:
            self.status.emit("没有可重做的操作")
            return
        self._undo.append(_clone(self._doc))
        self._doc = self._redo.pop()
        self._dirty = True
        self._refresh_list()
        self.status.emit("已重做")

    # ------------------------------------------------------------------
    # 回放 / 示教 分组
    # ------------------------------------------------------------------
    def _build_playback_group(self) -> QWidget:
        box, row = self._new_box("回放（平滑插值，段间不停顿）")

        self.play_btn = QPushButton("播放")
        self.play_btn.setToolTip("按当前点位做平滑规划后播放；播放前会先做就绪检查")
        self.play_btn.clicked.connect(self._on_play)
        self._row_add(row, self.play_btn)

        self.pause_btn = QPushButton("暂停")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self._on_pause_toggle)
        self._row_add(row, self.pause_btn)

        self.stop_play_btn = QPushButton("停止")
        self.stop_play_btn.setEnabled(False)
        self.stop_play_btn.clicked.connect(lambda: self._stop_playback("已停止播放"))
        self._row_add(row, self.stop_play_btn)

        self._row_add(row, QLabel("方式"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("一次", PlaybackMode.ONCE)
        self.mode_combo.addItem("循环", PlaybackMode.LOOP)
        self.mode_combo.addItem("往返", PlaybackMode.PINGPONG)
        self._row_add(row, self.mode_combo)

        self.loops_spin = QSpinBox()
        self.loops_spin.setRange(1, 99)
        self.loops_spin.setValue(1)
        self.loops_spin.setPrefix("次数 ")
        self.loops_spin.setFixedWidth(80 if not self.profile.touch else 100)
        self._row_add(row, self.loops_spin)

        self._row_add(row, QLabel("速度"))
        self.speed_combo = QComboBox()
        for label, value in (("0.25×（先慢速预览）", 0.25), ("0.5×", 0.5), ("1.0×", 1.0)):
            self.speed_combo.addItem(label, value)
        self.speed_combo.setCurrentIndex(1)
        self._row_add(row, self.speed_combo)

        self.step_check = QCheckBox("逐步")
        self.step_check.setToolTip("每到拐点停一下，点「下一步」继续（调试轨迹很有用）")
        self._row_add(row, self.step_check)

        self.safe_home_btn = QPushButton("回安全位")
        self.safe_home_btn.setToolTip("走到标记为「安全位」的那个点（收工/断电前用）")
        self.safe_home_btn.clicked.connect(self._on_safe_home)
        self._row_add(row, self.safe_home_btn)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFixedWidth(220)
        self._row_add(row, self.progress)
        if not self.profile.touch:
            self._row_stretch(row)
        return box

    def _build_teach_group(self) -> QWidget:
        box, row = self._new_box("示教（松手会掉臂！先扶住再按）")

        self._row_add(row, QLabel("关节"))
        self.teach_axis_combo = QComboBox()
        self.teach_axis_combo.setMinimumWidth(110 if not self.profile.touch else 150)
        self._row_add(row, self.teach_axis_combo)

        self.teach_release_btn = HoldButton("按住松手", hold_ms=0)
        self.teach_release_btn.setStyleSheet("color:#b00020;")
        self.teach_release_btn.setToolTip(
            "按住 = 只松这一个关节，其余保持锁定；松开按钮立刻回锁。\n"
            "松手期间防坠守卫会盯着这一轴，角速度过大自动回锁。"
        )
        self.teach_release_btn.held.connect(self._on_teach_release_pressed)
        self.teach_release_btn.released.connect(self._on_teach_release_released)
        self._row_add(row, self.teach_release_btn)

        # 注意：这是"先确认，再按住 1.5 秒"的两段式。hold_started 用于弹确认，
        # held 才是真正生效；确认框打开时手指会离开按钮，因此必须重新按住。
        self.teach_all_btn = HoldButton(
            "全部松手（确认→按住 1.5s）",
            hold_ms=_TEACH_ALL_HOLD_MS,
            hold_text="全部松手",
        )
        self.teach_all_btn.setStyleSheet("color:#b00020;")
        self.teach_all_btn.setToolTip(
            "整条臂松力矩。**会掉**：先扶住；先确认一次，再重新按住 1.5 秒才生效，"
            "一松开立刻全轴回锁。"
        )
        self.teach_all_btn.hold_started.connect(self._on_teach_all_hold_started)
        self.teach_all_btn.held.connect(self._on_teach_all_held)
        self.teach_all_btn.released.connect(self._on_teach_all_released)
        self._row_add(row, self.teach_all_btn)

        self.probe_btn = QPushButton("探测能否手掰")
        self.probe_btn.setToolTip(
            "两步：先记下当前角度，你用手掰一下，再点一次比较。\n"
            "用来回答\"这台机器到底能不能拖动示教\"。"
        )
        self.probe_btn.clicked.connect(self._on_probe)
        self._row_add(row, self.probe_btn)

        self.teach_mode_check = QCheckBox("手柄示教模式")
        self.teach_mode_check.setToolTip(
            "勾上后手柄进入示教模式：按住 RB 松当前关节、松开回锁、A 记点。\n"
            "（手柄在录制模式里不会松手，这是故意的手感保护。）"
        )
        self.teach_mode_check.toggled.connect(self._on_teach_mode_toggled)
        self._row_add(row, self.teach_mode_check)

        self.teach_hint = QLabel("")
        self.teach_hint.setStyleSheet("color:#666;")
        self.teach_hint.setWordWrap(True)
        self._row_add(row, self.teach_hint, 2)
        if not self.profile.touch:
            self._row_stretch(row)
        return box

    # ------------------------------------------------------------------
    # 回放
    # ------------------------------------------------------------------
    def _on_play(self) -> None:
        session = self._session
        if session is None or not session.is_connected:
            self.error.emit("未连接：先连接再播放。")
            return
        if self._doc.is_empty():
            self.error.emit("还没有点位：先「记录当前姿态」。")
            return
        if self._player is not None and self._player.running:
            self.status.emit("已经在播放了")
            return

        waypoints = [dict(wp.pose) for wp in self._doc.waypoints]
        scales = [wp.speed_scale for wp in self._doc.waypoints]
        current = session.capture_pose()

        # 规划是 O(重采样点数)，几千个点会明显变慢（界面上表现为"点播放后停一下"）。
        # 录制出来的程序正常只有几十个点；超了就问一句，别让人以为程序挂了。
        if len(waypoints) > _PLAN_WARN_POINTS:
            reply = QMessageBox.question(
                self,
                "点位很多",
                f"这个程序有 {len(waypoints)} 个点，规划可能要几秒（期间界面不响应）。\n\n继续吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        report = session.readiness(waypoints)
        if not report.ready:
            self.error.emit("还不能播放：\n\n" + report.as_text())
            return

        try:
            path, preflight = build_path(
                session,
                waypoints,
                segment_speed_scale=scales,
                start=current if self._doc.waypoints else None,
            )
        except Exception as exc:
            self.error.emit(f"规划失败：{exc}")
            return

        if not preflight.ok:
            detail = "\n".join(preflight.violations) or preflight.summary
            self.error.emit("规划预检没通过：\n\n" + detail)
            return

        options = PlaybackOptions(
            stream_hz=session.config.motion.playback_stream_hz,
            speed_scale=float(self.speed_combo.currentData() or 1.0),
            mode=self.mode_combo.currentData() or PlaybackMode.ONCE,
            loops=int(self.loops_spin.value()),
            step_mode=self.step_check.isChecked(),
        )
        session.begin_playback()
        self._player = PathPlayer(
            session,
            path,
            options=options,
            on_progress=self._on_player_progress,
            on_finished=self._on_player_finished,
        )
        try:
            self._player.start()
        except Exception as exc:
            self.error.emit(f"播放启动失败：{exc}")
            self._player = None
            return
        self.play_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.pause_btn.setText("暂停")
        self.stop_play_btn.setEnabled(True)
        self.status.emit(
            f"开始播放：{len(waypoints)} 点，预计 {preflight.duration_s:.1f} 秒（{preflight.summary}）"
        )
    def _on_pause_toggle(self) -> None:
        player = self._player
        if player is None:
            return
        if player.paused:
            player.resume()
            self.pause_btn.setText("暂停")
            self.status.emit("继续播放")
        else:
            player.pause()
            self.pause_btn.setText("继续")
            self.status.emit("已暂停（全轴保持）")

    def _stop_playback(self, message: str) -> None:
        player = self._player
        self._player = None
        if player is not None:
            player.stop(message)
        self._reset_playback_ui()
        self.status.emit(message)

    def _reset_playback_ui(self) -> None:
        self.play_btn.setEnabled(self._session is not None and self._session.is_connected)
        self.pause_btn.setEnabled(False)
        self.pause_btn.setText("暂停")
        self.stop_play_btn.setEnabled(False)
        self.progress.setValue(0)

    def _on_player_progress(self, progress: PlaybackProgress) -> None:
        """**在播放线程里被调用**：只存值，绝不碰控件（跨线程碰 Qt 会崩）。"""
        self._pending_progress = progress

    def _on_player_finished(self, message: str) -> None:
        """同上：只记消息，UI 由 ``poll_async`` 在 GUI 线程里收拾。"""
        self._pending_finish = message

    def poll_async(self) -> None:
        """GUI 线程每拍调用：把播放线程留下的进度/结束消息应用到界面。"""
        progress = self._pending_progress
        if progress is not None:
            self._pending_progress = None
            self.progress.setValue(int(progress.fraction * 1000))
        message = self._pending_finish
        if message is not None:
            self._pending_finish = None
            self._player = None
            self._reset_playback_ui()
            self.status.emit(message)

    def _on_safe_home(self) -> None:
        session = self._session
        if session is None or not session.is_connected:
            self.error.emit("未连接。")
            return
        safe = self._doc.safe_waypoint()
        if safe is None:
            self.error.emit("还没有标记安全位：选中一个点，勾上「安全位」。")
            return
        failed = session.move_to_pose(safe.pose)
        if failed:
            self.error.emit("部分轴下发失败：" + "、".join(failed))
        self.status.emit("正在回安全位…")

    # ------------------------------------------------------------------
    # 示教
    # ------------------------------------------------------------------
    def _refresh_teach_axes(self) -> None:
        session = self._session
        self.teach_axis_combo.clear()
        if session is None:
            return
        for axis in session.config.joints:
            self.teach_axis_combo.addItem(f"{axis.name} {axis.desc}".strip(), axis.name)

    def _selected_teach_axis(self) -> Optional[str]:
        data = self.teach_axis_combo.currentData()
        return None if data is None else str(data)

    def _on_teach_release_pressed(self) -> None:
        session = self._session
        name = self._selected_teach_axis()
        if session is None or not session.is_connected or name is None:
            self.error.emit("先连接总线并选一个关节。")
            return
        try:
            ok = session.release_axis(name)
        except Exception as exc:
            self.error.emit(f"{name} 松手失败：{exc}")
            return
        if not ok:
            self.error.emit(f"{name} 松手失败")
            return
        self.teach_hint.setText(f"正在示教 {name}：只手掰这一轴；松开按钮立刻回锁。")
        self.status.emit(f"{name} 已松手（其余关节保持锁定）")

    def _on_teach_release_released(self) -> None:
        session = self._session
        name = self._selected_teach_axis()
        if session is not None and name is not None:
            session.hold_axis(name)
            self.status.emit(f"{name} 已回锁")
        self.teach_hint.setText("")

    def _confirm_teach_all(self) -> bool:
        reply = QMessageBox.warning(
            self,
            "全部松手",
            "整条臂会失去支撑、**可能直接掉下来**。\n\n"
            "确认你已经扶住机械臂了吗？\n"
            "确认后还要重新按住按钮 1.5 秒，才会真正松力矩。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _on_teach_all_hold_started(self) -> None:
        """按钮刚按下：先做二次确认；确认后必须**重新按下**再计时。"""
        if self._teach_all_active:
            return
        if self._teach_all_confirmed:
            self.teach_hint.setText("已确认：请继续按住 1.5 秒……")
            return
        if not self._confirm_teach_all():
            self.teach_hint.setText("已取消；没有松力矩")
            self.status.emit("已取消全部松手")
            return
        self._teach_all_confirmed = True
        self.teach_hint.setText("已确认：请重新按住按钮 1.5 秒（会立刻松力矩）")
        self.status.emit("已确认全部松手；请重新按住按钮 1.5 秒")

    def _on_teach_all_held(self) -> None:
        """按住满 1.5 秒：真正松力矩。按钮与手柄 LT 共用。"""
        session = self._session
        if session is None or not session.is_connected:
            return
        try:
            failed = session.release_all_for_teach()
        except Exception as exc:
            # 哪怕一条都没发出去，也立刻回锁：不能留下"可能松着"的状态
            try:
                session.leave_teach()
            except Exception:
                pass
            self._teach_all_active = False
            self._teach_all_confirmed = False
            self.error.emit(f"全部松手失败，已回锁：{exc}")
            return
        if failed:
            # 部分轴可能已经松了：立刻全部回锁，绝不留在"松了没人管"的状态
            try:
                session.leave_teach()
            except Exception:
                pass
            self._teach_all_active = False
            self._teach_all_confirmed = False
            self.error.emit("部分轴松手失败，已回锁：" + "、".join(failed))
            return
        self._teach_all_active = True
        self.teach_hint.setText("全轴松手：松开按钮 / 松开 LT 立刻回锁")
        self.status.emit("全轴松手！会掉臂——松开按钮/松开 LT 立刻回锁")

    def teach_all_begin(self, *, confirm: bool = True) -> None:
        """程序入口（手柄 LT）。``confirm=True`` 只做确认，不开始松手。"""
        if confirm:
            self._on_teach_all_hold_started()
            return
        self._teach_all_armed = True
        QTimer.singleShot(_TEACH_ALL_HOLD_MS, self._on_teach_all_fire)

    def _on_teach_all_fire(self) -> None:
        """手柄路径：按住 LT 到点，没有模态框，直接松。"""
        if not self._teach_all_armed:
            return
        self._teach_all_armed = False
        self._on_teach_all_held()

    def _on_teach_all_released(self) -> None:
        """松开「全部松手」：真松过就**立刻回锁**（"按住才松"的另一半）。"""
        self._teach_all_armed = False
        if not self._teach_all_active:
            self.teach_hint.setText("")
            return
        self._teach_all_active = False
        self._teach_all_confirmed = False
        session = self._session
        if session is None or not session.is_connected:
            return
        session.leave_teach()
        self.teach_hint.setText("")
        self.status.emit("全轴已回锁到当前位置")

    def force_end_hold(self) -> None:
        """失焦/弹窗/触摸取消：立刻结束按住状态，保持帧由 session 统一发。"""
        self._teach_all_armed = False
        self.teach_all_btn.cancel_hold(notify=False)
        self.teach_release_btn.cancel_hold(notify=False)
        self._teach_all_active = False
        self.teach_hint.setText("")

    @property
    def is_releasing(self) -> bool:
        return bool(self._teach_all_active or self.teach_release_btn.is_holding())

    def _on_probe(self) -> None:
        session = self._session
        if session is None or not session.is_connected:
            self.error.emit("先连接总线，再探测。")
            return
        if self._probe_before is None:
            self._probe_before = teach_probe.snapshot(session)
            self.probe_btn.setText("完成探测（掰完了点这里）")
            self.status.emit(
                "请先按住「按住松手」把关节松开，用手掰动几度，回锁后再点这个按钮"
            )
            return

        after = teach_probe.snapshot(session)
        report = teach_probe.compare(self._probe_before, after)
        self._probe_before = None
        self.probe_btn.setText("探测能否手掰")
        box = QMessageBox(self)
        box.setWindowTitle("拖动示教能力探测")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(report.summary())
        box.setDetailedText(report.as_text())
        box.exec()
        self.status.emit(report.summary())

    # ------------------------------------------------------------------
    # 供手柄/快捷键调用的公开动作
    # ------------------------------------------------------------------
    def step_selection(self, delta: int, *, goto: bool = True) -> None:
        """选中上一步/下一步；``goto`` 为真时直接走过去（手柄 D-pad 用的就是这个）。"""
        count = self.list.count()
        if count == 0:
            return
        current = self._current_row()
        target = max(0, min(count - 1, (current if current >= 0 else 0) + delta))
        self.list.setCurrentRow(target)
        if goto:
            self._on_goto()

    def adjust_speed_scale(self, delta: float) -> None:
        """手柄 LT/RT 调"这一段的限速倍率"。"""
        row = self._current_row()
        if not 0 <= row < len(self._doc.waypoints):
            return
        current = self._doc.waypoints[row].speed_scale
        value = max(0.05, min(3.0, current + delta))
        self.speed_spin.setValue(value)

    def teach_begin(self, axis_name: Optional[str] = None) -> None:
        """开始单轴示教（手柄按住 RB / 按钮按下）。"""
        if axis_name:
            index = self.teach_axis_combo.findData(axis_name)
            if index >= 0:
                self.teach_axis_combo.setCurrentIndex(index)
        self._on_teach_release_pressed()

    def teach_end(self) -> None:
        self._on_teach_release_released()

    def teach_all_end(self) -> None:
        self._on_teach_all_released()

    def _on_teach_mode_toggled(self, checked: bool) -> None:
        self.status.emit(
            "手柄示教模式：按住 RB 松当前关节 / 松开回锁 / A 记点"
            if checked
            else "已退出示教模式（手柄回到录制模式）"
        )

    @property
    def teach_mode_armed(self) -> bool:
        """手柄是否应该进入 TEACH 模式（手柄在录制模式里不松手）。"""
        return bool(self.teach_mode_check.isChecked())

    def stop_playback(self, message: str = "已停止播放") -> None:
        self._stop_playback(message)

    @property
    def playing(self) -> bool:
        return self._player is not None and self._player.running

    def current_waypoint(self) -> Optional[Waypoint]:
        row = self._current_row()
        if 0 <= row < len(self._doc.waypoints):
            return self._doc.waypoints[row]
        return None

    # ------------------------------------------------------------------
    # 录制 / 编辑
    # ------------------------------------------------------------------
    def _on_record(self) -> None:
        session = self._session
        if session is None or not session.is_connected:
            self.error.emit("未连接：先连接（或勾仿真模式）再记录。")
            return
        pose = session.capture_pose()
        if not pose:
            self.error.emit("没有读到任何轴的角度：确认电机在线，或等 1 秒再点一次。")
            return
        note, ok = self._ask_note(default=f"点位 {len(self._doc) + 1}")
        if not ok:
            return
        self._snapshot_for_undo()
        self._doc.waypoints.append(Waypoint(pose=pose, note=note))
        self._dirty = True
        self._refresh_list(select=len(self._doc) - 1)
        self.status.emit(
            f"已记录 #{len(self._doc)}（{len(pose)} 轴）：{note or '无备注'}"
        )

    def _ask_note(self, default: str = "") -> tuple[str, bool]:
        return ask_note(self, default, profile=self.profile)

    def _on_edit_note(self) -> None:
        row = self._current_row()
        if not 0 <= row < len(self._doc.waypoints):
            return
        waypoint = self._doc.waypoints[row]
        note, ok = self._ask_note(default=waypoint.note)
        if not ok:
            return
        self._snapshot_for_undo()
        waypoint.note = note
        self._dirty = True
        self._refresh_list(select=row)
        self.status.emit(f"#{row + 1} 备注已改为：{note or '（空）'}")

    def _on_speed_scale_changed(self, value: float) -> None:
        row = self._current_row()
        if not 0 <= row < len(self._doc.waypoints):
            return
        self._snapshot_for_undo()
        self._doc.waypoints[row].speed_scale = float(value)
        self._dirty = True
        self._refresh_list(select=row)

    def _on_safe_toggled(self, checked: bool) -> None:
        row = self._current_row()
        if not 0 <= row < len(self._doc.waypoints):
            return
        self._snapshot_for_undo()
        if checked:
            self._doc.set_safe(row)
        else:
            self._doc.waypoints[row].safe = False
        self._dirty = True
        self._refresh_list(select=row)
        self.status.emit("安全位已更新" if checked else "已取消安全位")

    def _on_move(self, delta: int) -> None:
        row = self._current_row()
        if not 0 <= row < len(self._doc.waypoints):
            return
        self._snapshot_for_undo()
        new_row = self._doc.move(row, delta)
        self._dirty = True
        self._refresh_list(select=new_row)

    def _on_duplicate(self) -> None:
        row = self._current_row()
        if not 0 <= row < len(self._doc.waypoints):
            return
        self._snapshot_for_undo()
        new_row = self._doc.duplicate(row)
        self._dirty = True
        self._refresh_list(select=new_row)
        self.status.emit(f"已复制 #{row + 1} → #{new_row + 1}")

    def _on_delete(self) -> None:
        row = self._current_row()
        if not 0 <= row < len(self._doc.waypoints):
            return
        self._snapshot_for_undo()
        del self._doc.waypoints[row]
        self._dirty = True
        self._refresh_list(select=min(row, len(self._doc) - 1))
        self.status.emit("已删除（Ctrl+Z 可撤销）")

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------
    def _on_goto(self) -> None:
        session = self._session
        if session is None or not session.is_connected:
            self.error.emit("未连接：先连接再走位。")
            return
        row = self._current_row()
        if not 0 <= row < len(self._doc.waypoints):
            self.error.emit("先在列表里选一个点。")
            return
        waypoint = self._doc.waypoints[row]
        if session.phase is Phase.ESTOP:
            self.error.emit("急停中：请先点顶部「恢复」。")
            return
        failed = session.move_to_pose(
            waypoint.pose,
            speed_deg_s=session.config.motion.jog_deg_s,
        )
        if failed:
            self.error.emit("部分轴下发失败：" + "、".join(failed))
        self.status.emit(f"正在走到 #{row + 1}：{waypoint.note or '（无备注）'}")

    def _on_hold(self) -> None:
        if self._session is not None and self._session.is_connected:
            self._session.stop_jog()
            self.status.emit("全轴已保持")

    def _on_show_live(self) -> None:
        session = self._session
        if session is None or not session.is_connected:
            return
        pose = session.capture_pose()
        self.live_label.setText(
            "当前：" + " ".join(f"{k}:{v:.1f}°" for k, v in sorted(pose.items()))
        )

    # ------------------------------------------------------------------
    # 文件
    # ------------------------------------------------------------------
    def _on_new(self) -> None:
        if self._doc.waypoints and not self._confirm_discard():
            return
        self._snapshot_for_undo()
        self._doc = ProgramDocument(path=default_program_path())
        self._dirty = False
        self._refresh_list()
        self.status.emit("已新建空程序")

    def _on_open(self) -> None:
        start = str(paths.programs_dir())
        path_str, _ = QFileDialog.getOpenFileName(
            self, "打开录制程序", start, "录制程序 (*.json);;所有文件 (*)"
        )
        if not path_str:
            return
        try:
            document = load_program(Path(path_str))
        except ProgramError as exc:
            self.error.emit(str(exc))
            return
        self._snapshot_for_undo()
        self._doc = document
        self._dirty = False
        clear_draft()
        self._refresh_draft_button()
        self._refresh_list()
        self.status.emit(f"已打开：{document.path}（{summarize(document)}）")

    def _on_save(self) -> None:
        if self._doc.path is None:
            self._on_save_as()
            return
        try:
            self._doc.save()
        except ProgramError as exc:
            self.error.emit(str(exc))
            return
        self._dirty = False
        clear_draft()
        self._refresh_draft_button()
        self._refresh_list()
        self.status.emit(f"已保存：{self._doc.path}")

    def _on_save_as(self) -> None:
        paths.ensure_dir(paths.programs_dir())
        start = str(self._doc.path or default_program_path())
        path_str, _ = QFileDialog.getSaveFileName(
            self, "另存为", start, "录制程序 (*.json);;所有文件 (*)"
        )
        if not path_str:
            return
        target = Path(path_str)
        if target.suffix.lower() != ".json":
            target = target.with_suffix(".json")
        try:
            self._doc.save(target)
        except ProgramError as exc:
            self.error.emit(str(exc))
            return
        self._dirty = False
        clear_draft()
        self._refresh_draft_button()
        self._refresh_list()
        self.status.emit(f"已保存：{target}")

    def _on_export_csv(self) -> None:
        if self._doc.is_empty():
            self.error.emit("还没有点位可导出。")
            return
        start = str((self._doc.path or default_program_path()).with_suffix(".csv"))
        path_str, _ = QFileDialog.getSaveFileName(
            self, "导出 CSV", start, "CSV (*.csv);;所有文件 (*)"
        )
        if not path_str:
            return
        try:
            target = export_csv(self._doc, Path(path_str))
        except Exception as exc:
            self.error.emit(f"导出失败：{exc}")
            return
        self.status.emit(f"已导出：{target}")

    def _confirm_discard(self) -> bool:
        if not self._dirty:
            return True
        reply = QMessageBox.question(
            self,
            "未保存",
            "当前程序有未保存的改动，继续会丢失。继续吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    # ------------------------------------------------------------------
    # 草稿
    # ------------------------------------------------------------------
    def _autosave_draft(self) -> None:
        if not self._dirty:
            return
        if save_draft(self._doc):
            self._draft_saved_at = time.monotonic()
            self._refresh_draft_button()

    def offer_draft_recovery(self) -> None:
        """"恢复草稿"按钮：把上次没保存的改动接回来（没有草稿就提示一句）。"""
        draft = load_draft()
        if draft is None or draft.is_empty():
            self.status.emit("没有可恢复的草稿")
            self._refresh_draft_button()
            return
        reply = QMessageBox.question(
            self,
            "恢复草稿",
            f"上次退出前有没保存的改动（{summarize(draft)}）。\n要恢复吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._doc = draft
            self._dirty = True
            self._refresh_list()
            self.status.emit("已恢复草稿（记得点「保存」）")
        else:
            clear_draft()
            self.status.emit("已丢弃草稿")
        self._refresh_draft_button()

    def _refresh_draft_button(self) -> None:
        """只有真的存在草稿时才把按钮点亮。"""
        exists = False
        try:
            exists = load_draft() is not None
        except Exception:
            exists = False
        self.restore_draft_btn.setEnabled(exists)
        self.restore_draft_btn.setText("恢复草稿" if exists else "恢复草稿（无）")


def _clone(document: ProgramDocument) -> ProgramDocument:
    """深拷贝一份（撤销栈用）。"""
    return ProgramDocument(
        waypoints=[wp.copy() for wp in document.waypoints],
        title=document.title,
        caps={k: dict(v) for k, v in document.caps.items()},
        created=document.created,
        path=document.path,
    )


__all__ = ["RecordPage"]
