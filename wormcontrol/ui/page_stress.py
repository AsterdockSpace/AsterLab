"""放松页：数字顺序 + 分组松锁 + 最大转矩电流。

触屏优先：顺序只收**数字和空格**（``123 4 567``），下面直接给 1–7、空格、
退格、清空几个大按钮，不要求用户调系统键盘、更不要求输入逗号分号。

所有危险动作都通过 ``RigSession`` / ``StressReleaseRunner`` 完成；本页只负责
“收集参数、确认、显示进度、收结果”。后台线程不碰任何 Qt 控件，进度经 Signal
排队回 GUI 线程。
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Optional

from PySide6.QtCore import QRegularExpression, Qt, Signal
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from wormcontrol import config as config_module
from wormcontrol import paths
from wormcontrol.config import AppConfig
from wormcontrol.hub.session import Phase, RigSession, SessionSnapshot
from wormcontrol.safety.stress_release import (
    PHASE_RELEASE,
    PHASE_ROUND_DONE,
    StressPlan,
    StressProgress,
    StressReleaseError,
    StressReleaseRunner,
    StressResult,
    build_plan,
    default_groups,
    format_digit_order,
    parse_digit_order,
    resolve_groups,
    target_axes,
    target_names,
    validate_order,
)
from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile
from wormcontrol.ui.touch import enable_touch_scrolling, make_scroll_area, open_touch_keyboard
from wormcontrol.ui.widgets.hold_button import HoldButton

_STATUS_TEXT = {
    "lock": "保持",
    "position": "位置保持",
    "velocity": "速度",
    "released": "松手",
    "disabled": "失能",
    "idle": "空闲",
    "unknown": "未知",
}


class StressPage(QWidget):
    """放松（下电前释放应力）。"""

    status = Signal(str)
    error = Signal(str)
    config_saved = Signal(object)
    progress = Signal(object)
    finished = Signal(object)

    def __init__(
        self,
        config: AppConfig,
        parent: Optional[QWidget] = None,
        *,
        profile: Optional[UiProfile] = None,
    ) -> None:
        super().__init__(parent)
        self.profile = profile or DESKTOP_PROFILE
        self._config = config
        self._session: Optional[RigSession] = None
        self._last_snapshot: Optional[SessionSnapshot] = None
        self._plan: Optional[StressPlan] = None
        self._plan_error = ""
        self._runner: Optional[StressReleaseRunner] = None
        self._running = False
        self._confirmed = False
        self._order_dirty = False
        self._columns: dict[str, int] = {}
        self._order_widgets: list[QWidget] = []

        self.progress.connect(self._on_progress)
        self.finished.connect(self._on_finished)

        root = QVBoxLayout(self)
        margin = int(self.profile.margin)
        root.setContentsMargins(margin, margin, margin, margin)
        root.setSpacing(self.profile.spacing)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(self.profile.spacing)

        content_layout.addWidget(self._build_order_area())
        content_layout.addWidget(self._build_progress_area())
        content_layout.addWidget(self._build_table(), stretch=1)
        content_layout.addWidget(self._build_result_area())

        self.content_scroll = make_scroll_area(
            content,
            touch=self.profile.touch,
            object_name="stressScroll",
        )
        self.content_scroll.setMinimumHeight(160)
        root.addWidget(self.content_scroll, stretch=1)
        root.addWidget(self._build_actions())

        self._rebuild_axis_table()
        self._set_order_text_from_config()
        self._refresh_plan()

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------
    def _build_order_area(self) -> QWidget:
        host = QWidget()
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(max(4, self.profile.spacing // 2))

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(max(6, self.profile.spacing - 2))
        row_layout.addWidget(QLabel("顺序"))
        self.order_edit = QLineEdit()
        self.order_edit.setPlaceholderText("123 4 567")
        self.order_edit.setToolTip(
            "只用数字和空格：123 表示一组，4 表示一组，567 表示一组。\n"
            "每个数字 1–7 都要出现且只出现一次。"
        )
        self.order_edit.setValidator(
            QRegularExpressionValidator(QRegularExpression(r"[1-9 ]*"))
        )
        self.order_edit.setMinimumHeight(46 if self.profile.touch else 30)
        # 正常可编辑：触屏点一下由系统软键盘输入，桌面直接敲。
        self.order_edit.setReadOnly(False)
        self.order_edit.textEdited.connect(self._on_order_edited)
        row_layout.addWidget(self.order_edit, stretch=1)

        self.save_order_btn = QPushButton("保存顺序")
        self.save_order_btn.setToolTip("把顺序写回 config.json；不用重启")
        self.save_order_btn.clicked.connect(self._on_save_order)
        row_layout.addWidget(self.save_order_btn)

        # 输入框本身可直接弹系统软键盘；这颗按钮只是“手动叫出键盘”的兜底。
        self.keyboard_btn = QPushButton("⌨")
        self.keyboard_btn.setToolTip("调出 Windows 触控键盘")
        self.keyboard_btn.clicked.connect(self._on_keyboard)
        self.keyboard_btn.setVisible(bool(self.profile.touch))
        row_layout.addWidget(self.keyboard_btn)
        layout.addWidget(row)

        self._order_widgets = [
            self.order_edit,
            self.save_order_btn,
            self.keyboard_btn,
        ]
        return host

    def _build_progress_area(self) -> QWidget:
        host = QWidget()
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(max(2, self.profile.spacing // 2))

        self.status_label = QLabel("未连接：先在顶栏连接（或勾仿真模式）")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color:#333;font-weight:600;")
        layout.addWidget(self.status_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%v / %m")
        layout.addWidget(self.progress_bar)

        self.preflight_label = QLabel("")
        self.preflight_label.setWordWrap(True)
        self.preflight_label.setStyleSheet("color:#666;")
        layout.addWidget(self.preflight_label)
        return host

    def _build_table(self) -> QWidget:
        # 横表：列 = 各轴，行 = 轴/状态/位置/转矩电流/本轮 Δ。
        # 行名放左侧竖表头，第一行就是轴名。
        self.table = QTableWidget(5, 0)
        self.table.setVerticalHeaderLabels(
            ["轴", "状态", "位置 °", "转矩电流 A", "本轮 Δ °"]
        )
        self.table.verticalHeader().setVisible(True)
        self.table.verticalHeader().setFixedWidth(112 if self.profile.touch else 92)
        self.table.verticalHeader().setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.table.horizontalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(240 if self.profile.touch else 170)
        if self.profile.touch:
            self.table.verticalHeader().setDefaultSectionSize(
                max(36, int(self.profile.list_row_height))
            )
        else:
            self.table.verticalHeader().setDefaultSectionSize(30)
        enable_touch_scrolling(self.table, touch=self.profile.touch)
        return self.table

    def _build_result_area(self) -> QWidget:
        host = QWidget()
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(max(2, self.profile.spacing // 2))

        self.result_label = QLabel("还没有运行过")
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.result_label.setStyleSheet("color:#555;font-weight:600;")
        layout.addWidget(self.result_label)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setMaximumHeight(92)
        self.log.setPlaceholderText("进度与结果会记在这里")
        enable_touch_scrolling(self.log, touch=self.profile.touch)
        layout.addWidget(self.log)
        return host

    def _build_actions(self) -> QWidget:
        host = QWidget()
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(max(6, self.profile.spacing - 2))

        self.start_btn = HoldButton(
            "开始（先确认→按住 1.5s）",
            hold_ms=1500,
            hold_text="开始放松",
        )
        self.start_btn.setStyleSheet("color:#b00020;")
        self.start_btn.setToolTip(
            "先确认，再重新按住 1.5 秒才开始。\n"
            "每组轴会短暂松力矩，先扶住机械臂。"
        )
        self.start_btn.hold_started.connect(self._on_start_hold_started)
        self.start_btn.held.connect(self._on_start_held)
        row.addWidget(self.start_btn, stretch=1)

        self.stop_btn = QPushButton("停止并全轴保持")
        self.stop_btn.setStyleSheet("color:#b00020;")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)
        row.addWidget(self.stop_btn, stretch=1)
        if self.profile.touch:
            self.start_btn.setMinimumHeight(int(self.profile.button_min_height))
            self.stop_btn.setMinimumHeight(int(self.profile.button_min_height))
        return host

    # ------------------------------------------------------------------
    # 绑定 / 刷新
    # ------------------------------------------------------------------
    def bind_session(self, session: Optional[RigSession]) -> None:
        """（重新）绑定会话并重建轴表/计划；运行中先安全停下。"""
        if self._runner is not None:
            self.shutdown("重新绑定会话")
        self._session = session
        if session is not None:
            self._config = session.config
        self._last_snapshot = None
        self._running = False
        self._runner = None
        self._confirmed = False
        self._rebuild_axis_table()
        self._set_order_text_from_config()
        self._reset_result(clear_log=True)
        self._refresh_plan()
        if session is not None and session.is_connected:
            self.status_label.setText("已连接：等待状态刷新…")
        else:
            self.status_label.setText("未连接：先在顶栏连接（或勾仿真模式）")

    def update_snapshot(self, snapshot: SessionSnapshot) -> None:
        """主窗每 50 ms 调一次：刷新位置/iq/预检，不覆盖进度文字。"""
        self._last_snapshot = snapshot
        names = target_names(self._config)
        for name in names:
            if name not in self._columns:
                continue
            item = snapshot.axis(name)
            if item is None:
                continue
            self._set_value(
                name, 2, "—" if item.position is None else f"{item.position:.1f}"
            )
            self._set_value(name, 3, "—" if item.iq is None else f"{item.iq:.2f}")
            if not self._running:
                if not item.online:
                    text = "离线"
                else:
                    text = _STATUS_TEXT.get(str(item.mode), str(item.mode) or "未知")
                self._set_value(name, 1, text)
        self._refresh_preflight(snapshot)

    def _rebuild_axis_table(self) -> None:
        names = target_names(self._config)
        self._columns.clear()
        self.table.setRowCount(5)
        self.table.setColumnCount(len(names))
        for column, name in enumerate(names):
            self._columns[name] = column
            for row, text in enumerate((name, "待机", "—", "—", "—")):
                item = QTableWidgetItem(text)
                if row != 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, column, item)

    def _reset_result(self, *, clear_log: bool) -> None:
        self.result_label.setText("还没有运行过")
        self.result_label.setStyleSheet("color:#555;font-weight:600;")
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        if clear_log:
            self.log.clear()
        for name in list(self._columns):
            self._set_value(name, 1, "待机")
            for row in (2, 3, 4):
                self._set_value(name, row, "—")

    # ------------------------------------------------------------------
    # 顺序
    # ------------------------------------------------------------------
    def _set_order_text_from_config(self) -> None:
        names = target_names(self._config)
        text = ""
        try:
            text = format_digit_order(resolve_groups(self._config), names)
        except StressReleaseError:
            text = ""
        if not text:
            try:
                text = format_digit_order(
                    default_groups(target_axes(self._config)), names
                )
            except StressReleaseError:
                text = ""
        self.order_edit.blockSignals(True)
        self.order_edit.setText(text)
        self.order_edit.blockSignals(False)
        self._order_dirty = False

    def _on_order_edited(self, _text: str = "") -> None:
        self._order_dirty = True
        self._refresh_plan()

    def _on_keyboard(self) -> None:
        ok, message = open_touch_keyboard()
        if not ok:
            self.status.emit(message)

    def _on_save_order(self) -> None:
        if self._running:
            return
        names = target_names(self._config)
        try:
            groups = parse_digit_order(self.order_edit.text(), names)
        except StressReleaseError as exc:
            self.error.emit(str(exc))
            return
        problem = validate_order(self._config, groups)
        if problem:
            self.error.emit(problem)
            return
        path = self._config.path or paths.config_path()
        try:
            fresh = config_module.load_app_config(path)
        except config_module.ConfigError as exc:
            self.error.emit(f"保存前重新读取配置失败：{exc}")
            return
        if target_names(fresh) != names:
            self.error.emit(
                "配置文件里的鑫械技轴表已经变了：请关掉程序重开，再改释放顺序。"
            )
            return
        new_stress = replace(fresh.stress_release, order=groups, order_error="")
        new_config = replace(fresh, stress_release=new_stress)
        try:
            written = config_module.save_app_config(new_config)
        except Exception as exc:
            self.error.emit(f"写配置失败：{exc}")
            return
        self._config = new_config
        self._order_dirty = False
        self._set_order_text_from_config()
        self._refresh_plan()
        text = format_digit_order(groups, names)
        self.status.emit(f"顺序已保存到 {written}：{text}")
        self.config_saved.emit(new_config)

    # ------------------------------------------------------------------
    # 计划 / 预检
    # ------------------------------------------------------------------
    def _refresh_plan(self) -> None:
        try:
            self._plan = build_plan(self._config)
            self._plan_error = ""
        except StressReleaseError as exc:
            self._plan = None
            self._plan_error = str(exc)
        self._refresh_preflight(self._last_snapshot)

    def _refresh_preflight(self, snapshot: Optional[SessionSnapshot]) -> None:
        self._set_order_controls_enabled(not self._running)
        self.stop_btn.setEnabled(bool(self._running))
        if self._running:
            self.start_btn.setEnabled(False)
            return
        self.start_btn.setEnabled(False)
        if self._plan is None:
            self.preflight_label.setText("不能开始：" + self._plan_error)
            self.preflight_label.setStyleSheet("color:#b00020;")
            return
        if self._order_dirty:
            self.preflight_label.setText("顺序有未保存的修改：先点「保存顺序」")
            self.preflight_label.setStyleSheet("color:#b00020;")
            return
        session = self._session
        if session is None or not session.is_connected:
            self.preflight_label.setText("不能开始：还没连接总线")
            self.preflight_label.setStyleSheet("color:#b00020;")
            return
        if session.phase is Phase.ESTOP:
            self.preflight_label.setText("不能开始：急停中，先点「恢复」")
            self.preflight_label.setStyleSheet("color:#b00020;")
            return
        if session.phase not in (Phase.READY, Phase.JOG):
            self.preflight_label.setText("不能开始：先结束示教/回放并回到保持态")
            self.preflight_label.setStyleSheet("color:#b00020;")
            return
        if snapshot is None:
            self.preflight_label.setText("等待状态刷新…")
            self.preflight_label.setStyleSheet("color:#666;")
            return
        problems: list[str] = []
        for name in self._plan.axis_names:
            item = snapshot.axis(name)
            if item is None:
                problems.append(f"{name} 不在状态里")
                continue
            if not item.online:
                problems.append(f"{name} 离线")
            elif item.position is None:
                problems.append(f"{name} 没有位置")
            for text in item.errors:
                problems.append(f"{name}：{text}")
        for axis in self._config.anchors:
            item = snapshot.axis(axis.name)
            if item is not None and str(item.mode) in ("released", "disabled"):
                problems.append(f"锚点 {axis.name} 松着/失能")
        if problems:
            self.preflight_label.setText("不能开始：" + "；".join(problems))
            self.preflight_label.setStyleSheet("color:#b00020;")
            return
        # 一切就绪时不放常驻说明，只把开始按钮点亮；只有“不能开始”才写原因。
        self.preflight_label.setText("")
        self.preflight_label.setStyleSheet("color:#666;")
        self.start_btn.setEnabled(True)

    def _set_order_controls_enabled(self, enabled: bool) -> None:
        for widget in self._order_widgets:
            widget.setEnabled(bool(enabled))
        # 始终可编辑：触屏点输入框时由系统软键盘接管；运行中整行被禁用即可。
        self.order_edit.setReadOnly(False)

    # ------------------------------------------------------------------
    # 开始 / 停止
    # ------------------------------------------------------------------
    def _confirm_start(self) -> bool:
        plan = self._plan
        if plan is None:
            return False
        lines = ["即将开始放松：", ""]
        for index, group in enumerate(plan.groups, 1):
            lines.append(f"第 {index} 组：{'、'.join(group)}")
        lines.extend(
            [
                "",
                f"共 {plan.rounds} 轮；每组会短暂松力矩，可能下沉/掉臂。",
                "请先扶住机械臂或确认已有支撑。",
                "",
                "继续吗？",
            ]
        )
        reply = QMessageBox.question(
            self,
            "确认放松",
            "\n".join(lines),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _on_start_hold_started(self) -> None:
        if self._running or not self.start_btn.isEnabled():
            return
        if self._confirmed:
            self.status_label.setText("已确认：请继续按住 1.5 秒……")
            return
        if not self._confirm_start():
            self._confirmed = False
            self.start_btn.cancel_hold(notify=False)
            self.status.emit("已取消放松")
            return
        self._confirmed = True
        self.status_label.setText("已确认：请重新按住 1.5 秒（会开始松力矩）")
        self.status.emit("已确认放松；请重新按住按钮 1.5 秒")

    def _on_start_held(self) -> None:
        if self._running:
            return
        if not self._confirmed and not self._confirm_start():
            return
        self._confirmed = False
        self._begin_run()

    def _begin_run(self) -> None:
        session = self._session
        if session is None or not session.is_connected:
            self.error.emit("还没连接总线：先连接（或勾仿真模式）")
            return
        try:
            plan = build_plan(self._config)
        except StressReleaseError as exc:
            self.error.emit(str(exc))
            return
        try:
            runner = StressReleaseRunner(
                session,
                plan,
                on_progress=self.progress.emit,
                on_finished=self.finished.emit,
            )
            runner.start()
        except Exception as exc:
            self._confirmed = False
            self.error.emit(f"放松没能开始：{exc}")
            self._refresh_preflight(self._last_snapshot)
            return
        self._runner = runner
        self._running = True
        self._confirmed = False
        self.progress_bar.setRange(0, max(1, plan.total_steps))
        self.progress_bar.setValue(0)
        self.result_label.setText("运行中…")
        self.result_label.setStyleSheet("color:#333;font-weight:600;")
        self._reset_running_statuses()
        self._set_order_controls_enabled(False)
        self.stop_btn.setEnabled(True)
        self.start_btn.setEnabled(False)
        self._append_log("—— 开始放松 ——")
        self.status.emit("放松开始：每组松手后自动回锁；急停随时有效")

    def _reset_running_statuses(self) -> None:
        for name in list(self._columns):
            self._set_value(name, 1, "待机")
            self._set_value(name, 2, "—")
            self._set_value(name, 3, "—")
            self._set_value(name, 4, "—")

    def _on_stop(self) -> None:
        runner = self._runner
        if runner is None:
            return
        runner.request_stop("用户停止")
        try:
            if self._session is not None:
                self._session.hold_all("停止放松")
        except Exception:
            pass
        self.stop_btn.setEnabled(False)
        self.status_label.setText("正在停止并全轴保持…")
        self.status.emit("已请求停止：正在全轴回锁")

    def abort(self, reason: str) -> None:
        """失焦/急停/切页：请求停止并立即全轴保持（不阻塞 GUI）。"""
        runner = self._runner
        if runner is None:
            return
        runner.request_stop(reason)
        try:
            if self._session is not None:
                self._session.hold_all(f"放松中止：{reason}")
        except Exception:
            pass

    def shutdown(self, reason: str) -> None:
        """断开/关窗：请求停止、等线程收尾、再全轴保持。"""
        runner = self._runner
        if runner is None:
            return
        runner.request_stop(reason)
        try:
            if self._session is not None:
                self._session.hold_all(f"放松中止：{reason}")
        except Exception:
            pass
        runner.join(2.0)
        self._running = False
        self._runner = None

    @property
    def is_running(self) -> bool:
        return bool(self._running)

    # ------------------------------------------------------------------
    # 进度 / 结果
    # ------------------------------------------------------------------
    def _on_progress(self, payload: object) -> None:
        if not isinstance(payload, StressProgress):
            return
        progress = payload
        self.status_label.setText(progress.message)
        self.progress_bar.setMaximum(max(1, progress.total_steps))
        self.progress_bar.setValue(max(0, min(progress.step, progress.total_steps)))
        for name, status in progress.axis_status.items():
            if name not in self._columns:
                continue
            text = {
                "waiting": "待机",
                "released": "松开中",
                "locked": "已锁定",
                "unknown": "未知",
            }.get(status, status)
            self._set_value(name, 1, text)
        for name, position in progress.positions.items():
            if name in self._columns:
                self._set_value(
                    name, 2, "—" if position is None else f"{position:.1f}"
                )
        for name, value in progress.iq.items():
            if name in self._columns:
                self._set_value(name, 3, "—" if value is None else f"{value:.2f}")
        for name, delta in progress.deltas.items():
            if name in self._columns:
                self._set_value(
                    name, 4, "—" if delta is None else f"{delta:+.2f}"
                )
        self._append_log(progress.message)
        if progress.phase in (PHASE_RELEASE, PHASE_ROUND_DONE):
            self.status.emit(progress.message)

    def _on_finished(self, payload: object) -> None:
        if not isinstance(payload, StressResult):
            return
        result = payload
        self._running = False
        self._runner = None
        self._confirmed = False
        self.progress_bar.setValue(self.progress_bar.maximum())
        lines = [result.message]
        if result.iq_by_axis:
            lines.append(
                "各轴转矩电流："
                + "、".join(
                    f"{name} {'无回包' if value is None else f'{abs(value):.2f}A'}"
                    for name, value in result.iq_by_axis.items()
                )
            )
        if result.round_maxima:
            parts: list[str] = []
            for round_index, axis, value in result.round_maxima:
                if axis is None or value is None:
                    parts.append(f"第{round_index}轮 无读数")
                else:
                    parts.append(f"第{round_index}轮 {axis} {value:.2f}A")
            lines.append("每轮最大：" + "；".join(parts))
        lines.append(f"用时 {result.elapsed_s:.1f}s")
        self.result_label.setText("\n".join(lines))
        self.result_label.setStyleSheet(
            "color:#1b5e20;font-weight:700;"
            if result.ok
            else "color:#b00020;font-weight:700;"
        )
        self._append_log(result.message)
        if not result.ok:
            self._append_log("已全轴保持。")
        self.status.emit(result.message.splitlines()[0])
        self._refresh_preflight(self._last_snapshot)

    # ------------------------------------------------------------------
    # 小工具
    # ------------------------------------------------------------------
    def _set_value(self, name: str, row: int, text: str) -> None:
        column = self._columns.get(name)
        if column is None:
            return
        item = self.table.item(row, column)
        if item is None:
            item = QTableWidgetItem(text)
            if row != 0:
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row, column, item)
        else:
            item.setText(text)

    def _append_log(self, text: str) -> None:
        message = str(text or "").strip()
        if not message:
            return
        stamp = time.strftime("%H:%M:%S")
        self.log.appendPlainText(f"{stamp}  {message}")
        self.log.ensureCursorVisible()


__all__ = ["StressPage"]
