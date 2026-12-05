"""主窗：单行顶栏（连接 / 仿真 / 恢复 / 急停）+ 页面 + 状态栏 + 定时刷新。

默认六个工作页，外加一个**只在仿真连接时出现**的「3D 仿真」页：:class:`SimPage`
满页 3D 画布、无页内按钮，手柄沿用点动键位。真机模式下 3D 页连标签都不显示，
避免把仿真画面误当成真机。

这一层只做"装配与转发"：

- 顶栏按钮 → :class:`RigSession` 的方法；
- 每 50 ms ``session.poll()`` → 把 :class:`SessionSnapshot` 分发给当前页面；
- 页面抛上来的错误 → 中文弹窗（已经是人话，不再翻译）。

触屏档的页面收在左侧竖栏里（桌面档仍是横标签页），并把"未连接/就绪"文字
换成左上角那颗灯的颜色——横向换纵向，是掌机上唯一够用的省法。

**安全相关的三条在这里落地**（其余在 session / drivers）：

1. 急停按钮永远可点，且**不松力矩**（刹停并保持）；
2. 断线 / 窗口失焦 / 关闭窗口 → 全轴保持；
3. 仿真模式与真机互斥（连仿真时禁掉适配器下拉，反之亦然）。
"""

from __future__ import annotations

import sys
import time
from typing import Optional

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from wormcontrol import config as config_module
from wormcontrol.diag import translate
from wormcontrol.hub.session import Phase, RigSession, SessionSnapshot
from wormcontrol.ui.page_diag import DiagPage
from wormcontrol.ui.page_gamepad import GamepadPage
from wormcontrol.ui.page_jog import JogPage
from wormcontrol.ui.page_record import RecordPage
from wormcontrol.ui.page_settings import SettingsPage
from wormcontrol.ui.page_sim3d import SimPage
from wormcontrol.ui.page_stress import StressPage
from wormcontrol.ui.gamepad_bridge import GamepadBridge
from wormcontrol.ui.theme import UiProfile, apply_app_theme, profile_for_window
from wormcontrol.ui.touch import open_touch_keyboard

_POLL_MS = 50
"""普通页面的状态刷新周期（20 Hz）：够用，也省 CPU。"""

_SIM_POLL_MS = 20
"""3D 仿真页的刷新周期（50 Hz）：仿真总线本身就是 50 Hz，再快只是重复帧。"""
_STYLE_ESTOP = "background:#c62828;color:white;font-weight:700;padding:6px 18px;"
_STYLE_RECOVER = "background:#2e7d32;color:white;font-weight:600;padding:6px 12px;"
_COLOR_LIGHT_OK = "#2e7d32"
_COLOR_LIGHT_WARN = "#f9a825"
_COLOR_LIGHT_FAIL = "#c62828"
_COLOR_LIGHT_OFF = "#9e9e9e"


def _light_style(color: str, size: int) -> str:
    size = max(10, int(size))
    radius = max(4, size // 2)
    return (
        f"background:{color};border-radius:{radius}px;"
        f"min-width:{size}px;max-width:{size}px;"
        f"min-height:{size}px;max-height:{size}px;"
    )


def _light_state(color: str) -> str:
    """灯的颜色 → 一个可断言的短状态名（测试和读屏都用得着）。"""
    return {
        _COLOR_LIGHT_OK: "ok",
        _COLOR_LIGHT_WARN: "warn",
        _COLOR_LIGHT_FAIL: "fail",
    }.get(color, "off")


class MainWindow(QMainWindow):
    """整机主窗。"""

    alert_received = Signal(str, str)
    """会话告警（急停/防坠/一般）。走信号是为了**跨线程安全**：

    ``RigSession`` 的告警回调可能从工作线程（播放器、以后的其它线程）里触发，
    而 ``_on_alert`` 要动横幅/按钮/震动 —— 直接在非 GUI 线程碰控件会崩。
    ``Signal.emit`` 在跨线程时自动排队，于是回调统一在 GUI 线程执行。
    """

    def __init__(
        self,
        session: Optional[RigSession] = None,
        parent: Optional[QWidget] = None,
        *,
        profile: Optional[UiProfile] = None,
    ) -> None:
        super().__init__(parent)
        self._config = session.config if session is not None else config_module.load_app_config_or_default()
        self._session = session or RigSession(self._config)
        self.profile: UiProfile = profile or profile_for_window(self._config.ui)
        # 任何入口（正启动 / 测试 / 冒烟 / 嵌入式）建主窗时都保证主题与 profile 一致；
        # 桌面档的样式表是空串，不会改变现有外观。
        app = QApplication.instance()
        if app is not None:
            apply_app_theme(app, self.profile)
        self.setProperty("wormcontrolTouch", bool(self.profile.touch))
        self.setWindowTitle("wormControl —— 七轴臂 + 锚点电机（candleLight）")
        self._apply_window_size()

        self._last_snapshot: Optional[SessionSnapshot] = None
        self._closing = False
        self._estop_pending_ack = False
        self._safe_hold_busy = False
        self._startup_warning = ""
        self._phase_text = "未连接"
        self._sim_page_available = False
        self._sim_page_index = -1
        self.sim_nav_btn: Optional[QPushButton] = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        margin = int(self.profile.margin)
        root.setContentsMargins(margin, margin, margin, max(4, margin // 2))
        root.setSpacing(int(self.profile.spacing))

        root.addWidget(self._build_topbar())

        # 告警横幅：急停 / 防坠触发时闪红，比状态栏更不容易被忽略
        self.banner = QLabel("")
        self.banner.setStyleSheet(
            "background:#c62828;color:white;font-weight:700;"
            f"padding:{8 if self.profile.touch else 6}px 10px;"
            f"font-size:{self.profile.font_pt + 1:.0f}pt;"
        )
        self.banner.setWordWrap(True)
        self.banner.setVisible(False)
        root.addWidget(self.banner)

        self.tabs = self._build_pages()
        self._sim_page_index = self.tabs.indexOf(self.sim_page)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        if self.profile.touch:
            # 掌机纵向紧张、横向富余：把页面标签从左栏竖着排，
            # 省下一条 60px 的横标签栏（QTabWidget 就算把 tabBar 藏了仍会算最小高度）。
            body = QHBoxLayout()
            body.setSpacing(int(self.profile.spacing))
            body.addWidget(self._build_nav())
            body.addWidget(self.tabs, stretch=1)
            root.addLayout(body, stretch=1)
        else:
            root.addWidget(self.tabs, stretch=1)

        root.addLayout(self._build_statusbar())

        # 页面信号 → 主窗
        for page in (self.jog_page, self.diag_page):
            page.status.connect(self._show_status)
        self.stress_page.status.connect(self._show_status)
        self.stress_page.error.connect(self._show_error)
        self.stress_page.config_saved.connect(self._on_config_saved)
        self.jog_page.error.connect(self._show_error)
        self.diag_page.status.connect(self._show_status)
        self.record_page.status.connect(self._show_status)
        self.record_page.error.connect(self._show_error)
        self.gamepad_page.status.connect(self._show_status)
        self.gamepad_page.error.connect(self._show_error)
        self.settings_page.status.connect(self._show_status)
        self.settings_page.error.connect(self._show_error)
        self.sim_page.status.connect(self._show_status)
        self.sim_page.error.connect(self._on_sim_error)

        self.stress_page.bind_session(self._session)
        self.jog_page.bind_session(self._session)
        self.record_page.bind_session(self._session)
        self.settings_page.bind_session(self._session)
        self.diag_page.bind_session(self._session)
        self.diag_page.set_adapter_provider(lambda: self.adapter_combo.currentText())
        self.alert_received.connect(self._on_alert)
        self._session.add_alert_listener(self.alert_received.emit)

        # 手柄：模块没就绪时 start() 返回 False，只是没有手柄可用，不影响其它功能
        self.gamepad = GamepadBridge(self)
        self.gamepad.action.connect(self._on_gamepad_action)
        self.gamepad.connection_changed.connect(self._on_gamepad_connection)
        self._gamepad_ready = self.gamepad.start()
        self.gamepad_page.bind_gamepad(self.gamepad if self._gamepad_ready else None)
        self._on_tab_changed(self.tabs.currentIndex())

        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()
        self._sync_poll_rate()

        self._install_safety_guards()
        self._refresh_adapters()
        self._update_connect_ui(connected=False)
        self._update_sim_page_visibility()
        self._show_status("没有适配器也能用：勾「仿真模式」→ 点「连接」，先把流程走一遍")

    # ------------------------------------------------------------------
    # 页面容器与页面栏
    # ------------------------------------------------------------------
    def _build_pages(self) -> QWidget:
        """桌面档用横标签页；触屏档用堆叠页 + 左侧竖栏（不占纵向高度）。"""
        self.stress_page = StressPage(self._config, profile=self.profile)
        self.jog_page = JogPage(profile=self.profile)
        self.record_page = RecordPage(profile=self.profile)
        self.gamepad_page = GamepadPage(self._config, profile=self.profile)
        self.diag_page = DiagPage(profile=self.profile)
        self.settings_page = SettingsPage(self._config, profile=self.profile)
        self.sim_page = SimPage(profile=self.profile)
        self._pages = (
            ("录制", self.record_page),
            ("点动", self.jog_page),
            ("手柄", self.gamepad_page),
            ("诊断", self.diag_page),
            ("放松", self.stress_page),
            ("设置", self.settings_page),
            ("3D 仿真", self.sim_page),
        )
        if self.profile.touch:
            stack = QStackedWidget()
            stack.setObjectName("pageStack")
            for _title, page in self._pages:
                stack.addWidget(page)
            # 启动停在“录制”，不改变老用户习惯。
            stack.setCurrentWidget(self.record_page)
            return stack
        tabs = QTabWidget()
        for title, page in self._pages:
            tabs.addTab(page, title)
        tabs.setCurrentWidget(self.record_page)
        tabs.setTabVisible(tabs.indexOf(self.sim_page), False)
        return tabs

    def _build_nav(self) -> QWidget:
        """触屏档的左侧页面栏：七个页面 + 触控键盘（3D 仅在仿真时可见）。"""
        rail = QWidget()
        rail.setObjectName("pageRail")
        rail.setFixedWidth(int(self.profile.nav_width))
        font_pt = self.profile.font_pt + 1
        rail_height = int(self.profile.nav_button_height)
        rail.setStyleSheet(
            "#pageRail { background:#f2f3f5; border-right:1px solid #d9d9d9; }"
            f"#pageRail QPushButton {{ border:none; border-radius:8px;"
            f" background:transparent; font-size:{font_pt:.0f}pt; padding:0;"
            f" min-height:{rail_height}px; max-height:{rail_height}px; }}"
            "#pageRail QPushButton:checked { background:#1976d2; color:white; }"
            "#pageRail QPushButton:pressed { background:#c9dcf2; }"
        )
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)
        self.nav_buttons: list[QPushButton] = []
        for index, (title, page) in enumerate(self._pages):
            button = QPushButton(title)
            button.setCheckable(True)
            button.setFixedHeight(int(self.profile.nav_button_height))
            button.setToolTip(f"切到「{title}」页")
            button.clicked.connect(
                lambda _checked=False, i=index: self._select_page(i)
            )
            if page is self.sim_page:
                # 3D 页只在仿真连接时出现；真实硬件下连标签都不给。
                button.setVisible(False)
                self.sim_nav_btn = button
            layout.addWidget(button)
            self.nav_buttons.append(button)
        layout.addStretch(1)
        self.keyboard_btn.setFixedHeight(56)
        layout.addWidget(self.keyboard_btn)
        self._sync_nav()
        return rail

    def _select_page(self, index: int) -> None:
        """左栏点页：切页并保证被选中的那一格始终高亮（重复点同一页也不掉色）。"""
        self.tabs.setCurrentIndex(int(index))
        self._sync_nav()

    def _sync_nav(self) -> None:
        for index, button in enumerate(getattr(self, "nav_buttons", [])):
            button.setChecked(index == self.tabs.currentIndex())

    def _visible_page_indexes(self) -> list[int]:
        """当前真正可切换的页面（隐藏的 3D 页不参与 Start 循环）。"""
        count = self.tabs.count()
        if isinstance(self.tabs, QTabWidget):
            return [index for index in range(count) if self.tabs.isTabVisible(index)]
        return [
            index
            for index in range(count)
            if not (index == self._sim_page_index and not self._sim_page_available)
        ]

    def _update_sim_page_visibility(self) -> None:
        """3D 页只在“已连接 + 仿真”时可见；真机/断开时立刻收起。"""
        was_current = self.tabs.currentWidget() is self.sim_page
        available = bool(self._session.is_connected and self._session.is_sim)
        self._sim_page_available = available
        index = self._sim_page_index
        if isinstance(self.tabs, QTabWidget) and 0 <= index < self.tabs.count():
            # 隐藏当前标签时 QTabWidget 会自动跳到相邻页（可能是“设置”），
            # 所以先记住“刚才是不是 3D 页”，下面统一切回“录制”。
            self.tabs.setTabVisible(index, available)
        if self.sim_nav_btn is not None:
            self.sim_nav_btn.setVisible(available)
        if not available and (was_current or self.tabs.currentWidget() is self.sim_page):
            self.sim_page.force_end_hold()
            self.tabs.setCurrentWidget(self.record_page)
        self._sync_nav()

    def _active_jog_page(self) -> JogPage:
        """手柄/快捷键的点动目标：3D 页用隐藏控制器，其它页用原点动页。"""
        if self.tabs.currentWidget() is self.sim_page:
            return self.sim_page.jog
        return self.jog_page

    # ------------------------------------------------------------------
    # 顶栏
    # ------------------------------------------------------------------
    def _build_topbar(self) -> QWidget:
        """一行放完：连接区 + 恢复 + 急停。

        触屏档不再显示「未连接 / 就绪」文字：左上角的灯就是状态
        （灰=未连接，绿=已连接，黄=示教/告警，红=急停/掉线），长按悬停有说明。
        """
        host = QWidget()
        host.setObjectName("topBar")
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(max(6, int(self.profile.spacing) - 2))

        self.light = QLabel()
        self.light.setStyleSheet(_light_style(_COLOR_LIGHT_OFF, self.profile.light_px))
        self.light.setToolTip("状态灯：灰=未连接，绿=已连接，黄=示教/告警，红=急停/掉线")

        adapter_label = QLabel("适配器:")
        self.adapter_combo = QComboBox()
        self.adapter_combo.setEditable(True)
        self.adapter_combo.setMinimumWidth(320 if not self.profile.touch else 220)
        self.adapter_combo.setToolTip(
            "candleLight 适配器（USB）。没有这一项时点「刷新」；\n"
            "连不上先到「诊断」页体检——Windows 上多半是 WinUSB 驱动没绑好。"
        )

        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.clicked.connect(self._refresh_adapters)

        self.sim_check = QCheckBox("仿真模式")
        self.sim_check.setToolTip("没有硬件也能把点动/录制/回放整条流程走一遍")
        self.sim_check.toggled.connect(self._on_sim_toggled)

        self.connect_btn = QPushButton("连接")
        self.connect_btn.clicked.connect(self._on_connect)
        self.disconnect_btn = QPushButton("断开")
        self.disconnect_btn.clicked.connect(self._on_disconnect)
        # 两个按钮同一时刻只留一个：触屏档顶栏窄，也少一个灰度按钮让人犹豫
        self.disconnect_btn.setVisible(not self.profile.touch)

        self.phase_label = QLabel("未连接")
        self.phase_label.setStyleSheet(
            f"color:#555;font-weight:600;font-size:{self.profile.title_pt:.0f}pt;"
        )

        self.recover_btn = QPushButton("恢复")
        self.recover_btn.setStyleSheet(_STYLE_RECOVER)
        self.recover_btn.setVisible(False)
        self.recover_btn.clicked.connect(self._on_recover)

        self.estop_btn = QPushButton("急  停")
        self.estop_btn.setStyleSheet(_STYLE_ESTOP)
        self.estop_btn.setToolTip(
            "全部轴立即刹停并**保持**（不会松力矩，臂不会掉）。\n"
            "键盘 Esc 等效；手柄 Back 长按 0.8 秒等效。"
        )
        self.estop_btn.clicked.connect(self._on_estop)

        self.keyboard_btn = QPushButton("⌨ 键盘")
        self.keyboard_btn.setToolTip("调出 Windows 触控键盘（掌机没有实体键盘时用）")
        self.keyboard_btn.clicked.connect(self._on_keyboard)
        self.keyboard_btn.setVisible(self.profile.touch)

        if self.profile.touch:
            self.estop_btn.setMinimumSize(
                self.profile.estop_min_width, self.profile.estop_min_height
            )
            self.estop_btn.setStyleSheet(
                _STYLE_ESTOP + f"font-size:{max(16, self.profile.font_pt + 7):.0f}pt;"
            )
            self.recover_btn.setMinimumSize(120, self.profile.estop_min_height - 8)
            self.recover_btn.setStyleSheet(
                _STYLE_RECOVER + f"font-size:{self.profile.font_pt + 1:.0f}pt;"
            )

        row.addWidget(self.light)
        row.addWidget(adapter_label)
        row.addWidget(self.adapter_combo, stretch=1)
        row.addWidget(self.refresh_btn)
        row.addWidget(self.sim_check)
        row.addWidget(self.connect_btn)
        row.addWidget(self.disconnect_btn)
        row.addStretch(1)
        if not self.profile.touch:
            # 桌面档保持原样：文字相位 + 一个横标签栏
            row.addWidget(self.phase_label)
        row.addWidget(self.recover_btn)
        row.addWidget(self.estop_btn)
        return host

    def _apply_window_size(self) -> None:
        if not self.profile.touch:
            self.resize(1180, 820)
            return
        try:
            screen = QGuiApplication.primaryScreen()
            avail = screen.availableGeometry() if screen is not None else None
            width = min(1280, avail.width()) if avail is not None else 1280
            height = min(720, avail.height()) if avail is not None else 720
            self.resize(max(960, width), max(560, height))
            self.setMinimumSize(min(960, width), min(560, height))
        except Exception:
            self.resize(1280, 720)

    def _on_keyboard(self) -> None:
        ok, message = open_touch_keyboard()
        self._show_status(message if ok else message)

    def _build_statusbar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(max(8, int(self.profile.spacing) + 2))
        self.status_label = QLabel("就绪")
        # 触屏档只有一行高：宁可省略，也不要换行把页面再顶矮一截
        self.status_label.setWordWrap(not self.profile.touch)
        bar.addWidget(self.status_label, stretch=3)

        self.hot_label = QLabel("")
        self.hot_label.setStyleSheet("color:#555;")
        self.hot_label.setWordWrap(False)
        bar.addWidget(self.hot_label, stretch=1)

        self.warn_label = QLabel("")
        self.warn_label.setStyleSheet("color:#b00020;")
        self.warn_label.setWordWrap(not self.profile.touch)
        bar.addWidget(self.warn_label, stretch=2)
        return bar

    # ------------------------------------------------------------------
    # 适配器
    # ------------------------------------------------------------------
    def _refresh_adapters(self) -> None:
        from wormcontrol.link.gs_usb import (
            format_device_label,
            gs_usb_available,
            list_gs_usb_devices,
        )

        self.adapter_combo.clear()
        if not gs_usb_available():
            self.adapter_combo.setEditText("（缺少 libusb / gs_usb 依赖 → 去「诊断」页）")
            self._show_status(
                "真机不可用：缺少 libusb。去「诊断」页点「开始体检」看怎么装；先勾「仿真模式」也能用。"
            )
            return
        devices = list_gs_usb_devices()
        for device in devices:
            self.adapter_combo.addItem(format_device_label(device))
        if devices:
            self._show_status(f"已刷新适配器，共 {len(devices)} 个候选")
        else:
            self.adapter_combo.setEditText("（没有发现适配器）")
            self._show_status(
                "没发现 candleLight 适配器：换一根能传数据的 USB 线、直插主板；"
                "还是不行就去「诊断」页体检。"
            )

    def _on_sim_toggled(self, checked: bool) -> None:
        self.adapter_combo.setEnabled(not checked)
        self.refresh_btn.setEnabled(not checked)
        if checked:
            self._show_status("仿真模式：点「连接」连上虚拟九轴（不占 USB）")

    # ------------------------------------------------------------------
    # 连接 / 断开
    # ------------------------------------------------------------------
    def _on_connect(self) -> None:
        self.connect_btn.setEnabled(False)
        # 先把"正在连接…"画出来：打开 USB 设备本身是同步的（通常 0.2~1 秒），
        # 期间窗口不响应是**预期行为**，但用户得先看到"它在动"。
        self._show_status("正在连接…（打开 USB 设备通常 0.2~1 秒）")
        QApplication.processEvents()
        try:
            if self.sim_check.isChecked():
                self._session.connect(sim=True)
            else:
                adapter = self.adapter_combo.currentText().strip()
                self._session.connect(adapter)
        except Exception as exc:
            explanation = translate.explain_exception(exc)
            self._show_error(explanation.as_text())
            self._update_connect_ui(connected=False)
            return
        finally:
            self.connect_btn.setEnabled(True)

        self.stress_page.bind_session(self._session)
        self.jog_page.bind_session(self._session)
        self.record_page.bind_session(self._session)
        self.diag_page.bind_session(self._session)
        self.sim_page.bind_session(self._session if self._session.is_sim else None)
        self._update_connect_ui(connected=True)
        self._estop_pending_ack = False
        if self._session.is_sim:
            self._show_status(
                "已连接（仿真）——全轴已进入保持态；3D 仿真页已可用"
                "（点标签或按 Start 切过去）"
            )
        else:
            self._show_status(
                f"已连接（{self._session.adapter}）——全轴已进入保持态"
            )

    def _on_disconnect(self) -> None:
        # 顺序要紧：**先停播放器线程**（它每 1/30 秒会往总线发帧），再断总线。
        # 反过来的话，断开过程中播放线程还在调用 send，行为不可预测。
        self.record_page.stop_playback("已断开，播放中止")
        self.stress_page.shutdown("断开连接")
        self._session.disconnect()
        self.stress_page.bind_session(self._session)
        self.jog_page.bind_session(self._session)
        self.record_page.bind_session(self._session)
        self.diag_page.bind_session(self._session)
        self.sim_page.bind_session(None)
        self._update_connect_ui(connected=False)
        self._show_status("已断开（断开前已让全轴保持）")

    def _update_connect_ui(self, *, connected: bool) -> None:
        if self.profile.touch:
            # 同一时刻只留一个连接按钮，顶栏才放得下急停
            self.connect_btn.setVisible(not connected)
            self.disconnect_btn.setVisible(connected)
        else:
            self.connect_btn.setEnabled(not connected)
            self.disconnect_btn.setEnabled(connected)
        self.sim_check.setEnabled(not connected)
        self.estop_btn.setEnabled(True)
        if not connected:
            self._phase_text = "未连接"
            self.phase_label.setText("未连接")
            self.light.setStyleSheet(_light_style(_COLOR_LIGHT_OFF, self.profile.light_px))
            self.light.setToolTip("未连接：点「连接」，或先勾「仿真模式」走一遍流程")
            self.light.setProperty("wormcontrol_light", "off")
        self._update_sim_page_visibility()

    # ------------------------------------------------------------------
    # 急停 / 恢复
    # ------------------------------------------------------------------
    def _on_estop(self) -> None:
        try:
            self._session.estop("手动急停")
        except Exception as exc:
            self._show_error(f"急停下发失败：{exc}")
            return
        self._estop_pending_ack = True
        self._stress_page_abort("急停")
        self.jog_page.force_end_hold()
        self.sim_page.force_end_hold()
        self.recover_btn.setVisible(True)
        self.jog_page.bind_session(self._session)
        self.record_page.bind_session(self._session)
        self._show_status("已急停：全部轴保持中（**没有**松力矩）。确认安全后点「恢复」。")

    def _on_recover(self) -> None:
        self._session.confirm_recover()
        self._estop_pending_ack = False
        self.recover_btn.setVisible(False)
        self.banner.setVisible(False)
        self.jog_page.force_end_hold()
        self.sim_page.force_end_hold()
        self.jog_page.bind_session(self._session)
        self.record_page.bind_session(self._session)
        self._show_status("已恢复：全轴保持，可以继续操作")

    def _on_tab_changed(self, _index: int) -> None:
        """切到「手柄」页时暂停手柄动作：按 A 是学习绑定，不是记点。

        **暂停的是动作分发，不是急停**：Back 长按仍然会在桥接层被放行。
        进入这一页前先把整机收进保持态，避免"摇杆还压着，页面已经切走"。
        """
        page = self.tabs.currentWidget()
        self._sync_nav()
        self._sync_poll_rate()
        # 切页先静默复位两套点动控件；真正的停止帧由手柄路由的模式切换补 jog_stop。
        self.jog_page.force_end_hold()
        self.sim_page.force_end_hold()
        entering = page is self.gamepad_page
        entering_stress = page is self.stress_page
        if entering or (entering_stress and not self.stress_page.is_running):
            self._ensure_safe_hold(
                "进入手柄设置页" if entering else "进入放松页"
            )
        try:
            self.gamepad.set_suspended(entering)
            if entering:
                self.gamepad.set_mode("IDLE")
        except Exception:
            pass
        if entering:
            self._show_status(
                "手柄设置页：其它手柄动作已暂停（按 A 只是学习绑定）；"
                "Back 长按急停仍然有效；改完点「保存并生效」"
            )

    # ------------------------------------------------------------------
    # 定时刷新
    # ------------------------------------------------------------------
    def _sync_poll_rate(self) -> None:
        """3D 页用 50 Hz 刷新，其它页保持原来的 20 Hz。

        ``__init__`` 里 ``_on_tab_changed`` 会先于 ``_timer`` 创建被调用，
        所以这里必须容忍 timer 还不存在。
        """
        timer = getattr(self, "_timer", None)
        if timer is None:
            return
        interval = _SIM_POLL_MS if self.tabs.currentWidget() is self.sim_page else _POLL_MS
        if timer.interval() != interval:
            timer.setInterval(interval)

    def _on_tick(self) -> None:
        if self._closing:
            return
        try:
            snapshot = self._session.poll()
        except Exception as exc:  # pragma: no cover
            self.warn_label.setText(f"状态刷新异常：{exc}")
            return
        self._last_snapshot = snapshot

        page = self.tabs.currentWidget()
        if page is self.jog_page:
            self.jog_page.update_snapshot(snapshot)
        elif page is self.record_page:
            self.record_page.update_snapshot(snapshot)
        elif page is self.stress_page:
            self.stress_page.update_snapshot(snapshot)
        elif page is self.sim_page:
            self.sim_page.update_snapshot(snapshot)
        # 播放线程只把进度/结束消息存起来，真正的控件更新在这里做（GUI 线程）
        self.record_page.poll_async()
        # 总线时序（写耗时/超时/急停延迟）只在诊断页可见时刷新，省点无谓的控件重绘
        if self.tabs.currentWidget() is self.diag_page:
            self.diag_page.update_bus_stats(snapshot.bus_stats)

        self._update_health(snapshot)
        self._update_phase(snapshot)

        # 手柄模式跟着界面走；选中轴也同步过去（示教 RB 松的是"当前选中的关节"）
        if self._gamepad_ready:
            self.gamepad.set_mode(self._gamepad_mode())
            selected = self.record_page._selected_teach_axis()  # noqa: SLF001
            if selected:
                self.gamepad.set_selected_axis(selected)

    def _update_phase(self, snapshot: SessionSnapshot) -> None:
        phase_text = {
            Phase.DISCONNECTED: "未连接",
            Phase.READY: "就绪（保持中）",
            Phase.JOG: "点动中",
            Phase.TEACH: "示教中（有轴松手）",
            Phase.PLAYBACK: "回放中",
            Phase.STRESS_RELEASE: "放松中",
            Phase.CLAMP: "锚点夹紧中",
            Phase.ESTOP: "急停（保持中）",
        }.get(snapshot.phase, str(snapshot.phase))
        self._phase_text = phase_text
        self.phase_label.setText(phase_text)
        # 灯在相位之后刷新：急停/示教要盖过"总线正常"的绿色
        self._update_light(snapshot, phase_text)
        if snapshot.phase is Phase.ESTOP and not self.recover_btn.isVisible():
            self.recover_btn.setVisible(True)
        if snapshot.phase is not Phase.ESTOP and self.recover_btn.isVisible() and not self._estop_pending_ack:
            self.recover_btn.setVisible(False)
        if snapshot.phase is not Phase.ESTOP:
            self._estop_pending_ack = False

    def _update_light(self, snapshot: SessionSnapshot, phase_text: str) -> None:
        """状态灯：触屏档用它代替「未连接 / 就绪」那行文字。

        颜色优先级：急停/掉线（红）> 示教/告警（黄）> 已连接（绿）> 未连接（灰）。
        桌面档保持原样：灯只表示总线健康，相位另有文字。
        """
        warnings = list(getattr(snapshot, "warnings", ()) or ())
        if not self.profile.touch:
            if not snapshot.connected:
                color = _COLOR_LIGHT_OFF
            elif snapshot.link_dead:
                color = _COLOR_LIGHT_FAIL
            elif warnings or snapshot.tx_drops:
                color = _COLOR_LIGHT_WARN
            else:
                color = _COLOR_LIGHT_OK
            self.light.setStyleSheet(_light_style(color, self.profile.light_px))
            self.light.setToolTip("总线健康灯：灰=未连接，绿=正常，黄=有告警，红=掉线/不通过")
            self.light.setProperty("wormcontrol_light", _light_state(color))
            return

        if not snapshot.connected:
            color = _COLOR_LIGHT_OFF
            tip = "未连接：点「连接」，或先勾「仿真模式」走一遍流程"
        elif snapshot.link_dead:
            color = _COLOR_LIGHT_FAIL
            tip = "适配器掉线：已自动急停并保持"
        elif snapshot.phase is Phase.ESTOP:
            color = _COLOR_LIGHT_FAIL
            tip = "急停（保持中）：确认安全后点「恢复」"
        elif snapshot.phase is Phase.TEACH:
            color = _COLOR_LIGHT_WARN
            tip = "示教中（有轴松手）：松开按钮立刻回锁，小心掉臂"
        elif snapshot.phase is Phase.STRESS_RELEASE:
            color = _COLOR_LIGHT_WARN
            tip = "放松中：单组轴短暂松力矩，确认已扶住机械臂"
        elif warnings or snapshot.tx_drops:
            color = _COLOR_LIGHT_WARN
            detail = warnings[0] if warnings else f"丢帧 {snapshot.tx_drops} 次"
            tip = f"{phase_text}｜{detail}"
        else:
            color = _COLOR_LIGHT_OK
            tip = f"{phase_text}｜总线正常"
        self.light.setStyleSheet(_light_style(color, self.profile.light_px))
        self.light.setToolTip(tip)
        self.light.setProperty("wormcontrol_light", _light_state(color))

    def _update_health(self, snapshot: SessionSnapshot) -> None:
        if snapshot.hottest is not None:
            name, temp = snapshot.hottest
            text = f"最热 {name} {temp:.0f}℃"
            if snapshot.max_current is not None:
                cname, current = snapshot.max_current
                text += f"　最大电流 {cname} {current:.2f}A"
            self.hot_label.setText(text)
            self.hot_label.setToolTip(text)
        else:
            self.hot_label.setText("")
            self.hot_label.setToolTip("")

        if snapshot.warnings:
            text = snapshot.warnings[0]
            if len(snapshot.warnings) > 1:
                text += f"（另 {len(snapshot.warnings) - 1} 条）"
            self.warn_label.setText(text)
            self.warn_label.setToolTip("\n".join(snapshot.warnings))
        elif self._startup_warning and not snapshot.connected:
            # pythonw 没有控制台：启动自检的问题要一直留在告警位，直到真的连上
            self.warn_label.setText(self._startup_warning)
            self.warn_label.setToolTip(self._startup_warning)
        else:
            self.warn_label.setText("")
            self.warn_label.setToolTip("")

        if snapshot.link_dead and snapshot.phase is not Phase.ESTOP:
            # 掉线自动进入急停保持相位（掉线时"继续转"最危险）
            try:
                self._session.estop("适配器掉线")
            except Exception:
                pass

    # ------------------------------------------------------------------
    def _show_status(self, text: str) -> None:
        self.status_label.setText(str(text))
        self.status_label.setToolTip(str(text))

    def report_startup_warning(self, text: str) -> None:
        """pythonw 没有控制台：把启动自检的第一条问题显示在红色告警位。"""
        message = str(text or "").strip()
        if not message:
            return
        self._startup_warning = message.splitlines()[0]
        self.warn_label.setText(self._startup_warning)
        self._show_status(self._startup_warning)

    # ------------------------------------------------------------------
    # 触屏/失焦安全网
    # ------------------------------------------------------------------
    def _install_safety_guards(self) -> None:
        """窗口失焦、应用切后台、触摸取消时，先让整机回到保持态。"""
        try:
            app = QGuiApplication.instance()
            if app is not None:
                app.applicationStateChanged.connect(self._on_application_state)
        except Exception:
            pass

    def _on_application_state(self, state: Qt.ApplicationState) -> None:
        try:
            if state != Qt.ApplicationState.ApplicationActive:
                self._ensure_safe_hold("应用切到后台")
        except Exception:
            pass

    def event(self, event: QEvent) -> bool:
        event_type = event.type()
        if event_type in (
            QEvent.Type.WindowDeactivate,
            QEvent.Type.ApplicationDeactivate,
            QEvent.Type.Hide,
        ):
            if not self._closing:
                self._ensure_safe_hold("窗口失焦")
        elif event_type == QEvent.Type.WindowStateChange and self.isMinimized():
            self._ensure_safe_hold("窗口最小化")
        elif event_type == QEvent.Type.TouchCancel:
            self._ensure_safe_hold("触摸取消")
        return super().event(event)

    def _stress_page_abort(self, reason: str) -> None:
        """释放应力页可能还不存在（初始化/测试）；任何异常都只吞掉。"""
        page = getattr(self, "stress_page", None)
        if page is None:
            return
        try:
            page.abort(reason)
        except Exception:
            pass

    def _stress_page_shutdown(self, reason: str) -> None:
        page = getattr(self, "stress_page", None)
        if page is None:
            return
        try:
            page.shutdown(reason)
        except Exception:
            pass

    def _ensure_safe_hold(self, reason: str) -> None:
        """立刻回到"全轴保持"；幂等，任何异常都不能把界面打崩。"""
        if self._closing or self._safe_hold_busy:
            return
        if not self._session.is_connected:
            return
        self._safe_hold_busy = True
        try:
            self._stress_page_abort(reason)
            if self.record_page.playing:
                self.record_page.stop_playback(f"{reason}：播放已停止")
            # 按住式按钮可能还停在"已按住"状态：先让页面复位（不重复发帧）
            try:
                self.record_page.force_end_hold()
            except Exception:
                pass
            try:
                self.jog_page.force_end_hold()
            except Exception:
                pass
            try:
                self.sim_page.force_end_hold()
            except Exception:
                pass
            if self._session.phase is Phase.TEACH:
                self._session.leave_teach()
            else:
                self._session.stop_jog()
            self._show_status(f"{reason}：已全轴保持")
        except Exception:
            pass
        finally:
            self._safe_hold_busy = False

    # ------------------------------------------------------------------
    # 手柄
    # ------------------------------------------------------------------
    def _gamepad_mode(self) -> str:
        """把界面状态翻成手柄路由的模式名。"""
        if not self._session.is_connected:
            return "IDLE"
        phase = self._session.phase
        if phase is Phase.TEACH:
            return "TEACH"
        if phase is Phase.PLAYBACK:
            return "PLAYBACK"
        if phase is Phase.STRESS_RELEASE:
            # 释放应力期间不允许手柄点动/示教；Back 长按急停仍由桥接层放行。
            return "IDLE"
        if phase is Phase.ESTOP:
            return "IDLE"
        page = self.tabs.currentWidget()
        if page is self.sim_page:
            # 3D 页沿用点动键位；回放/示教/急停的相位已在上面优先处理。
            return "JOG"
        if page is self.record_page:
            # 手柄在"录制"里故意不绑松手（防误触）；想用手柄示教要勾上示教模式
            return "TEACH" if self.record_page.teach_mode_armed else "RECORD"
        if page is self.jog_page:
            return "JOG"
        return "IDLE"

    def _on_gamepad_connection(self, connected: bool, text: str) -> None:
        self._show_status(text)
        try:
            self.sim_page.view.set_gamepad_state(connected, text)
        except Exception:
            pass
        if not connected:
            # 摇杆可能还停在某个位置：立刻让全部轴保持，别让它继续转
            try:
                if self._session.is_connected:
                    self._session.stop_jog()
            except Exception:
                pass

    def _on_gamepad_action(self, action: object) -> None:
        """手柄动作 → 界面动作。**所有动作最终都走和按钮同一个方法**。"""
        kind = str(getattr(action, "kind", ""))
        axis = str(getattr(action, "axis", "") or "")
        value = float(getattr(action, "value", 0.0) or 0.0)

        if kind == "pad_disconnected":
            if self._session.is_connected:
                self._session.stop_jog()
            self.gamepad.vibrate("long")
            return
        if kind == "estop":
            self._on_estop()
            self.gamepad.vibrate("long")
            return
        if kind == "switch_page":
            indexes = self._visible_page_indexes()
            if not indexes:
                return
            current = self.tabs.currentIndex()
            if current in indexes:
                position = indexes.index(current)
                target = indexes[(position + 1) % len(indexes)]
            else:
                target = indexes[0]
            self.tabs.setCurrentIndex(target)
            return

        # 录制相关：先切到录制页，避免用户看不见发生了什么
        if kind in ("record_point", "delete_point", "play", "step_prev", "step_next"):
            self.tabs.setCurrentWidget(self.record_page)
            if kind == "record_point":
                self.record_page._on_record()  # noqa: SLF001 - 与按钮同一入口
                self.gamepad.vibrate("short")
            elif kind == "delete_point":
                self.record_page._on_delete()  # noqa: SLF001
            elif kind == "play":
                self.record_page._on_play()  # noqa: SLF001
            elif kind == "step_prev":
                self.record_page.step_selection(-1)
            elif kind == "step_next":
                self.record_page.step_selection(1)
            return

        if kind == "stop_playback":
            self.record_page.stop_playback()
            return
        if kind == "hold_all":
            self.stress_page.abort("手柄全轴保持")
            self._active_jog_page().hold_all()
            self.record_page.teach_end()
            return
        if kind == "clear_fault":
            self._active_jog_page().clear_fault_all()
            return
        if kind == "jog":
            self._active_jog_page().jog(axis, value)
            return
        if kind == "jog_stop":
            self._active_jog_page().jog_stop(axis)
            return
        if kind == "anchor_clamp":
            self._active_jog_page().anchor(axis, True)
            return
        if kind == "anchor_release":
            self._active_jog_page().anchor(axis, False)
            return
        if kind == "teach_release_start":
            self.record_page.teach_begin(axis or None)
            return
        if kind == "teach_release_end":
            self.record_page.teach_end()
            return
        if kind == "teach_all_start":
            self.tabs.setCurrentWidget(self.record_page)
            self.record_page.teach_all_begin(confirm=False)
            self.gamepad.vibrate("double")
            return
        if kind == "teach_all_end":
            self.record_page.teach_all_end()
            return
        if kind == "speed_scale_delta":
            # 手柄 LT/RT 的语义跟着当前页面走：3D 页调隐藏点动控制器，
            # 录制页调段限速，其它页调全局倍率。
            if self.tabs.currentWidget() is self.record_page:
                self.record_page.adjust_speed_scale(value)
            else:
                self._active_jog_page().adjust_speed_scale(value)
            return

    def _on_alert(self, kind: str, text: str) -> None:
        """会话告警回调：急停 / 防坠 / 一般告警都汇到这里。

        为什么要有横幅而不只是状态栏：急停和下坠是"必须抬头看一眼"的事件，
        状态栏经常被别的提示刷掉。
        """
        if kind == "estop":
            self.banner.setText(f"已急停：{text}　—— 全轴保持中，确认安全后点「恢复」")
            self.banner.setVisible(True)
            self.recover_btn.setVisible(True)
            self.gamepad.vibrate("long")
        elif kind == "drop":
            self.banner.setText(f"防坠守卫触发：{text}　—— 已自动回锁，请检查机械与负载")
            self.banner.setVisible(True)
            self.gamepad.vibrate("long")
        else:
            self.status_label.setText(str(text))

    def _on_sim_error(self, text: str) -> None:
        """3D 页的操作错误：先全轴保持，再用状态栏+横幅提示，**不弹模态**。

        3D 页主要靠手柄；模态框会把手柄流程卡死（而且模态弹出前会触发一次
        全轴保持，反而容易打断正在跑的动作）。所以这里复用顶部红色横幅。
        """
        message = str(text or "3D 页操作失败")
        self._ensure_safe_hold("3D 页操作失败")
        self.banner.setText(message)
        self.banner.setVisible(True)
        self._show_status(message.splitlines()[0] if message else "3D 页操作失败")

    def _on_config_saved(self, config: object) -> None:
        """释放应力页保存顺序后，让主窗/设置页/会话都拿同一份新配置。

        设置页自己有 ``_config`` 副本；不同步的话，下一次锚点学习会把旧的
        ``stress_release.order`` 又写回去。两页写盘前也都会重新读盘，
        这里再做一次同步，双保险。
        """
        try:
            new_config = config
            self._config = new_config  # type: ignore[assignment]
            settings = getattr(self, "settings_page", None)
            if settings is not None:
                settings.apply_config(new_config)  # type: ignore[arg-type]
            self._session.apply_config(new_config)  # type: ignore[arg-type]
            self.sim_page.reload_geometry()
        except Exception:
            pass

    def _show_error(self, text: str) -> None:
        # 模态框会挡住按住的手指：先确保整机在保持态，避免"松手事件丢失"
        self._ensure_safe_hold("弹出错误提示")
        self._show_status(text.splitlines()[0] if text else "出错了")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("出错了")
        box.setText(str(text))
        box.exec()

    # ------------------------------------------------------------------
    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.key() == Qt.Key.Key_Escape:
            self._on_estop()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt 命名
        """关窗：先停播放线程 → 全轴保持 → 断总线 → 停手柄。**顺序不能反**。"""
        self._closing = True
        try:
            self._timer.stop()
            self._stress_page_shutdown("程序退出")
            self.record_page.stop_playback("程序退出")
            self.sim_page.force_end_hold()
            self.gamepad.stop()
            self._session.disconnect()
        except Exception:
            pass
        super().closeEvent(event)


__all__ = ["MainWindow"]
