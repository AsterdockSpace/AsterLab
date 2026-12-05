"""诊断页：一键体检 + 结果树 + 总线扫描 + 复制报告。

两条线程规则（都很重要，改之前先看这里）
----------------------------------------

1. **环境体检同步跑**（最长几百毫秒，且连上总线时会跳过"试着打开设备"那一步，
   否则会和正在用的 python-can 抢设备）。跑之前把光标变等待状。
2. **总线扫描（听帧 / 点名 / ID 盘点 / 波特率）一律丢到工作线程**。原因不是性能，
   而是**安全**：这些操作要 3~8 秒，如果占着 GUI 线程，窗口会"未响应"，
   而急停按钮和 `Esc` 就在这个窗口里。工作线程只碰总线，结果经 Qt 信号回到
   GUI 线程再更新控件。
"""

from __future__ import annotations

import platform
import sys
import threading
import time
from typing import Callable, Optional

from PySide6.QtCore import QObject, QSize, Qt, Signal
from PySide6.QtGui import QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from wormcontrol import paths
from wormcontrol.diag import checks, scan, translate
from wormcontrol.hub.session import RigSession
from wormcontrol.ui.theme import DESKTOP_PROFILE, UiProfile
from wormcontrol.ui.touch import enable_touch_scrolling
from wormcontrol.ui.widgets.flow_layout import FlowLayout


class _ScanWorker(QObject):
    """在工作线程里跑一个扫描函数，用信号把结果送回 GUI 线程。

    只做"调函数、发信号"两件事 —— 不碰控件、不碰 session。

    两个防呆（都是实测踩到的）：

    - **不挂父对象**：如果挂到诊断页上，用户扫到一半关窗口会把 QObject 删掉，
      工作线程随后 ``emit`` 就抛 ``Signal source has been deleted``；
    - ``emit`` 一律包 ``try/except``：窗口已经关掉时静默丢弃结果即可，
      在后台线程里抛异常只会污染日志。
    """

    done = Signal(str, object)
    failed = Signal(str, str)

    def __init__(self, title: str, work: Callable[[], object], parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._title = str(title)
        self._work = work

    def start(self) -> None:
        thread = threading.Thread(target=self._run, name=f"wormcontrol-scan-{self._title}", daemon=True)
        thread.start()

    def _run(self) -> None:
        try:
            payload = self._work()
        except Exception as exc:  # 扫描失败要报，不要静默
            message = str(exc) or type(exc).__name__
            try:
                self.failed.emit(self._title, message)
            except RuntimeError:
                pass
            return
        try:
            self.done.emit(self._title, payload)
        except RuntimeError:
            pass


# --------------------------------------------------------------------------
# 渲染器：只在 GUI 线程调用，只吃"报告对象"，不碰总线
# --------------------------------------------------------------------------


def _format_listen(report: object) -> str:
    assert isinstance(report, scan.ListenReport)
    lines = [report.summary(), ""]
    for frame in report.frames[:20]:
        name = report.known_ids.get(frame.arb_id, "")
        lines.append(f"  {frame.label:<14}{frame.count:>5} 帧  {name}")
    return "\n".join(lines)


def _format_ping(report: object) -> str:
    assert isinstance(report, scan.PingReport)
    lines = [report.summary(), ""]
    for axis in report.axes:
        lines.append(f"  {axis.name:<5}{axis.vendor:<10}{axis.status_text}")
    return "\n".join(lines)


def _format_inventory(report: object, configured: dict[int, str]) -> str:
    assert isinstance(report, scan.InventoryReport)
    lines = [report.summary()]
    for motor_id in report.found:
        name = configured.get(motor_id, "（配置里没有这个 ID）")
        lines.append(f"  ID {motor_id:<3}→ {name}")
    if report.note:
        lines.append("  注意：" + report.note)
    return "\n".join(lines)


def _format_bitrates(results: object) -> str:
    assert isinstance(results, list)
    lines: list[str] = []
    for item in results:
        mark = "✓" if item.heard_anything else "·"
        lines.append(f"  {mark} {item.bitrate // 1000:>4} kbps　{item.detail[:80]}")
    best = scan.best_bitrate(results)
    lines.append("")
    if best:
        lines.append(f"结论：{best // 1000} kbps 上有帧 —— 电机与适配器的波特率应该就是这个")
    else:
        lines.append(
            "结论：四种波特率都没听到帧 —— 这不是波特率问题，查强电 / 120Ω / CANH-CANL / 适配器"
        )
    return "\n".join(lines)


class DiagPage(QWidget):
    """诊断与排障。"""

    status = Signal(str)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        profile: Optional[UiProfile] = None,
    ) -> None:
        super().__init__(parent)
        self.profile = profile or DESKTOP_PROFILE
        self._results: list[checks.CheckResult] = []
        self._session: Optional[RigSession] = None
        self._scan_log: list[str] = []
        self._scan_running = False
        self._worker: Optional[_ScanWorker] = None
        self._pending_formatter: Optional[Callable[[object], str]] = None
        self.section_tabs: Optional[QTabWidget] = None

        root = QVBoxLayout(self)
        margin = int(self.profile.margin)
        root.setContentsMargins(margin, margin, margin, margin)
        root.setSpacing(self.profile.spacing)

        self.run_btn = QPushButton("开始体检")
        self.run_btn.setToolTip("检查 Python / 依赖 / libusb / 适配器 / 配置文件")
        self.run_btn.clicked.connect(self.run_checks)
        self.copy_btn = QPushButton("复制报告")
        self.copy_btn.clicked.connect(self._on_copy)
        self.paths_btn = QPushButton("打开日志文件夹")
        self.paths_btn.clicked.connect(self._on_open_logs)
        self.summary_label = QLabel("还没体检")
        self.summary_label.setWordWrap(True)

        self.tree = QTreeWidget()
        self.tree.setObjectName("diagTree")
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["结果", "检查项", "说明 / 下一步"])
        self.tree.setRootIsDecorated(True)
        self.tree.setColumnWidth(0, 125 if self.profile.touch else 70)
        self.tree.setColumnWidth(1, 220 if self.profile.touch else 170)
        self.tree.setAlternatingRowColors(True)
        self.tree.header().setStretchLastSection(True)
        enable_touch_scrolling(self.tree, touch=self.profile.touch)

        self.listen_btn = QPushButton("听 3 秒总线")
        self.listen_btn.setToolTip("统计各 ID 的帧数：0 帧说明线上没人说话（强电/电阻/接线/波特率）")
        self.listen_btn.clicked.connect(self.run_listen)
        self.ping_btn = QPushButton("逐轴点名")
        self.ping_btn.setToolTip('给每个轴发一条只读查询，看谁回包——排查"哪个轴没接上"最快的一步')
        self.ping_btn.clicked.connect(self.run_ping)
        self.inventory_btn = QPushButton("鑫械技 ID 盘点")
        self.inventory_btn.setToolTip("用 0x300 广播读 ID（只读）：总线上到底有哪些 ID")
        self.inventory_btn.clicked.connect(self.run_inventory)
        self.bitrate_btn = QPushButton("扫描波特率")
        self.bitrate_btn.setToolTip("依次用 1M/500k/250k/125k 听一秒，谁会说话就是哪个（需要先断开）")
        self.bitrate_btn.clicked.connect(self.run_bitrate_scan)

        self.scan_view = QTextBrowser()
        self.scan_view.setMinimumHeight(120 if self.profile.touch else 90)
        self.scan_view.setPlaceholderText("上面几项的结果会显示在这里")
        enable_touch_scrolling(self.scan_view, touch=self.profile.touch)

        self.timing_label = QLabel("总线时序：未连接")
        self.timing_label.setStyleSheet("color:#333;")
        self.timing_label.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.timing_label.setWordWrap(True)

        self.hint = QTextBrowser()
        self.hint.setOpenExternalLinks(False)
        self.hint.setMinimumHeight(140 if self.profile.touch else 120)
        self.hint.setHtml(self._welcome_html())
        enable_touch_scrolling(self.hint, touch=self.profile.touch)

        check_bar = self._button_row(
            [self.run_btn, self.copy_btn, self.paths_btn]
        )
        bus_bar = self._button_row(
            [
                QLabel("需要连上总线："),
                self.listen_btn,
                self.ping_btn,
                self.inventory_btn,
                self.bitrate_btn,
            ]
        )

        if self.profile.touch:
            self.section_tabs = QTabWidget()
            self.section_tabs.setObjectName("diagSectionTabs")
            check_tab = QWidget()
            check_layout = QVBoxLayout(check_tab)
            check_layout.setContentsMargins(0, 8, 0, 0)
            check_layout.setSpacing(self.profile.spacing)
            check_layout.addWidget(check_bar)
            check_layout.addWidget(self.summary_label)
            check_layout.addWidget(self.tree, stretch=1)
            self.section_tabs.addTab(check_tab, "体检结果")

            bus_tab = QWidget()
            bus_layout = QVBoxLayout(bus_tab)
            bus_layout.setContentsMargins(0, 8, 0, 0)
            bus_layout.setSpacing(self.profile.spacing)
            bus_layout.addWidget(bus_bar)
            bus_layout.addWidget(self.scan_view, stretch=1)
            bus_layout.addWidget(self.timing_label)
            self.section_tabs.addTab(bus_tab, "总线检查")

            help_tab = QWidget()
            help_layout = QVBoxLayout(help_tab)
            help_layout.setContentsMargins(0, 8, 0, 0)
            help_layout.addWidget(self.hint)
            self.section_tabs.addTab(help_tab, "帮助")
            root.addWidget(self.section_tabs, stretch=1)
        else:
            root.addWidget(check_bar)
            root.addWidget(self.tree, stretch=3)
            root.addWidget(bus_bar)
            root.addWidget(self.scan_view, stretch=1)
            root.addWidget(self.timing_label)
            root.addWidget(self.hint, stretch=1)

    def _button_row(self, widgets: list[QWidget]) -> QWidget:
        host = QWidget()
        if self.profile.touch:
            gap = max(8, self.profile.spacing)
            layout: object = FlowLayout(host, margin=0, h_spacing=gap, v_spacing=gap)
        else:
            layout = QHBoxLayout(host)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(8)
        for widget in widgets:
            layout.addWidget(widget)
        if isinstance(layout, QHBoxLayout):
            layout.addStretch(1)
        return host

    # ------------------------------------------------------------------
    def _welcome_html(self) -> str:
        info = paths.describe()
        rows = "".join(
            f"<tr><td style='color:#666;padding-right:8px'>{key}</td><td>{value}</td></tr>"
            for key, value in info.items()
        )
        return (
            "<b>连不上就点「开始体检」</b>：它按“电脑认不认适配器 → 驱动装没装 → "
            "总线上有没有人说话 → 轴表对不对”的顺序查，每一项都会说清下一步做什么。<br><br>"
            "<table>" + rows + "</table>"
        )

    # ------------------------------------------------------------------
    def run_checks(self) -> None:
        """跑一遍环境体检并填树。

        **连上总线时跳过"试着打开适配器"那一项**：python-can 已经占着设备了，
        再 open 一次要么失败（显示成"驱动有问题"，误导），要么把正在用的连接打乱。
        """
        self.run_btn.setEnabled(False)
        self.status.emit("正在体检…")
        self.tree.clear()
        connected = self._session is not None and self._session.is_connected
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        started = time.monotonic()
        try:
            results = checks.run_environment_checks(
                include_device_open=not connected
            )
        except Exception as exc:  # pragma: no cover - 体检本身不该炸
            explanation = translate.explain_exception(exc)
            results = [
                checks.fail("diag", "体检", explanation.summary, explanation.actions)
            ]
        finally:
            QGuiApplication.restoreOverrideCursor()
            self.run_btn.setEnabled(True)

        self._results = list(results)
        for result in results:
            item = QTreeWidgetItem(
                [f"{result.icon} {result.status_text}", result.title, result.detail]
            )
            if result.status == "fail":
                for column in range(3):
                    item.setForeground(column, Qt.GlobalColor.darkRed)
            elif result.status == "warn":
                for column in range(3):
                    item.setForeground(column, Qt.GlobalColor.darkYellow)
            elif result.status == "ok":
                item.setForeground(0, Qt.GlobalColor.darkGreen)
            if self.profile.touch:
                item.setSizeHint(0, QSize(0, self.profile.list_row_height))
            for action in result.actions:
                child = QTreeWidgetItem(["→", "怎么办", action])
                if self.profile.touch:
                    child.setSizeHint(0, QSize(0, self.profile.list_row_height))
                item.addChild(child)
            self.tree.addTopLevelItem(item)
            item.setExpanded(result.status in ("fail", "warn"))

        ok, warn, fail, skip = checks.summarize(results)
        elapsed = time.monotonic() - started
        self.summary_label.setText(
            f"通过 {ok} / 注意 {warn} / 不通过 {fail} / 跳过 {skip}　（{elapsed:.1f}s）"
        )
        self.status.emit(
            "体检完成" if fail == 0 else f"体检发现 {fail} 项不通过，展开红色项看「怎么办」"
        )

    # ------------------------------------------------------------------
    # 需要连上总线的检查（**一律放到工作线程**，否则界面会卡住好几秒）
    # ------------------------------------------------------------------
    #
    # 为什么要线程：听总线要 3 秒、逐轴点名约 5 秒、波特率扫描约 5 秒。这些如果跑在
    # GUI 线程上，窗口会"未响应"——而**急停按钮和 Esc 就在那个窗口里**。安全相关的
    # 按钮不允许被一次诊断扫描冻住，所以扫描必须离开 GUI 线程。
    #
    # 线程边界：工作线程只碰总线（add_log_listener / send / sleep），拿到报告对象后
    # 通过 Qt 信号送回 GUI 线程；**所有控件更新都在 GUI 线程**。
    def bind_session(self, session: Optional[RigSession]) -> None:
        self._session = session
        self._update_scan_buttons()
        if session is None or not session.is_connected:
            self.timing_label.setText("总线时序：未连接")

    def update_bus_stats(self, stats: dict) -> None:
        """主窗每拍调用：显示总线级时序（**不碰总线**，只读快照字典）。"""
        if not stats:
            return
        def _num(key: str, digits: int = 1) -> str:
            value = stats.get(key, 0)
            try:
                return f"{float(value):.{digits}f}"
            except (TypeError, ValueError):
                return "?"

        self.timing_label.setText(
            "总线时序："
            f"写一帧 平均 {_num('tx_ms_avg', 2)} ms / 最长 {_num('tx_ms_max', 1)} ms　"
            f"慢写 {stats.get('tx_slow', 0)}　卡顿 {stats.get('tx_stall', 0)}　"
            f"写超时 {stats.get('tx_timeouts', 0)}　等锁超时 {stats.get('tx_lock_timeouts', 0)}　"
            f"队列丢弃 {stats.get('tx_q_drops', 0)}　"
            f"USB 写超时上限 {stats.get('usb_write_timeout_ms', '?')} ms　"
            f"急停 {stats.get('estop_count', 0)} 次（迟到 {stats.get('estop_late', 0)}，"
            f"最长 {_num('estop_latency_ms_max', 0)} ms）"
        )

    def set_adapter_provider(self, provider) -> None:
        """主窗注入"当前下拉框里选的适配器"（波特率扫描要自己开总线）。"""
        self._adapter_provider = provider

    _adapter_provider = None

    def _update_scan_buttons(self) -> None:
        connected = self._session is not None and self._session.is_connected
        running = bool(self._scan_running)
        for button, enabled in (
            (self.listen_btn, connected and not running),
            (self.ping_btn, connected and not running),
            (self.inventory_btn, connected and not running),
            # 波特率扫描要独占适配器：连着的状态下点了也打不开
            (self.bitrate_btn, (not connected) and not running),
        ):
            button.setEnabled(enabled)

    def _append_scan(self, title: str, text: str) -> None:
        self._scan_log.append(f"【{title}】\n{text}")
        if len(self._scan_log) > 12:
            self._scan_log = self._scan_log[-12:]
        self.scan_view.setPlainText("\n\n".join(self._scan_log))

    def _live_session(self) -> Optional[RigSession]:
        session = self._session
        if session is None or not session.is_connected:
            self.status.emit("这一项要先连接总线：顶栏选适配器 → 连接（或勾仿真模式）")
            return None
        return session

    # ---- 工作线程 ----
    def _run_scan(self, title: str, work, formatter) -> None:
        """把 ``work()`` 丢到工作线程；结果用 ``formatter`` 在 GUI 线程渲染。"""
        if self._scan_running:
            self.status.emit("上一个检查还在跑，等它出结果")
            return
        self._scan_running = True
        self._pending_formatter = formatter
        self._update_scan_buttons()
        self.status.emit(f"{title} 进行中…（界面不会卡，急停随时可用）")

        worker = _ScanWorker(title, work)  # 不挂父对象，见 _ScanWorker 的注释
        worker.done.connect(self._on_scan_done)
        worker.failed.connect(self._on_scan_failed)
        self._worker = worker  # 必须留住引用，否则信号对象被回收
        worker.start()

    def _on_scan_done(self, title: str, payload: object) -> None:
        self._scan_running = False
        self._worker = None
        self._update_scan_buttons()
        formatter = self._pending_formatter
        self._pending_formatter = None
        text = ""
        if callable(formatter):
            try:
                text = str(formatter(payload))
            except Exception as exc:  # 渲染出错也要把原始数据说出来
                text = f"结果渲染失败：{exc}\n原始：{payload!r}"
        self._append_scan(title, text or "（没有内容）")
        self.status.emit(f"{title} 完成")

    def _on_scan_failed(self, title: str, message: str) -> None:
        self._scan_running = False
        self._worker = None
        self._pending_formatter = None
        self._update_scan_buttons()
        explanation = translate.explain(message)
        self._append_scan(title, explanation.as_text())
        self.status.emit(f"{title} 失败：{explanation.summary}")

    # ---- 四个检查 ----
    def run_listen(self) -> None:
        session = self._live_session()
        if session is None:
            return
        bus = session.bus
        axes = tuple(session.config.axes)
        self._run_scan(
            "听 3 秒总线",
            lambda: scan.listen_bus(bus, 3.0, axes=axes),
            _format_listen,
        )

    def run_ping(self) -> None:
        session = self._live_session()
        if session is None:
            return
        bus = session.bus
        axes = tuple(session.config.axes)
        self._run_scan("逐轴点名", lambda: scan.ping_axes(bus, axes), _format_ping)

    def run_inventory(self) -> None:
        session = self._live_session()
        if session is None:
            return
        bus = session.bus
        configured = {
            axis.motor_id: axis.name
            for axis in session.config.axes
            if axis.vendor == "xinxieji"
        }
        self._run_scan(
            "鑫械技 ID 盘点",
            lambda: scan.inventory_xxj(bus),
            lambda report: _format_inventory(report, configured),
        )

    def run_bitrate_scan(self) -> None:
        session = self._session
        if session is not None and session.is_connected:
            self.status.emit("扫描波特率需要独占适配器：请先在顶栏「断开」")
            return
        adapter = ""
        if callable(self._adapter_provider):
            try:
                adapter = str(self._adapter_provider() or "").strip()
            except Exception:
                adapter = ""
        if not adapter:
            self.status.emit("先在顶栏「刷新」并选一个适配器，再扫描")
            return
        self._run_scan(
            "扫描波特率",
            lambda: scan.scan_bitrates(adapter, listen_s=1.0),
            _format_bitrates,
        )

        self.status.emit("波特率扫描完成")

    # ------------------------------------------------------------------
    def report_text(self) -> str:
        """可复制/可保存的诊断报告（用户直接发给人看）。"""
        lines: list[str] = []
        lines.append("==== wormControl 诊断报告 ====")
        lines.append(time.strftime("%Y-%m-%d %H:%M:%S"))
        lines.append(
            f"Python {sys.version.split()[0]} / {platform.system()} {platform.release()}"
        )
        for key, value in paths.describe().items():
            lines.append(f"{key}: {value}")
        lines.append("")
        for result in self._results:
            lines.append(result.as_line())
            for action in result.actions:
                lines.append(f"    → {action}")
        if not self._results:
            lines.append("(还没体检)")
        return "\n".join(lines)

    def _on_copy(self) -> None:
        QGuiApplication.clipboard().setText(self.report_text())
        self.status.emit("诊断报告已复制到剪贴板")

    def _on_open_logs(self) -> None:
        import subprocess

        folder = paths.ensure_logs_dir()
        try:
            if sys.platform.startswith("win"):
                subprocess.Popen(["explorer", str(folder)])
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])
            self.status.emit(f"已打开日志目录：{folder}")
        except Exception as exc:
            self.status.emit(f"打不开日志目录：{exc}（路径：{folder}）")


__all__ = ["DiagPage"]
