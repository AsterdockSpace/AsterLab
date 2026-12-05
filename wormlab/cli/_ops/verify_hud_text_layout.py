"""Verify that HUD text follows its content without clipping or empty rows, in Chinese and in English."""
from __future__ import annotations

import argparse
import json

from wormlab.cli import ROOT


def verify(window, output):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    window.timer.stop()
    output.mkdir(parents=True, exist_ok=True)
    counts = window.planning_counts(dict(ik_calls=33, optimizer_attempts=1,
        residual_evaluations=203, fk_calls=562, collision_checks=131, rrt_extensions=0))
    large_counts = window.planning_counts({key: 1234567 for key in (
        'ik_calls', 'optimizer_attempts', 'residual_evaluations', 'fk_calls',
        'collision_checks', 'rrt_extensions')})
    placeholders = window.planning_counts({})
    assert placeholders.count('-') == 6
    assert '逆解 0 次' in window.planning_counts({'ik_calls': 0})
    cases = (
        ('short', '沿旧锚点法线退出', '-', '-'),
        ('waiting', '前往锚点外侧 80mm 预对准位', '当前规划 -s\n' + placeholders,
         '后台计算逆解与碰撞路径…\n' + placeholders),
        ('complete', '仿真已就绪：A 端支撑，B 端可运动', '最近规划 0.11s\n' + counts,
         '80mm 预对准 → 轴向直线对接 · 0.11s 规划\n预计运动 7.00s\n' + counts),
        ('long', '实时目标不可达或路径受阻；保持最后一个可执行目标，可改用完整规划。'
         '当前位置与目标位置的误差需要在对接门控通过后重新确认。',
         '最近规划未通过 · 10.00s\n' + large_counts,
         '未在规划预算内找到无碰撞路径；可调整朝向或目标后重新规划。\n' + large_counts),
        ('short_again', '沿旧锚点法线退出', '-', '-'),
    )
    results = []
    widgets = dict(telemetry=window.hud.telemetry, overview=window.hud.overview,
        right_planning=window.planning_metrics, left_planning=window.plan_info)
    for width, height in ((1100, 720), (1280, 900), (1600, 900), (1724, 1068)):
        window.resize(width, height)
        app.processEvents()
        # The plan text lives on the control page; it is laid out only while that page is shown.
        # No page asks for more width than the panel has: none shows a bar to slide it sideways.
        for page in range(window.tabs.count()):
            window.tabs.setCurrentIndex(page)
            app.processEvents()
            scroll = window.tabs.widget(page)
            assert scroll.widget().minimumSizeHint().width() <= scroll.viewport().width(), (width, window.hud.PAGES[page][0], scroll.widget().minimumSizeHint().width(), scroll.viewport().width())
        window.tabs.setCurrentIndex(window.CONTROL_PAGE)
        states = []
        for name, status, right, left in cases:
            window.metrics.setText('支撑 A · g0    活动端 B    目标误差 10000.00mm / 89.98°')
            window.status.setText(status)
            window.planning_metrics.setText(right)
            window.plan_info.setText(left)
            for _ in range(4):
                window.hud.layout_hud()
                app.processEvents()
            for label in (window.metrics, window.status, window.planning_metrics, window.plan_info):
                assert label.height() >= label.heightForWidth(label.width()), (name, label.text(), label.size())
                assert label.minimumHeight() != label.maximumHeight()
            deck = window.hud
            assert deck.rect().contains(deck.telemetry.geometry())
            assert not deck.telemetry.geometry().intersects(deck.overview.geometry())
            assert not deck.overview.geometry().intersects(deck.log_panel.geometry())
            for field in window.inputs:
                assert field.lineEdit().width() >= field.fontMetrics().horizontalAdvance('10000.00') + 4
            states.append(dict(name=name, heights={key: widget.height() for key, widget in widgets.items()}))
            if name in ('waiting', 'complete', 'long'):
                window.grab().save(str(output / f'{width}x{height}_{name}.png'))
        for key in ('telemetry', 'right_planning', 'left_planning'):
            assert states[0]['heights'][key] < states[3]['heights'][key], (width, key, states)
            assert states[0]['heights'][key] == states[-1]['heights'][key], (width, key, states)
        results.append(dict(width=width, height=height, states=states))
    english = verify_english(window, output)
    report = dict(success=True, layouts=results, placeholders=True, text_fully_visible=True,
                  content_expands_and_shrinks=True, english_fits=english)
    (output / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    window.refresh()
    return report


def clipped(page):
    """The texts on a page that do not fit their widgets: buttons, check boxes and labels that do not wrap, each narrower than it asks to be."""
    from PySide6.QtWidgets import QCheckBox, QLabel, QPushButton

    found = []
    for widget in page.findChildren(QPushButton) + page.findChildren(QCheckBox) + page.findChildren(QLabel):
        if not widget.isVisible() or not widget.text() or isinstance(widget, QLabel) and (widget.wordWrap() or not widget.width()):
            continue
        if widget.sizeHint().width() > widget.width() + 1:
            found.append((type(widget).__name__, widget.text(), widget.width(), widget.sizeHint().width()))
    return found


def verify_english(window, output):
    """The same window switched to English: no page wider than the panel, no button, box or label cut short."""
    from PySide6.QtWidgets import QApplication

    from wormlab import i18n

    app = QApplication.instance()
    before = i18n.current()
    window.hud.switch_language("en")
    try:
        found = {}
        for width, height in ((1100, 720), (1600, 900)):
            window.resize(width, height)
            app.processEvents()
            for page in range(window.tabs.count()):
                window.hud.select_tab(page)
                window.refresh()
                app.processEvents()
                scroll = window.tabs.widget(page)
                assert scroll.widget().minimumSizeHint().width() <= scroll.viewport().width(), ("en", width, page, scroll.widget().minimumSizeHint().width(), scroll.viewport().width())
                cut = clipped(scroll.widget()) + clipped(window.hud.top)
                if cut:
                    found[f"{width}x{height}/{page}"] = cut
                window.grab().save(str(output / f"en_{width}x{height}_page{page:02d}.png"))
        assert not found, found
        return True
    finally:
        window.hud.switch_language(before)
        window.tabs.setCurrentIndex(window.CONTROL_PAGE)
        app.processEvents()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "分项验收")
    parser.parse_args(argv)
    try:
        from wormlab.qt_runtime import prepare_qt_plugins
        prepare_qt_plugins()
        from PySide6.QtWidgets import QApplication
        from wormlab.workbench import Workbench
    except ImportError as exc:
        raise RuntimeError("此分项验收需要 Qt 环境 (PySide6)，请在 .venv 环境下运行。") from exc
    app = QApplication.instance() or QApplication([])
    window = Workbench()
    window.show()
    app.processEvents()
    try:
        report = verify(window, ROOT / "outputs/hud_content_layout")
        print(json.dumps({key: value for key, value in report.items() if key != "layouts"}), flush=True)
    finally:
        window.close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())