"""The interface language: Chinese unless another is chosen, English from its catalog, and nothing stored changes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import string
import subprocess
import sys

import pytest

from wormlab import i18n
from wormlab.i18n import Catalog, tr

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


@pytest.fixture
def english(monkeypatch):
    """English for the length of a test, back to Chinese after it."""
    i18n.use("en")
    yield i18n.catalog("en")
    i18n.use("zh")


@pytest.fixture
def small(monkeypatch):
    """A catalog of a few entries in place of the real one."""
    book = Catalog({"锚点": "Anchor", "{end} 端已安装作业部": "End {end} already carries a tool",
                    "已到达：位置误差 {pe:.2f} mm": "Arrived: position error {pe:.2f} mm",
                    "正在沿来路退回": "retreating along the path it came", "关节尚未停稳": "Joints have not settled"})
    monkeypatch.setitem(i18n._catalogs, "en", book)
    i18n.use("en")
    yield book
    i18n.use("zh")


def test_chinese_is_the_default_and_shows_texts_as_written(monkeypatch, tmp_path):
    monkeypatch.delenv(i18n.ENV, raising=False)
    monkeypatch.setattr(i18n, "LOCAL", tmp_path / "settings.json")
    assert i18n.chosen() == "zh" and i18n.use() == "zh"
    assert tr("锚点") == "锚点" and tr("  -h, --help  显示本帮助信息并退出") == "  -h, --help  显示本帮助信息并退出"
    value = 1.23456
    assert tr("已到达：位置误差 {pe:.2f} mm", pe=value) == f"已到达：位置误差 {value:.2f} mm"
    # A message already filled in, a refusal or anything else is shown unchanged.
    assert tr("A 端已安装作业部") == "A 端已安装作业部" and tr(ValueError("关节尚未停稳")) == "关节尚未停稳" and tr(None) == ""


def test_the_language_is_chosen_explicitly_then_by_environment_then_as_saved(monkeypatch, tmp_path):
    saved = tmp_path / "settings.json"
    monkeypatch.setattr(i18n, "LOCAL", saved)
    monkeypatch.delenv(i18n.ENV, raising=False)
    saved.write_text(json.dumps({"schema": "wormlab.local/1", "language": "en"}), encoding="utf-8")
    assert i18n.saved() == "en" and i18n.chosen() == "en"
    monkeypatch.setenv(i18n.ENV, "zh")
    assert i18n.chosen() == "zh" and i18n.chosen("en") == "en"
    with pytest.raises(ValueError):
        i18n.chosen("fr")
    # Settings that cannot be read choose nothing.
    saved.write_text("{", encoding="utf-8")
    monkeypatch.delenv(i18n.ENV, raising=False)
    assert i18n.saved() is None and i18n.chosen() == "zh"


def test_english_comes_from_the_catalog_with_its_fields_filled_in(small):
    assert tr("锚点") == "Anchor"
    assert tr("{end} 端已安装作业部", end="B") == "End B already carries a tool"
    assert tr("已到达：位置误差 {pe:.2f} mm", pe=1.234) == "Arrived: position error 1.23 mm"


def test_a_message_filled_in_elsewhere_is_found_by_its_template(small):
    # Refusals and events are kept in Chinese; where they are shown, the template they were filled in from is found.
    assert tr("A 端已安装作业部") == "End A already carries a tool"
    assert tr("已到达：位置误差 0.12 mm") == "Arrived: position error 0.12 mm"
    # A message made of two, joined as the controller joins them, is translated part by part.
    assert tr("关节尚未停稳；正在沿来路退回") == "Joints have not settled; retreating along the path it came"


def test_a_text_without_an_entry_is_shown_in_chinese(small):
    assert tr("没有这一条") == "没有这一条"
    assert tr("没有这一条 {x}", x=3) == "没有这一条 3"
    assert tr("plain ascii") == "plain ascii"


def test_a_shown_text_can_be_turned_back_and_into_the_other_language(small):
    assert i18n.source("End B already carries a tool", "en") == "B 端已安装作业部"
    assert i18n.switch("Anchor", "en", "zh") == "锚点" and i18n.switch("锚点", "zh", "en") == "Anchor"
    # What did not come from the catalog stays as it is: a scene's or an anchor's own name.
    assert i18n.switch("地面锚点 3", "zh", "en") == "地面锚点 3" and i18n.switch("Ground 3", "en", "zh") == "Ground 3"


def test_the_saved_settings_are_written_as_before_unless_a_language_was_chosen(tmp_path):
    from wormlab.settings import LocalState

    path = tmp_path / "local" / "settings.json"
    local = LocalState(path)
    local.default_posture = "平稳"
    local.save()
    assert json.loads(path.read_text(encoding="utf-8")) == {"schema": "wormlab.local/1", "default_posture": "平稳", "archive": None}
    local.language = "en"
    local.save()
    assert LocalState(path).language == "en" and i18n.saved(path) == "en"


def test_every_entry_keeps_the_fields_of_its_chinese():
    data = json.loads((ROOT / "wormlab" / "locale" / "en.json").read_text(encoding="utf-8"))
    assert data["schema"] == "wormlab.locale/1" and data["language"] == "en" and data["glossary"]["锚点"] == "anchor"
    formatter = string.Formatter()

    def fields(text):
        try:
            return {name: spec for _, name, spec, _ in formatter.parse(text) if name is not None}
        except ValueError:
            return None
    wrong = []
    for source, english in data["texts"].items():
        theirs, ours = fields(source), fields(english)
        if not english or (theirs is None) != (ours is None) or theirs is not None and (not set(ours) <= set(theirs) or any(theirs[n] != s for n, s in ours.items())):
            wrong.append(source)
    assert not wrong, wrong[:10]


def test_the_command_line_the_window_and_its_messages_are_all_routed_and_translated():
    from wormlab.cli._ops import i18n_coverage

    report = i18n_coverage.survey("en", {1, 2, 3})
    for number, tier in report["tiers"].items():
        assert not tier["missing"], (number, tier["missing"][:10])
        assert not tier["remaining"], (number, tier["remaining"][:10])


def _run(*args, language=None):
    env = {key: value for key, value in os.environ.items() if key != i18n.ENV}
    if language:
        env[i18n.ENV] = language
    return subprocess.run([PYTHON, *args], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)


def test_the_language_layer_and_the_help_load_nothing_heavy():
    probe = ("import sys, wormlab.i18n, wormlab.cli, wormlab.cli.__main__, wormlab.cli.asset, wormlab.cli.ops;"
             "print([m for m in ('mujoco', 'PySide6', 'torch', 'lerobot', 'OCP') if m in sys.modules])")
    done = _run("-c", probe)
    assert done.returncode == 0 and done.stdout.strip() == "[]", done.stdout + done.stderr


def test_the_command_line_speaks_english_when_asked():
    chinese = _run("-m", "wormlab.cli", "--help", language="zh")
    assert chinese.returncode == 0 and chinese.stdout.startswith("用法: python -m wormlab.cli")
    english = _run("-m", "wormlab.cli", "--lang", "en", "--help", language="zh")
    assert english.returncode == 0 and english.stdout.startswith("Usage: python -m wormlab.cli") and "可用领域" not in english.stdout
    domain = _run("-m", "wormlab.cli", "asset", "--help", language="en")
    assert domain.returncode == 0 and "Robot model" not in domain.stderr and not any("一" <= ch <= "鿿" for ch in domain.stdout)
    wrong = _run("-m", "wormlab.cli", "--lang", "en", "nope")
    assert wrong.returncode == 2 and wrong.stderr.startswith("Error: unknown domain 'nope'")
    unknown = _run("-m", "wormlab.cli", "--lang", "fr", "--help")
    assert unknown.returncode == 2 and "不支持的界面语言" in unknown.stderr


WIDGETS = """
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QLabel, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget
from wormlab import i18n
from wormlab.i18n import Catalog, tr
i18n._catalogs["en"] = Catalog({"锚点": "Anchor", "{end} 端已安装作业部": "End {end} already carries a tool",
                                "正在沿来路退回": "retreating along the path it came", "关节尚未停稳": "Joints have not settled"})
app = QApplication([])
i18n.use("zh")
window = QWidget(); layout = QVBoxLayout(window)
label = QLabel(tr("锚点")); label.setToolTip(tr("关节尚未停稳")); layout.addWidget(label)
box = QCheckBox(tr("{end} 端已安装作业部", end="A")); layout.addWidget(box)
combo = QComboBox(); combo.addItem(tr("锚点"), "anchor"); combo.addItem("地面锚点 3", "g3"); layout.addWidget(combo)
tree = QTreeWidget(); tree.setHeaderLabels([tr("锚点")]); tree.addTopLevelItem(QTreeWidgetItem([tr("正在沿来路退回")])); layout.addWidget(tree)
i18n.use("en"); i18n.retranslate(window, "zh", "en")
assert (label.text(), label.toolTip(), box.text()) == ("Anchor", "Joints have not settled", "End A already carries a tool")
assert [combo.itemText(i) for i in range(2)] == ["Anchor", "地面锚点 3"] and combo.currentData() == "anchor"
assert tree.headerItem().text(0) == "Anchor" and tree.topLevelItem(0).text(0) == "retreating along the path it came"
i18n.use("zh"); i18n.retranslate(window, "en", "zh")
assert (label.text(), label.toolTip(), box.text(), combo.itemText(0)) == ("锚点", "关节尚未停稳", "A 端已安装作业部", "锚点")
print("turned")
"""


def test_a_window_is_turned_into_the_other_language_and_back():
    pytest.importorskip("PySide6")
    # In a process of its own: Qt allows one application per process, and other tests make theirs.
    env = {key: value for key, value in os.environ.items() if key != i18n.ENV}
    env["QT_QPA_PLATFORM"] = "offscreen"
    done = subprocess.run([PYTHON, "-c", WIDGETS], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0 and done.stdout.strip().endswith("turned"), done.stdout + done.stderr
