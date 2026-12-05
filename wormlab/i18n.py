"""The language the program speaks to its user, and translation where text is shown.

The program is written in Chinese, and a text's Chinese is its key in every
other language's catalog (``wormlab/locale/<language>.json``). Only what is
shown changes with the language: messages, refusals, events, reports and
files are made and kept in Chinese, and become another language where they
are shown, through :func:`tr`.

Which language is chosen, first that applies: a command line's ``--lang`` (or
:func:`use`), the environment variable ``WORMLAB_LANG``, the language saved
in this machine's ``local/settings.json``, else Chinese. A text without an
entry is shown as it is written.

Only the standard library is imported here, so that the command line can
translate its help without loading the simulation or Qt.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import string

ROOT = Path(__file__).resolve().parents[1]
#: Settings of this machine alone (see ``settings.LocalState``), read here for the language without loading the rest.
LOCAL = ROOT / "local" / "settings.json"
LOCALE = Path(__file__).resolve().parent / "locale"
ENV = "WORMLAB_LANG"
#: The language the program is written in.
SOURCE = "zh"
#: The languages it can be shown in, each by the name it calls itself.
LANGUAGES = {"zh": "中文", "en": "English"}  # i18n: keep

_CJK = re.compile(r"[　-〿㐀-䶿一-鿿＀-￯]")  # i18n: keep
_WORD = re.compile(r"[㐀-䶿一-鿿]")  # i18n: keep
_FORMATTER = string.Formatter()


def chinese(text) -> bool:
    """Whether a text has any Chinese in it (CJK characters or full-width punctuation)."""
    return isinstance(text, str) and _CJK.search(text) is not None


def N_(text):
    """Mark a text kept in a table to be translated where it is shown; returns it unchanged."""
    return text


def _known(language) -> str:
    language = str(language or "").strip().lower().replace("_", "-")
    language = {"cn": "zh", "zh-cn": "zh", "zh-hans": "zh", "en-us": "en", "en-gb": "en"}.get(language, language)
    if language not in LANGUAGES:
        raise ValueError(f"不支持的界面语言：{language}（可选：{'、'.join(LANGUAGES)}）")
    return language


def saved(path=None):
    """The language saved on this machine, or None when none was chosen or the settings cannot be read."""
    path = Path(path) if path is not None else LOCAL
    try:
        language = json.loads(path.read_text(encoding="utf-8")).get("language")
        return _known(language) if language else None
    except (OSError, ValueError, AttributeError):
        return None


def chosen(explicit=None) -> str:
    """The language to use: the one asked for explicitly, else the environment's, else the saved one, else Chinese."""
    for candidate in (explicit, os.environ.get(ENV), saved()):
        if candidate:
            return _known(candidate)
    return SOURCE


class Catalog:
    """One language's texts by their Chinese, and the patterns that find them again in text already filled in."""

    def __init__(self, texts):
        self.texts = dict(texts)
        self._patterns = None
        self._reverse = None
        #: Texts shown before, as they were translated: the same status line is shown many times a second.
        self.memo = {}

    @classmethod
    def load(cls, language):
        path = LOCALE / f"{language}.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        return cls(data.get("texts", {}))

    @staticmethod
    def _fields(template):
        """A template's literal parts and its fields, or None when it has no fields or cannot be read as a template."""
        try:
            parts = list(_FORMATTER.parse(template))
        except ValueError:
            return None
        if not any(field is not None for _, field, _, _ in parts):
            return None
        return parts

    @classmethod
    def _pattern(cls, template):
        """A regular expression matching the template filled in, with one group per field; None where it would match too much."""
        parts = cls._fields(template)
        if parts is None:
            return None
        literal = "".join(text for text, *_ in parts)
        # A template that is only fields and punctuation would be found in almost anything.
        if not _WORD.search(literal) and not re.search(r"[A-Za-z]{2}", literal):
            return None
        # Two fields with nothing between them cannot be told apart in the text they fill in.
        if any(field is not None and text == "" for i, (text, field, _, _) in enumerate(parts) if i and parts[i - 1][1] is not None):
            return None
        regex, names = [], []
        for text, field, _, _ in parts:
            regex.append(re.escape(text))
            if field is not None:
                regex.append(f"(?P<g{len(names)}>.*?)")
                names.append(field)
        longest = max((text for text, *_ in parts), key=len)
        return re.compile("".join(regex), re.DOTALL), names, longest, len(literal)

    def _build(self, mapping):
        found = []
        for template, translation in mapping.items():
            pattern = self._pattern(template)
            if pattern is not None:
                found.append((*pattern, translation))
        # The most specific first: the one with the most fixed text.
        found.sort(key=lambda item: -item[3])
        return found

    def patterns(self):
        if self._patterns is None:
            self._patterns = self._build(self.texts)
        return self._patterns

    def reverse(self):
        """The Chinese of each translation, and the patterns that find a translation filled in."""
        if self._reverse is None:
            exact = {}
            for source, translation in self.texts.items():
                exact.setdefault(translation, source)
            self._reverse = (exact, self._build(exact))
        return self._reverse


def _fill(template, values):
    """Fill a template's fields with texts already formatted, leaving out their format specifications."""
    out = []
    for text, field, _, _ in _FORMATTER.parse(template):
        out.append(text)
        if field is not None:
            out.append(values.get(field, "{" + field + "}"))
    return "".join(out)


_language = None
_catalogs = {}


def catalog(language=None) -> Catalog:
    language = language or current()
    if language not in _catalogs:
        _catalogs[language] = Catalog.load(language)
    return _catalogs[language]


def current() -> str:
    """The language texts are shown in now."""
    global _language
    if _language is None:
        try:
            _language = chosen()
        except ValueError:
            _language = SOURCE
    return _language


def use(language=None) -> str:
    """Show texts in this language from now on (None: choose again as at start); returns the language in use."""
    global _language
    _language = chosen(language)
    return _language


def _match(text, patterns, translate, depth):
    """A text filled in from one of the templates, given in the other language with its fields carried over."""
    for regex, names, longest, _, other in patterns:
        if longest and longest not in text:
            continue
        found = regex.fullmatch(text)
        if found is None:
            continue
        values = {}
        for i, name in enumerate(names):
            values.setdefault(name, translate(found.group(f"g{i}"), depth + 1))
        return _fill(other, values)
    return None


def _pieces(text, language, depth):
    """A text that has no entry of its own, translated line by line, clause by clause, item by item and sentence by sentence."""
    if "\n" not in text:
        # A short label and what it labels, such as a key and what it does.
        head, colon, rest = text.partition("：")  # i18n: keep
        if colon and head and rest and len(head) <= 16 and "；" not in head:  # i18n: keep
            shown = (_translate(head, language, depth + 1), _translate(rest, language, depth + 1))
            if shown != (head, rest):
                return f"{shown[0]}: {shown[1]}"
    for separator, joined in (("\n", "\n"), ("；", "; "), ("、", ", ")):  # i18n: keep
        if separator in text:
            pieces = text.split(separator)
            shown = [_translate(piece, language, depth + 1) for piece in pieces]
            return joined.join(shown) if shown != pieces else None
    sentences = re.findall(r"[^。]+。?", text)  # i18n: keep
    if len(sentences) > 1:
        shown = []
        for sentence in sentences:
            done = _translate(sentence, language, depth + 1)
            if done == sentence and sentence.endswith("。"):  # i18n: keep
                bare = _translate(sentence[:-1], language, depth + 1)
                done = bare + "." if bare != sentence[:-1] else sentence
            shown.append(done)
        return " ".join(shown) if shown != sentences else None
    head, colon, rest = text.partition("：")  # i18n: keep
    if colon and head and rest:
        shown = (_translate(head, language, depth + 1), _translate(rest, language, depth + 1))
        return f"{shown[0]}: {shown[1]}" if shown != (head, rest) else None
    return None


def _translate(text, language, depth=0):
    """A shown text in a language: its own entry, a template it fills in, or its parts one by one."""
    if language == SOURCE or not chinese(text) or depth > 6:
        return text
    book = catalog(language)
    found = book.texts.get(text)
    if found is not None:
        return found
    if depth == 0 and text in book.memo:
        return book.memo[text]
    stripped = text.strip()
    if stripped != text and stripped:
        inner = _translate(stripped, language, depth)
        found = text[: len(text) - len(text.lstrip())] + inner + text[len(text.rstrip()):] if inner != stripped else text
    else:
        found = _match(text, book.patterns(), lambda part, d: _translate(part, language, d), depth)
        if found is None:
            found = _pieces(text, language, depth)
        if found is None:
            found = text
    if depth == 0:
        if len(book.memo) > 4096:
            book.memo.clear()
        book.memo[text] = found
    return found


def tr(text, /, **fields) -> str:
    """A text as shown in the current language, with its fields filled in.

    ``text`` is the Chinese as written in the program: a plain text, a
    template whose ``{fields}`` are given as keywords, or a message already
    filled in elsewhere (an event, a refusal), which is matched against the
    catalog's templates. Anything else is turned into text first.
    """
    text = "" if text is None else str(text)
    language = current()
    if fields:
        template = text if language == SOURCE else catalog(language).texts.get(text, text)
        return template.format(**fields)
    return _translate(text, language)


def source(text, language=None):
    """The Chinese a text shown in a language was made from, or None when it is not known to come from the catalog."""
    language = language or current()
    if language == SOURCE:
        return text
    exact, patterns = catalog(language).reverse()
    if text in exact:
        return exact[text]
    found = _match(text, patterns, lambda part, d: source(part, language) or part, 0)
    if found is None and "\n" in text:
        lines = text.split("\n")
        made = [source(line, language) or line if line else line for line in lines]
        found = "\n".join(made) if made != lines else None
    return found


def switch(text, before, after):
    """A text shown in one language as it is shown in another; unchanged when where it came from is not known."""
    if before == after or not text:
        return text
    original = text if before == SOURCE else source(text, before)
    if original is None:
        return text
    if after == SOURCE:
        return original
    return _translate(original, after)


def retranslate(root, before, after):
    """Turn every text a Qt window shows from one language into another, in place.

    Labels, buttons and check boxes, group and tab titles, list, tree, table
    and combo items, headers, placeholders, spin box prefixes and suffixes,
    window titles, actions and every tool tip. A text that did not come from
    the catalog (a name, a path, a number) stays as it is; texts the window
    writes again as it refreshes are written in the new language then. Qt is
    imported here only, so that the rest of this module stays light.
    """
    if before == after:
        return
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (QAbstractButton, QComboBox, QDoubleSpinBox, QGroupBox, QLabel, QLineEdit, QListWidget,
                                   QPlainTextEdit, QSpinBox, QTabWidget, QTableWidget, QTextEdit, QTreeWidget, QWidget)

    def turn(get, put):
        text = get()
        if text:
            shown = switch(text, before, after)
            if shown != text:
                put(shown)

    def items(item, columns):
        for column in range(columns):
            turn(lambda: item.text(column), lambda text: item.setText(column, text))
            turn(lambda: item.toolTip(column), lambda text: item.setToolTip(column, text))
        for i in range(item.childCount()):
            items(item.child(i), columns)

    for widget in (root, *root.findChildren(QWidget)):
        turn(widget.toolTip, widget.setToolTip)
        if widget.isWindow():
            turn(widget.windowTitle, widget.setWindowTitle)
        for action in widget.actions():
            turn(action.text, action.setText)
            turn(action.toolTip, action.setToolTip)
        if isinstance(widget, (QLabel, QAbstractButton)):
            turn(widget.text, widget.setText)
        elif isinstance(widget, QGroupBox):
            turn(widget.title, widget.setTitle)
        elif isinstance(widget, QTabWidget):
            for i in range(widget.count()):
                turn(lambda: widget.tabText(i), lambda text: widget.setTabText(i, text))
                turn(lambda: widget.tabToolTip(i), lambda text: widget.setTabToolTip(i, text))
        elif isinstance(widget, QComboBox):
            for i in range(widget.count()):
                turn(lambda: widget.itemText(i), lambda text: widget.setItemText(i, text))
                turn(lambda: widget.itemData(i, Qt.ItemDataRole.ToolTipRole), lambda text: widget.setItemData(i, text, Qt.ItemDataRole.ToolTipRole))
        elif isinstance(widget, (QLineEdit, QPlainTextEdit, QTextEdit)):
            turn(widget.placeholderText, widget.setPlaceholderText)
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            turn(widget.prefix, widget.setPrefix)
            turn(widget.suffix, widget.setSuffix)
            turn(widget.specialValueText, widget.setSpecialValueText)
        if isinstance(widget, QTreeWidget):
            items(widget.headerItem(), widget.columnCount())
            for i in range(widget.topLevelItemCount()):
                items(widget.topLevelItem(i), widget.columnCount())
        elif isinstance(widget, QListWidget):
            for i in range(widget.count()):
                item = widget.item(i)
                turn(item.text, item.setText)
                turn(item.toolTip, item.setToolTip)
        elif isinstance(widget, QTableWidget):
            for column in range(widget.columnCount()):
                header = widget.horizontalHeaderItem(column)
                if header is not None:
                    turn(header.text, header.setText)
            for row in range(widget.rowCount()):
                for column in range(widget.columnCount()):
                    cell = widget.item(row, column)
                    if cell is not None:
                        turn(cell.text, cell.setText)
                        turn(cell.toolTip, cell.setToolTip)
