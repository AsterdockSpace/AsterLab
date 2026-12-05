"""备注输入框：桌面用系统 QInputDialog，触屏用大按钮 + 快捷备注。

掌机上打字很慢，所以触屏版把最常用的几个备注做成一块块大按钮，点一下就填好；
需要自由输入时再点「⌨ 键盘」调 Windows 触控键盘。备注本身是可选的，点
「不写备注」也能直接保存这个点。
"""

from __future__ import annotations

from typing import Optional, Sequence

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from wormcontrol.ui.theme import UiProfile
from wormcontrol.ui.touch import open_touch_keyboard
from wormcontrol.ui.widgets.flow_layout import FlowLayout

DEFAULT_QUICK_NOTES: tuple[str, ...] = (
    "起点",
    "抓取位",
    "抬起",
    "放下",
    "安全位",
    "过渡点",
)


class NoteDialog(QDialog):
    """触屏备注对话框。"""

    def __init__(
        self,
        parent: Optional[QWidget],
        default: str = "",
        *,
        profile: UiProfile,
        quick_notes: Sequence[str] = DEFAULT_QUICK_NOTES,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("点位备注")
        self.setModal(True)
        self._profile = profile
        self._accepted_text = str(default or "")

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        hint = QLabel("给这个点写一句话；也可以直接点下面的常用名字。")
        hint.setWordWrap(True)
        root.addWidget(hint)

        self.edit = QLineEdit(str(default or ""))
        self.edit.setMinimumHeight(max(48, profile.slider_height))
        self.edit.selectAll()
        self.edit.returnPressed.connect(self._accept_current)
        root.addWidget(self.edit)

        quick = QWidget()
        flow = FlowLayout(quick, margin=0, h_spacing=10, v_spacing=10)
        for note in quick_notes:
            button = QPushButton(note)
            button.setMinimumHeight(max(46, profile.button_min_height))
            button.clicked.connect(lambda _checked=False, text=note: self._use_quick(text))
            flow.addWidget(button)
        root.addWidget(quick)

        self.keyboard_hint = QLabel("")
        self.keyboard_hint.setStyleSheet("color:#666;")
        self.keyboard_hint.setWordWrap(True)
        root.addWidget(self.keyboard_hint)

        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        self.keyboard_btn = QPushButton("⌨ 键盘")
        self.keyboard_btn.clicked.connect(self._on_keyboard)
        buttons.addWidget(self.keyboard_btn)

        self.empty_btn = QPushButton("不写备注")
        self.empty_btn.clicked.connect(self._accept_empty)
        buttons.addWidget(self.empty_btn)

        buttons.addStretch(1)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(self.cancel_btn)

        self.ok_btn = QPushButton("保存")
        self.ok_btn.setDefault(True)
        self.ok_btn.setStyleSheet(
            "background:#2e7d32;color:white;font-weight:700;"
        )
        self.ok_btn.clicked.connect(self._accept_current)
        buttons.addWidget(self.ok_btn)
        root.addLayout(buttons)

    # ------------------------------------------------------------------
    def _use_quick(self, text: str) -> None:
        self.edit.setText(text)
        self.edit.setFocus()

    def _on_keyboard(self) -> None:
        ok, message = open_touch_keyboard()
        self.keyboard_hint.setText(message)
        if ok:
            self.edit.setFocus()

    def _accept_current(self) -> None:
        self._accepted_text = str(self.edit.text()).strip()
        self.accept()

    def _accept_empty(self) -> None:
        self._accepted_text = ""
        self.accept()

    def result_text(self) -> str:
        return self._accepted_text


def ask_note(
    parent: Optional[QWidget],
    default: str = "",
    *,
    profile: UiProfile,
    quick_notes: Sequence[str] = DEFAULT_QUICK_NOTES,
) -> tuple[str, bool]:
    """统一入口：桌面档走 QInputDialog，触屏档走大按钮对话框。"""
    if not profile.touch:
        from PySide6.QtWidgets import QInputDialog

        text, ok = QInputDialog.getText(
            parent, "备注", "给这个点写一句话（可以留空）：", text=str(default)
        )
        return str(text).strip(), bool(ok)

    dialog = NoteDialog(
        parent, default, profile=profile, quick_notes=quick_notes
    )
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    return dialog.result_text(), bool(accepted)


__all__ = ["DEFAULT_QUICK_NOTES", "NoteDialog", "ask_note"]
