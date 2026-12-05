"""Settings kept outside the running program.

Posture configurations are shared: one JSON file each under config/postures,
versioned with the repository. What this machine prefers is not: its default
posture configuration, its saved window settings and the language it is shown
in live in local/settings.json, which the repository ignores.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import re

from .config import ROOT
from .i18n import LOCAL
from .posture import MODES, Weights

POSTURES = ROOT / "config" / "postures"
POSTURE_SCHEMA = "wormlab.posture/1"
LOCAL_SCHEMA = "wormlab.local/1"


def posture_modes(folder=POSTURES):
    """Every posture configuration by name: the built-in ones, then those saved in the repository."""
    modes = dict(MODES)
    for path in sorted(Path(folder).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != POSTURE_SCHEMA:
            raise ValueError(f"不支持的姿态配置格式：{path.name}")
        modes[str(data["name"])] = Weights(**data["weights"])
    return modes


def save_posture(name, weights, folder=POSTURES):
    """Save weights under a name as a new posture configuration, or over one saved before."""
    name = str(name).strip()
    if not name or len(name) > 40 or re.search(r'[\\/:*?"<>|\x00-\x1f]', name) or name.startswith("."):
        raise ValueError("配置名称须为 1–40 个字符，且不含路径符号")
    if name in MODES or name == "自定义":
        raise ValueError(f"“{name}”是内置名称，请换一个名称")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    content = {"schema": POSTURE_SCHEMA, "name": name, "weights": asdict(weights)}
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


class LocalState:
    """What this machine keeps for itself: a default posture configuration, saved window settings and a language.

    The language is kept only once one has been chosen (``i18n`` reads it from here at start).
    """

    def __init__(self, path=LOCAL):
        self.path = Path(path)
        self.default_posture = None
        self.archive = None
        self.language = None
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("schema") != LOCAL_SCHEMA:
                raise ValueError(f"不支持的本机设置格式：{self.path}")
            self.default_posture = data.get("default_posture")
            self.archive = data.get("archive")
            self.language = data.get("language")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        content = {"schema": LOCAL_SCHEMA, "default_posture": self.default_posture, "archive": self.archive}
        if self.language is not None:
            content["language"] = self.language
        self.path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
