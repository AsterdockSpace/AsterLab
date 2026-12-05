"""录制程序文档（``programs/*.json``）：点位 + 备注 + 每段限速 + 安全位。

设计要点
--------

1. **只存位置，不存时间**：回放的速度/加速度由 :mod:`wormcontrol.record.planner` 现算。
   这一条来自用户明确要求（"我甚至想让你回放的时候直接顺滑移动，示教只示教位置"），
   也顺带让文件小、可读、可手改。
2. **角度一律逻辑角（°）**：与界面、限位、规划器同一套（换算只在
   :mod:`wormcontrol.hub.axes` / :mod:`wormcontrol.models`）。
3. **向后兼容第二代**：``host2/motion_program.json`` 的
   ``{"waypoints": [{"J1": {"vendor": ..., "pos_deg": ...}}]}`` 能直接读进来，
   自动升成 v2（备注为空、速度倍率 1.0）。
4. **原子写 + 草稿**：写一半掉电不会留下半截 JSON；编辑过程中每 5 秒存一份草稿，
   崩溃/断电重开后能问"要不要恢复"。

文件格式::

    {
      "format": "wormcontrol/2",
      "title": "抓取演示",
      "created": "2026-03-01T10:22:00",
      "caps": {"J1": {"v_deg_s": 20.0, "a_deg_s2": 60.0}},
      "waypoints": [
        {"note": "抓取位", "speed_scale": 0.3, "safe": false,
         "pose": {"J1": 12.3, "J2": -40.0}}
      ]
    }
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from wormcontrol import paths

FORMAT = "wormcontrol/2"
"""本代文件格式标识。读到别的值按"尽力解析"处理，不直接拒绝。"""

DEFAULT_SPEED_SCALE = 1.0
MIN_SPEED_SCALE = 0.05
MAX_SPEED_SCALE = 3.0


class ProgramError(ValueError):
    """程序文件读写/解析失败（消息可直接给用户看）。"""


def _now_text() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _clamp_scale(value: object) -> float:
    try:
        scale = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_SPEED_SCALE
    return max(MIN_SPEED_SCALE, min(MAX_SPEED_SCALE, scale))


@dataclass
class Waypoint:
    """一个录制点：姿态 + 备注 + 段限速 + 是否安全位。"""

    pose: dict[str, float] = field(default_factory=dict)
    """``{轴名: 逻辑角°}``。只包含当时**在线**的轴。"""

    note: str = ""
    """这一点的备注（用户唯一要求写的东西）。"""

    speed_scale: float = DEFAULT_SPEED_SCALE
    """走到这一点所在段的限速倍率（1.0 = 用该轴 v_cap）。"""

    safe: bool = False
    """安全位：收工/断电前可以让机械臂回到这里。"""

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"pose": {k: round(float(v), 4) for k, v in self.pose.items()}}
        if self.note:
            payload["note"] = self.note
        if abs(self.speed_scale - DEFAULT_SPEED_SCALE) > 1e-9:
            payload["speed_scale"] = round(float(self.speed_scale), 3)
        if self.safe:
            payload["safe"] = True
        return payload

    @classmethod
    def from_json(cls, raw: object) -> Optional["Waypoint"]:
        if not isinstance(raw, dict):
            return None
        pose_raw = raw.get("pose")
        pose: dict[str, float] = {}
        if isinstance(pose_raw, dict):
            for name, value in pose_raw.items():
                try:
                    pose[str(name)] = float(value)
                except (TypeError, ValueError):
                    continue
        if not pose:
            return None
        return cls(
            pose=pose,
            note=str(raw.get("note") or ""),
            speed_scale=_clamp_scale(raw.get("speed_scale", DEFAULT_SPEED_SCALE)),
            safe=bool(raw.get("safe")),
        )

    def copy(self) -> "Waypoint":
        return replace(self, pose=dict(self.pose))

    def angles_text(self, limit: int = 4) -> str:
        """``J1:12.3° J2:-40.0° …``（列表里显示用，长了截断）。"""
        items = sorted(self.pose.items())
        head = " ".join(f"{name}:{value:.1f}°" for name, value in items[:limit])
        if len(items) > limit:
            head += f" …(+{len(items) - limit})"
        return head


@dataclass
class ProgramDocument:
    """一份录制程序。"""

    waypoints: list[Waypoint] = field(default_factory=list)
    title: str = ""
    caps: dict[str, dict[str, float]] = field(default_factory=dict)
    """``{轴名: {"v_deg_s": .., "a_deg_s2": ..}}``；缺省用全局默认。"""

    created: str = field(default_factory=_now_text)
    path: Optional[Path] = None

    # ---- 便捷 ----
    def __len__(self) -> int:
        return len(self.waypoints)

    def is_empty(self) -> bool:
        return not self.waypoints

    def safe_waypoint(self) -> Optional[Waypoint]:
        """安全位（有多个取最后一个）。"""
        found = [wp for wp in self.waypoints if wp.safe]
        return found[-1] if found else None

    def axes_used(self) -> tuple[str, ...]:
        names: list[str] = []
        for waypoint in self.waypoints:
            for name in waypoint.pose:
                if name not in names:
                    names.append(name)
        return tuple(sorted(names))

    def replace_waypoint(self, index: int, waypoint: Waypoint) -> None:
        if not 0 <= index < len(self.waypoints):
            raise IndexError(f"点位下标越界：{index}")
        self.waypoints[index] = waypoint

    def move(self, index: int, delta: int) -> int:
        """上移/下移一个点，返回新下标。"""
        target = max(0, min(len(self.waypoints) - 1, index + delta))
        if target == index:
            return index
        waypoint = self.waypoints.pop(index)
        self.waypoints.insert(target, waypoint)
        return target

    def duplicate(self, index: int) -> int:
        """复制一个点（插在它后面），返回新下标。"""
        if not 0 <= index < len(self.waypoints):
            raise IndexError(f"点位下标越界：{index}")
        clone = self.waypoints[index].copy()
        clone.safe = False
        self.waypoints.insert(index + 1, clone)
        return index + 1

    def set_safe(self, index: int) -> None:
        """把某点设为唯一安全位。"""
        if not 0 <= index < len(self.waypoints):
            raise IndexError(f"点位下标越界：{index}")
        for position, waypoint in enumerate(self.waypoints):
            waypoint.safe = position == index

    def caps_for(self, axis: str) -> dict[str, float]:
        return dict(self.caps.get(axis, {}))

    # ---- 序列化 ----
    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format": FORMAT,
            "title": self.title,
            "created": self.created,
            "waypoints": [wp.to_json() for wp in self.waypoints],
        }
        if self.caps:
            payload["caps"] = {
                name: {key: float(value) for key, value in caps.items()}
                for name, caps in self.caps.items()
            }
        return payload

    @classmethod
    def from_json(cls, raw: object, path: Optional[Path] = None) -> "ProgramDocument":
        if not isinstance(raw, dict):
            raise ProgramError(f"程序文件根须为对象，实际是 {type(raw).__name__}")
        waypoints_raw = raw.get("waypoints")
        if waypoints_raw is None:
            raise ProgramError("程序文件缺少「waypoints」")
        if not isinstance(waypoints_raw, list):
            raise ProgramError("「waypoints」须为数组")

        waypoints: list[Waypoint] = []
        for item in waypoints_raw:
            if _looks_like_legacy_pose(item):
                converted = _convert_legacy_pose(item)
                if converted is not None:
                    waypoints.append(converted)
                continue
            parsed = Waypoint.from_json(item)
            if parsed is not None:
                waypoints.append(parsed)

        caps: dict[str, dict[str, float]] = {}
        caps_raw = raw.get("caps")
        if isinstance(caps_raw, dict):
            for name, entry in caps_raw.items():
                if not isinstance(entry, dict):
                    continue
                clean: dict[str, float] = {}
                for key in ("v_deg_s", "a_deg_s2"):
                    value = entry.get(key)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        clean[key] = float(value)
                if clean:
                    caps[str(name)] = clean

        # 第二代的限速键（v_xxj_deg_s / v_dm_deg_s）没有逐轴含义，直接忽略：
        # 第三代的速度上限在 config.json 的 v_cap_deg_s 上，逐轴更准。
        return cls(
            waypoints=waypoints,
            title=str(raw.get("title") or ""),
            caps=caps,
            created=str(raw.get("created") or _now_text()),
            path=path,
        )

    # ---- 磁盘 ----
    def save(self, path: Optional[Path] = None) -> Path:
        target = Path(path) if path is not None else (self.path or default_program_path())
        write_program(self, target)
        self.path = target
        return target


# --------------------------------------------------------------------------
# 旧格式（第二代）兼容
# --------------------------------------------------------------------------


def _looks_like_legacy_pose(item: object) -> bool:
    """判断是不是第二代的裸点位 ``{轴: {vendor, pos_deg}}``。"""
    if not isinstance(item, dict) or not item:
        return False
    if "pose" in item:
        return False
    for value in item.values():
        if isinstance(value, dict) and ("pos_deg" in value or "pos" in value):
            return True
    return False


def _convert_legacy_pose(item: Mapping[str, Any]) -> Optional[Waypoint]:
    """第二代点位 → v2 点位（角度已经是度；旧档没有备注）。"""
    pose: dict[str, float] = {}
    for name, entry in item.items():
        if not isinstance(entry, dict):
            continue
        value = entry.get("pos_deg", entry.get("pos"))
        try:
            pose[str(name)] = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
    if not pose:
        return None
    return Waypoint(pose=pose)


# --------------------------------------------------------------------------
# 读写
# --------------------------------------------------------------------------


def default_program_path() -> Path:
    """默认保存位置：``wormControl/programs/``。"""
    return paths.programs_dir() / "untitled.json"


def list_programs() -> list[Path]:
    """程序库里的所有程序（按修改时间新→旧）。"""
    folder = paths.programs_dir()
    if not folder.is_dir():
        return []
    files = [p for p in folder.glob("*.json") if p.name.endswith(".json")]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def load_program(path: Path) -> ProgramDocument:
    """读一份程序；文件坏了抛 :class:`ProgramError`（带路径与原因）。"""
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProgramError(f"读不了程序文件（{target}）：{exc}") from exc
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProgramError(f"程序文件 JSON 语法错误（{target}）：{exc}") from exc
    document = ProgramDocument.from_json(raw, target)
    document.path = target
    return document


def load_program_or_empty(path: Optional[Path] = None) -> ProgramDocument:
    """读程序，失败返回空文档（界面启动用，绝不崩）。"""
    if path is None:
        return ProgramDocument(path=default_program_path())
    try:
        return load_program(path)
    except ProgramError:
        return ProgramDocument(path=Path(path))


def write_program(document: ProgramDocument, path: Path) -> None:
    """原子写（同目录临时文件 + ``os.replace``）。"""
    payload = document.to_json()
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except OSError as exc:
        raise ProgramError(f"保存失败（{target}）：{exc}") from exc


# --------------------------------------------------------------------------
# 草稿（防崩溃丢数据）
# --------------------------------------------------------------------------


def draft_path() -> Path:
    return paths.drafts_dir() / "current.json"


def save_draft(document: ProgramDocument) -> bool:
    """存草稿；失败返回 ``False``（草稿存不下不该打断用户）。"""
    try:
        payload = document.to_json()
        payload["draft"] = True
        payload["saved_at"] = _now_text()
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        paths.ensure_drafts_dir()
        target = draft_path()
        tmp = target.with_name(target.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp, target)
        return True
    except OSError:
        return False


def load_draft() -> Optional[ProgramDocument]:
    target = draft_path()
    if not target.is_file():
        return None
    try:
        return load_program(target)
    except ProgramError:
        return None


def clear_draft() -> None:
    try:
        draft_path().unlink()
    except OSError:
        pass


# --------------------------------------------------------------------------
# 导出
# --------------------------------------------------------------------------


def export_csv(document: ProgramDocument, path: Path) -> Path:
    """导出 CSV：每行一个点，每轴一列（Excel 直接开）。

    表头：``序号, 备注, 段限速, 安全位, <轴1>, <轴2>, …``
    缺失角度写空字符串（不写 0 —— 0 是"真的在 0°"，空才是"当时没读到"）。
    """
    axes = document.axes_used()
    lines = [
        ",".join(
            ["序号", "备注", "段限速", "安全位"]
            + [f"{name}(°)" for name in axes]
        )
    ]
    for index, waypoint in enumerate(document.waypoints, 1):
        row = [
            str(index),
            _csv_escape(waypoint.note),
            f"{waypoint.speed_scale:.2f}",
            "1" if waypoint.safe else "",
        ]
        for name in axes:
            value = waypoint.pose.get(name)
            row.append("" if value is None else f"{value:.3f}")
        lines.append(",".join(row))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _csv_escape(text: str) -> str:
    value = str(text)
    if any(ch in value for ch in (",", '"', "\n")):
        return '"' + value.replace('"', '""') + '"'
    return value


def summarize(document: ProgramDocument) -> str:
    """一行摘要（状态栏/标题用）。"""
    if document.is_empty():
        return "空程序"
    notes = sum(1 for wp in document.waypoints if wp.note)
    return f"{len(document.waypoints)} 点（{notes} 个有备注）｜{len(document.axes_used())} 轴"


__all__ = [
    "DEFAULT_SPEED_SCALE",
    "FORMAT",
    "MAX_SPEED_SCALE",
    "MIN_SPEED_SCALE",
    "ProgramDocument",
    "ProgramError",
    "Waypoint",
    "clear_draft",
    "default_program_path",
    "draft_path",
    "export_csv",
    "list_programs",
    "load_draft",
    "load_program",
    "load_program_or_empty",
    "save_draft",
    "summarize",
    "write_program",
]
