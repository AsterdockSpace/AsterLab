"""The episodes that have been recorded, and the sets made from them.

An episode is a directory, as the recorder leaves it. Here they are found
and listed, with what each one is: its task, how it ended, who made it, in
which scene, with which calibration. From the list a set is chosen, divided
into parts for training and for testing, and written down as a manifest
with a version, so that what a model was trained on can be said exactly
and traced back to every episode in it.

A set is divided by whole episodes, never by samples: the samples of one
episode are next to each other in time and would give the test away. It can
also be divided by where the target stood or by scene, to test on places or
scenes that were never trained on.

What a person says about an episode after the fact, that it is to be
discarded, that a stretch of it was a take-over, a tag, is kept beside it
in ``labels.json``. The recording itself is never altered.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .exporting import EXAM_SEEDS, HELD_OUT, by_hand, exam_seeds_in, hesitating
from .recording import validate_episode

SCHEMA = "wormlab.dataset/1"
LABELS = "wormlab.labels/1"
PARTS = ("train", "val", "test")

_SKIP_DIRS = frozenset({"first_person", "first_person_depth", "overview", "datasets", "__pycache__"})
_INDEX_CACHE_FILE = ".index_cache.json"
_INDEX_CACHE_SCHEMA = "wormlab.index_cache/3"


def _iter_episode_dirs(root: Path, max_depth: int = 3) -> list[Path]:
    """Fast shallow discovery of episode directories up to ``max_depth`` levels.

    Stops descending as soon as a directory containing ``metadata.json`` is
    reached and explicitly skips image frame folders, dataset manifests, caches,
    and hidden directories so multi-thousand-episode shelves never stat PNGs.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    if (root / "metadata.json").is_file():
        return [root] if (root / "observations.jsonl").is_file() else []

    found: list[Path] = []

    def _scan(current: str, depth: int) -> None:
        try:
            scanner = os.scandir(current)
        except OSError:
            return
        with scanner as entries:
            for entry in entries:
                name = entry.name
                if name.startswith(".") or name in _SKIP_DIRS:
                    continue
                try:
                    if not entry.is_dir():
                        continue
                except OSError:
                    continue
                entry_path = entry.path
                if os.path.isfile(os.path.join(entry_path, "metadata.json")):
                    if os.path.isfile(os.path.join(entry_path, "observations.jsonl")):
                        found.append(Path(entry_path))
                    continue
                if depth < max_depth:
                    _scan(entry_path, depth + 1)

    _scan(os.fspath(root), 1)
    found.sort(key=lambda p: (p / "metadata.json").as_posix())
    return found


def _stat_pair(file_path: Path) -> tuple[int, int]:
    try:
        st = file_path.stat()
    except OSError:
        return (-1, -1)
    return (st.st_mtime_ns, st.st_size)


def _episode_fingerprint(path: Path) -> list[object]:
    meta_ns, meta_sz = _stat_pair(path / "metadata.json")
    obs_ns, obs_sz = _stat_pair(path / "observations.jsonl")
    labels_file = path / "labels.json"
    lbl_ns, lbl_sz = _stat_pair(labels_file)
    lbl_digest = ""
    if 0 <= lbl_sz <= 65536:
        try:
            lbl_digest = hashlib.blake2b(labels_file.read_bytes(), digest_size=8).hexdigest()
        except OSError:
            lbl_digest = ""
    scene_ns, scene_sz = _stat_pair(path / "scene.json")
    return [meta_ns, meta_sz, obs_ns, obs_sz, lbl_ns, lbl_sz, lbl_digest, scene_ns, scene_sz]


def _load_index_cache(root: Path) -> dict[str, dict]:
    cache_file = root / _INDEX_CACHE_FILE
    try:
        if not cache_file.is_file():
            return {}
        doc = json.loads(cache_file.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or doc.get("schema") != _INDEX_CACHE_SCHEMA:
            return {}
        episodes = doc.get("episodes")
        return episodes if isinstance(episodes, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _save_index_cache(root: Path, cache_entries: dict[str, dict]) -> None:
    cache_file = root / _INDEX_CACHE_FILE
    payload = {
        "schema": _INDEX_CACHE_SCHEMA,
        "episodes": cache_entries,
    }
    try:
        cache_file.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    except OSError:
        pass


def labels(path):
    """What has been said about an episode after it was recorded."""
    file = Path(path) / "labels.json"
    if not file.is_file():
        return {"schema": LABELS, "discarded": False, "reason": None, "tags": [], "takeover": [], "segments": []}
    data = json.loads(file.read_text(encoding="utf-8"))
    if data.get("schema") != LABELS:
        raise ValueError("不支持的标注格式：" + str(file))
    return data


def label(path, *, discard=None, reason=None, tags=None, takeover=None, segments=None):
    """Say something about an episode: discard it or take that back, tag it, mark stretches of samples as take-overs or as named segments.

    Stretches are [first sample, last sample]; a segment has a name as well: {"from", "to", "label"}.
    """
    path = Path(path)
    data = labels(path)
    samples = json.loads((path / "metadata.json").read_text(encoding="utf-8"))["samples"]

    def stretch(first, last):
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in (first, last)) or not 0 <= first <= last < samples:
            raise ValueError(f"样本区间须在 0 到 {samples - 1} 之内且先后有序")
        return [first, last]

    if discard is not None:
        data["discarded"] = bool(discard)
        data["reason"] = reason if discard else None
    if tags is not None:
        if not all(isinstance(tag, str) and tag for tag in tags):
            raise ValueError("标签须为非空文字")
        data["tags"] = sorted(set(tags))
    if takeover is not None:
        data["takeover"] = [stretch(*pair) for pair in takeover]
    if segments is not None:
        data["segments"] = [{"from": stretch(item["from"], item["to"])[0], "to": item["to"], "label": str(item["label"])} for item in segments]
    (path / "labels.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def stages(path):
    """An episode cut where the controller went from one thing to the next: stretches of samples in one phase, as segments."""
    cut = []
    rows = [json.loads(line) for line in (Path(path) / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    for index, row in enumerate(rows):
        name = row["phase"] + (":" + row["transfer_stage"] if row.get("transfer_stage") else "")
        if cut and cut[-1]["label"] == name:
            cut[-1]["to"] = index
        else:
            cut.append({"from": index, "to": index, "label": name})
    return cut


def describe(path, root, check=False):
    """One episode as the list has it."""
    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    said = labels(path)
    scene = json.loads((path / "scene.json").read_text(encoding="utf-8")) if (path / "scene.json").is_file() else {}
    rows = [json.loads(line) for line in (path / "observations.jsonl").read_text(encoding="utf-8").splitlines()] if metadata.get("status") == "complete" else []
    made = metadata.get("demonstration") or {}
    # Where the target stood, for dividing a set by place: the anchor named, or the one docked to at the end.
    target = made.get("target_anchor") or (rows[-1]["anchor_ids"].get(rows[-1]["support"]) if rows else None)
    place = next((np.asarray(anchor["pose"], dtype=float)[:3, 3].round(4).tolist() for anchor in scene.get("anchors", []) if anchor["id"] == target), None)
    # A recording that was cut short can leave rows that name pictures never written. The first and the last are looked at here,
    # cheaply, every time; the rest when the episode is checked in full.
    named = [path / row["first_person_image_path"] for row in (rows[:1] + rows[-1:]) if row.get("first_person_image_path")]
    entry = {
        "episode": path.relative_to(root).as_posix(),
        "pod_id": metadata.get("pod_id"),
        "pictures_ok": all(file.is_file() and file.stat().st_size > 0 for file in named) if named else None,
        "schema": metadata.get("schema"),
        "status": metadata.get("status"),
        "task": metadata.get("task"),
        "task_id": made.get("task_id"),
        "outcome": metadata.get("outcome"),
        "operator": metadata.get("operator"),
        "source": metadata.get("source"),
        "created_utc": metadata.get("created_utc"),
        "samples": metadata.get("samples", 0),
        "duration_s": round(rows[-1]["sim_time_s"] - rows[0]["sim_time_s"], 3) if rows else 0.,
        "scene_id": scene.get("id"),
        "scene_base": made.get("scene_base") or scene.get("id"),
        # Who made it: the planner's teacher, a policy tried, a person at a device, or the teacher gone back into where a policy went wrong.
        "generator": made.get("generator"),
        "calibration_version": metadata.get("calibration_version"),
        "robot_config_sha256": metadata.get("robot_config_sha256"),
        "observation_sha256": metadata.get("observation_sha256"),
        "camera_streams": metadata.get("camera_streams", []),
        "target_anchor": target,
        "target_position_m": place,
        "seed": (made.get("variation") or {}).get("seed"),
        "assisted_samples": sum(bool((row.get("assist") or {}).get("on")) for row in rows),
        # Of an episode driven by hand: the samples in which the hand hesitated, which are left out of a set.
        "hesitant_samples": sum(hesitating(rows)) if by_hand(metadata) else None,
        "takeover_samples": sum(bool(row.get("takeover")) for row in rows) + sum(last - first + 1 for first, last in said["takeover"]),
        "sources": sorted({row["intent_source"] for row in rows if row.get("intent_source")}),
        "discarded": said["discarded"],
        "tags": said["tags"],
    }
    if check:
        result = validate_episode(path)
        entry["valid"] = result["success"]
        entry["errors"] = result.get("errors", [])
    return entry


def index(root, check=False, workers: int = 1):
    """Every episode under a directory, listed, and the list written there as ``index.json``.

    With ``check=False`` (default), uses shallow directory discovery and an
    incremental sidecar cache (``.index_cache.json``) keyed by file mtimes/sizes
    so unchanged episodes do not re-parse ``observations.jsonl``.
    With ``check=True``, validates every episode (optionally across ``workers``
    threads) and orders results deterministically by episode path.
    """
    if workers < 1:
        raise ValueError("workers 须不小于 1")
    root = Path(root)
    episode_dirs = _iter_episode_dirs(root)
    if check:
        if workers > 1 and len(episode_dirs) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(int(workers), len(episode_dirs))) as pool:
                entries = list(pool.map(lambda ep: describe(ep, root, True), episode_dirs))
        else:
            entries = [describe(ep, root, True) for ep in episode_dirs]
    else:
        cached_map = _load_index_cache(root)
        next_cache: dict[str, dict] = {}
        entries = []
        for ep in episode_dirs:
            rel = ep.relative_to(root).as_posix()
            fp = _episode_fingerprint(ep)
            cached = cached_map.get(rel)
            if isinstance(cached, dict) and cached.get("fp") == fp and isinstance(cached.get("entry"), dict):
                entry = dict(cached["entry"])
            else:
                entry = describe(ep, root, False)
            entries.append(entry)
            next_cache[rel] = {"fp": fp, "entry": dict(entry)}
        _save_index_cache(root, next_cache)

    listing = {
        "schema": SCHEMA,
        "kind": "index",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checked": bool(check),
        "episodes": entries,
    }
    (root / "index.json").write_text(json.dumps(listing, ensure_ascii=False, indent=2), encoding="utf-8")
    return entries


def select(entries, *, discarded=False, complete=True, **wanted):
    """The episodes of a list that are what is asked for: any of their fields, given as one value or as several to choose among. Discarded and unfinished ones are left out unless asked for."""
    unknown = set(wanted) - set(entries[0]) if entries else set()
    if unknown:
        raise ValueError("片段没有这些字段：" + "、".join(sorted(unknown)))

    def fits(entry):
        if entry["discarded"] and not discarded or complete and entry["status"] != "complete":
            return False
        return all(entry[key] in value if isinstance(value, (list, tuple, set)) else entry[key] == value for key, value in wanted.items())

    return [entry for entry in entries if fits(entry)]


def summarise(entries):
    """What a list of episodes amounts to."""
    count = lambda key: dict(sorted(Counter(str(entry.get(key)) for entry in entries).items()))
    return {
        "episodes": len(entries),
        "samples": sum(entry["samples"] for entry in entries),
        "hours": round(sum(entry["duration_s"] for entry in entries) / 3600, 4),
        "by_task": count("task_id"),
        "by_outcome": count("outcome"),
        "by_operator": count("operator"),
        "by_generator": count("generator"),
        "by_scene": count("scene_base"),
        "by_pod": count("pod_id"),
        "by_calibration": count("calibration_version"),
        "assisted_samples": sum(entry["assisted_samples"] for entry in entries),
        "takeover_samples": sum(entry["takeover_samples"] for entry in entries),
        "discarded": sum(entry["discarded"] for entry in entries),
    }


def _group(entry, by, cell_m):
    if by == "episode":
        return entry["episode"]
    if by == "scene":
        return str(entry["scene_base"])
    if by == "target":
        # Targets that stood in the same cell of a grid go together, so a part can be tested on places the others never saw.
        if entry["target_position_m"] is None:
            raise ValueError(f"片段 {entry['episode']} 没有目标位置，不能按目标位置划分")
        return str(entry["scene_base"]) + ":" + ",".join(str(int(np.floor(value / cell_m))) for value in entry["target_position_m"])
    raise ValueError("划分方式须为 episode、target、scene 或 pod")


def leaks(placed):
    """Episodes of a held-out pod that sit in a part other than that pod's own, as (episode, pod, part): given (entry, part) pairs. An empty list is a set with no leak."""
    return [(entry["episode"], entry["pod_id"], part) for entry, part in placed if HELD_OUT.get(entry.get("pod_id"), part) != part]


def split(entries, by="episode", shares=(.8, .1, .1), seed=0, cell_m=.03):
    """Divide a list of episodes into parts for training, validation and testing. Episodes that belong together, by ``by``, go to the same part; no episode is ever divided.

    By ``pod`` nothing is drawn by lot: each episode goes where its pod's episodes go, the held-out pods to validation and to testing and every other to training.
    """
    if by == "pod":
        unknown = [entry["episode"] for entry in entries if not entry.get("pod_id")]
        if unknown:
            raise ValueError(f"按采集舱划分时每条片段都须写明采集舱；{len(unknown)} 条没有，如 {unknown[0]}")
        return {part: sorted(entry["episode"] for entry in entries if HELD_OUT.get(entry["pod_id"], "train") == part) for part in PARTS}
    shares = np.asarray(shares, dtype=float)
    if shares.shape != (3,) or (shares < 0).any() or shares[0] <= 0 or abs(shares.sum() - 1) > 1e-9:
        raise ValueError("三部分的比例须非负、训练部分大于零、合计为 1")
    groups = {}
    for entry in entries:
        groups.setdefault(_group(entry, by, cell_m), []).append(entry["episode"])
    names = sorted(groups)
    np.random.default_rng(seed).shuffle(names)
    # Whole groups are dealt out, each to the part furthest below its share of the episodes.
    parts = {name: [] for name in PARTS}
    total = len(entries)
    for name in names:
        behind = [shares[i] - len(parts[part]) / total if shares[i] > 0 else -np.inf for i, part in enumerate(PARTS)]
        parts[PARTS[int(np.argmax(behind))]].extend(groups[name])
    return {part: sorted(members) for part, members in parts.items()}


def build(root, name, version, entries, parts, note=""):
    """Write a set down: its name and version, the episodes in it with what each is and which part it is in, and a fingerprint of exactly what it holds."""
    root = Path(root)
    where = {episode: part for part, members in parts.items() for episode in members}
    if set(where) != {entry["episode"] for entry in entries} or sum(len(members) for members in parts.values()) != len(entries):
        raise ValueError("划分与片段列表不一致")
    if any(entry["discarded"] or entry["status"] != "complete" or not entry["observation_sha256"] for entry in entries):
        raise ValueError("数据集里不能有废弃或未正常结束的片段")
    torn = [entry["episode"] for entry in entries if entry.get("pictures_ok") is False]
    if torn:
        raise ValueError(f"{len(torn)} 条片段的首帧或末帧画面缺失或为空，如 {torn[0]}：请重录或废弃")
    examined = [entry["episode"] for entry in entries if exam_seeds_in([entry.get("seed")])]
    if examined:
        raise ValueError(f"{len(examined)} 条片段是在考题种子（{EXAM_SEEDS.start}–{EXAM_SEEDS.stop - 1}）上录的，如 {examined[0]}：考题种子不进数据集")
    leaked = leaks((entry, where[entry["episode"]]) for entry in entries)
    if leaked:
        raise ValueError(f"留出舱的片段不在它该在的部分：{len(leaked)} 条，如 {leaked[0][0]}（{leaked[0][1]}）被划入 {leaked[0][2]}，应为 {HELD_OUT[leaked[0][1]]}")
    keep = (
        "episode", "task", "task_id", "outcome", "operator", "source", "scene_id", "scene_base",
        "calibration_version", "robot_config_sha256", "observation_sha256", "samples", "duration_s",
        "target_anchor", "target_position_m", "seed", "tags",
    )
    # Entries listed before pods were noted have none: an episode from no pod.
    listed = [{**{key: entry[key] for key in keep}, "pod_id": entry.get("pod_id"), "part": where[entry["episode"]]} for entry in sorted(entries, key=lambda entry: entry["episode"])]
    fingerprint = hashlib.sha256(json.dumps([[item["episode"], item["observation_sha256"], item["part"]] for item in listed]).encode()).hexdigest()
    manifest = {
        "schema": SCHEMA,
        "kind": "dataset",
        "name": name,
        "version": str(version),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "note": note,
        "fingerprint_sha256": fingerprint,
        "summary": summarise(entries),
        "parts": {part: len(members) for part, members in parts.items()},
        "episodes": listed,
    }
    out = root / "datasets"
    out.mkdir(exist_ok=True)
    file = out / f"{name}-{version}.json"
    if file.exists() and json.loads(file.read_text(encoding="utf-8"))["fingerprint_sha256"] != fingerprint:
        raise ValueError(f"{file.name} 已存在且内容不同；内容变了要换版本号")
    file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return file
