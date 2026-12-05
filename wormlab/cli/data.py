"""WormLab 数据领域统一命令行模块（``python -m wormlab.cli data``）。

涵盖自动示范批量录制（``record`` / ``generate``）、片段库索引与完整性校验（``index`` / ``stats``）、
回看元数据与录后标注管理（``review`` / ``annotate``）、防泄漏数据集划分（``split`` / ``build``）
LeRobot v3 数据集导出与回读核验（``export``）、错题回流（``mine``），以及遥操作采集服务（``teleop``）。

遵循双环境零顶层重型导入原则：顶层不导入 ``mujoco``、``PySide6``、``torch``、``lerobot``，
并将并发与文件工具模块延迟至具体子命令内导入，确保 ``--help`` 瞬时返回退出码 ``0``。
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from . import DOMAINS, ROOT, ensure_train_python
from ..i18n import tr

DOMAIN = "data"
SUMMARY = DOMAINS["data"]

#: H.264 rather than SVT-AV1 to avoid macOS encoder teardown crashes on multi-hundred-episode exports.
VIDEO = {"vcodec": "h264", "crf": 18}
DEFAULT_THREADS = min(8, max(2, os.cpu_count() or 4))
_MIX_CHOICES = ("none", "s1")


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (ROOT / path)


def shown(path: str | Path) -> str:
    """将路径格式化为相对仓库根目录的字符串（若位于仓库外则返回绝对路径）。"""
    resolved = Path(path).resolve()
    root_resolved = ROOT.resolve()
    return str(resolved.relative_to(root_resolved)) if resolved.is_relative_to(root_resolved) else str(resolved)


def _dump_json(payload: object) -> None:
    import json

    print(json.dumps(payload, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# 1. 自动示范批量录制（收纳 tools/generate_demos.py）
# ---------------------------------------------------------------------------


def _run_one(job: dict) -> dict:
    import inspect
    import time
    from wormlab.demonstrations import record

    started = time.perf_counter()
    kwargs = {
        "ranges": job["ranges"] or None,
        "overview": job["overview"],
        "base": job["base"],
        "support": job["support"],
        "robot": job["robot"],
        "compact": job["compact"],
    }
    if job.get("teacher"):
        kwargs["teacher"] = job["teacher"]
    if job.get("task") and "task" in inspect.signature(record).parameters:
        kwargs["task"] = job["task"]
    row = record(job["seed"], Path(job["episode_path"]), **kwargs)
    row["wall_seconds"] = round(time.perf_counter() - started, 2)
    return row


def _folder_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def _format_line(row: dict) -> str:
    tag = f"{row['base']}/{row['support']}"
    tail = "" if row["docked"] else "  " + str(row["failure"])[:48]
    return (
        f"种子 {row['seed']:5d}  [{tag:15s}]  "
        f"{'对接成功' if row['docked'] else '请求驻留' if row.get('stood_off') else '未对接  '}  "
        f"{'校验通过' if row['valid'] else '校验未过'}  "
        f"{row['samples']:4d} 个样本  "
        f"仿真 {row['sim_seconds']:5.1f} s  "
        f"用时 {row['wall_seconds']:4.1f} s"
        + tail
    )


def _cmd_record(args: argparse.Namespace) -> int:
    import inspect
    import time
    from wormlab import library
    from wormlab.demonstrations import MIX_PRESETS, RANGES, TASK, record, schedule_item

    if args.workers < 1:
        raise SystemExit("--workers 须不小于 1")
    if args.count < 0:
        raise SystemExit("--count 不能为负数")
    if not 0 <= args.tag_lost <= 1:
        raise SystemExit("--tag-lost 须在 0 到 1 之间")
    bases = tuple(item.strip() for item in args.base.split(",") if item.strip())
    if not bases:
        raise SystemExit("--base 不能为空")
    if args.mix != "none" and args.mix not in MIX_PRESETS:
        raise SystemExit(f"未知采集配比预设：{args.mix}")

    task_id = args.task or TASK["id"]
    if task_id != TASK["id"] and "task" not in inspect.signature(record).parameters:
        raise SystemExit(f"不支持的示范任务：{task_id}（当前支持：{TASK['id']}）")

    from wormlab.exporting import EXAM_SEEDS, exam_seeds_in

    examined = exam_seeds_in(range(args.first_seed, args.first_seed + args.count))
    if examined:
        raise SystemExit(
            f"种子 {args.first_seed}–{args.first_seed + args.count - 1} 里有 {len(examined)} 个是考题种子（{EXAM_SEEDS.start}–{EXAM_SEEDS.stop - 1}），"
            "考题种子不录示范；换一段种子，如 --first-seed 10000"
        )

    root = _resolve_path(args.out)
    root.mkdir(parents=True, exist_ok=True)

    jobs = []
    for seed in range(args.first_seed, args.first_seed + args.count):
        base, support, extra_ranges = schedule_item(seed, bases=bases, support=args.support, mix=args.mix)
        if args.tag_lost > 0:
            extra_ranges = {**extra_ranges, "tag_lost": args.tag_lost}
        jobs.append(
            {
                "teacher": "wary" if args.tag_lost > 0 else None,
                "seed": seed,
                "episode_path": str(root / f"{task_id}_{seed:05d}"),
                "base": base,
                "support": support,
                "ranges": extra_ranges,
                "robot": args.robot,
                "task": task_id,
                "compact": bool(args.compact),
                "overview": bool(args.overview),
            }
        )

    wall_start = time.perf_counter()
    rows = []
    if args.workers == 1 or len(jobs) <= 1:
        for job in jobs:
            row = _run_one(job)
            rows.append(row)
            print(_format_line(row), flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=ctx) as pool:
            futures = {pool.submit(_run_one, job): job["seed"] for job in jobs}
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                print(_format_line(row), flush=True)
        rows.sort(key=lambda item: item["seed"])

    entries = library.index(root)
    total_wall = round(time.perf_counter() - wall_start, 1)
    size_mb = _folder_mb(root)
    _dump_json(
        {
            "recorded": len(rows),
            "docked": sum(row["docked"] for row in rows),
            "valid": sum(row["valid"] for row in rows),
            "compact": bool(args.compact),
            "workers": args.workers,
            "wall_seconds": total_wall,
            "size_mb": size_mb,
            "mb_per_episode": round(size_mb / max(len(rows), 1), 3),
            "library": library.summarise(entries),
            "ranges_status": RANGES["status"],
        }
    )
    return 0 if all(row["valid"] for row in rows) else 1


# ---------------------------------------------------------------------------
# 2. 索引、筛选、回看元数据与录后标注（收纳 tools/dataset.py index/stats/stages/label）
# ---------------------------------------------------------------------------


def wanted(pairs: list[str] | tuple[str, ...]) -> dict[str, object]:
    """``field=value`` 形式筛选条件解析；逗号分隔表示多选。"""
    chosen: dict[str, object] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit("筛选条件写成 字段=值：" + pair)
        key, value = pair.split("=", 1)
        chosen[key] = value.split(",") if "," in value else value
    return chosen


def _coerce_value(sample_val: object, raw: str) -> object:
    if isinstance(sample_val, bool):
        low = raw.lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        return raw
    if isinstance(sample_val, int):
        try:
            return int(raw)
        except ValueError:
            return raw
    if isinstance(sample_val, float):
        try:
            return float(raw)
        except ValueError:
            return raw
    return raw


def _select_with_filters(entries: list[dict], pairs: list[str], *, include_discarded: bool = False) -> list[dict]:
    from wormlab import library

    parsed = wanted(pairs)
    if entries and parsed:
        exemplar = entries[0]
        coerced: dict[str, object] = {}
        for key, val in parsed.items():
            if key in exemplar and exemplar[key] is not None:
                if isinstance(val, list):
                    coerced[key] = [_coerce_value(exemplar[key], item) for item in val]
                else:
                    coerced[key] = _coerce_value(exemplar[key], str(val))
            else:
                coerced[key] = val
        parsed = coerced

    discard_flag = include_discarded
    if "discarded" in parsed:
        d_val = parsed.pop("discarded")
        if d_val is True or d_val == "true":
            entries = [e for e in library.select(entries, discarded=True, **parsed) if e["discarded"]]
            return entries
        discard_flag = False
    return library.select(entries, discarded=discard_flag, **parsed)


def _cmd_index(args: argparse.Namespace) -> int:
    from wormlab import library

    workers = getattr(args, "workers", 1)
    if workers < 1:
        raise SystemExit("--workers 须不小于 1")
    root = _resolve_path(args.root)
    if not root.is_dir():
        raise SystemExit(f"片段库目录不存在：{root}")
    filters = [*(args.where or []), *(args.filter_opt or [])]
    entries = library.index(root, check=args.check, workers=workers)
    selected = _select_with_filters(entries, filters, include_discarded=args.include_discarded) if filters else entries
    summary = library.summarise(selected)
    if args.check:
        invalid = [entry["episode"] for entry in selected if not entry.get("valid", False)]
        summary = {
            **summary,
            "checked": True,
            "valid": len(selected) - len(invalid),
            "invalid": invalid,
        }
    if args.list_episodes:
        summary = {**summary, "items": selected}
    _dump_json(summary)
    if args.check and summary.get("invalid"):
        return 1
    return 0


def _cmd_mine(args: argparse.Namespace) -> int:
    from wormlab import mining

    recorded = _resolve_path(args.recorded)
    if not recorded.is_dir():
        raise SystemExit(f"评测录制目录不存在：{recorded}")
    if args.refused < 1 or args.back_s < 0 or (args.limit is not None and args.limit < 1):
        raise SystemExit("--refused 与 --limit 须不小于 1，--back-s 不小于 0")

    def said(item: dict) -> None:
        print(f"{item['from']}：" + (f"略过，{item['passed_over']}" if "passed_over" in item else f"已回流，{'对接成功' if item['docked'] else '未对接'}，{item['samples']} 个样本"), file=sys.stderr, flush=True)

    report = mining.mine(recorded, _resolve_path(args.out), args.refused, args.back_s, args.limit, said)
    report.update(root=shown(recorded), out=shown(report["out"]))
    for item in report["episodes"]:
        item["path"] = shown(item["path"])
    _dump_json(report)
    return 0


def _parse_stretch(spec: str) -> list[int]:
    sep = ":" if ":" in spec else ("-" if "-" in spec else ("," if "," in spec else None))
    if sep is None:
        raise ValueError(f"接管区间格式须为 起始帧:结束帧（如 40:60）：{spec}")
    left, right = spec.split(sep, 1)
    return [int(left.strip()), int(right.strip())]


def _parse_segment(spec: str) -> dict[str, object]:
    if spec.count(":") >= 2:
        first_s, last_s, seg_label = spec.split(":", 2)
    elif ":" in spec and "-" in spec.split(":", 1)[0]:
        span, seg_label = spec.split(":", 1)
        first_s, last_s = span.split("-", 1)
    else:
        raise ValueError(f"分段格式须为 起始帧:结束帧:名称（如 0:39:接近）：{spec}")
    clean = seg_label.strip()
    if not clean:
        raise ValueError(f"分段名称不能为空：{spec}")
    return {"from": int(first_s.strip()), "to": int(last_s.strip()), "label": clean}


def _parse_tag_items(raw_items: list[str] | None) -> list[str]:
    tags: list[str] = []
    for raw in raw_items or ():
        for piece in raw.replace("，", ",").split(","):
            stripped = piece.strip()
            if stripped:
                tags.append(stripped)
    return tags


def _is_episode_dir(path: Path) -> bool:
    return (path / "metadata.json").is_file() and (path / "observations.jsonl").is_file()


def _inspect_episode(path: Path, root: Path | None = None, *, check: bool = False, include_stages: bool = True) -> dict:
    import json
    from wormlab import library

    base_root = root if root is not None else path.parent
    entry = library.describe(path, base_root, check=check)
    said = library.labels(path)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    made = metadata.get("demonstration") or {}
    rows = (
        [json.loads(line) for line in (path / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
        if (path / "observations.jsonl").is_file()
        else []
    )
    support = made.get("support") or (rows[0].get("support") if rows else None)
    end_support = rows[-1].get("support") if rows else support
    recorded_takeover = sum(bool(row.get("takeover")) for row in rows)
    labelled_takeover = sum(last - first + 1 for first, last in said["takeover"])

    info: dict[str, object] = {
        "episode": entry["episode"],
        "path": shown(path),
        "status": entry["status"],
        "samples": entry["samples"],
        "duration_s": entry["duration_s"],
        "task": entry["task"],
        "task_id": entry["task_id"],
        "outcome": entry["outcome"],
        "operator": entry["operator"],
        "support": support,
        "end_support": end_support,
        "scene_id": entry["scene_id"],
        "scene_base": entry["scene_base"],
        "target_anchor": entry["target_anchor"],
        "seed": entry["seed"],
        "assisted_samples": entry["assisted_samples"],
        "takeover_samples": entry["takeover_samples"],
        "recorded_takeover_samples": recorded_takeover,
        "labelled_takeover_samples": labelled_takeover,
        "discarded": said["discarded"],
        "reason": said["reason"],
        "tags": said["tags"],
        "takeover": said["takeover"],
        "segments": said["segments"],
        "labels": said,
    }
    if include_stages:
        info["stages"] = library.stages(path) if rows else []
    if check:
        info["valid"] = entry.get("valid", False)
        info["errors"] = entry.get("errors", [])
    return info


def _apply_label_mutations(ep_path: Path, args: argparse.Namespace) -> dict:
    from wormlab import library

    discard = True if args.discard else (False if args.keep else None)
    tags: list[str] | None = None
    if getattr(args, "clear_tags", False):
        tags = []
    if args.tag is not None:
        tags = _parse_tag_items(args.tag)
    if getattr(args, "add_tag", None):
        current = list(tags) if tags is not None else list(library.labels(ep_path)["tags"])
        tags = sorted(set(current + _parse_tag_items(args.add_tag)))

    takeover = None
    segments = None
    if getattr(args, "clear_marks", False):
        takeover = []
        segments = []
    if getattr(args, "takeover", None) is not None:
        takeover = [_parse_stretch(spec) for spec in args.takeover]
    if getattr(args, "auto_stages", False):
        segments = library.stages(ep_path)
    elif getattr(args, "segment", None) is not None:
        segments = [_parse_segment(spec) for spec in args.segment]

    return library.label(
        ep_path,
        discard=discard,
        reason=args.reason,
        tags=tags,
        takeover=takeover,
        segments=segments,
    )


def _has_label_mutations(args: argparse.Namespace) -> bool:
    return any(
        (
            args.discard,
            args.keep,
            args.tag is not None,
            bool(getattr(args, "add_tag", None)),
            getattr(args, "clear_tags", False),
            getattr(args, "takeover", None) is not None,
            getattr(args, "segment", None) is not None,
            getattr(args, "auto_stages", False),
            getattr(args, "clear_marks", False),
        )
    )


def _cmd_review(args: argparse.Namespace) -> int:
    from wormlab import library

    if args.discard and args.keep:
        raise SystemExit("--discard 与 --keep 只能给一个")
    if getattr(args, "auto_stages", False) and getattr(args, "segment", None):
        raise SystemExit("--auto-stages 与 --segment 只能给一个")

    targets: list[tuple[Path, Path]] = []
    single_episode_input = len(args.paths) == 1 and _is_episode_dir(_resolve_path(args.paths[0]))
    for raw in args.paths:
        resolved = _resolve_path(raw)
        if _is_episode_dir(resolved):
            targets.append((resolved, resolved.parent))
        elif resolved.is_dir():
            if args.where:
                entries = _select_with_filters(library.index(resolved), args.where, include_discarded=True)
                for entry in entries:
                    targets.append((resolved / entry["episode"], resolved))
            else:
                for ep_dir in library._iter_episode_dirs(resolved):
                    targets.append((ep_dir, resolved))
        else:
            raise SystemExit(f"未找到片段或片段库目录：{resolved}")

    if not targets:
        raise SystemExit("没有找到符合条件的片段")

    mutating = _has_label_mutations(args)
    results = []
    for ep_path, root_dir in targets:
        if mutating:
            _apply_label_mutations(ep_path, args)
        include_stages = single_episode_input or bool(args.stages)
        results.append(_inspect_episode(ep_path, root_dir, check=args.check, include_stages=include_stages))

    if single_episode_input:
        _dump_json(results[0])
        if args.check and not results[0].get("valid", True):
            return 1
        return 0

    invalid = [item["episode"] for item in results if args.check and not item.get("valid", True)]
    payload: dict[str, object] = {"count": len(results), "episodes": results}
    if args.check:
        payload["invalid"] = invalid
    _dump_json(payload)
    return 1 if invalid else 0


def _cmd_stages(args: argparse.Namespace) -> int:
    from wormlab import library

    ep = _resolve_path(args.episode)
    if not _is_episode_dir(ep):
        raise SystemExit(f"未找到有效片段目录：{ep}")
    _dump_json(library.stages(ep))
    return 0


def _cmd_label(args: argparse.Namespace) -> int:
    if args.discard and args.keep:
        raise SystemExit("--discard 与 --keep 只能给一个")
    ep = _resolve_path(args.episode)
    if not _is_episode_dir(ep):
        raise SystemExit(f"未找到有效片段目录：{ep}")
    _dump_json(_apply_label_mutations(ep, args))
    return 0


# ---------------------------------------------------------------------------
# 3. 数据集防泄漏划分（收纳 tools/dataset.py build）
# ---------------------------------------------------------------------------


def _cmd_split(args: argparse.Namespace) -> int:
    from wormlab import library

    root = _resolve_path(args.root)
    if not root.is_dir():
        raise SystemExit(f"片段库目录不存在：{root}")
    filters = [*(args.where or []), *(args.filter_opt or [])]
    entries = _select_with_filters(library.index(root), filters)
    if not entries:
        raise SystemExit("没有符合条件的片段")
    parts = library.split(entries, by=args.by, shares=args.shares, seed=args.seed, cell_m=args.cell_m)
    manifest_file = library.build(root, args.name, args.version, entries, parts, note=args.note)
    _dump_json(
        {
            "written": shown(manifest_file),
            "parts": {part: len(members) for part, members in parts.items()},
            "summary": library.summarise(entries),
        }
    )
    return 0


# ---------------------------------------------------------------------------
# 4. LeRobot v3 导出与回读核验（收纳 tools/export_lerobot.py）
# ---------------------------------------------------------------------------


def roi_rgb(path: str | Path):
    import numpy as np
    from PIL import Image
    from wormlab import exporting

    with Image.open(path) as image:
        return exporting.crop_roi(np.asarray(image.convert("RGB")))


def _decode_sample(sample: dict):
    return sample, roi_rgb(sample["image"])


def _load_episode(pool, item: dict, trim: str):
    """Read an episode's samples and queue their PNG decoding on ``pool``, without waiting for it.

    This runs as a task on the same pool, so it must not wait on the decodes it queues: with few
    workers, every worker would sit in this function waiting for decodes no worker is left to run.
    ``Executor.map`` submits all decodes at once; the caller takes the results in order from its iterator.
    """
    from wormlab import exporting

    kept = exporting.samples(item["path"], trim)
    return kept, pool.map(_decode_sample, kept)


def _import_lerobot():
    try:
        import lerobot
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        raise SystemExit("这个工具要在训练环境里运行：.venv-train/bin/python tools/export_lerobot.py …")
    return lerobot, RGBEncoderConfig, LeRobotDataset


def write(manifest: str | Path, out: str | Path, trim: str, threads: int = DEFAULT_THREADS):
    """Write train/val/test parts as separate LeRobot datasets using in-memory streaming threads."""
    from concurrent.futures import ThreadPoolExecutor
    import json
    import shutil

    lerobot, RGBEncoderConfig, LeRobotDataset = _import_lerobot()
    from wormlab import exporting

    manifest_path = Path(manifest)
    out_path = Path(out)
    listed, order, parts = exporting.layout(manifest_path)
    name = f"{listed['name']}-{listed['version']}"
    top = out_path / name
    if top.exists():
        if not (top / "export.json").is_file():
            raise SystemExit(f"{top} 已存在且不是本工具导出的数据集，不覆盖")
        shutil.rmtree(top)
    top.mkdir(parents=True)
    height, width = exporting.ROI_SIZE, exporting.ROI_SIZE
    max_samples = max((int(item.get("samples") or 0) for item in order), default=512)
    queue_size = max(2048, max_samples + 128)
    enc_threads = max(2, min(4, threads // 2))
    made = []

    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        for part, (begin, end) in parts.items():
            members = order[begin:end]
            if not members:
                continue
            root = top / part
            repo = f"wormlab/{name}-{part}"
            dataset = LeRobotDataset.create(
                repo_id=repo,
                fps=exporting.FPS,
                features=exporting.features(height, width),
                root=root,
                robot_type=exporting.ROBOT,
                use_videos=True,
                rgb_encoder=RGBEncoderConfig(**VIDEO),
                streaming_encoding=True,
                encoder_queue_maxsize=queue_size,
                encoder_threads=enc_threads,
            )
            written = []
            # Prefetch the next episode's decoded PNGs on the thread pool while PyAV encodes the current episode.
            prefetched = pool.submit(_load_episode, pool, members[0], trim)
            for index, item in enumerate(members):
                next_future = (
                    pool.submit(_load_episode, pool, members[index + 1], trim)
                    if index + 1 < len(members)
                    else None
                )
                kept, decoded = prefetched.result()
                prefetched = next_future
                for sample, rgb in decoded:
                    dataset.add_frame(
                        {
                            "observation.state": sample["state"],
                            "action": sample["action"],
                            exporting.IMAGE: rgb,
                            "task": item["task"],
                        }
                    )
                dataset.save_episode()
                stream_enc = getattr(dataset.writer, "_streaming_encoder", None)
                dropped = getattr(stream_enc, "_dropped_frames", {}) if stream_enc is not None else {}
                if any(dropped.values()):
                    raise RuntimeError(f"流式编码队列溢出丢帧：{dropped}")
                written.append(
                    {
                        "episode_index": index,
                        "episode": item["episode"],
                        "seed": item["seed"],
                        "observation_sha256": item["observation_sha256"],
                        "scene_id": item["scene_id"],
                        "calibration_version": item["calibration_version"],
                        "operator": item["operator"],
                        "frames": len(kept),
                        "first_sample": kept[0]["sample"],
                        "last_sample": kept[-1]["sample"],
                    }
                )
                print(f"{part}  {index + 1}/{len(members)}  {item['episode']}  {len(kept)} 帧", flush=True)
            dataset.finalize()
            trace = {
                "schema": exporting.FORMAT,
                "part": part,
                "dataset": {
                    "name": listed["name"],
                    "version": listed["version"],
                    "fingerprint_sha256": listed["fingerprint_sha256"],
                    "manifest": shown(manifest_path),
                },
                "lerobot_version": lerobot.__version__,
                "video": VIDEO,
                "streaming_encoding": True,
                "threads": threads,
                "trim": trim,
                "fps": exporting.FPS,
                "roi_size": exporting.ROI_SIZE,
                "state_names": exporting.STATE_NAMES,
                "action_names": exporting.ACTION_NAMES,
                "episodes": written,
            }
            (root / "meta" / "wormlab.json").write_text(
                json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            made.append({"part": part, "root": root, "repo": repo, "members": members, "written": written})
    return top, listed, made


def _check_episode(dataset, at: int, index: int, item: dict, trim: str) -> dict[str, float]:
    import numpy as np
    from wormlab import exporting

    kept = exporting.samples(item["path"], trim)
    indices = sorted({0, len(kept) // 2, len(kept) - 1})
    batch_items = dataset.__getitems__([at + local for local in indices])
    ep_worst = {"state": 0.0, "action": 0.0, "image": 0.0}
    for local, got in zip(indices, batch_items):
        sample = kept[local]
        assert (
            int(got["episode_index"]) == index
            and int(got["frame_index"]) == local
            and got["task"] == item["task"]
        ), (index, local)
        assert abs(float(got["timestamp"]) - local / exporting.FPS) < 1e-4
        ep_worst["state"] = max(
            ep_worst["state"], float(np.abs(got["observation.state"].numpy() - sample["state"]).max())
        )
        ep_worst["action"] = max(
            ep_worst["action"], float(np.abs(got["action"].numpy() - sample["action"]).max())
        )
        seen = got[exporting.IMAGE].numpy().transpose(1, 2, 0) * 255.0
        ep_worst["image"] = max(
            ep_worst["image"], float(np.abs(seen - roi_rgb(sample["image"]).astype(float)).mean())
        )
    return ep_worst


def check(
    root: str | Path,
    repo: str,
    order: list[dict],
    written: list[dict],
    trim: str,
    threads: int = DEFAULT_THREADS,
) -> dict:
    """Open the dataset as a training run would and compare it with the recordings."""
    from collections import OrderedDict
    from concurrent.futures import ThreadPoolExecutor
    import threading

    _, _, LeRobotDataset = _import_lerobot()
    import av
    import lerobot.datasets.video_utils as vu
    import numpy as np
    import torch
    from wormlab import exporting

    # LeRobot DatasetReader._query_videos creates a temporary ThreadPoolExecutor per sample;
    # keeping ATen intra-op threads at 1 prevents Windows libiomp5md from leaking a permanent
    # OpenMP worker team for every short-lived thread.
    prev_torch_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    orig_decode_pyav = vu.decode_video_frames_pyav
    mp4_cache: OrderedDict[tuple[str, bool], tuple[torch.Tensor, torch.Tensor, int]] = OrderedDict()
    mp4_locks: dict[tuple[str, bool], threading.Lock] = {}
    cache_guard = threading.Lock()
    max_cache_bytes = 24 * (1024**3)
    try:
        import ctypes

        if sys.platform == "win32":
            class _MemStat(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            _ms = _MemStat()
            _ms.dwLength = ctypes.sizeof(_MemStat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(_ms)):
                max_cache_bytes = max(2 * (1024**3), min(28 * (1024**3), int(_ms.ullAvailPhys * 0.55)))
    except Exception:
        pass

    def _load_mp4_once(key: tuple[str, bool]) -> tuple[torch.Tensor, torch.Tensor] | None:
        with cache_guard:
            if key in mp4_cache:
                mp4_cache.move_to_end(key)
                ts_c, fr_c, _ = mp4_cache[key]
                return ts_c, fr_c
            key_lock = mp4_locks.setdefault(key, threading.Lock())
        with key_lock:
            with cache_guard:
                if key in mp4_cache:
                    mp4_cache.move_to_end(key)
                    ts_c, fr_c, _ = mp4_cache[key]
                    return ts_c, fr_c
            vpath, is_dep = key
            n_pkts = 0
            with av.open(vpath) as probe:
                ps = probe.streams.video[0]
                vh = int(ps.codec_context.height)
                vw = int(ps.codec_context.width)
                for pkt in probe.demux(ps):
                    if pkt.pts is not None:
                        n_pkts += 1
            cap = max(1, n_pkts + 16)
            vc = 1 if is_dep else 3
            np_dt = np.uint16 if is_dep else np.uint8
            est_bytes = cap * vc * vh * vw * np.dtype(np_dt).itemsize
            if est_bytes > max_cache_bytes:
                return None
            with cache_guard:
                cur_bytes = sum(entry[2] for entry in mp4_cache.values())
                while mp4_cache and (len(mp4_cache) >= 4 or cur_bytes + est_bytes > max_cache_bytes):
                    _, evicted = mp4_cache.popitem(last=False)
                    cur_bytes -= evicted[2]
            buf_arr = np.empty((cap, vc, vh, vw), dtype=np_dt)
            ts_list: list[float] = []
            cnt = 0
            with av.open(vpath) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                for frame in container.decode(stream):
                    if frame.pts is None:
                        continue
                    if cnt >= cap:
                        cap = cap + max(64, cap // 8)
                        grown = np.empty((cap, vc, vh, vw), dtype=np_dt)
                        grown[:cnt] = buf_arr[:cnt]
                        buf_arr = grown
                    ts_list.append(float(frame.pts * stream.time_base))
                    if is_dep:
                        buf_arr[cnt, 0] = frame.to_ndarray(format="gray12le")
                    else:
                        buf_arr[cnt] = np.transpose(frame.to_ndarray(format="rgb24"), (2, 0, 1))
                    cnt += 1
            if cnt == 0:
                raise vu.FrameTimestampError(f"No frames decoded from {vpath}")
            ts_np = np.asarray(ts_list, dtype=np.float64)
            frames_np = buf_arr[:cnt]
            if cnt > 1 and not bool(np.all(np.diff(ts_np) >= 0.0)):
                perm = np.argsort(ts_np, kind="mergesort")
                ts_np = ts_np[perm]
                frames_np = np.ascontiguousarray(frames_np[perm])
            actual_bytes = int(frames_np.nbytes + ts_np.nbytes)
            ts_out, fr_out = torch.from_numpy(ts_np), torch.from_numpy(frames_np)
            with cache_guard:
                cur_bytes = sum(entry[2] for entry in mp4_cache.values())
                while mp4_cache and (len(mp4_cache) >= 4 or cur_bytes + actual_bytes > max_cache_bytes):
                    _, evicted = mp4_cache.popitem(last=False)
                    cur_bytes -= evicted[2]
                mp4_cache[key] = (ts_out, fr_out, actual_bytes)
            return ts_out, fr_out

    def _cached_decode_pyav(
        video_path,
        timestamps: list[float],
        tolerance_s: float,
        log_loaded_timestamps: bool = False,
        return_uint8: bool = False,
        is_depth: bool = False,
    ) -> torch.Tensor:
        if log_loaded_timestamps or not isinstance(video_path, (str, Path)):
            return orig_decode_pyav(
                video_path, timestamps, tolerance_s, log_loaded_timestamps, return_uint8, is_depth
            )
        norm_p = os.path.normcase(os.path.abspath(str(video_path)))
        loaded = _load_mp4_once((norm_p, bool(is_depth)))
        if loaded is None:
            return orig_decode_pyav(
                video_path, timestamps, tolerance_s, log_loaded_timestamps, return_uint8, is_depth
            )
        ts_t, frames_t = loaded
        n = int(ts_t.numel())
        query_ts = torch.tensor(timestamps, dtype=torch.float64)
        pos = torch.searchsorted(ts_t, query_ts).clamp(0, n - 1)
        prev_pos = (pos - 1).clamp(0, n - 1)
        d_cur = (ts_t[pos] - query_ts).abs()
        d_prv = (ts_t[prev_pos] - query_ts).abs()
        best = torch.where(d_prv <= d_cur, prev_pos, pos)
        min_dist = torch.minimum(d_prv, d_cur)
        if not bool((min_dist <= tolerance_s).all()):
            return orig_decode_pyav(
                video_path, timestamps, tolerance_s, log_loaded_timestamps, return_uint8, is_depth
            )
        closest = frames_t.index_select(0, best).clone()
        return vu.normalize_rgb_frames(closest, return_uint8 or is_depth)

    try:
        root_path = Path(root)
        # Pin PyAV: the threaded check below is only safe through the locked per-file cache above,
        # which replaces decode_video_frames_pyav. LeRobot otherwise picks torchcodec whenever it can
        # load a system FFmpeg (e.g. Homebrew on macOS), and its VideoDecoderCache hands the same
        # torchcodec decoder to every thread, so concurrent get_frames_at on the shared mp4 corrupts
        # the heap (SIGSEGV/SIGABRT/SIGTRAP). Training on the 4090 host decodes with PyAV as well.
        dataset = LeRobotDataset(repo, root=root_path, video_backend="pyav")
        frames = sum(item["frames"] for item in written)
        found = {
            "episodes": dataset.num_episodes,
            "frames": dataset.num_frames,
            "fps": dataset.fps,
            "features": sorted(dataset.features),
        }
        assert (
            dataset.num_episodes == len(order)
            and dataset.num_frames == frames
            and len(dataset) == frames
            and dataset.fps == exporting.FPS
        ), found
        if frames > 0:
            # Initialize lazy Arrow table once on the main thread before worker threads query it.
            dataset.reader.load_and_activate()
        offsets = []
        at = 0
        for item in written:
            offsets.append(at)
            at += item["frames"]
        worst = {"state": 0.0, "action": 0.0, "image": 0.0}
        part_name = root_path.name
        total_eps = len(order)
        vu.decode_video_frames_pyav = _cached_decode_pyav
        try:
            with ThreadPoolExecutor(max_workers=max(1, min(threads, 8))) as pool:
                futures = [
                    pool.submit(_check_episode, dataset, offsets[index], index, item, trim)
                    for index, item in enumerate(order)
                ]
                try:
                    for done_count, fut in enumerate(futures, 1):
                        ep_worst = fut.result()
                        for key in worst:
                            worst[key] = max(worst[key], ep_worst[key])
                        if done_count == total_eps or done_count % 50 == 0:
                            print(f"check  {part_name}  {done_count}/{total_eps}", flush=True)
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
        finally:
            vu.decode_video_frames_pyav = orig_decode_pyav
            mp4_cache.clear()
        assert worst["state"] < 1e-6 and worst["action"] < 1e-6, worst
        assert worst["image"] < 6.0, worst
        # Exercise unpatched LeRobotDataset + DataLoader video seek/decode end-to-end.
        size = min(8, frames)
        batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=size, shuffle=True)))
        shapes = {
            key: list(batch[key].shape)
            for key in ("observation.state", "action", exporting.IMAGE)
        }
        assert (
            shapes["observation.state"] == [size, len(exporting.STATE_NAMES)]
            and shapes["action"] == [size, len(exporting.ACTION_NAMES)]
            and shapes[exporting.IMAGE] == [size, 3, exporting.ROI_SIZE, exporting.ROI_SIZE]
        ), shapes
        return {
            **found,
            "largest_difference": {
                "state": worst["state"],
                "action": worst["action"],
                "image_mean_abs_of_255": round(worst["image"], 3),
            },
            "batch_shapes": shapes,
            "stats_keys": sorted(dataset.meta.stats) if dataset.meta.stats else [],
        }
    finally:
        vu.decode_video_frames_pyav = orig_decode_pyav
        mp4_cache.clear()
        torch.set_num_threads(prev_torch_threads)


def verify_export_dir(export_dir: str | Path) -> dict[str, object]:
    """快速核验已有 LeRobot 导出目录（``export.json``、``meta/wormlab.json``、``meta/info.json`` 与数据文件）。"""
    import json
    from wormlab import exporting

    top = _resolve_path(export_dir)
    errors: list[str] = []
    export_json = top / "export.json"
    if not export_json.is_file():
        return {
            "valid": False,
            "export_dir": shown(top),
            "errors": [f"缺少导出报告文件：{export_json}"],
        }

    try:
        report = json.loads(export_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {
            "valid": False,
            "export_dir": shown(top),
            "errors": [f"export.json 解析失败：{exc}"],
        }

    if report.get("schema") != exporting.FORMAT:
        errors.append(f"不支持的导出契约版本：{report.get('schema')}（期望 {exporting.FORMAT}）")
    ds_meta = report.get("dataset") or {}
    for req_key in ("name", "version", "fingerprint_sha256"):
        if not ds_meta.get(req_key):
            errors.append(f"export.json dataset 缺少字段：{req_key}")
    if report.get("trim") not in ("lock", "none"):
        errors.append(f"export.json trim 字段非法：{report.get('trim')}")

    parts = report.get("parts")
    if not isinstance(parts, dict) or not parts:
        errors.append("export.json parts 为空或格式错误")
        parts = {}

    verified_parts: dict[str, object] = {}
    for part_name, part_info in parts.items():
        part_dir = top / part_name
        part_errors: list[str] = []
        wormlab_meta_path = part_dir / "meta" / "wormlab.json"
        info_meta_path = part_dir / "meta" / "info.json"
        stats_meta_path = part_dir / "meta" / "stats.json"
        data_dir = part_dir / "data"
        videos_dir = part_dir / "videos"

        if not part_dir.is_dir():
            part_errors.append(f"缺少分片目录：{part_name}")
        else:
            if not wormlab_meta_path.is_file():
                part_errors.append(f"{part_name} 缺少 meta/wormlab.json")
            if not info_meta_path.is_file():
                part_errors.append(f"{part_name} 缺少 meta/info.json")
            if not stats_meta_path.is_file():
                part_errors.append(f"{part_name} 缺少 meta/stats.json")
            if not data_dir.is_dir() or not any(f.is_file() for f in data_dir.rglob("*")):
                part_errors.append(f"{part_name}/data 目录缺失或无数据文件")
            if not videos_dir.is_dir() or not any(f.is_file() for f in videos_dir.rglob("*")):
                part_errors.append(f"{part_name}/videos 目录缺失或无视频文件")

        episodes_count = 0
        frames_count = 0
        if wormlab_meta_path.is_file() and info_meta_path.is_file():
            trace = json.loads(wormlab_meta_path.read_text(encoding="utf-8"))
            info = json.loads(info_meta_path.read_text(encoding="utf-8"))
            episodes_list = trace.get("episodes") or []
            episodes_count = len(episodes_list)
            frames_count = sum(int(ep.get("frames", 0)) for ep in episodes_list)
            if trace.get("schema") != exporting.FORMAT:
                part_errors.append(f"{part_name} wormlab.json schema 不匹配：{trace.get('schema')}")
            if trace.get("part") != part_name:
                part_errors.append(f"{part_name} wormlab.json part 字段不匹配：{trace.get('part')}")
            if (trace.get("dataset") or {}).get("fingerprint_sha256") != ds_meta.get("fingerprint_sha256"):
                part_errors.append(f"{part_name} 数据集指纹与 export.json 不一致")
            if trace.get("fps") != exporting.FPS or info.get("fps") != exporting.FPS:
                part_errors.append(f"{part_name} 采样率与 {exporting.FPS} Hz 不一致")
            if trace.get("roi_size") != exporting.ROI_SIZE:
                part_errors.append(f"{part_name} ROI 尺寸与 {exporting.ROI_SIZE} 不一致")
            if trace.get("state_names") != exporting.STATE_NAMES:
                part_errors.append(f"{part_name} state_names 与契约不一致")
            if trace.get("action_names") != exporting.ACTION_NAMES:
                part_errors.append(f"{part_name} action_names 与契约不一致")
            if info.get("robot_type") != exporting.ROBOT:
                part_errors.append(f"{part_name} info.json robot_type 不匹配：{info.get('robot_type')}")
            if info.get("total_frames") != frames_count:
                part_errors.append(
                    f"{part_name} info.json total_frames ({info.get('total_frames')}) != 追溯帧数 ({frames_count})"
                )
            read_back = (part_info or {}).get("read_back") or {}
            if read_back.get("episodes") != episodes_count or read_back.get("frames") != frames_count:
                part_errors.append(f"{part_name} export.json read_back 计数与 wormlab.json 不一致")

        errors.extend(part_errors)
        verified_parts[part_name] = {
            "episodes": episodes_count,
            "frames": frames_count,
            "valid": len(part_errors) == 0,
        }

    return {
        "valid": len(errors) == 0,
        "export_dir": shown(top),
        "schema": report.get("schema"),
        "dataset": ds_meta,
        "trim": report.get("trim"),
        "parts": verified_parts,
        "errors": errors,
    }


def _cmd_export(args: argparse.Namespace, export_argv: list[str]) -> int:
    import json
    import time

    if args.verify_only:
        result = verify_export_dir(args.verify_only)
        _dump_json(result)
        return 0 if result["valid"] else 1

    if not args.manifest:
        raise SystemExit("必须指定数据集清单路径 manifest，或使用 --verify-only <export_dir>")
    if args.threads < 1:
        raise SystemExit("--threads 须不小于 1")

    ensure_train_python(["data", "export", *export_argv])
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    lerobot, _, _ = _import_lerobot()
    from wormlab import exporting

    started = time.perf_counter()
    manifest_path = _resolve_path(args.manifest)
    out_path = _resolve_path(args.out)
    top, listed, made = write(manifest_path, out_path, args.trim, threads=args.threads)
    write_s = round(time.perf_counter() - started, 2)
    check_started = time.perf_counter()
    report = {
        "schema": exporting.FORMAT,
        "written": shown(top),
        "dataset": {
            "name": listed["name"],
            "version": listed["version"],
            "fingerprint_sha256": listed["fingerprint_sha256"],
        },
        "lerobot_version": lerobot.__version__,
        "trim": args.trim,
        "threads": args.threads,
        "parts": {
            item["part"]: {
                "repo_id": item["repo"],
                "root": shown(item["root"]),
                "read_back": check(
                    item["root"], item["repo"], item["members"], item["written"], args.trim, threads=args.threads
                ),
            }
            for item in made
        },
    }
    report["write_seconds"] = write_s
    report["check_seconds"] = round(time.perf_counter() - check_started, 2)
    report["seconds"] = round(time.perf_counter() - started, 1)
    (top / "export.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _dump_json(report)
    return 0


# ---------------------------------------------------------------------------
# 5. 参数解析器与领域统一入口契约
# ---------------------------------------------------------------------------


def _populate_record_parser(p: argparse.ArgumentParser) -> None:
    p.add_argument("--count", type=int, default=20, help=tr("录多少条"))
    p.add_argument("--first-seed", type=int, default=0, help=tr("第一条的随机种子，之后逐条加一"))
    p.add_argument("--out", default="outputs/episodes/dock_demos", help=tr("片段库目录，相对仓库根目录"))
    p.add_argument(
        "--base",
        default="01_ground",
        help=tr("场景编号或逗号分隔列表，例如 01_ground,02_wall,03_transition,09_cylinder"),
    )
    p.add_argument("--support", default="A", choices=("A", "B", "AB"), help=tr("支撑端：A、B 或 AB 交替"))
    p.add_argument(
        "--mix",
        default="none",
        choices=_MIX_CHOICES,
        help=tr("多场景多支撑配比预设（如 s1：40%% 地面 + 30%% 墙面 + 15%% 折角 + 15%% 圆柱，覆盖 A/B 双端）"),
    )
    p.add_argument("--robot", default="default", help=tr("机器人型号 ID（如 default、anchor_05m）或配置文件路径"))
    p.add_argument("--task", default="dock_to_anchor", help=tr("示范任务 ID（默认 dock_to_anchor）"))
    p.add_argument("--tag-lost", type=float, default=0., help=tr("末端相机丢失目标二维码的时间占比（0 到 1）；大于 0 时由读不到码就请求驻留的教师示范，片段结果可能为 stood_off"))
    p.add_argument("--workers", type=int, default=1, help=tr("多进程并发采集工作进程数（推荐 4）"))
    p.add_argument(
        "--compact",
        dest="compact",
        action="store_true",
        default=True,
        help=tr("紧凑模式（默认）：存 160x160 ROI 与三尺度可视深度，锁紧触发留 5 帧后立停"),
    )
    p.add_argument(
        "--full",
        dest="compact",
        action="store_false",
        help=tr("全量模式：存 480x320 全幅画面与 16 位深度，跑完 44 秒完整交接流程"),
    )
    p.add_argument("--overview", action="store_true", help=tr("同时保存总览画面（每条体积增大）"))


def _populate_export_parser(p: argparse.ArgumentParser) -> None:
    p.add_argument("manifest", nargs="?", default=None, help=tr("数据集清单路径（相对仓库根目录或绝对路径）"))
    p.add_argument("--out", default="outputs/lerobot", help=tr("导出目录，相对仓库根目录"))
    p.add_argument(
        "--trim",
        default="lock",
        choices=("lock", "none"),
        help=tr("lock：要求夹紧后再留几个样本就截断；none：整条保留"),
    )
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS, help=tr("并发读图、编码与回读校验线程数"))
    p.add_argument(
        "--verify-only",
        metavar="EXPORT_DIR",
        default=None,
        help=tr("仅快速核验已有导出目录（检查 export.json、meta/wormlab.json、meta/info.json 与数据文件一致性）"),
    )


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN}",
        description=tr(SUMMARY),
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    rec = sub.add_parser(
        "record",
        aliases=["generate"],
        help=tr("自动示范批量录制生成（默认紧凑模式，支持 --mix s1 多场景配比）"),
        description=tr("在多表面场景、A/B 双端支撑与多机型下批量录制漏斗纠偏示范片段。"),
    )
    _populate_record_parser(rec)

    idx = sub.add_parser(
        "index",
        aliases=["stats"],
        help=tr("片段库列出、键值条件筛选统计与完整性校验（--check）"),
        description=tr("扫描片段库目录生成 index.json，支持按 字段=值 条件筛选与逐帧图像完整性校验。"),
    )
    idx.add_argument("root", help=tr("片段库目录路径"))
    idx.add_argument("where", nargs="*", help=tr("可选筛选条件（格式：字段=值，多值逗号分隔）"))
    idx.add_argument("--where", dest="filter_opt", action="append", default=[], help=tr("附加筛选条件（字段=值）"))
    idx.add_argument("--check", action="store_true", help=tr("逐条打开图像与观测文件执行完整性校验"))
    idx.add_argument("--workers", type=int, default=1, help=tr("--check 完整性校验时的并发线程数（默认 1）"))
    idx.add_argument("--include-discarded", action="store_true", help=tr("筛选统计时包含已标记废弃的片段"))
    idx.add_argument("--list", dest="list_episodes", action="store_true", help=tr("在输出中附带匹配的片段条目明细"))

    rev = sub.add_parser(
        "review",
        aliases=["annotate"],
        help=tr("片段回看元数据查看与录后标注（labels.json）读写管理"),
        description=tr("查看单条或批量片段的回看元数据，或更新旁挂 labels.json（绝不修改原始观测文件）。"),
    )
    rev.add_argument("paths", nargs="+", help=tr("单条或多条片段目录，或包含多个片段的片段库目录"))
    rev.add_argument("--where", action="append", default=[], help=tr("传入片段库目录时的筛选条件（字段=值）"))
    rev.add_argument("--check", action="store_true", help=tr("同时校验片段数据与图像完整性"))
    rev.add_argument("--stages", action="store_true", help=tr("批量查看时一并输出按控制器阶段切分的区间"))
    rev.add_argument("--discard", action="store_true", help=tr("将片段标记为废弃（写入 labels.json）"))
    rev.add_argument("--keep", action="store_true", help=tr("取消废弃标记，恢复片段可用"))
    rev.add_argument("--reason", default=None, help=tr("废弃原因说明"))
    rev.add_argument("--tag", action="append", default=None, help=tr("设置标签列表（逗号分隔或多次指定）"))
    rev.add_argument("--add-tag", action="append", default=None, help=tr("在已有标签基础上追加标签"))
    rev.add_argument("--clear-tags", action="store_true", help=tr("清空全部标签"))
    rev.add_argument("--takeover", action="append", default=None, metavar="FROM:TO", help=tr("标记人工接管样本区间，如 40:60"))
    rev.add_argument(
        "--segment",
        action="append",
        default=None,
        metavar="FROM:TO:LABEL",
        help=tr("标记命名分段区间，如 0:39:接近"),
    )
    rev.add_argument("--auto-stages", action="store_true", help=tr("按控制器阶段自动切分并写入 labels.json segments"))
    rev.add_argument("--clear-marks", action="store_true", help=tr("清空 labels.json 中的接管段与分段标记"))

    spl = sub.add_parser(
        "split",
        aliases=["build"],
        help=tr("按整条片段、目标网格或场景防泄漏划分训练/验证/测试数据集清单"),
        description=tr("从片段库筛选可用片段，按整条片段防泄漏划分为 train/val/test 并写出带指纹的数据集清单。"),
    )
    spl.add_argument("root", help=tr("片段库目录路径"))
    spl.add_argument("where", nargs="*", help=tr("可选筛选条件（如 outcome=success）"))
    spl.add_argument("--where", dest="filter_opt", action="append", default=[], help=tr("附加筛选条件（字段=值）"))
    spl.add_argument("--name", required=True, help=tr("数据集名称（如 funnel、dock）"))
    spl.add_argument("--version", required=True, help=tr("数据集版本号（如 2.2、0.1）"))
    spl.add_argument("--by", default="episode", choices=("episode", "target", "scene", "pod"), help=tr("防泄漏分组方式；pod 按采集舱整舱划分，留出舱固定进验证或测试"))
    spl.add_argument(
        "--shares",
        type=float,
        nargs=3,
        default=(0.8, 0.1, 0.1),
        metavar=("TRAIN", "VAL", "TEST"),
        help=tr("训练、验证、测试三部分比例（默认 0.8 0.1 0.1）"),
    )
    spl.add_argument("--seed", type=int, default=0, help=tr("划分随机种子"))
    spl.add_argument("--cell-m", type=float, default=0.03, help=tr("--by target 时的空间网格边长（米，默认 0.03）"))
    spl.add_argument("--note", default="", help=tr("写入清单的备注说明"))

    exp = sub.add_parser(
        "export",
        help=tr("导出为 LeRobot v3 数据集并执行首中尾 DataLoader 回读校验"),
        description=tr("在 .venv-train 环境中将数据集清单导出为 LeRobot v3 数据集并回读校验，支持 --verify-only 快速核验。"),
    )
    _populate_export_parser(exp)

    mined = sub.add_parser(
        "mine",
        help=tr("错题回流：从评测录下的失败尝试里，由教师自受阻前的姿态接手完成对接并录成示范"),
        description=tr("扫描评测 --record 录下的目录，对失败或多次被拒的尝试，按原布置把机器人摆到受阻前的姿态，由教师完成对接并录成片段。"),
    )
    mined.add_argument("recorded", help=tr("评测 --record 录下的目录，相对仓库根目录"))
    mined.add_argument("--out", default="outputs/episodes/mined", help=tr("片段库目录，相对仓库根目录（默认 outputs/episodes/mined）"))
    mined.add_argument("--refused", type=int, default=3, help=tr("成功的尝试里被拒不少于这么多次也算错题（默认 3）"))
    mined.add_argument("--back-s", type=float, default=1.5, help=tr("自受阻前多少秒的姿态接手（默认 1.5）"))
    mined.add_argument("--limit", type=int, default=None, help=tr("最多回流多少条"))

    tel = sub.add_parser(
        "teleop",
        help=tr("遥操作采集服务：操作员经浏览器读取的空间鼠标带动仿真机器人并录成示范片段"),
        description=tr("在本机提供遥操作服务（wormlab.teleop/1）。布置与自动示范相同（场景、支撑端、种子），设备映射取自 config/spacemouse.json。"),
    )
    tel.add_argument("--base", default="01_ground", help=tr("场景名或场景文件路径（默认 01_ground）"))
    tel.add_argument("--support", default="A", choices=("A", "B"), help=tr("保持支撑的一端（默认 A）"))
    tel.add_argument("--robot", default="default", help=tr("机器人型号（默认 default）"))
    tel.add_argument("--seed", type=int, default=0, help=tr("首个布置的种子（默认 0）"))
    tel.add_argument("--library", default="outputs/teleop", help=tr("片段库目录，相对仓库根目录（默认 outputs/teleop）"))
    tel.add_argument("--pod", default=None, help=tr("采集舱编号，写入片段"))
    tel.add_argument("--operator", default=None, help=tr("操作员，写入片段"))
    tel.add_argument("--host", default="127.0.0.1", help=tr("监听地址（默认 127.0.0.1）"))
    tel.add_argument("--port", type=int, default=0, help=tr("监听端口（默认由系统分配）"))

    # 兼容 tools/dataset.py 原有 stages 与 label 子命令
    stg = sub.add_parser("stages", help=argparse.SUPPRESS)
    stg.add_argument("episode")

    lbl = sub.add_parser("label", help=argparse.SUPPRESS)
    lbl.add_argument("episode")
    lbl.add_argument("--discard", action="store_true")
    lbl.add_argument("--keep", action="store_true")
    lbl.add_argument("--reason", default=None)
    lbl.add_argument("--tag", action="append", default=None)
    lbl.add_argument("--add-tag", action="append", default=None)
    lbl.add_argument("--clear-tags", action="store_true")
    lbl.add_argument("--takeover", action="append", default=None)
    lbl.add_argument("--segment", action="append", default=None)
    lbl.add_argument("--auto-stages", action="store_true")
    lbl.add_argument("--clear-marks", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    try:
        if not raw_args:
            parser.print_help()
            return 0
        args, extras = parser.parse_known_args(raw_args)
        if extras:
            if args.command in ("index", "stats", "split", "build") and all(
                not tok.startswith("-") and "=" in tok for tok in extras
            ):
                args.where = [*(args.where or []), *extras]
            else:
                args = parser.parse_args(raw_args)

        cmd = args.command
        if cmd in ("record", "generate"):
            return _cmd_record(args)
        if cmd in ("index", "stats"):
            return _cmd_index(args)
        if cmd in ("review", "annotate"):
            return _cmd_review(args)
        if cmd == "stages":
            return _cmd_stages(args)
        if cmd == "label":
            return _cmd_label(args)
        if cmd in ("split", "build"):
            return _cmd_split(args)
        if cmd == "mine":
            return _cmd_mine(args)
        if cmd == "teleop":
            from wormlab.cli import _data_teleop

            args.library = _resolve_path(args.library)
            return _data_teleop.main(args)
        if cmd == "export":
            sub_idx = raw_args.index("export")
            return _cmd_export(args, raw_args[sub_idx + 1 :])
        parser.error(f"未知子命令：{cmd}")
        return 2
    except ValueError as failure:
        print(str(failure), file=sys.stderr)
        return 1
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        print(str(exc.code), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
