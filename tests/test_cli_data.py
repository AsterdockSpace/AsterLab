"""Fast unit tests for ``wormlab.cli.data``, legacy ``tools/*.py`` wrappers, and ``wormlab-data`` skill."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from wormlab.cli import DOMAINS, ROOT, find_venv_python
from wormlab.cli import data as data_cli

SIM_PYTHON = find_venv_python(train=False)
TRAIN_PYTHON = find_venv_python(train=True)


def _make_synthetic_episode(
    ep_dir: Path,
    *,
    seed: int = 0,
    scene_base: str = "01_ground",
    support: str = "A",
    target_anchor: str = "g1",
    target_xyz: tuple[float, float, float] = (0.5, 0.0, 0.12),
    outcome: str = "success",
    samples_count: int = 8,
    takeover_idx: int | None = None,
) -> Path:
    """Create a tiny valid v3 compact episode in ``tmp_path`` (< 5 ms, zero MuJoCo simulation)."""
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "first_person").mkdir(exist_ok=True)
    (ep_dir / "first_person_depth").mkdir(exist_ok=True)

    free_end = "B" if support == "A" else "A"
    rgb = np.full((160, 160, 3), 120, dtype=np.uint8)
    depth = np.full((160, 160, 3), 180, dtype=np.uint8)

    anchor_pose = [
        [1.0, 0.0, 0.0, float(target_xyz[0])],
        [0.0, 1.0, 0.0, float(target_xyz[1])],
        [0.0, 0.0, 1.0, float(target_xyz[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]
    scene_doc = {
        "id": scene_base,
        "name": scene_base,
        "anchors": [{"id": target_anchor, "name": target_anchor, "pose": anchor_pose}],
    }
    (ep_dir / "scene.json").write_text(json.dumps(scene_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (ep_dir / "robot_config.json").write_text("{}", encoding="utf-8")

    ident = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.2],
        [0.0, 0.0, 0.0, 1.0],
    ]
    lines: list[str] = []
    for idx in range(samples_count):
        img_rel = f"first_person/{idx:06d}.png"
        dep_rel = f"first_person_depth/{idx:06d}.png"
        Image.fromarray(rgb).save(ep_dir / img_rel, compress_level=1)
        Image.fromarray(depth).save(ep_dir / dep_rel, compress_level=1)
        is_last = idx == samples_count - 1
        phase = "MOVING" if idx < samples_count - 3 else "TRANSFER"
        transfer_stage = None if phase == "MOVING" else "clamping"
        clamp_wanted_free = idx >= 2
        action = None
        if not is_last:
            action = {
                "dt_s": 0.1,
                "q_target_rad": [0.01 * (idx + 1)] * 7,
                "ee_delta_support": [0.0, 0.0, -0.005, 0.0, 0.0, 0.0],
                "ee_delta_local": [0.0, 0.0, 0.005, 0.0, 0.0, 0.0],
                "clamp_wanted": {"A": support == "A" or clamp_wanted_free, "B": support == "B" or clamp_wanted_free},
                "attached": {"A": support == "A", "B": support == "B"},
                "support": support,
            }
        row = {
            "schema": "wormlab.observation/4",
            "source": "simulation",
            "sample_index": idx,
            "sim_time_s": round(0.1 * (idx + 1), 4),
            "stale": False,
            "streams": {
                "state": {"t_s": round(0.1 * (idx + 1), 4), "stale": False},
                "active_end": {"t_s": round(0.1 * (idx + 1), 4), "stale": False},
                "active_end_depth": {"t_s": round(0.1 * (idx + 1), 4), "stale": False},
            },
            "q_rad": [0.01 * idx] * 7,
            "qd_rad_s": [0.0] * 7,
            "command_q_rad": [0.01 * idx] * 7,
            "command_qd_rad_s": [0.0] * 7,
            "support": support,
            "free_end": free_end,
            "attached": {"A": support == "A", "B": support == "B"},
            "anchor_ids": {"A": "g0" if support == "A" else None, "B": "g0" if support == "B" else None},
            "clamp": {
                "A": {"state": "locked" if support == "A" else "open", "angle_rad": 0.0, "torque_nm": 1.2},
                "B": {"state": "locked" if support == "B" else "open", "angle_rad": 0.0, "torque_nm": 0.1},
            },
            "ee_pose_support": ident,
            "command_ee_support": ident,
            "tcp_A_world": ident,
            "tcp_B_world": ident,
            "ee_wrench_local": {"A": [0.0] * 6, "B": [0.1, -0.1, 0.5, 0.0, 0.0, 0.0]},
            "phase": phase,
            "transfer_stage": transfer_stage,
            "intent_source": "policy:teacher",
            "assist": {"on": False},
            "takeover": idx == takeover_idx,
            "image_path": None,
            "first_person_image_path": img_rel,
            "first_person_depth_path": dep_rel,
            "first_person_camera": {"active_end": free_end, "frame_valid": True, "render_policy": "raw_unmasked"},
            "action": action,
        }
        lines.append(json.dumps(row, ensure_ascii=False))

    obs_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    (ep_dir / "observations.jsonl").write_bytes(obs_bytes)
    metadata = {
        "schema": "wormlab.episode/4",
        "observation_schema": "wormlab.observation/4",
        "source": "simulation",
        "status": "complete",
        "created_utc": "2026-01-01T00:00:00+00:00",
        "task": f"{support} 端保持支撑，把 {free_end} 端对接到指定锚点",
        "outcome": outcome,
        "operator": "planner",
        "samples": samples_count,
        "roi_size": 160,
        "calibration_version": "nominal_v1",
        "robot_config_sha256": "cfg-sha256",
        "observation_sha256": hashlib.sha256(obs_bytes).hexdigest(),
        "camera_streams": ["active_end", "active_end_depth"],
        "demonstration": {
            "task_id": "dock_to_anchor",
            "scene_base": scene_base,
            "support": support,
            "target_anchor": target_anchor,
            "compact": True,
            "variation": {"seed": seed},
        },
    }
    (ep_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return ep_dir


@pytest.fixture()
def synthetic_shelf(tmp_path: Path) -> Path:
    shelf = tmp_path / "episodes" / "funnel_s1"
    _make_synthetic_episode(shelf / "ep_00", seed=0, scene_base="01_ground", support="A", target_xyz=(0.50, 0.00, 0.12), takeover_idx=1)
    _make_synthetic_episode(shelf / "ep_01", seed=1, scene_base="01_ground", support="B", target_xyz=(0.62, 0.10, 0.12))
    _make_synthetic_episode(shelf / "ep_02", seed=2, scene_base="02_wall", support="A", target_xyz=(0.80, -0.15, 0.45))
    _make_synthetic_episode(shelf / "ep_03", seed=3, scene_base="02_wall", support="B", target_xyz=(0.95, 0.20, 0.55), outcome="failure")
    _make_synthetic_episode(shelf / "ep_04", seed=4, scene_base="09_cylinder", support="A", target_xyz=(0.35, 0.30, 0.25))
    return shelf


def test_domain_contract_zero_heavy_imports_and_legacy_reexports():
    assert data_cli.DOMAIN == "data"
    assert data_cli.SUMMARY == DOMAINS["data"]
    parser = data_cli.build_parser()
    assert parser.prog == "python -m wormlab.cli data"

    check_code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import wormlab.cli.data, tools.generate_demos, tools.dataset, tools.export_lerobot; "
        "heavy = {'mujoco', 'PySide6', 'torch', 'lerobot'} & set(sys.modules); "
        "assert not heavy, heavy; "
        "assert hasattr(tools.export_lerobot, 'VIDEO') and hasattr(tools.export_lerobot, 'DEFAULT_THREADS') and callable(tools.export_lerobot.write) and callable(tools.export_lerobot.check); "
        "assert callable(tools.dataset.wanted) and callable(tools.generate_demos._run_one)"
    )
    envs = [SIM_PYTHON]
    if TRAIN_PYTHON.is_file() and TRAIN_PYTHON != SIM_PYTHON:
        envs.append(TRAIN_PYTHON)
    for py in envs:
        res = subprocess.run([str(py), "-c", check_code, str(ROOT)], capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, (py, res.stderr)


def test_help_exits_zero_across_subcommands_wrappers_and_venvs():
    subcommands = ([], ["record"], ["generate"], ["index"], ["stats"], ["review"], ["annotate"], ["split"], ["build"], ["export"])
    for sub in subcommands:
        assert data_cli.main([*sub, "--help"]) == 0

    wrappers = ("tools/generate_demos.py", "tools/dataset.py", "tools/export_lerobot.py")
    envs = [SIM_PYTHON]
    if TRAIN_PYTHON.is_file() and TRAIN_PYTHON != SIM_PYTHON:
        envs.append(TRAIN_PYTHON)
    for py in envs:
        res_dom = subprocess.run([str(py), "-m", "wormlab.cli", "data", "--help"], cwd=ROOT, capture_output=True, text=True, timeout=30)
        assert res_dom.returncode == 0 and "record" in res_dom.stdout and "export" in res_dom.stdout
        for rel in wrappers:
            res_w = subprocess.run([str(py), str(ROOT / rel), "--help"], cwd=ROOT, capture_output=True, text=True, timeout=30)
            assert res_w.returncode == 0, (py, rel, res_w.stderr)


def test_record_argument_parsing_and_validation():
    parser = data_cli.build_parser()
    ns = parser.parse_args(
        [
            "generate",
            "--count",
            "12",
            "--first-seed",
            "5",
            "--mix",
            "s1",
            "--support",
            "AB",
            "--robot",
            "anchor_05m",
            "--task",
            "dock_to_anchor",
            "--workers",
            "4",
            "--full",
            "--overview",
            "--out",
            "outputs/episodes/custom",
        ]
    )
    assert (ns.count, ns.first_seed, ns.mix, ns.support, ns.robot, ns.task, ns.workers, ns.compact, ns.overview) == (
        12,
        5,
        "s1",
        "AB",
        "anchor_05m",
        "dock_to_anchor",
        4,
        False,
        True,
    )
    assert data_cli.main(["record", "--workers", "0"]) != 0
    assert data_cli.main(["record", "--base", " , "]) != 0
    assert data_cli.main(["record", "--task", "unknown_task_xyz"]) != 0


def test_index_review_annotate_and_dataset_wrapper_compatibility(synthetic_shelf: Path, capsys):
    import tools.dataset as legacy_dataset

    # 1. index --check validates all 5 synthetic episodes and writes index.json.
    assert data_cli.main(["index", str(synthetic_shelf), "--check"]) == 0
    idx_out = json.loads(capsys.readouterr().out)
    assert idx_out["episodes"] == 5 and idx_out["checked"] is True and idx_out["invalid"] == []
    assert (synthetic_shelf / "index.json").is_file()

    # 2. stats / filtered index supports comma-separated field=value filters.
    assert legacy_dataset.main(["stats", str(synthetic_shelf), "outcome=success", "scene_base=01_ground,02_wall"]) == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["episodes"] == 3

    # 3. Single-episode review reports support, takeover counts, and stages without altering observations.jsonl.
    ep0 = synthetic_shelf / "ep_00"
    obs_before = (ep0 / "observations.jsonl").read_bytes()
    assert data_cli.main(["review", str(ep0), "--check"]) == 0
    rev0 = json.loads(capsys.readouterr().out)
    assert rev0["samples"] == 8 and rev0["support"] == "A" and rev0["valid"] is True
    assert rev0["recorded_takeover_samples"] == 1 and rev0["takeover_samples"] == 1
    assert any(seg["label"] == "MOVING" for seg in rev0["stages"])

    # 4. Annotate writes takeover stretches, named segments, tags, and discard ONLY to labels.json.
    assert (
        data_cli.main(
            [
                "annotate",
                str(ep0),
                "--takeover",
                "3:5",
                "--segment",
                "0:2:接近",
                "--tag",
                "dagger,wall",
                "--add-tag",
                "checked",
            ]
        )
        == 0
    )
    ann0 = json.loads(capsys.readouterr().out)
    assert ann0["takeover"] == [[3, 5]]
    assert ann0["labelled_takeover_samples"] == 3 and ann0["takeover_samples"] == 4
    assert ann0["segments"] == [{"from": 0, "to": 2, "label": "接近"}]
    assert ann0["tags"] == ["checked", "dagger", "wall"]
    assert (ep0 / "labels.json").is_file()
    assert (ep0 / "observations.jsonl").read_bytes() == obs_before

    # 5. Legacy dataset.py label and stages subcommands remain 100% compatible.
    ep3 = synthetic_shelf / "ep_03"
    assert legacy_dataset.main(["stages", str(ep3)]) == 0
    stages_out = json.loads(capsys.readouterr().out)
    assert stages_out[0]["from"] == 0 and stages_out[-1]["to"] == 7

    assert legacy_dataset.main(["label", str(ep3), "--discard", "--reason", "测试弃用", "--tag", "bad"]) == 0
    lbl_out = json.loads(capsys.readouterr().out)
    assert lbl_out["discarded"] is True and lbl_out["reason"] == "测试弃用" and lbl_out["tags"] == ["bad"]
    assert data_cli.main(["annotate", str(ep3), "--keep", "--clear-tags", "--auto-stages"]) == 0
    kept_out = json.loads(capsys.readouterr().out)
    assert kept_out["discarded"] is False and kept_out["tags"] == [] and kept_out["segments"] == stages_out


def test_split_and_export_verify_only(synthetic_shelf: Path, tmp_path: Path, capsys):
    # 1. Split by target grid (with intermixed trailing filter, matching legacy dataset.py build usage).
    rc = data_cli.main(
        [
            "split",
            str(synthetic_shelf),
            "--name",
            "funnel",
            "--version",
            "0.1",
            "--by",
            "target",
            "--shares",
            "0.5",
            "0.25",
            "0.25",
            "--seed",
            "7",
            "--note",
            "单元测试划分",
            "outcome=success",
        ]
    )
    assert rc == 0
    split_out = json.loads(capsys.readouterr().out)
    assert sum(split_out["parts"].values()) == 4
    manifest_file = synthetic_shelf / "datasets" / "funnel-0.1.json"
    assert manifest_file.is_file()
    manifest_doc = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest_doc["note"] == "单元测试划分"

    # Changing selection without bumping version must fail with exit code 1.
    rc_conflict = data_cli.main(
        [
            "build",
            str(synthetic_shelf),
            "scene_base=01_ground",
            "--name",
            "funnel",
            "--version",
            "0.1",
            "--shares",
            "0.5",
            "0.0",
            "0.5",
        ]
    )
    assert rc_conflict == 1
    capsys.readouterr()

    # 2. Construct a valid mock export directory structure in tmp_path and test --verify-only.
    from wormlab import exporting

    export_top = tmp_path / "lerobot" / "funnel-0.1"
    part_dir = export_top / "train"
    (part_dir / "meta").mkdir(parents=True)
    (part_dir / "data" / "chunk-000").mkdir(parents=True)
    (part_dir / "videos" / "chunk-000").mkdir(parents=True)
    (part_dir / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"PAR1")
    (part_dir / "videos" / "chunk-000" / "file-000.mp4").write_bytes(b"mp4")
    (part_dir / "meta" / "stats.json").write_text("{}", encoding="utf-8")

    fp = manifest_doc["fingerprint_sha256"]
    (part_dir / "meta" / "wormlab.json").write_text(
        json.dumps(
            {
                "schema": exporting.FORMAT,
                "part": "train",
                "dataset": {"name": "funnel", "version": "0.1", "fingerprint_sha256": fp, "manifest": str(manifest_file)},
                "fps": exporting.FPS,
                "roi_size": exporting.ROI_SIZE,
                "state_names": exporting.STATE_NAMES,
                "action_names": exporting.ACTION_NAMES,
                "episodes": [{"episode_index": 0, "episode": "ep_00", "frames": 7}],
            }
        ),
        encoding="utf-8",
    )
    (part_dir / "meta" / "info.json").write_text(
        json.dumps({"fps": exporting.FPS, "robot_type": exporting.ROBOT, "total_episodes": 1, "total_frames": 7}),
        encoding="utf-8",
    )
    (export_top / "export.json").write_text(
        json.dumps(
            {
                "schema": exporting.FORMAT,
                "written": str(export_top),
                "dataset": {"name": "funnel", "version": "0.1", "fingerprint_sha256": fp},
                "trim": "lock",
                "parts": {"train": {"repo_id": "wormlab/funnel-0.1-train", "root": str(part_dir), "read_back": {"episodes": 1, "frames": 7}}},
            }
        ),
        encoding="utf-8",
    )

    assert data_cli.main(["export", "--verify-only", str(export_top)]) == 0
    ver_ok = json.loads(capsys.readouterr().out)
    assert ver_ok["valid"] is True and ver_ok["parts"]["train"]["frames"] == 7

    # Missing export.json, invalid --threads, or missing manifest returns non-zero.
    assert data_cli.main(["export", "--verify-only", str(tmp_path / "nonexistent_export")]) == 1
    assert data_cli.main(["export", str(manifest_file), "--threads", "0"]) != 0
    assert data_cli.main(["export"]) == 1
    capsys.readouterr()

    # 3. End-to-end real LeRobot export + read-back + --verify-only via .venv -> .venv-train auto-switch.
    if TRAIN_PYTHON.is_file():
        real_out = tmp_path / "real_lerobot"
        proc = subprocess.run(
            [str(SIM_PYTHON), "-m", "wormlab.cli", "data", "export", str(manifest_file), "--out", str(real_out)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, proc.stderr[-1500:]
        real_top = real_out / "funnel-0.1"
        assert (real_top / "export.json").is_file()
        assert data_cli.main(["export", "--verify-only", str(real_top)]) == 0
        real_ver = json.loads(capsys.readouterr().out)
        assert real_ver["valid"] is True and set(real_ver["parts"]).issubset({"train", "val", "test"})


@pytest.mark.skipif(not TRAIN_PYTHON.is_file(), reason="训练环境 .venv-train 不存在")
def test_export_with_one_thread_finishes(synthetic_shelf: Path, tmp_path: Path, capsys):
    # Episode prefetch and PNG decoding share one pool. A prefetch task that waited on its own decodes
    # held the only worker of a one-thread pool, so the decodes never ran and the export hung for good.
    rc = data_cli.main(
        ["split", str(synthetic_shelf), "--name", "funnel", "--version", "0.1", "--by", "target",
         "--shares", "0.5", "0.25", "0.25", "--seed", "7", "outcome=success"]
    )
    assert rc == 0
    capsys.readouterr()
    manifest_file = synthetic_shelf / "datasets" / "funnel-0.1.json"
    out = tmp_path / "lerobot"
    proc = subprocess.run(
        [str(SIM_PYTHON), "-m", "wormlab.cli", "data", "export", str(manifest_file), "--out", str(out), "--threads", "1"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-1500:]
    assert data_cli.main(["export", "--verify-only", str(out / "funnel-0.1")]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True


def test_export_reexecs_into_train_python_when_needed(monkeypatch, tmp_path: Path):
    captured: list[list[str]] = []

    def fake_ensure_train(argv=None):
        captured.append(list(argv))
        raise SystemExit(0)

    monkeypatch.setattr(data_cli, "ensure_train_python", fake_ensure_train)
    manifest = tmp_path / "dummy.json"
    manifest.write_text("{}", encoding="utf-8")
    rc = data_cli.main(["export", str(manifest), "--out", str(tmp_path / "out"), "--trim", "none"])
    assert rc == 0
    assert captured == [["data", "export", str(manifest), "--out", str(tmp_path / "out"), "--trim", "none"]]


def test_wormlab_data_skill_frontmatter_and_links():
    skill_md = ROOT / ".agents" / "skills" / "wormlab-data" / "SKILL.md"
    assert skill_md.is_file()
    content = skill_md.read_text(encoding="utf-8")
    assert content.startswith("---\n")
    front = content.split("---\n", 2)[1]
    assert "name: wormlab-data" in front and "description:" in front
    for target in re.findall(r"\]\(([^)#]+)\)", content):
        if not target.startswith("http"):
            assert (skill_md.parent / target).exists(), target


def test_shallow_scan_skips_image_dirs_and_incremental_cache_invalidates_on_label(tmp_path: Path, monkeypatch, capsys):
    import os
    from wormlab import library

    shelf = tmp_path / "sharded_shelf"
    ep_flat = _make_synthetic_episode(shelf / "ep_flat", seed=10, scene_base="01_ground")
    ep_sharded = _make_synthetic_episode(shelf / "shard_01" / "ep_nested", seed=11, scene_base="02_wall")

    # Place decoy episode files inside first_person / first_person_depth / overview / .hidden:
    # shallow scanner must NEVER enter these directories or index decoy metadata.json files.
    for ignored_sub in (
        ep_flat / "first_person" / "decoy_a",
        ep_flat / "first_person_depth" / "decoy_b",
        ep_sharded / "overview" / "decoy_c",
        shelf / ".stage" / "decoy_d",
    ):
        ignored_sub.mkdir(parents=True, exist_ok=True)
        (ignored_sub / "metadata.json").write_text("{}", encoding="utf-8")
        (ignored_sub / "observations.jsonl").write_text("{}\n", encoding="utf-8")

    scanned_dirs: list[str] = []
    real_scandir = os.scandir

    def tracking_scandir(path="."):
        scanned_dirs.append(Path(path).name)
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", tracking_scandir)

    describe_calls: list[str] = []
    real_describe = library.describe

    def tracking_describe(path, root, check=False):
        describe_calls.append(Path(path).relative_to(root).as_posix())
        return real_describe(path, root, check=check)

    monkeypatch.setattr(library, "describe", tracking_describe)

    # 1. Cold index discovers flat + sharded episodes without entering image/hidden dirs.
    entries_1 = library.index(shelf)
    assert [e["episode"] for e in entries_1] == ["ep_flat", "shard_01/ep_nested"]
    assert set(scanned_dirs).isdisjoint({"first_person", "first_person_depth", "overview", ".stage"})
    assert describe_calls == ["ep_flat", "shard_01/ep_nested"]
    assert (shelf / ".index_cache.json").is_file()

    # Ensure index.json schema & keys remain strictly unchanged.
    index_doc = json.loads((shelf / "index.json").read_text(encoding="utf-8"))
    assert set(index_doc.keys()) == {"schema", "kind", "created_utc", "checked", "episodes"}
    assert index_doc["checked"] is False

    # 2. Warm index hits incremental fingerprint cache: zero calls to describe() / zero JSONL re-reads.
    describe_calls.clear()
    entries_2 = library.index(shelf)
    assert describe_calls == []
    assert entries_2 == entries_1

    # 3. Mutating labels.json on one episode invalidates ONLY that episode's cache fingerprint immediately.
    library.label(ep_sharded, discard=True, reason="姿态异常", tags=["review"])
    entries_3 = library.index(shelf)
    assert describe_calls == ["shard_01/ep_nested"]
    by_ep = {e["episode"]: e for e in entries_3}
    assert by_ep["ep_flat"]["discarded"] is False
    assert by_ep["shard_01/ep_nested"]["discarded"] is True
    assert by_ep["shard_01/ep_nested"]["tags"] == ["review"]
    reloaded_doc = json.loads((shelf / "index.json").read_text(encoding="utf-8"))
    assert {e["episode"]: e["discarded"] for e in reloaded_doc["episodes"]} == {
        "ep_flat": False,
        "shard_01/ep_nested": True,
    }

    # 4. Concurrent --check --workers 2 produces identical sorted validated output as --workers 1.
    assert data_cli.main(["index", str(shelf), "--check", "--workers", "2", "--include-discarded", "--list"]) == 0
    parallel_out = json.loads(capsys.readouterr().out)
    assert parallel_out["checked"] is True and parallel_out["valid"] == 2 and parallel_out["invalid"] == []
    assert [item["episode"] for item in parallel_out["items"]] == ["ep_flat", "shard_01/ep_nested"]
    assert data_cli.main(["index", str(shelf), "--workers", "0"]) != 0
    capsys.readouterr()

