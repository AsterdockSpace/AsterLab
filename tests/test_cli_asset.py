"""Fast unit tests for ``wormlab.cli.asset``, 7 legacy ``tools/`` shims, and asset skills."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from wormlab.cli import DOMAINS, ROOT
from wormlab.cli import __main__ as cli_root
from wormlab.cli import asset as asset_cli


def test_domain_contract_and_zero_heavy_top_level_imports():
    assert asset_cli.DOMAIN == "asset"
    assert asset_cli.DOMAIN in DOMAINS
    assert isinstance(asset_cli.SUMMARY, str) and asset_cli.SUMMARY.strip()
    parser = asset_cli.build_parser()
    assert isinstance(parser, argparse.ArgumentParser)

    # Importing wormlab.cli.asset in a fresh interpreter must not pull heavy libraries.
    code = (
        "import sys, wormlab.cli.asset as m; "
        "banned = {'mujoco', 'OCP', 'cascadio', 'trimesh', 'scipy', 'PySide6', 'torch', 'lerobot'}; "
        "loaded = banned & set(sys.modules); "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'; "
        "assert m.main(['--help']) == 0"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--help"],
        ["robot-step", "--help"],
        ["import-step", "--help"],
        ["layout", "--help"],
        ["audit", "--help"],
        ["anchors", "--help"],
        ["anchors", "layout", "--help"],
        ["anchors", "audit", "--help"],
        ["inspect", "--help"],
        ["placeholder-satellites", "--help"],
        ["fetch-sky", "--help"],
        ["build-sky", "--help"],
    ],
)
def test_all_asset_subcommands_help_fast(argv, capsys):
    assert cli_root.main(["asset", *argv]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip()


def test_robot_step_list_scales_text_and_json(capsys):
    assert asset_cli.main(["robot-step", "--list-scales"]) == 0
    text_out = capsys.readouterr().out
    expected_ids = {"default", "worm_2_0", "worm_2_0_077", "worm_2_0_062", "worm_2_0_047", "anchor_05m"}
    for rid in expected_ids:
        assert rid in text_out

    assert asset_cli.main(["robot-step", "--list-scales", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    found_ids = {row["id"] for row in rows}
    assert expected_ids.issubset(found_ids)
    by_id = {row["id"]: row for row in rows}
    assert by_id["worm_2_0"]["geometry_scale"] == pytest.approx(1.0)
    assert by_id["worm_2_0_077"]["geometry_scale"] == pytest.approx(0.77)
    assert by_id["worm_2_0_047"]["reach_mm"] < by_id["worm_2_0_077"]["reach_mm"] < by_id["worm_2_0"]["reach_mm"]
    assert by_id["anchor_05m"]["torque_limit_nm"] == pytest.approx(150.0)


def test_audit_fast_and_layout_failure_exit_codes(tmp_path):
    audit_json = tmp_path / "audit_geo.json"
    rc = asset_cli.main(
        [
            "audit",
            str(ROOT / "assets" / "satellites" / "geo_box"),
            "--robot",
            "default",
            "--fast",
            "--out",
            str(audit_json),
        ]
    )
    assert rc == 0
    report = json.loads(audit_json.read_text(encoding="utf-8"))
    assert report["passed"] is True

    # Missing both --out and --in-place must return non-zero without crashing.
    assert asset_cli.main(["layout", str(ROOT / "assets" / "satellites" / "geo_box")]) != 0

    # Impossible tiny obstacle with no valid 2-anchor surface must exit non-zero via both asset layout and anchors layout.
    from wormlab.scenarios import load_scene

    sc = load_scene(ROOT / "scenes" / "01_ground.json")
    bad = sc.clone()
    bad.obstacles = [
        {"name": "tiny_cube", "type": "box", "size": [0.08, 0.08, 0.08], "position": [0, 0, 0], "rotation_deg": [0, 0, 0]}
    ]
    blocked_path = tmp_path / "blocked.json"
    bad.save(blocked_path)
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "wormlab.cli",
            "asset",
            "layout",
            str(blocked_path),
            "--out",
            str(tmp_path / "out_bad.json"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode != 0


def test_placeholder_satellites_writes_four_assets_to_tmp(tmp_path):
    assert asset_cli.main(["placeholder-satellites", "--out", str(tmp_path)]) == 0
    for sat_id in ("leo_flat", "geo_box", "ir_scope", "compute_large"):
        folder = tmp_path / sat_id
        for fname in ("manifest.json", "shape.json", "mass.json", "interfaces.json", "moving.json"):
            assert (folder / fname).is_file(), (sat_id, fname)


def test_seven_legacy_tools_help_and_symbol_reexports(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))

    tool_scripts = (
        "build_robot_step_assets.py",
        "import_step.py",
        "layout_anchors.py",
        "inspect_asset.py",
        "build_placeholder_satellites.py",
        "fetch_sky_sources.py",
        "build_orbit_sky.py",
    )
    for script_name in tool_scripts:
        mod_name = Path(script_name).stem
        mod = importlib.import_module(mod_name)
        assert mod.main(["--help"]) == 0, script_name

    import build_orbit_sky
    import build_placeholder_satellites
    import build_robot_step_assets
    import fetch_sky_sources
    import import_step
    import inspect_asset
    import layout_anchors

    assert import_step.T5_SHA256_PREFIX == "f810a52e014ab816"
    assert import_step.THIN_M == pytest.approx(0.002)
    assert import_step.ROOM_RADIUS_M == pytest.approx(0.10)
    assert callable(import_step.enclose) and callable(import_step.volume) and callable(import_step.anchors_on)
    assert callable(import_step._double_sided) and callable(import_step.build)

    assert build_orbit_sky.STAR_MAP == "space/nasa_deep_star_map_16k.jpg"
    assert build_orbit_sky.STAR_ROTATION.shape == (3, 3)
    assert callable(build_orbit_sky.deep_space) and callable(build_orbit_sky.build)

    assert build_robot_step_assets.FROZEN_SHA256.startswith("3c3f45e3")
    tiers = build_robot_step_assets.SCALE_TIERS
    assert tiers and len({name for _, name, _, _ in tiers}) == len(tiers)
    for _, name, _, _ in tiers:
        assert (ROOT / "config" / "robots" / name).is_file(), name
    assert callable(build_robot_step_assets.build_assets)

    assert callable(layout_anchors._cmd_audit) and callable(layout_anchors._cmd_layout)
    assert len(inspect_asset.SIX_VIEWS) == 6 and callable(inspect_asset.inspect_target)
    assert callable(build_placeholder_satellites.leo_flat) and callable(build_placeholder_satellites.geo_box)
    assert "space/nasa_deep_star_map_16k.jpg" in fetch_sky_sources.SOURCES and callable(fetch_sky_sources.fetch)


def test_asset_skills_frontmatter_links_and_scripts():
    skills_root = ROOT / ".agents" / "skills"
    for sname in ("wormlab-asset", "wormlab-spacecraft-anchors"):
        skill_md = skills_root / sname / "SKILL.md"
        assert skill_md.is_file(), skill_md
        content = skill_md.read_text(encoding="utf-8")
        assert content.startswith("---\n")
        front = content.split("---\n", 2)[1]
        assert f"name: {sname}" in front and "description:" in front
        for target in re.findall(r"\]\(([^)#]+)\)", content):
            if not target.startswith("http"):
                assert (skill_md.parent / target).exists(), (sname, target)
        for script in (skills_root / sname / "scripts").glob("*.py"):
            res = subprocess.run(
                [sys.executable, str(script), "--help"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=20,
            )
            assert res.returncode == 0, (script, res.stderr)


def test_robot_step_missing_source_preserves_existing_meshes_and_no_hardcoded_overlay(tmp_path, monkeypatch, capsys):
    # Ensure no local delivery overlay path remains hardcoded in asset.py or _asset_robot_step.py.
    for rel in ("wormlab/cli/asset.py", "wormlab/cli/_asset_robot_step.py"):
        src_text = (ROOT / rel).read_text(encoding="utf-8")
        assert "卫星机械臂冻结方案_寻路UI交付包" not in src_text, rel

    monkeypatch.delenv("WORMLAB_ROBOT_STEP_SOURCE", raising=False)
    out_dir = tmp_path / "robot_step_out"
    out_dir.mkdir(parents=True)
    msh_a = out_dir / "step_connector_shell.msh"
    msh_b = out_dir / "step_rod_alloy.msh"
    stl_a = out_dir / "step_connector.stl"
    msh_a.write_bytes(b"KEEP_MSH_A_PAYLOAD")
    msh_b.write_bytes(b"KEEP_MSH_B_PAYLOAD")
    stl_a.write_bytes(b"KEEP_STL_A_PAYLOAD")

    # 1) Omitting --source without env var returns 2 and leaves existing .msh/.stl untouched.
    rc_no_src = asset_cli.main(["robot-step", "--out", str(out_dir)])
    assert rc_no_src == 2
    assert "WORMLAB_ROBOT_STEP_SOURCE" in capsys.readouterr().err
    assert msh_a.read_bytes() == b"KEEP_MSH_A_PAYLOAD"
    assert msh_b.read_bytes() == b"KEEP_MSH_B_PAYLOAD"
    assert stl_a.read_bytes() == b"KEEP_STL_A_PAYLOAD"

    # 2) Passing a nonexistent --source directory returns 2 and leaves existing .msh/.stl untouched.
    missing_src = tmp_path / "nonexistent_step_dir"
    rc_missing = asset_cli.main(["robot-step", "--source", str(missing_src), "--out", str(out_dir)])
    assert rc_missing == 2
    assert msh_a.read_bytes() == b"KEEP_MSH_A_PAYLOAD"
    assert msh_b.read_bytes() == b"KEEP_MSH_B_PAYLOAD"
    assert stl_a.read_bytes() == b"KEEP_STL_A_PAYLOAD"

    # 3) Passing an existing directory that lacks required STEP files returns non-zero and preserves .msh/.stl,
    #    both via CLI and when calling _asset_robot_step.build_assets directly.
    empty_src = tmp_path / "empty_step_dir"
    empty_src.mkdir()
    rc_empty = asset_cli.main(["robot-step", "--source", str(empty_src), "--out", str(out_dir)])
    assert rc_empty == 2
    capsys.readouterr()

    from wormlab.cli import _asset_robot_step

    with pytest.raises(FileNotFoundError):
        _asset_robot_step.build_assets(empty_src, out_dir)
    assert msh_a.read_bytes() == b"KEEP_MSH_A_PAYLOAD"
    assert msh_b.read_bytes() == b"KEEP_MSH_B_PAYLOAD"
    assert stl_a.read_bytes() == b"KEEP_STL_A_PAYLOAD"


def test_audit_parallel_workers_and_pure_json_stdout(capsys):
    target = str(ROOT / "assets" / "satellites" / "geo_box")

    rc1 = asset_cli.main(
        ["audit", target, "--robot", "default,worm_2_0_077", "--fast", "--workers", "1", "--json"]
    )
    cap1 = capsys.readouterr()
    assert rc1 == 0
    rep1 = json.loads(cap1.out)
    assert "通过" in cap1.err
    assert isinstance(rep1.get("robots"), list) and len(rep1["robots"]) == 2
    assert [r["robot"] for r in rep1["robots"]] == ["default", "worm_2_0_077"]

    rc2 = asset_cli.main(
        ["audit", target, "--robot", "default,worm_2_0_077", "--fast", "--workers", "2", "--json"]
    )
    cap2 = capsys.readouterr()
    assert rc2 == 0
    rep2 = json.loads(cap2.out)
    assert rep2 == rep1

    # Grouped `asset anchors audit` also exposes --workers and --json.
    rc_grp = asset_cli.main(
        ["anchors", "audit", target, "--robot", "default", "--fast", "--workers", "1", "--json"]
    )
    cap_grp = capsys.readouterr()
    assert rc_grp == 0
    rep_grp = json.loads(cap_grp.out)
    assert len(rep_grp["robots"]) == 1 and rep_grp["robots"][0]["robot"] == "default"


def test_spacecraft_anchors_skill_uses_ops_run_task():
    s_asset = (ROOT / ".agents" / "skills" / "wormlab-asset" / "SKILL.md").read_text(encoding="utf-8")
    s_anc = (ROOT / ".agents" / "skills" / "wormlab-spacecraft-anchors" / "SKILL.md").read_text(encoding="utf-8")
    assert "tools/run_task.py" not in s_anc
    assert "wormlab.cli ops run-task" in s_anc

    # The asset skill hands multi-surface anchor work over to the anchors skill.
    assert "wormlab-spacecraft-anchors" in s_asset
