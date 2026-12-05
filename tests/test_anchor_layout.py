"""Multi-surface anchor layout, convex-edge zero-torsion bridges, corridor audit, and tool/skill asset integrity."""
from __future__ import annotations

import json
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from wormlab import anchor_layout as al
from wormlab.assets import ANCHOR_STAND_HEIGHT_M, _frame, load_asset, scene_from_asset
from wormlab.scenarios import FLIP_B, MAX_ANCHORS, Anchor, SceneSpec
import run_checks


def _binary_stl(triangles: np.ndarray) -> bytes:
    tris = np.asarray(triangles, dtype=np.float32).reshape(-1, 3, 3)
    chunks = [bytes(80), struct.pack("<I", len(tris))]
    for tri in tris:
        chunks.append(struct.pack("<12fH", 0.0, 0.0, 1.0, *tri[0], *tri[1], *tri[2], 0))
    return b"".join(chunks)


def test_robot_resolution_and_scaled_parameters():
    cfg_def = al.resolve_robot_config("default")
    cfg_077 = al.resolve_robot_config("worm_2_0_077")
    cfg_047 = al.resolve_robot_config("worm_2_0_047")
    cfg_path = al.resolve_robot_config("config/robots/worm_2_0_062.json")
    assert cfg_def.cad_model is None
    assert cfg_077.cad_model is not None and cfg_047.cad_model is not None and cfg_path.cad_model is not None
    assert al.resolve_robot_configs(cfg_077)[0][0] == "worm_2_0_077"
    assert [rid for rid, _ in al.resolve_robot_configs([cfg_def, "worm_2_0_077"])] == ["default", "worm_2_0_077"]

    with pytest.raises(ValueError, match="未知机器人型号"):
        al.resolve_robot_config("nonexistent_robot_999")

    p_077 = al.robot_layout_params(cfg_077)
    p_047 = al.robot_layout_params(cfg_047)
    assert p_047["spacing_m"] < p_077["spacing_m"]
    assert p_047["max_inplane_step_m"] < p_077["max_inplane_step_m"]
    for params in (p_077, p_047):
        for inset in params["bridge_insets_m"]:
            assert np.sqrt(2.0) * (ANCHOR_STAND_HEIGHT_M + inset) <= params["max_cross_step_m"] + 1e-6


def test_stl_reader_aperture_rejection_and_box_reconciliation(tmp_path):
    # Ring deck around a central [-0.25, 0.25]^2 open optical barrel aperture at z = 0.0,
    # with an internal mirror recessed deep at z = -0.35.
    ring_quads = [
        ((-0.6, -0.6, 0.0), (0.6, -0.6, 0.0), (0.6, -0.25, 0.0), (-0.6, -0.25, 0.0)),
        ((-0.6, 0.25, 0.0), (0.6, 0.25, 0.0), (0.6, 0.6, 0.0), (-0.6, 0.6, 0.0)),
        ((-0.6, -0.25, 0.0), (-0.25, -0.25, 0.0), (-0.25, 0.25, 0.0), (-0.6, 0.25, 0.0)),
        ((0.25, -0.25, 0.0), (0.6, -0.25, 0.0), (0.6, 0.25, 0.0), (0.25, 0.25, 0.0)),
        ((-0.25, -0.25, -0.35), (0.25, -0.25, -0.35), (0.25, 0.25, -0.35), (-0.25, 0.25, -0.35)),
    ]
    tris_list = []
    for a, b, c, d in ring_quads:
        tris_list.append([a, b, c])
        tris_list.append([a, c, d])
    tris_arr = np.asarray(tris_list, dtype=float)
    stl_file = tmp_path / "ring.stl"
    stl_file.write_bytes(_binary_stl(tris_arr))
    loaded = al.read_stl_triangles(stl_file)
    assert loaded.shape == tris_arr.shape and np.allclose(loaded, tris_arr, atol=1e-5)

    ascii_stl = tmp_path / "ascii.stl"
    ascii_stl.write_text(
        "solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid s\n",
        encoding="utf-8",
    )
    assert al.read_stl_triangles(ascii_stl).shape == (1, 3, 3)

    # Conservative box sits 4 mm above the STL skin (z_max = 0.004).
    boxes = np.array([[-0.6, -0.6, -0.5, 0.6, 0.6, 0.004]])
    # Center point plunges into z = -0.35 optical cavity (> 85 mm) -> rejected!
    assert al.project_anchor_to_surface([0.0, 0.0, 0.004], [0, 0, 1], boxes, loaded) is None
    # Rim point hits z = 0.0 skin and reconciles flush to z = 0.004 box envelope!
    rim = al.project_anchor_to_surface([0.42, 0.0, 0.0], [0, 0, 1], boxes, loaded)
    assert rim is not None and abs(rim[2] - 0.004) < 1e-6

    patches = al.discover_surfaces(boxes, tris=loaded)
    top = next(p for p in patches if p.key == "+Z")
    # No standable grid cell may fall inside the deep optical aperture!
    assert not ((np.abs(top.points_uv[:, 0]) < 0.20) & (np.abs(top.points_uv[:, 1]) < 0.20)).any()


def test_multi_surface_synthesis_zero_torsion_bridges_and_corridor_audit():
    parts = [
        {"name": "bus", "type": "box", "size": [0.55, 0.55, 0.65], "position": [0.0, 0.0, -0.65], "rotation_deg": [0, 0, 0], "visible": True},
        {"name": "wing_n", "type": "box", "size": [0.50, 1.40, 0.015], "position": [0.0, 2.05, -0.65], "rotation_deg": [0, 0, 0], "visible": True},
        {"name": "wing_s", "type": "box", "size": [0.50, 1.40, 0.015], "position": [0.0, -2.05, -0.65], "rotation_deg": [0, 0, 0], "visible": True},
    ]
    boxes = al.parts_to_boxes(parts)
    res = al.synthesize_layout(boxes, config="worm_2_0_077", parts=parts, mode="multi", max_anchors=18, verify_corridor=True)
    assert res["mode_used"] == "multi"
    assert len(res["surfaces"]) >= 5
    assert 6 <= len(res["anchors"]) <= 18 <= MAX_ANCHORS
    assert res["route"][-1] == res["start"]

    # Zero anchors on the thin solar wings (|y| > 0.60).
    for item in res["anchors"]:
        assert abs(item["surface_point"][1]) <= 0.56

    # Check zero-torsion planar alignment across every 90° step in the closed tour.
    anc_map = {
        item["id"]: al._anchor_obj(item["id"], item["name"], item["surface_point"], item["normal"], item["forward"])
        for item in res["anchors"]
    }
    chain = [res["start"], *res["route"]]
    cross_steps = 0
    for u_id, v_id in zip(chain[:-1], chain[1:]):
        ua, va = anc_map[u_id], anc_map[v_id]
        assert al._step_geometry_ok(ua, va, 0.74, 0.49)
        cos_n = float(ua.pose[:3, 2] @ va.pose[:3, 2])
        if abs(cos_n) < 0.2:
            cross_steps += 1
            # Y axis of support A and Y axis of mate B must align parallel to the shared ridge!
            mate_b = va.pose @ FLIP_B
            assert abs(abs(float(ua.pose[:3, 1] @ mate_b[:3, 1])) - 1.0) < 1e-6
    assert cross_steps >= 4

    scene = SceneSpec(
        "multi_box_sat",
        "多表面箱体星",
        "",
        list(anc_map.values()),
        [0.0] * 7,
        res["route"],
        res["start"],
        parts,
        True,
    )
    audit = al.audit_anchor_layout(scene, configs=["default", "worm_2_0_077"], check_plans=True, max_plan_legs=6)
    assert audit["passed"], audit


def test_apply_layout_to_existing_asset_and_thin_plate_fallback(tmp_path):
    # 1. Adapt geo_box (originally 9 anchors on +Z top face alone) to the 2.0 CAD arm (0.77x) across >= 4 faces.
    adapted_077 = tmp_path / "geo_077"
    out_077 = al.apply_layout_to_asset(
        ROOT / "assets" / "satellites" / "geo_box",
        config="worm_2_0_077",
        mode="multi",
        max_anchors=18,
        out_folder=adapted_077,
    )
    assert out_077["stand_ok"] and len(out_077["surfaces"]) >= 4
    loaded = load_asset(adapted_077)
    assert loaded["interfaces"]["status"] == "placeholder"
    scene_077 = scene_from_asset(loaded, config=al.resolve_robot_config("worm_2_0_077"))
    assert len(scene_077.anchors) == out_077["anchors"]
    audit_077 = al.audit_anchor_layout(adapted_077, configs=["default", "worm_2_0_077"], check_plans=True, max_plan_legs=4)
    assert audit_077["passed"], audit_077

    # 2. Ultra-compact 0.47x arm (552 mm reach) cannot span 120 mm unscaled stilts + 80 mm hover across 90° corners;
    #    _feasible_corner_insets fast-rejects infeasible corner bridges and produces a verified single-deck layout.
    adapted_047 = tmp_path / "geo_047"
    out_047 = al.apply_layout_to_asset(
        ROOT / "assets" / "satellites" / "geo_box",
        config="worm_2_0_047",
        mode="multi",
        max_anchors=10,
        out_folder=adapted_047,
    )
    assert out_047["stand_ok"] and out_047["mode_used"] in ("single_deck", "single")
    audit_047 = al.audit_anchor_layout(adapted_047, configs="worm_2_0_047", check_plans=True, max_plan_legs=4)
    assert audit_047["passed"], audit_047

    # 3. Thin single-deck plate gracefully falls back without error.
    plate = np.array([[-0.6, -0.45, -0.02, 0.6, 0.45, 0.0]])
    thin_res = al.synthesize_layout(plate, config="default", mode="multi", max_anchors=8, verify_corridor=True)
    assert len(thin_res["anchors"]) >= 2 and thin_res["route"][-1] == thin_res["start"]


def test_cylindrical_hull_layout_on_ir_scope_and_scene(tmp_path):
    # Cylindrical spacecraft bus must place anchors on the curved cylinder skin (not floating on AABB corners or solar wings).
    ir_out = tmp_path / "ir_077"
    res_ir = al.apply_layout_to_asset(
        ROOT / "assets" / "satellites" / "ir_scope",
        config="worm_2_0_077",
        max_anchors=16,
        out_folder=ir_out,
    )
    assert res_ir["mode_used"] == "cylindrical" and res_ir["surfaces"] == ["cyl"]
    ir_asset = load_asset(ir_out)
    for anc in ir_asset["interfaces"]["anchors"]:
        sp = np.asarray(anc["surface_point"], dtype=float)
        assert abs(float(np.hypot(sp[1], sp[2] + 0.7)) - 0.7) < 1e-3, anc
    aud_ir = al.audit_anchor_layout(ir_out, configs=["default", "worm_2_0_077"], check_plans=True, max_plan_legs=6)
    assert aud_ir["passed"], aud_ir

    cyl_sc = tmp_path / "cyl_077.json"
    res_cyl = al.apply_layout_to_scene(ROOT / "scenes" / "09_cylinder.json", config="worm_2_0_077", max_anchors=12, out_path=cyl_sc)
    assert res_cyl["mode_used"] == "cylindrical"
    aud_cyl = al.audit_anchor_layout(cyl_sc, configs=["default", "worm_2_0_077"], check_plans=True, max_plan_legs=4)
    assert aud_cyl["passed"], aud_cyl


def test_cross_robot_standing_import_profile_and_layout_cli_exit_code(tmp_path):
    from wormlab import catalog
    from wormlab.scenarios import load_scene
    import import_step
    import package_release

    # 1. A scene whose initial_q_deg violates limits/clearance on default robot is automatically re-stood via stand_if_needed.
    sc = load_scene(ROOT / "scenes" / "01_ground.json")
    authored_q = list(sc.initial_q_deg)
    assert catalog.stand_if_needed(sc, al.resolve_robot_config("default")).initial_q_deg == authored_q
    corrupted = sc.clone()
    corrupted.initial_q_deg = [500.0] * 7
    rescued = catalog.stand_if_needed(corrupted, al.resolve_robot_config("default"))
    assert rescued.initial_q_deg != corrupted.initial_q_deg

    # 2. Asset enclosed by a low ceiling where only 0.47x compact arm fits still loads cleanly via load_scene(path, config=cfg).
    enc = tmp_path / "enc_047"
    enc.mkdir()
    (enc / "manifest.json").write_text(json.dumps({
        "schema": "wormlab.asset/1", "id": "enc_047", "name": "窄高舱", "class": "test", "note": "test", "camera": {},
        "files": {"shape": "shape.json", "mass": "mass.json", "interfaces": "interfaces.json", "moving": "moving.json"},
    }), encoding="utf-8")
    (enc / "shape.json").write_text(json.dumps({
        "status": "placeholder", "source": "test",
        "parts": [
            {"name": "plate", "type": "box", "size": [0.5, 0.35, 0.03], "position": [0, 0, -0.03], "rotation_deg": [0, 0, 0], "visible": True},
            {"name": "ceil_top", "type": "box", "size": [0.6, 0.45, 0.02], "position": [0, 0, 0.30], "rotation_deg": [0, 0, 0], "visible": True},
            {"name": "ceil_bot", "type": "box", "size": [0.6, 0.45, 0.02], "position": [0, 0, -0.36], "rotation_deg": [0, 0, 0], "visible": True},
        ],
    }), encoding="utf-8")
    (enc / "mass.json").write_text(json.dumps({"status": "placeholder", "source": "test", "mass_kg": 150, "com_m": [0, 0, 0], "inertia_kg_m2": [8, 8, 8]}), encoding="utf-8")
    (enc / "interfaces.json").write_text(json.dumps({"status": "placeholder", "source": "test", "anchors": [], "start": "a1", "route": []}), encoding="utf-8")
    (enc / "moving.json").write_text(json.dumps({"status": "placeholder", "source": "test", "wings": [], "objects": []}), encoding="utf-8")
    al.apply_layout_to_asset(enc, config="worm_2_0_047", mode="multi", max_anchors=6, out_folder=enc)
    loaded_047 = load_scene(enc, config=al.resolve_robot_config("worm_2_0_047"))
    assert len(loaded_047.anchors) >= 2

    # 3. Arbitrary STEP stem containing 't5' (like 'sat5.stp' or 'project5.step') must not match T5 SHA-256 auto-profile.
    assert import_step.T5_SHA256_PREFIX == "f810a52e014ab816"

    # 4. layout_anchors.py layout exits non-zero when no valid 2-anchor surface exists or post-layout audit fails.
    blocked = tmp_path / "blocked.json"
    bad_sc = sc.clone()
    bad_sc.obstacles = [
        {"name": "tiny_cube", "type": "box", "size": [0.08, 0.08, 0.08], "position": [0, 0, 0], "rotation_deg": [0, 0, 0]},
    ]
    bad_sc.save(blocked)
    cli_res = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "layout_anchors.py"), "layout", str(blocked), "--out", str(tmp_path / "out_bad.json")],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert cli_res.returncode != 0

    # 5. Release packager includes .agents/skills, wormlab/cli, and requirements-train.txt so unpacked bundles pass tests.
    kept = set(package_release.kept_files())
    skill_dirs = [p.name for p in (ROOT / ".agents" / "skills").iterdir() if p.is_dir() and not p.name.startswith(".")]
    assert skill_dirs
    for sname in skill_dirs:
        assert f".agents/skills/{sname}/SKILL.md" in kept, sname
    for dom in ("__init__", "__main__", "asset", "data", "train", "eval", "ops"):
        assert f"wormlab/cli/{dom}.py" in kept, dom
    assert "requirements-train.txt" in kept


def test_tools_manifest_and_agent_skills_assets_integrity():
    import argparse
    import importlib
    from wormlab.cli import DOMAINS

    manifest_res = run_checks.validate_manifest()
    assert manifest_res["valid"], manifest_res

    catalog_data = run_checks.load_catalog()
    subcommands_by_domain: dict[str, set[str]] = {}
    for dom in DOMAINS:
        mod = importlib.import_module(f"wormlab.cli.{dom}")
        parser = mod.build_parser()
        sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        subcommands_by_domain[dom] = set(sub_actions[0].choices.keys()) if sub_actions else set()

    cli_entries = [entry for entry in catalog_data["tools"] if entry.get("cli")]
    # Every top-level tools/*.py is a shim for a `wormlab.cli` subcommand.
    shims = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tools").glob("*.py"))
    assert sorted(entry["path"] for entry in cli_entries) == shims
    for entry in cli_entries:
        parts = entry["cli"].split()
        assert parts[:3] == ["python", "-m", "wormlab.cli"], entry
        dom, subcmd = parts[3], parts[4]
        assert dom in DOMAINS and subcmd in subcommands_by_domain[dom], entry

    skills_root = ROOT / ".agents" / "skills"
    expected_skills = sorted(p.name for p in skills_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    assert "wormlab-dev-toolkit" in expected_skills
    # The navigation skill links every other skill.
    toolkit = (skills_root / "wormlab-dev-toolkit" / "SKILL.md").read_text(encoding="utf-8")
    for sname in expected_skills:
        if sname != "wormlab-dev-toolkit":
            assert f"../{sname}/SKILL.md" in toolkit, sname

    referenced_cli_pairs: set[tuple[str, str]] = set()
    cli_ref_pattern = re.compile(r"wormlab\.cli\s+([a-z_]+)\s+([a-z][a-z0-9_-]*)")
    for sname in expected_skills:
        skill_md = skills_root / sname / "SKILL.md"
        assert skill_md.is_file(), skill_md
        content = skill_md.read_text(encoding="utf-8")
        assert content.startswith("---\n")
        front = content.split("---\n", 2)[1]
        assert f"name: {sname}" in front and "description:" in front
        # Every local markdown link in SKILL.md must exist.
        for target in re.findall(r"\]\(([^)#]+)\)", content):
            if not target.startswith("http"):
                assert (skill_md.parent / target).exists(), (sname, target)
        # Every concrete `wormlab.cli <domain> <subcmd>` reference in SKILL.md must be registered.
        for dom, subcmd in cli_ref_pattern.findall(content):
            assert dom in DOMAINS, (sname, dom, subcmd)
            assert subcmd in subcommands_by_domain[dom], (sname, dom, subcmd)
            referenced_cli_pairs.add((dom, subcmd))
        for script in (skills_root / sname / "scripts").glob("*.py"):
            res = subprocess.run([sys.executable, str(script), "--help"], cwd=ROOT, capture_output=True, text=True, timeout=30)
            assert res.returncode == 0, (script, res.stderr)

    # Every CLI domain is documented by at least one skill.
    assert {dom for dom, _ in referenced_cli_pairs} == set(DOMAINS)
    for dom, subcmd in sorted(referenced_cli_pairs):
        res = subprocess.run(
            [sys.executable, "-m", "wormlab.cli", dom, subcmd, "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res.returncode == 0, (dom, subcmd, res.stderr)


def test_anchors_are_laid_where_a_person_points_and_refused_where_the_robot_cannot_walk():
    import trimesh

    # A plate 1.2 m square, its top at z = 0.
    plate = trimesh.creation.box(extents=[1.2, 1.2, .04])
    plate.apply_translation([0, 0, -.02])
    parts = [{"name": "box_00", "type": "box", "size": [.6, .6, .02], "position": [0, 0, -.02], "rotation_deg": [0, 0, 0], "visible": False}]
    wanted = [{"name": "左", "near": [-.2, 0, .05], "normal": [0, 0, 1]}, {"name": "右", "near": [.2, 0, .05], "normal": [0, 0, 1]}]
    laid = al.place_layout(wanted, tris=plate.triangles, parts=parts)
    assert [anchor["name"] for anchor in laid["anchors"]] == ["左", "右"] and laid["start"] == "a1" and laid["route"] == ["a2", "a1"]
    # Brought down onto the surface along its normal, and turned one of the four ways along it.
    assert np.allclose([anchor["surface_point"][2] for anchor in laid["anchors"]], 0., atol=1e-6) and laid["steps"] == ["a1-a2"]
    assert all(min(np.abs(np.asarray(anchor["forward"]) @ way) for way in ([1, 0, 0], [0, 1, 0])) < 1e-6 for anchor in laid["anchors"])
    with pytest.raises(ValueError, match="没有模型表面"):
        al.place_layout([*wanted, {"name": "空处", "near": [2., 2., .05], "normal": [0, 0, 1]}], tris=plate.triangles, parts=parts)
    with pytest.raises(ValueError, match="走不通.*远"):
        al.place_layout([wanted[0], {"name": "远", "near": [.58, .58, .05], "normal": [0, 0, 1]}, {"name": "远处", "near": [-.58, -.58, .05], "normal": [0, 0, 1]}][::2] + [{"name": "远", "near": [.58, .58, .05], "normal": [0, 0, 1]}], tris=plate.triangles, parts=parts)

