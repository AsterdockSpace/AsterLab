"""WormLab ops 模块化命令行与兼容转发入口单元测试。"""
from __future__ import annotations

import ast
import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from wormlab.cli import ROOT, find_venv_python, ops
from wormlab.cli.ops import (
    DOMAIN,
    FIGURE_TARGETS,
    SUMMARY,
    VERIFY_TARGETS,
    build_parser,
    format_figures_list,
    format_verify_list,
    normalize_verify_target,
)

TOOLS_DIR = ROOT / "tools"
SCRIPTS_23 = [
    "run_task.py",
    "calibrate_bench.py",
    "run_checks.py",
    "verify_assist_entry.py",
    "verify_calibration_entry.py",
    "verify_camera_v038.py",
    "verify_data_entry.py",
    "verify_hud_text_layout.py",
    "verify_hud_v040.py",
    "verify_library_entry.py",
    "verify_lighting_v037.py",
    "verify_manual_controls.py",
    "verify_policy_entry.py",
    "verify_review_entry.py",
    "verify_scene_refinements.py",
    "verify_task_entry.py",
    "verify_ui_controls.py",
    "build_tech_doc.py",
    "build_manual_figures.py",
    "build_asset_figures.py",
    "build_tech_figures.py",
    "build_plan_figures.py",
    "package_release.py",
]


def test_ops_domain_contract():
    assert DOMAIN == "ops"
    assert "无头任务" in SUMMARY
    parser = build_parser()
    assert parser.prog == "python -m wormlab.cli ops"


def test_ops_help_exits_zero(capsys):
    rc = ops.main(["--help"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "run-task" in captured.out
    assert "calibrate" in captured.out
    assert "checks" in captured.out
    assert "verify" in captured.out
    assert "docs" in captured.out
    assert "figures" in captured.out
    assert "package" in captured.out


@pytest.mark.parametrize(
    "subcmd",
    ["run-task", "calibrate", "checks", "verify", "docs", "figures", "package"],
)
def test_subcommands_help(subcmd, capsys):
    with pytest.raises(SystemExit) as exc:
        ops.main([subcmd, "--help"])
    assert exc.value.code == 0


def test_verify_list_output(capsys):
    rc = ops.main(["verify", "--list"])
    assert rc == 0
    out = capsys.readouterr().out
    # Every verify_*.py module under _ops is reachable by exactly one short name.
    modules = sorted(p.stem for p in (ROOT / "wormlab" / "cli" / "_ops").glob("verify_*.py"))
    assert sorted(module for module, _ in VERIFY_TARGETS.values()) == modules
    for target in VERIFY_TARGETS:
        assert target in out


def test_verify_target_normalization():
    assert normalize_verify_target("ui-controls") == "ui-controls"
    assert normalize_verify_target("ui_controls") == "ui-controls"
    assert normalize_verify_target("verify_ui_controls") == "ui-controls"
    assert normalize_verify_target("verify-hud-v040") == "hud-v040"
    assert normalize_verify_target("hud_v040") == "hud-v040"
    assert normalize_verify_target("unknown-target") is None


def test_verify_unknown_target_returns_error(capsys):
    rc = ops.main(["verify", "nonexistent-target"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "未知分项验收目标" in err


def test_figures_list_output(capsys):
    rc = ops.main(["figures", "--list"])
    assert rc == 0
    out = capsys.readouterr().out
    for fig in ["manual", "asset", "tech", "plan", "all"]:
        assert fig in out


def test_figures_unknown_target_returns_error(capsys):
    rc = ops.main(["figures", "nonexistent-fig"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "未知配图目标" in err


def test_package_release_dry_run(capsys):
    rc = ops.main(["package", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["dry_run"] is True
    assert data["files_count"] > 100
    assert data["status"] == "ok"


def test_package_release_list_files(capsys):
    rc = ops.main(["package", "--list-files"])
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert "files" in data
    assert "README.md" in data["files"]
    assert "wormlab/cli/ops.py" in data["files"]


def test_checks_validate_manifest(capsys):
    rc = ops.main(["checks", "--validate-manifest"])
    assert rc == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["valid"] is True
    assert report["missing_on_disk"] == []
    assert report["unindexed_scripts"] == []


def test_docs_check(capsys):
    rc = ops.main(["docs", "--check"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "技术方案.html 与 Markdown 一致" in out


def test_run_checks_symbol_reexports():
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import run_checks

    assert callable(run_checks.load_catalog)
    assert callable(run_checks.validate_manifest)
    assert callable(run_checks.extract_ui_strings)
    assert callable(run_checks.run_scopes)
    assert callable(run_checks.print_catalog)
    assert run_checks.MANIFEST.is_file()
    assert run_checks.ROOT == ROOT
    assert callable(run_checks.main)

    res = run_checks.validate_manifest()
    assert res["valid"] is True


def test_build_tech_doc_symbol_reexports():
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import build_tech_doc

    assert isinstance(build_tech_doc.DOCUMENTS, (tuple, list))
    assert len(build_tech_doc.DOCUMENTS) >= 7
    assert callable(build_tech_doc.page)
    assert callable(build_tech_doc.main)
    assert build_tech_doc.ROOT == ROOT


def test_package_release_symbol_reexports():
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import package_release

    assert callable(package_release.kept_files)
    assert callable(package_release.digest)
    assert callable(package_release.build)
    assert "wormlab" in package_release.DIRECTORIES
    assert "README.md" in package_release.FILES
    assert package_release.ROOT == ROOT

    files = package_release.kept_files()
    assert len(files) > 100
    assert "wormlab/cli/ops.py" in files


def test_build_manual_figures_symbol_reexports():
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import build_manual_figures

    assert hasattr(build_manual_figures, "picture")
    assert callable(build_manual_figures.build)
    assert callable(build_manual_figures.main)


def test_build_tech_figures_symbol_reexports():
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import build_tech_figures

    assert hasattr(build_tech_figures, "BG")
    assert hasattr(build_tech_figures, "Canvas")
    assert callable(build_tech_figures.main)


@pytest.mark.parametrize("script_name", SCRIPTS_23)
def test_all_23_forwarders_help_in_subprocess(script_name):
    cmd = [sys.executable, str(TOOLS_DIR / script_name), "--help"]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=10)
    assert res.returncode == 0, f"{script_name} --help failed: {res.stderr}"
    assert "usage:" in res.stdout.lower() or "options:" in res.stdout.lower()


def _check_block_unreachable(stmts: list[ast.stmt], where: str) -> list[str]:
    issues: list[str] = []
    terminated_at: int | None = None
    for stmt in stmts:
        if terminated_at is not None:
            issues.append(f"{where}: statement at line {stmt.lineno} is unreachable after terminator at line {terminated_at}")
            break
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            terminated_at = stmt.lineno
        elif isinstance(stmt, ast.If):
            issues.extend(_check_block_unreachable(stmt.body, where))
            issues.extend(_check_block_unreachable(stmt.orelse, where))
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            issues.extend(_check_block_unreachable(stmt.body, where))
            issues.extend(_check_block_unreachable(stmt.orelse, where))
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            issues.extend(_check_block_unreachable(stmt.body, where))
        elif isinstance(stmt, ast.Try):
            issues.extend(_check_block_unreachable(stmt.body, where))
            issues.extend(_check_block_unreachable(stmt.orelse, where))
            issues.extend(_check_block_unreachable(stmt.finalbody, where))
            for handler in stmt.handlers:
                issues.extend(_check_block_unreachable(handler.body, where))
    return issues


def _reachable_call_names(stmts: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in stmts:
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    names.add(node.func.id)
            break
        if isinstance(stmt, ast.If):
            for sub in (stmt.test,):
                for node in ast.walk(sub):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                        names.add(node.func.id)
            names.update(_reachable_call_names(stmt.body))
            names.update(_reachable_call_names(stmt.orelse))
        elif isinstance(stmt, ast.Try):
            names.update(_reachable_call_names(stmt.body))
            names.update(_reachable_call_names(stmt.orelse))
            names.update(_reachable_call_names(stmt.finalbody))
            for handler in stmt.handlers:
                names.update(_reachable_call_names(handler.body))
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            names.update(_reachable_call_names(stmt.body))
        else:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    names.add(node.func.id)
    return names


def test_ast_no_dead_code_and_all_verify_mains_call_entry():
    ops_dir = ROOT / "wormlab" / "cli" / "_ops"
    py_files = sorted(ops_dir.glob("*.py"))
    assert len(py_files) >= 24

    all_issues: list[str] = []
    verify_checked = 0
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_issues.extend(_check_block_unreachable(node.body, f"{path.name}:{node.name}"))
        if path.name.startswith("verify_"):
            verify_checked += 1
            main_fn = next(
                (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"),
                None,
            )
            assert main_fn is not None, f"{path.name} missing main()"
            called = _reachable_call_names(main_fn.body)
            assert called & {"verify", "run", "verify_ui", "verify_physics"}, (
                f"{path.name}:main() has no reachable verification call, found: {sorted(called)}"
            )

    assert verify_checked == len(VERIFY_TARGETS)
    assert not all_issues, "\n".join(all_issues)


def test_zero_heavy_imports_and_cold_start_latency():
    venv_py = find_venv_python(train=False)
    check_import_code = (
        "import importlib, pathlib, sys; "
        "import wormlab.cli, wormlab.cli.__main__, wormlab.cli.ops; "
        "ops_dir = pathlib.Path(wormlab.cli.ROOT) / 'wormlab' / 'cli' / '_ops'; "
        "[importlib.import_module(f'wormlab.cli._ops.{p.stem}') for p in sorted(ops_dir.glob('*.py')) if p.stem != '__init__']; "
        "heavy = {'mujoco', 'PySide6', 'scipy', 'numpy', 'PIL', 'torch', 'lerobot'} & set(sys.modules); "
        "assert not heavy, f'Leaked heavy modules on import: {heavy}'"
    )
    res_imp = subprocess.run([str(venv_py), "-c", check_import_code], cwd=ROOT, capture_output=True, text=True, timeout=10)
    assert res_imp.returncode == 0, res_imp.stderr

    help_cmds = [
        ["-m", "wormlab.cli", "--help"],
        ["-m", "wormlab.cli", "ops", "run-task", "--help"],
        ["-m", "wormlab.cli", "ops", "calibrate", "--help"],
        ["-m", "wormlab.cli", "ops", "verify", "hud-text-layout", "--help"],
    ]
    # Warm filesystem cache once, then assert each cold subprocess completes < 250 ms.
    subprocess.run([str(venv_py), "-c", "pass"], cwd=ROOT, check=True)
    for args in help_cmds:
        best_ms = min(
            _measure_subprocess_ms([str(venv_py), *args])
            for _ in range(2)
        )
        assert best_ms < 250.0, f"{' '.join(args)} took {best_ms:.1f} ms (>= 250 ms)"


def _measure_subprocess_ms(cmd: list[str]) -> float:
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=10)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.returncode == 0, f"{cmd} failed ({res.returncode}): {res.stderr}"
    return elapsed_ms


def test_run_scopes_deduplicates_pytest_into_single_invocation(capsys):
    from wormlab.cli._ops import run_checks

    rc = run_checks.run_scopes(["planning", "anchors", "assets", "docs"], dry_run=True)
    assert rc == 0
    out = capsys.readouterr().out
    cmd_lines = [line.strip()[2:].strip() for line in out.splitlines() if line.strip().startswith("$ ")]
    pytest_cmds = [line for line in cmd_lines if " -m pytest " in line]
    assert len(pytest_cmds) == 1, f"Expected single merged pytest command, got: {cmd_lines}"
    # Merged pytest runs before non-pytest commands
    assert cmd_lines[0] == pytest_cmds[0]
    tokens = pytest_cmds[0].split()
    m_idx = tokens.index("pytest")
    targets = [t for t in tokens[m_idx + 1 :] if not t.startswith("-")]
    # Expected plan follows the scopes in tools/manifest.json: pytest targets merged in order
    # without repeats, then every other command once.
    scopes = run_checks.load_catalog()["scopes"]
    expected_targets: list[str] = []
    expected_other: list[list[str]] = []
    for scope in ("planning", "anchors", "assets", "docs"):
        for args in scopes[scope]["commands"]:
            if args[:2] == ["-m", "pytest"]:
                expected_targets += [a for a in args[2:] if not a.startswith("-") and a not in expected_targets]
            elif args not in expected_other:
                expected_other.append(args)
    assert targets == expected_targets
    assert tokens[-1] == "-q"
    assert len(cmd_lines) == 1 + len(expected_other)


def test_package_release_agents_md_docstring_and_gitless_fallback(tmp_path, monkeypatch):
    from wormlab.cli._ops import package_release

    assert package_release.__doc__ is not None and "Build the release packages" in package_release.__doc__
    assert "AGENTS.md" in package_release.FILES

    repo_files = package_release.kept_files()
    assert "AGENTS.md" in repo_files
    assert "README.md" in repo_files

    # Simulate unpacked release directory without .git
    (tmp_path / "README.md").write_text("# WormLab\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("# Agents\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("numpy\n", encoding="utf-8")
    pkg_dir = tmp_path / "wormlab" / "cli"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "ops.py").write_text("DOMAIN = 'ops'\n", encoding="utf-8")
    pycache = pkg_dir / "__pycache__"
    pycache.mkdir()
    (pycache / "ops.cpython-312.pyc").write_bytes(b"\0\0")
    (pkg_dir / ".DS_Store").write_bytes(b"\0")
    (tmp_path / "untracked_root.tmp").write_text("ignore", encoding="utf-8")

    monkeypatch.setattr(package_release, "ROOT", tmp_path)
    fallback_files = package_release.kept_files()
    assert fallback_files == [
        "AGENTS.md",
        "README.md",
        "requirements.txt",
        "wormlab/cli/ops.py",
    ]

    # Also verify MANIFEST.sha256.json fallback path when present
    (tmp_path / package_release.MANIFEST).write_text(
        json.dumps(
            {
                "AGENTS.md": "abc",
                "README.md": "def",
                "START.bat": "123",
                "outputs/acceptance_report.json": "456",
            }
        ),
        encoding="utf-8",
    )
    manifest_files = package_release.kept_files()
    assert manifest_files == ["AGENTS.md", "README.md"]


def test_cli_init_portability_worktree_resolution_and_setup_bat(tmp_path, monkeypatch):
    import wormlab.cli as cli_init

    init_src = (ROOT / "wormlab" / "cli" / "__init__.py").read_text(encoding="utf-8")
    assert "/Users/bytedance" not in init_src

    setup_bat = (ROOT / "SETUP.bat").read_text(encoding="utf-8")
    assert "Python 3.12+ x64" in setup_bat
    assert "Python 3.14" not in setup_bat

    # Verify .git worktree file resolution without spawning git
    fake_main = tmp_path / "main_repo"
    fake_git_wt = fake_main / ".git" / "worktrees" / "worker_1"
    fake_git_wt.mkdir(parents=True)
    fake_wt = tmp_path / "wt_worker_1"
    fake_wt.mkdir()
    (fake_wt / ".git").write_text(f"gitdir: {fake_git_wt}\n", encoding="utf-8")
    assert cli_init._resolve_worktree_main_root(fake_wt) == fake_main

    # Verify WORMLAB_VENV_ROOT priority and strict OS interpreter isolation (no Windows Scripts/python.exe on POSIX)
    custom_venv_root = tmp_path / "custom_env_root"
    win_only = custom_venv_root / ".venv" / "Scripts" / "python.exe"
    win_only.parent.mkdir(parents=True)
    win_only.write_text("fake", encoding="utf-8")
    monkeypatch.setattr(cli_init, "ROOT", fake_wt)
    monkeypatch.setenv("WORMLAB_VENV_ROOT", str(custom_venv_root))
    if sys.platform != "win32":
        # Must NOT match Scripts/python.exe on POSIX/WSL2!
        assert cli_init.find_venv_python(train=False) == Path(sys.executable)
        posix_py = custom_venv_root / ".venv" / "bin" / "python"
        posix_py.parent.mkdir(parents=True)
        posix_py.write_text("fake", encoding="utf-8")
        assert cli_init.find_venv_python(train=False) == posix_py


def test_preflight_rules_cover_cli_domains_and_scenes():
    spec = importlib.util.spec_from_file_location(
        "wormlab_preflight",
        ROOT / ".agents" / "skills" / "wormlab-dev-toolkit" / "scripts" / "preflight.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert "anchors" in mod.infer_scopes(["wormlab/cli/asset.py"])
    assert "data" in mod.infer_scopes(["wormlab/cli/data.py"])
    assert "policy" in mod.infer_scopes(["wormlab/cli/train.py", "wormlab/cli/_train_server.py", "wormlab/cli/eval.py"])
    assert "docs" in mod.infer_scopes(["wormlab/cli/ops.py"])
    assert "tasks" in mod.infer_scopes(["wormlab/cli/_ops/run_task.py"])
    assert "calibration" in mod.infer_scopes(["wormlab/cli/_ops/calibrate_bench.py"])
    assert "planning" in mod.infer_scopes(["scenes/01_ground.json"])
    assert set(mod.infer_scopes(["scenes/examples/solar_wing.json"])) >= {"planning", "tasks"}


def test_asterworm_figures_and_pdf_doc_targets():
    assert "asterworm" in FIGURE_TARGETS
    from wormlab.cli._ops import build_tech_doc as btd

    doc_names = [p.name for p in btd.DOCUMENTS]
    assert "AsterWorm训练报告.md" not in doc_names
    assert "AsterWorm模型发布报告.md" not in doc_names
    resolved = btd._resolve_pdf_sources([])
    assert [p.stem for p in resolved] == ["AsterWorm训练报告", "AsterWorm模型发布报告"]
