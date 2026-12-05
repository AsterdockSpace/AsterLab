"""WormLab eval 领域统一 CLI 及兼容旧脚本快速单测。"""
from __future__ import annotations

import io
from pathlib import Path
import subprocess
import sys

import pytest

from wormlab.cli import DOMAINS, ROOT, eval as cli_eval


def test_eval_domain_registration():
    assert "eval" in DOMAINS
    assert cli_eval.DOMAIN == "eval"
    assert cli_eval.SUMMARY == DOMAINS["eval"]
    parser = cli_eval.build_parser()
    assert parser is not None
    assert parser.prog.endswith("eval")


def test_zero_heavy_imports():
    """验证顶层导入 wormlab.cli.eval 绝不拉入 mujoco, scipy, PySide6 等重型环境受限依赖。"""
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "from wormlab.cli import eval as cli_eval; "
            "heavy = {'mujoco', 'scipy', 'PySide6', 'torch', 'lerobot'}.intersection(sys.modules); "
            "assert not heavy, f'检测到非法顶层重型依赖导入: {heavy}'; "
            "print('ZERO_HEAVY_OK')"
        ),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    assert res.returncode == 0, res.stderr
    assert "ZERO_HEAVY_OK" in res.stdout


def test_benchmark_list_fast(capsys):
    """验证 benchmark --list 毫秒级打印 13 个基准用例清单与动量守恒判据，无需运行仿真。"""
    rc = cli_eval.main(["benchmark", "--list"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "13 个用例" in captured.out
    assert "walk_leo_flat" in captured.out
    assert "deploy_leo_flat_wing_jammed" in captured.out
    assert "0.05°/s" in captured.out
    assert "REST_DEG_S" in captured.out


def test_cli_eval_help_returns_zero(capsys):
    """验证根级及全部 8 个子命令的 --help 均以 0 退出并打印说明。"""
    assert cli_eval.main(["--help"]) == 0
    captured = capsys.readouterr()
    assert "WormLab 统一评测与基准领域命令行入口" in captured.out

    subcommands = [
        "policy",
        "assist",
        "observe",
        "grasp",
        "insert",
        "wing",
        "planning",
        "benchmark",
    ]
    for sub in subcommands:
        rc = cli_eval.main([sub, "--help"])
        assert rc == 0, f"子命令 {sub} --help 退出码非 0: {rc}"


def test_tools_forwarding_help_exit_zero():
    """验证 8 个旧 tools/*.py 脚本作为兼容转发入口，执行 --help 均以 0 秒回。"""
    tools = [
        "tools/evaluate_policy.py",
        "tools/evaluate_assist.py",
        "tools/evaluate_observe.py",
        "tools/evaluate_grasp.py",
        "tools/evaluate_insert.py",
        "tools/evaluate_wing.py",
        "tools/benchmark_planning.py",
        "tools/run_benchmark.py",
    ]
    for script_path in tools:
        cmd = [sys.executable, str(ROOT / script_path), "--help"]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
        assert res.returncode == 0, f"{script_path} --help 执行失败:\n{res.stderr}"


def test_tools_reexported_symbols():
    """验证 8 个 tools/*.py 脚本完整重导出原模块公共符号，确保零破坏兼容。"""
    # 1. evaluate_policy
    from tools import evaluate_policy
    assert callable(evaluate_policy.main)
    assert callable(evaluate_policy.evaluate_policy)

    # 2. evaluate_assist
    from tools import evaluate_assist
    assert callable(evaluate_assist.main)
    assert callable(evaluate_assist.scenes)
    assert callable(evaluate_assist.first)
    assert callable(evaluate_assist.docking)
    assert callable(evaluate_assist.walking)

    # 3. evaluate_observe
    from tools import evaluate_observe
    assert callable(evaluate_observe.main)
    assert callable(evaluate_observe.picture_agrees)
    assert callable(evaluate_observe.case)

    # 4. evaluate_grasp
    from tools import evaluate_grasp
    assert callable(evaluate_grasp.main)
    assert hasattr(evaluate_grasp, "PLACES")
    assert hasattr(evaluate_grasp, "YAWS_DEG")
    assert callable(evaluate_grasp.case)

    # 5. evaluate_insert
    from tools import evaluate_insert
    assert callable(evaluate_insert.main)
    assert hasattr(evaluate_insert, "OFFSETS_MM")
    assert hasattr(evaluate_insert, "DIRECTIONS_DEG")
    assert callable(evaluate_insert.case)

    # 6. evaluate_wing
    from tools import evaluate_wing
    assert callable(evaluate_wing.main)
    assert hasattr(evaluate_wing, "ANGLES_DEG")
    assert hasattr(evaluate_wing, "TORQUES_NM")
    assert callable(evaluate_wing.case)

    # 7. benchmark_planning
    from tools import benchmark_planning
    assert callable(benchmark_planning.main)
    assert hasattr(benchmark_planning, "DATA")
    assert hasattr(benchmark_planning, "OUT")
    assert callable(benchmark_planning.case)
    assert callable(benchmark_planning.run_planning_benchmark)

    # 8. run_benchmark
    from tools import run_benchmark
    assert callable(run_benchmark.main)
    assert callable(run_benchmark.run_benchmark_cmd)


def test_policy_arguments_validation(capsys):
    """验证 policy 子命令对参数的合法性校验，避免非预期长仿真。"""
    # 1. 未给 --seeds 也未给 --dataset
    parser = cli_eval.build_policy_parser()
    args = parser.parse_args([])
    rc = cli_eval._run_policy_subcommand(args)
    assert rc == 2
    err = capsys.readouterr().err
    assert "--seeds 与 --dataset 给且只给一个" in err

    # 2. 同时给 --seeds 和 --dataset
    args = parser.parse_args(["--seeds", "100-105", "--dataset", "dummy.json"])
    rc = cli_eval._run_policy_subcommand(args)
    assert rc == 2

    # 3. 种子范围格式错误
    args = parser.parse_args(["--seeds", "110-100"])
    rc = cli_eval._run_policy_subcommand(args)
    assert rc == 2

    # 种子可以写成多段：范围与单个数用逗号隔开，重复的只取一次
    assert cli_eval.seeds_listed("100-103") == [100, 101, 102, 103]
    assert cli_eval.seeds_listed("3001, 3007-3010,3001") == [3001, 3007, 3008, 3009, 3010]
    for wrong in ("110-100", "a", "", "100-", "100,,101", "1-2-3"):
        with pytest.raises(ValueError):
            cli_eval.seeds_listed(wrong)
        assert cli_eval._run_policy_subcommand(parser.parse_args(["--seeds", wrong])) == 2 if wrong else True
    capsys.readouterr()

    # 4. 验证 --assist 参数帮助包含醒目红线告警
    help_out = io.StringIO()
    parser.print_help(help_out)
    help_text = help_out.getvalue()
    assert "评估模型真实能力时严禁开启" in help_text
    assert "--assist" in help_text


def test_unknown_subcommand(capsys):
    rc = cli_eval.main(["non_existent_command"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "invalid choice" in err or "未知评测子命令" in err


def test_single_source_of_truth_cases_and_categories():
    """验证 eval.py 的基准用例列表与策略类别列表同 wormlab.benchmark.CASES / wormlab.evaluation.CATEGORIES 严格一致。"""
    from wormlab import benchmark, evaluation

    assert list(cli_eval.POLICY_CATEGORIES) == list(evaluation.CATEGORIES.keys())
    assert len(cli_eval.BENCHMARK_CASES) == len(benchmark.CASES)
    assert [row[0] for row in cli_eval.BENCHMARK_CASES] == [case[0] for case in benchmark.CASES]
    assert [row[1] for row in cli_eval.BENCHMARK_CASES] == [case[1] for case in benchmark.CASES]
    for cli_row, raw_case in zip(cli_eval.BENCHMARK_CASES, benchmark.CASES):
        expected_raw = raw_case[4]
        if expected_raw == "done":
            assert cli_row[5].startswith("完成")
        else:
            assert expected_raw in cli_row[5]


def test_workers_and_json_flags_registered_across_subcommands(capsys):
    """验证各评测子命令均暴露 --json 与（适用子命令）--workers 参数，且非法 --workers 返回退出码 2。"""
    for sub in ("policy", "assist", "observe", "grasp", "insert", "wing"):
        parser = cli_eval.build_parser()
        parsed = parser.parse_args([sub, "--workers", "3", "--json"])
        assert parsed.workers == 3 and parsed.json is True
        rc = cli_eval.main([sub, "--workers", "0"])
        assert rc == 2
        capsys.readouterr()

    for sub in ("planning", "benchmark"):
        parser = cli_eval.build_parser()
        parsed = parser.parse_args([sub, "--json"])
        assert parsed.json is True


def test_eval_policy_parallel_workers_and_pure_json_matches_serial(tmp_path: Path, capsys):
    """验证 eval policy --workers 2 --json 输出合法纯净 JSON，且与 --workers 1 结构及确定性指标一致。"""
    import json

    out_w2 = tmp_path / "policy_w2.json"
    rc_w2 = cli_eval.main(
        [
            "policy",
            "--policy",
            "local:servo",
            "--privileged",
            "--seeds",
            "100-101",
            "--no-baseline",
            "--workers",
            "2",
            "--json",
            "--out",
            str(out_w2),
        ]
    )
    assert rc_w2 == 0
    cap_w2 = capsys.readouterr()
    stdout_w2 = json.loads(cap_w2.out)
    assert "种子" in cap_w2.err
    assert out_w2.is_file()
    report_w2 = json.loads(out_w2.read_text(encoding="utf-8"))

    out_w1 = tmp_path / "policy_w1.json"
    rc_w1 = cli_eval.main(
        [
            "policy",
            "--policy",
            "local:servo",
            "--privileged",
            "--seeds",
            "100-101",
            "--no-baseline",
            "--workers",
            "1",
            "--json",
            "--out",
            str(out_w1),
        ]
    )
    assert rc_w1 == 0
    cap_w1 = capsys.readouterr()
    stdout_w1 = json.loads(cap_w1.out)
    report_w1 = json.loads(out_w1.read_text(encoding="utf-8"))

    def _strip_wall_latency(doc: dict) -> dict:
        cleaned = json.loads(json.dumps(doc))
        # 报告里记下了并行进程数，串行与并行两份报告本来就该在这一项上不同
        cleaned.pop("workers", None)
        if isinstance(cleaned.get("summary"), dict):
            cleaned["summary"].pop("latency_ms", None)
        for att in cleaned.get("attempts", []):
            att.pop("latency_ms", None)
        return cleaned

    assert set(stdout_w2.keys()) == set(stdout_w1.keys()) == {"policy", "category", "summary", "baseline"}
    assert set(stdout_w2["summary"].keys()) == set(stdout_w1["summary"].keys())
    assert set(report_w2.keys()) == set(report_w1.keys())
    assert report_w2["workers"] == 2 and report_w1["workers"] == 1
    assert [a["seed"] for a in report_w2["attempts"]] == [100, 101]
    assert _strip_wall_latency(stdout_w2) == _strip_wall_latency(stdout_w1)
    assert _strip_wall_latency(report_w2) == _strip_wall_latency(report_w1)


def test_observe_reuses_single_opengl_view_per_scene_and_outputs_json(tmp_path: Path, monkeypatch, capsys):
    """验证 eval observe 在同一场景的多锚点评测中仅创建并关闭一次离屏 OpenGL View。"""
    import json
    from wormlab import rendering

    real_view = rendering.View
    lifecycle = {"created": 0, "closed": 0}

    class CountingView(real_view):
        def __init__(self, *args, **kwargs):
            lifecycle["created"] += 1
            super().__init__(*args, **kwargs)

        def close(self):
            lifecycle["closed"] += 1
            super().close()

    monkeypatch.setattr(rendering, "View", CountingView)
    out_obs = tmp_path / "observe_ground.json"
    rc = cli_eval.main(["observe", "01_ground", "--json", "--out", str(out_obs)])
    assert rc == 0
    cap = capsys.readouterr()
    summary = json.loads(cap.out)
    assert summary["cases"] >= 2 and summary["passed"] == summary["cases"]
    assert lifecycle == {"created": 1, "closed": 1}
    assert out_obs.is_file()


def test_benchmark_run_custom_out_avoids_default_path_collision(tmp_path: Path, monkeypatch):
    """验证 benchmark.run(..., out=custom_dir) 直接写入指定路径，不触碰默认 outputs/benchmark。"""
    import json
    from wormlab import benchmark

    monkeypatch.setattr(
        benchmark,
        "run_case",
        lambda name: {
            "case": name,
            "asset": "leo_flat",
            "task": "patrol",
            "faults": [],
            "expected": "done",
            "passed": True,
            "success": True,
            "failure": None,
            "sim_seconds": 1.0,
            "wall_seconds": 0.1,
        },
    )
    custom_dir = tmp_path / "isolated_bench"
    default_json = ROOT / "outputs" / "benchmark" / "report.json"
    before_mtime = default_json.stat().st_mtime_ns if default_json.is_file() else None

    rows = benchmark.run(only="patrol_leo_flat", workers=1, out=custom_dir)
    assert len(rows) == 2
    assert (custom_dir / "report.json").is_file() and (custom_dir / "report.md").is_file()
    written = json.loads((custom_dir / "report.json").read_text(encoding="utf-8"))
    assert written["passed"] == 2 and len(written["cases"]) == 2
    after_mtime = default_json.stat().st_mtime_ns if default_json.is_file() else None
    assert after_mtime == before_mtime

