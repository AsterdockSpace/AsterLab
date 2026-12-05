"""``wormlab.cli.train`` 领域 CLI 与策略服务转发兼容测试。"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import urllib.request

import pytest

from wormlab.cli import ROOT, find_venv_python
from wormlab.cli import train as train_cli


def _make_dummy_dataset(base: Path, *, frames: int = 13863, episodes: int = 95) -> Path:
    train_dir = base / "funnel-2.1" / "train"
    meta_dir = train_dir / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text(
        json.dumps({"total_frames": frames, "total_episodes": episodes, "fps": 10}),
        encoding="utf-8",
    )
    (meta_dir / "wormlab.json").write_text(
        json.dumps(
            {
                "schema": "wormlab.lerobot_export/2",
                "part": "train",
                "dataset": {"name": "funnel", "version": "2.1"},
            }
        ),
        encoding="utf-8",
    )
    return train_dir


def _make_v2_checkpoint(
    ckpt_dir: Path,
    *,
    policy_type: str = "diffusion",
    down_dims: list[int] | None = None,
    drop_n_last_frames: int = 0,
    state_dim: int = 32,
    action_dim: int = 7,
    include_depth: bool = True,
    with_weights: bool = True,
    state_std: list[float] | None = None,
    extra: dict | None = None,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    inputs = {
        "observation.state": {"type": "STATE", "shape": [state_dim]},
        "observation.images.active_end": {"type": "VISUAL", "shape": [3, 160, 160]},
    }
    if include_depth:
        inputs["observation.images.active_end_depth"] = {"type": "VISUAL", "shape": [3, 160, 160]}
    cfg: dict = {
        "type": policy_type,
        "input_features": inputs,
        "output_features": {"action": {"type": "ACTION", "shape": [action_dim]}},
        "n_action_steps": 8,
    }
    if policy_type == "diffusion":
        cfg["down_dims"] = down_dims or [128, 256, 512]
        cfg["drop_n_last_frames"] = drop_n_last_frames
        cfg["crop_shape"] = None
    cfg.update(extra or {})
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (ckpt_dir / "policy_preprocessor.json").write_text("{}", encoding="utf-8")
    (ckpt_dir / "policy_postprocessor.json").write_text("{}", encoding="utf-8")
    if with_weights:
        (ckpt_dir / "model.safetensors").write_bytes(b"SAFEMODEL" * 16)
    if state_std is not None:
        import struct

        header = json.dumps({"observation.state.std": {"dtype": "F32", "shape": [len(state_std)], "data_offsets": [0, 4 * len(state_std)]}}).encode("utf-8")
        (ckpt_dir / "policy_preprocessor_step_3_normalizer_processor.safetensors").write_bytes(
            struct.pack("<Q", len(header)) + header + struct.pack(f"<{len(state_std)}f", *state_std)
        )
    return ckpt_dir


def test_module_contract_and_zero_heavy_imports():
    assert train_cli.DOMAIN == "train"
    assert isinstance(train_cli.SUMMARY, str) and train_cli.SUMMARY
    parser = train_cli.build_parser()
    assert parser.prog == "python -m wormlab.cli train"

    # 在独立子进程核验导入 wormlab.cli.train 时绝不加载重型库
    code = (
        "import sys; import wormlab.cli.train; "
        "heavy = {'mujoco', 'PySide6', 'torch', 'lerobot'} & set(sys.modules); "
        "assert not heavy, heavy"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr

    assert train_cli.main(["--help"]) == 0
    for sub in ("presets", "run", "start", "check-log", "check-ckpt", "serve", "serve-scripted"):
        assert train_cli.main([sub, "--help"]) == 0


def test_presets_and_four_parameter_scaling_law(capsys, tmp_path):
    # 对齐 docs/训练规模化规划.md 4.2 节四档缩放表
    s16 = train_cli.compute_scaling(preset="diffusion_slim", total_frames=16000, batch_size=16, device="cpu")
    assert s16["optimizer_lr"] == pytest.approx(1.0e-4)
    assert s16["steps"] == 28000
    assert s16["scheduler_warmup_steps"] == 500

    s64 = train_cli.compute_scaling(preset="diffusion_slim", total_frames=14000, batch_size=64, device="mps")
    assert s64["optimizer_lr"] == pytest.approx(2.0e-4)
    assert s64["steps"] == round(28 * 14000 / 64)
    assert s64["scheduler_warmup_steps"] == 250

    s128 = train_cli.compute_scaling(preset="diffusion_slim", total_frames=12800, batch_size=128, device="cuda")
    assert s128["optimizer_lr"] == pytest.approx(1.0e-4 * (8**0.5), rel=1e-4)
    assert s128["steps"] == 3000
    assert s128["scheduler_warmup_steps"] == 200

    s256 = train_cli.compute_scaling(preset="diffusion_slim", total_frames=25600, batch_size=256, device="cuda")
    assert s256["optimizer_lr"] == pytest.approx(4.0e-4)
    assert s256["steps"] == 3200
    assert s256["scheduler_warmup_steps"] == 200

    ds_dir = _make_dummy_dataset(tmp_path, frames=10000)
    rc = train_cli.main(["presets", "--dataset-root", str(ds_dir.parent), "--batch-size", "64", "--device", "mps", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["frames"] == 10000
    by_name = {p["name"]: p for p in out["presets"]}
    assert set(by_name) == {"diffusion_slim", "act", "smolvla"}
    assert "--policy.down_dims=[128,256,512]" in by_name["diffusion_slim"]["mandatory_flags"]
    assert "--policy.drop_n_last_frames=0" in by_name["diffusion_slim"]["mandatory_flags"]



def test_act_scales_the_backbone_learning_rate_with_the_rest():
    from wormlab.cli import train

    scaling = train.compute_scaling(preset="act", total_frames=98194, batch_size=128, device="cuda")
    cmd = train.build_lerobot_train_command(preset="act", dataset_root="d", repo_id="r", output_dir="o", scaling=scaling)
    # The run 0.0.3 made: 1e-5 at a batch of 16, scaled by the square root of eight.
    assert scaling["optimizer_lr"] == pytest.approx(2.8284e-5, rel=1e-3) and scaling["base_lr"] == 1.0e-5
    lr = f"{scaling['optimizer_lr']}"
    assert f"--policy.optimizer_lr={lr}" in cmd and f"--policy.optimizer_lr_backbone={lr}" in cmd
    other = train.build_lerobot_train_command(preset="diffusion_slim", dataset_root="d", repo_id="r", output_dir="o", scaling=train.compute_scaling(preset="diffusion_slim", total_frames=98194, batch_size=128, device="cuda"))
    assert not [flag for flag in other if "lr_backbone" in flag]
    kept = train.build_lerobot_train_command(preset="act", dataset_root="d", repo_id="r", output_dir="o", scaling=scaling, extra_args=["--policy.optimizer_lr_backbone=1e-05"])
    assert "--policy.optimizer_lr_backbone=1e-05" in kept and len([flag for flag in kept if "lr_backbone" in flag]) == 1


def test_run_dry_run_command_generation_and_extra_overrides(capsys, tmp_path):
    ds_dir = _make_dummy_dataset(tmp_path, frames=14000)
    rc = train_cli.main(
        [
            "run",
            "--preset",
            "diffusion_slim",
            "--dataset-root",
            str(ds_dir),
            "--device",
            "mps",
            "--batch-size",
            "64",
            "--save-freq",
            "2500",
            "--extra",
            "--policy.num_inference_steps=8",
            "--dry-run",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    cmd = plan["command"]
    assert plan["dry_run"] is True
    assert plan["dataset"]["repo_id"] == "wormlab/funnel-2.1-train"
    assert "--policy.type=diffusion" in cmd
    assert "--policy.down_dims=[128,256,512]" in cmd
    assert "--policy.drop_n_last_frames=0" in cmd
    assert "--policy.optimizer_lr=0.0002" in cmd
    assert "--policy.scheduler_warmup_steps=250" in cmd
    assert "--policy.num_inference_steps=8" in cmd
    assert "--policy.num_inference_steps=10" not in cmd
    assert "--save_freq=2500" in cmd

    # start 别名 + ACT 预设（不注入 ACT 不支持的 --policy.scheduler_warmup_steps）
    rc_act = train_cli.main(["start", "--preset", "act", "--frames", "8000", "--batch-size", "32", "--no-amp", "--dry-run"])
    assert rc_act == 0
    act_plan = json.loads(capsys.readouterr().out)
    assert "--policy.type=act" in act_plan["command"]
    assert "--policy.use_amp=false" in act_plan["command"]
    assert not any(arg.startswith("--policy.scheduler_warmup_steps=") for arg in act_plan["command"])

    # 指定不存在的数据集且未提供 --frames 时返回错误码 2
    assert train_cli.main(["run", "--dataset-root", str(tmp_path / "missing"), "--dry-run"]) == 2
    capsys.readouterr()

    # 验证日志 tee 落盘辅助
    log_path = tmp_path / "logs" / "tee_test.log"
    rc_tee = train_cli._run_with_optional_tee(
        [sys.executable, "-c", "print('line-1'); print('line-2')"],
        log_file=log_path,
        env={"PATH": ""},
    )
    assert rc_tee == 0
    assert "line-1\nline-2" in log_path.read_text(encoding="utf-8")
    capsys.readouterr()


def test_check_log_health_diagnostics(capsys, tmp_path):
    diff_log = tmp_path / "diffusion.log"
    diff_log.write_text(
        "\n".join(
            [
                "INFO 2026-11-26 21:36:34 ot_train.py:784 Output dir: outputs/train/diffusion_slim_2.1",
                "INFO 2026-11-26 21:36:34 ot_train.py:791 cfg.steps=15000 (15K)",
                "INFO 2026-11-26 21:36:34 ot_train.py:792 dataset.num_frames=13863 (14K)",
                "INFO 2026-11-26 21:36:34 ot_train.py:799 num_learnable_params=41011655 (41M)",
                "Training:   1%|▏ | 200/15000 [01:13<1:12:31, 3.40step/s]INFO 2026-11-26 21:37:47 ot_train.py:894 step:200 smpl:3K ep:22 epch:0.23 loss:0.972 grdn:2.120 lr:2.0e-05 step_s:0.366 smp/s:44",
                "Training: 100%|██| 15000/15000 [1:14:47<00:00, 3.67step/s]INFO 2026-11-26 22:51:22 ot_train.py:894 step:15K smpl:240K ep:2K epch:28.50 loss:0.015 grdn:0.299 lr:1.6e-08 step_s:0.279 smp/s:57",
                "INFO 2026-11-26 22:51:22 ot_train.py:936 Checkpoint policy after step 15000",
                "INFO 2026-11-26 22:51:22 t_train.py:1026 End of training",
            ]
        ),
        encoding="utf-8",
    )
    assert train_cli.main(["check-log", str(diff_log), "--strict", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["healthy"] is True and rep["policy_type"] == "diffusion"
    assert rep["last_step"] == 15000 and rep["final_loss"] == pytest.approx(0.015)

    under_act = tmp_path / "act_under.log"
    under_act.write_text(
        "Training: 50%|████| 1500/3000 [05:00<05:00, 5.0step/s]INFO step:1.5K epch:4.0 loss:0.350 grdn:12.0 lr:1.0e-05 step_s:0.200 l1_loss:0.180 kld_loss:0.020\n",
        encoding="utf-8",
    )
    assert train_cli.main(["check-log", str(under_act), "--strict", "--json"]) == 1
    bad_rep = json.loads(capsys.readouterr().out)
    assert bad_rep["healthy"] is False and bad_rep["policy_type"] == "act"
    assert len(bad_rep["issues"]) >= 2


def test_check_ckpt_contract_and_trap_warnings(capsys, tmp_path):
    # 空目录扫描应正常返回 0
    empty_runs = tmp_path / "empty_runs"
    empty_runs.mkdir()
    assert train_cli.main(["check-ckpt", str(empty_runs)]) == 0
    capsys.readouterr()

    good = _make_v2_checkpoint(tmp_path / "runs" / "slim_ok" / "checkpoints" / "015000" / "pretrained_model")
    assert train_cli.main(["check-ckpt", str(good), "--strict", "--json"]) == 0
    good_rep = json.loads(capsys.readouterr().out)
    assert good_rep["valid_count"] == good_rep["valid_v2_count"] == 1 and good_rep["warning_count"] == 0
    assert good_rep["checkpoints"][0]["contract"] == "wormlab.lerobot_export/2" and good_rep["checkpoints"][0]["contract_ok"] is True

    # 现行 /3 契约：44 维状态、8 维动作、不带深度画面
    current = _make_v2_checkpoint(
        tmp_path / "runs" / "slim_v3" / "checkpoints" / "015000" / "pretrained_model",
        state_dim=44, action_dim=8, include_depth=False, state_std=[1e-4] * 32 + [.5] * 12,
    )
    assert train_cli.main(["check-ckpt", str(current), "--strict", "--json"]) == 0
    now_rep = json.loads(capsys.readouterr().out)
    assert now_rep["valid_count"] == 1 and now_rep["checkpoints"][0]["contract"] == "wormlab.lerobot_export/3" and now_rep["warning_count"] == 0

    # 只在一种重力、固定基座上训练：重力与基座三个量恒定，核验给出警示
    one_gravity = _make_v2_checkpoint(
        tmp_path / "runs" / "one_g" / "checkpoints" / "015000" / "pretrained_model",
        state_dim=44, action_dim=8, include_depth=False, state_std=[1e-4] * 32 + [.3, .3, 0., 0.] + [.5] * 8,
    )
    assert train_cli.main(["check-ckpt", str(one_gravity), "--json"]) == 0
    flat_rep = json.loads(capsys.readouterr().out)["checkpoints"][0]
    assert flat_rep["valid"] and len(flat_rep["warnings"]) == 1 and "gravity_z_local、host_mass_tier" in flat_rep["warnings"][0] and "lag_x" not in flat_rep["warnings"][0]

    # 形状不属于任何契约：44 维状态却带深度画面
    mixed = _make_v2_checkpoint(tmp_path / "runs" / "mixed" / "checkpoints" / "001000" / "pretrained_model", state_dim=44, action_dim=8)
    assert train_cli.main(["check-ckpt", str(mixed), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["checkpoints"][0]["contract"] is None

    # 未瘦身 279M + drop_n_last_frames=7 陷阱应被捕获并在 --strict 下返回 1
    trapped = _make_v2_checkpoint(
        tmp_path / "runs" / "fat_diff" / "checkpoints" / "005000" / "pretrained_model",
        down_dims=[512, 1024, 2048],
        drop_n_last_frames=7,
    )
    assert train_cli.main(["check-ckpt", str(trapped), "--strict", "--json"]) == 1
    trap_rep = json.loads(capsys.readouterr().out)
    warns = " ".join(trap_rep["checkpoints"][0]["warnings"])
    assert "down_dims" in warns and "drop_n_last_frames" in warns

    # 流匹配 DiT 的 LeRobot 默认值：末 7 帧不作训练起点、一次开环 24 步
    ditflow = _make_v2_checkpoint(
        tmp_path / "runs" / "ditflow" / "checkpoints" / "010000" / "pretrained_model",
        policy_type="multi_task_dit", state_dim=44, action_dim=8, include_depth=False,
        extra={"drop_n_last_frames": 7, "n_action_steps": 24, "n_obs_steps": 2},
    )
    assert train_cli.main(["check-ckpt", str(ditflow), "--json"]) == 0
    dit_rep = json.loads(capsys.readouterr().out)["checkpoints"][0]
    assert dit_rep["contract"] == "wormlab.lerobot_export/3" and dit_rep["drop_n_last_frames"] == 7
    assert "drop_n_last_frames=7" in " ".join(dit_rep["warnings"]) and "--steps" in " ".join(dit_rep["warnings"])

    # 从 xvla-base 微调：特征名和尺寸沿用底模，画面经 rename_map 改名、由模型自己缩放，状态截到 max_state_dim
    xvla = tmp_path / "runs" / "xvla" / "checkpoints" / "030000" / "pretrained_model"
    _make_v2_checkpoint(xvla, policy_type="xvla", action_dim=8, include_depth=False, extra={
        "input_features": {
            "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
            "observation.images.image2": {"type": "VISUAL", "shape": [3, 256, 256]},
            "observation.state": {"type": "STATE", "shape": [8]},
        },
        "max_state_dim": 20, "resize_imgs_with_padding": [224, 224], "n_action_steps": 30,
    })
    (xvla / "policy_preprocessor.json").write_text(json.dumps({"steps": [{"registry_name": "rename_observations_processor", "config": {
        "rename_map": {"observation.images.active_end": "observation.images.image"}}}]}), encoding="utf-8")
    assert train_cli.main(["check-ckpt", str(xvla), "--json"]) == 0
    xvla_rep = json.loads(capsys.readouterr().out)["checkpoints"][0]
    xvla_warns = " ".join(xvla_rep["warnings"])
    assert xvla_rep["contract"] == "wormlab.lerobot_export/3"
    assert "前 20 维" in xvla_warns and "hist2_lag_x" in xvla_warns and "tag_confidence" in xvla_warns and "hist1_lag_rz" not in xvla_warns
    # 没有改名表时，模型输入里找不到我们的画面，不属于任何契约
    (xvla / "policy_preprocessor.json").write_text("{}", encoding="utf-8")
    assert train_cli.main(["check-ckpt", str(xvla), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["checkpoints"][0]["contract"] is None

    # 旧版 v1 16 维无深度检查点不兼容 export/2 契约
    legacy = _make_v2_checkpoint(
        tmp_path / "runs" / "legacy_v1" / "checkpoints" / "030000" / "pretrained_model",
        policy_type="act",
        state_dim=16,
        include_depth=False,
    )
    assert train_cli.main(["check-ckpt", str(legacy), "--json"]) == 1
    leg_rep = json.loads(capsys.readouterr().out)
    assert leg_rep["checkpoints"][0]["contract_ok"] is False and leg_rep["checkpoints"][0]["contract"] is None and leg_rep["valid_count"] == 0


def test_serve_cli_validation_and_tools_shims_compatibility():
    from tools import lerobot_policy_server, policy_server
    from wormlab.policy import Policy, serve

    # 参数互斥与必填校验
    assert train_cli.main(["serve"]) == 2
    assert train_cli.main(["serve", "some_ckpt", "--policy", "servo"]) == 2

    # 符号重导出完整性核验
    assert issubclass(lerobot_policy_server.Trained, Policy)
    assert callable(lerobot_policy_server.main) and callable(lerobot_policy_server.build_parser)
    assert callable(policy_server.main) and callable(policy_server.build_parser)
    assert policy_server.serve is serve

    # 两个旧脚本 --help 必须以退出码 0 快速返回
    for script in ("tools/lerobot_policy_server.py", "tools/policy_server.py"):
        done = subprocess.run([sys.executable, str(ROOT / script), "--help"], capture_output=True, text=True, timeout=15)
        assert done.returncode == 0, done.stderr

    # 验证内置脚本服务在当前仿真环境下 HTTP /info 正常响应
    if "servo" in policy_server.LOCAL:
        srv = policy_server.serve(policy_server.LOCAL["servo"](), "127.0.0.1", 0)
        try:
            with urllib.request.urlopen(srv.address + "/info", timeout=3) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            assert info["schema"] == "wormlab.policy/3" and info["policy"] == "servo"
        finally:
            srv.shutdown()
            srv.server_close()


def test_generated_flags_parse_cleanly_in_lerobot_draccus():
    train_py = find_venv_python(train=True)
    if not train_py.is_file():
        pytest.skip("训练环境 .venv-train 不存在")
    probe = subprocess.run([str(train_py), "-c", "import draccus, lerobot"], capture_output=True)
    if probe.returncode != 0:
        pytest.skip("当前解释器未安装 lerobot")

    payload = {}
    for preset in ("diffusion_slim", "act", "smolvla"):
        sc = train_cli.compute_scaling(preset=preset, total_frames=14000, batch_size=64, device="mps")
        cmd = train_cli.build_lerobot_train_command(
            preset=preset,
            dataset_root="outputs/lerobot/funnel-2.1/train",
            repo_id="wormlab/funnel-2.1-train",
            output_dir=f"outputs/train/check_{preset}",
            scaling=sc,
            train_py=train_py,
        )
        # 去掉可变的启动器前缀（lerobot-train 或 python -m lerobot.scripts.lerobot_train）
        flags = [tok for tok in cmd if tok.startswith("--")]
        payload[preset] = flags

    script = (
        "import json, sys, draccus, lerobot.scripts.lerobot_train\n"
        "from lerobot.configs.train import TrainPipelineConfig\n"
        "cases = json.loads(sys.argv[1])\n"
        "for name, flags in cases.items():\n"
        "    cfg = draccus.parse(config_class=TrainPipelineConfig, args=flags)\n"
        "    assert cfg.batch_size == 64, (name, cfg.batch_size)\n"
        "print('ALL_OK')\n"
    )
    res = subprocess.run([str(train_py), "-c", script, json.dumps(payload)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0 and "ALL_OK" in res.stdout, res.stderr[-1500:]


def test_flatten_extra_args_windows_backslashes_and_win32_shell_preview():
    win_flag = r"--config_path=C:\runs\config.json"
    assert train_cli._flatten_extra_args([win_flag], posix=False) == [win_flag]
    assert train_cli._flatten_extra_args([win_flag]) == [win_flag]
    quoted_win = r'--dataset.root="C:\My Runs\funnel\train" --steps=1200'
    assert train_cli._flatten_extra_args([quoted_win], posix=False) == [
        r"--dataset.root=C:\My Runs\funnel\train",
        "--steps=1200",
    ]
    assert train_cli._flatten_extra_args([r"--note=hello\ world"], posix=True) == ["--note=hello world"]

    sample_cmd = [r"C:\wormlab\.venv-train\Scripts\lerobot-train.exe", r"--dataset.root=C:\My Runs\train"]
    win_preview = train_cli._format_shell_preview(sample_cmd, platform_name="win32")
    posix_cmd = ["/usr/bin/python", "--dataset.root=/tmp/my runs"]
    posix_preview = train_cli._format_shell_preview(posix_cmd, platform_name="linux")
    assert win_preview == subprocess.list2cmdline(sample_cmd)
    assert "'--dataset.root=/tmp/my runs'" in posix_preview


def test_reexec_python_posix_execve_and_win32_keyboard_interrupt(monkeypatch, tmp_path):
    from wormlab.cli import _train_server

    fake_py = tmp_path / "python"
    fake_py.write_text("", encoding="utf-8")
    captured: dict = {}

    def fake_execve(path, argv, env):
        captured["path"] = path
        captured["argv"] = argv
        captured["env"] = env
        raise SystemExit(0)

    monkeypatch.setattr(_train_server.sys, "platform", "darwin")
    monkeypatch.setattr(_train_server.os, "execve", fake_execve)
    with pytest.raises(SystemExit) as exc_posix:
        _train_server._reexec_python(fake_py, [str(fake_py), "-m", "wormlab.cli", "train", "serve"], {"K": "V"})
    assert exc_posix.value.code == 0
    assert captured["path"] == str(fake_py)
    assert captured["argv"][0] == str(fake_py)

    def raise_kb_interrupt(*_a, **_kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(_train_server.sys, "platform", "win32")
    monkeypatch.setattr(_train_server.subprocess, "run", raise_kb_interrupt)
    with pytest.raises(SystemExit) as exc_win:
        _train_server._reexec_python(fake_py, [str(fake_py), "-m", "wormlab.cli"], {"K": "V"})
    assert exc_win.value.code == 130


def test_policy_server_shims_cold_start_and_zero_scipy_import():
    for script in ("tools/policy_server.py", "tools/lerobot_policy_server.py"):
        code = (
            "import runpy, sys\n"
            f"sys.argv = [{str(ROOT / script)!r}, '--help']\n"
            "try:\n"
            f"    runpy.run_path({str(ROOT / script)!r}, run_name='__main__')\n"
            "except SystemExit as e:\n"
            "    assert e.code == 0, e.code\n"
            "banned = {'scipy', 'numpy', 'PIL', 'torch', 'lerobot', 'mujoco'} & set(sys.modules)\n"
            "assert not banned, f'Unexpected heavy modules loaded on --help: {banned}'\n"
        )
        res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=10)
        assert res.returncode == 0, (script, res.stderr)


def test_asterworm_catalog_and_pi05_log_detection(tmp_path):
    assert train_cli.MODEL_BRAND == "AsterWorm"
    cat = train_cli.load_asterworm_catalog()
    assert cat["brand"] == "AsterWorm"
    assert cat["release_version"] == "0.0.3"
    model_ids = [m["model_id"] for m in cat["models"]]
    assert model_ids == ["AsterWorm-Fast-52M", "AsterWorm-Slim-41M", "AsterWorm-VLA-450M", "AsterWorm-Pro-3B"]
    assert train_cli.PRESETS["diffusion_slim"]["asterworm_id"] == "AsterWorm-Slim-41M"
    assert train_cli.PRESETS["act"]["asterworm_id"] == "AsterWorm-Fast-52M"
    assert train_cli.PRESETS["smolvla"]["asterworm_id"] == "AsterWorm-VLA-450M"

    pi_log = tmp_path / "pi05.log"
    pi_log.write_text(
        "\n".join(
            [
                "INFO 2026-11-27 15:49:22 ot_train.py:565 {'policy': {'type': 'pi05'}}",
                "INFO 2026-11-27 15:49:22 ot_train.py:799 num_learnable_params=1352704 (1M)",
                "Training:   2%|▏ | 100/4000 [03:38<2:16:32, 2.10s/step]INFO step:100 epch:0.02 loss:0.363 grdn:0.198 lr:2.6e-05 step_s:2.186",
                "Training: 100%|██| 4000/4000 [2:18:37<00:00, 2.07s/step]INFO step:4K epch:0.65 loss:0.075 grdn:0.283 lr:2.5e-06 step_s:2.088",
            ]
        ),
        encoding="utf-8",
    )
    rep = train_cli.analyze_training_log(pi_log)
    assert rep["policy_type"] == "pi05"
    assert rep["healthy"] is True
    assert rep["final_loss"] == pytest.approx(0.075)
