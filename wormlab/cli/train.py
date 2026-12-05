"""WormLab ``train`` 领域命令行模块：ACT / Diffusion 策略训练、健康度诊断、检查点核验与推理服务。

严格遵循双环境零顶层重型导入铁律：模块顶层仅导入标准库与 ``wormlab.cli`` 公共轻量工具，
不导入 ``mujoco``、``PySide6``、``torch``、``lerobot``，保证在 ``.venv`` 与 ``.venv-train``
双环境下毫秒级响应 ``--help``、``presets``、``run --dry-run``、``check-log`` 与 ``check-ckpt``。
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any

from wormlab.cli import ROOT, ensure_train_python, find_venv_python
from wormlab.i18n import N_, tr

DOMAIN = "train"
SUMMARY = N_("AsterWorm 策略模型训练、检查点校验与策略推理服务")
MODEL_BRAND = "AsterWorm"
MODEL_CATALOG_PATH = ROOT / "config" / "models" / "asterworm_s1.json"

#: Gravity, the host and the tag reading are of the order of one. One of them that hardly varied in training is divided by next
#: to nothing when the model is run where it does vary. (Lags and wrenches are small by nature and are not judged by this.)
STATE_STD_FLOOR = 1e-3
#: Policies whose LeRobot config holds back the last frames of each episode as training starts (``drop_n_last_frames``).
DROPS_LAST_FRAMES = ("diffusion", "multi_task_dit")
#: More actions per query than this and a model runs open loop for long enough to be worth a word (Slim and Fast are evaluated with fewer).
OPEN_LOOP_STEPS = 8
SETTING_FROM = 32

BASE_BATCH_SIZE = 16
BASE_LR = 1.0e-4
BASE_WARMUP_STEPS = 500
DEFAULT_DRY_FRAMES = 14000

PRESETS: dict[str, dict[str, Any]] = {
    "diffusion_slim": {
        "name": "diffusion_slim",
        "asterworm_id": "AsterWorm-Slim-41M",
        "title": "AsterWorm-Slim-41M（瘦身版 Diffusion Policy，41.01M 高精主力）",
        "policy_type": "diffusion",
        "parameters_million": 41.01,
        "summary": "采用 [128,256,512] 时序 UNet 瘦身通道、DDIM 10 步采样与 drop_n_last_frames=0 锁紧帧保护",
        "policy_flags": [
            "--policy.type=diffusion",
            "--policy.down_dims=[128,256,512]",
            "--policy.drop_n_last_frames=0",
            "--policy.horizon=16",
            "--policy.n_obs_steps=2",
            "--policy.n_action_steps=8",
            "--policy.crop_shape=null",
            "--policy.noise_scheduler_type=DDIM",
            "--policy.num_inference_steps=10",
            "--policy.push_to_hub=false",
        ],
        "pipeline_flags": [
            "--trackio.enable=false",
            "--env_eval_freq=0",
        ],
        "supports_policy_warmup": True,
        "supports_policy_decay": False,
        "compile_flag": "--policy.compile_model",
    },
    "act": {
        "name": "act",
        "asterworm_id": "AsterWorm-Fast-52M",
        "title": "AsterWorm-Fast-52M（ACT v2，51.6M 超低延迟基线）",
        "policy_type": "act",
        # ACT 自身的默认学习率是 1e-5，比扩散策略低一个量级；0.0.3 在批大小 128 下用的是 2.8e-5。
        "base_lr": 1.0e-5,
        "parameters_million": 51.6,
        "summary": "单次前向生成 16 步动作块、执行前 8 步，适合 266 TOPS 星载高频闭环与快速收敛验证",
        "policy_flags": [
            "--policy.type=act",
            "--policy.chunk_size=16",
            "--policy.n_action_steps=8",
            "--policy.push_to_hub=false",
        ],
        "pipeline_flags": [
            "--trackio.enable=false",
            "--env_eval_freq=0",
        ],
        "supports_policy_warmup": False,
        "supports_policy_decay": False,
        "compile_flag": "--accelerator.compile.enabled",
    },
    "smolvla": {
        "name": "smolvla",
        "asterworm_id": "AsterWorm-VLA-450M",
        "title": "AsterWorm-VLA-450M（SmolVLA，450M 多表面跨端旗舰）",
        "policy_type": "smolvla",
        "parameters_million": 450.0,
        "summary": "融合语言指令与双路视觉力觉特征，面向多表面跨端对接与多接触技能微调（推荐 4090 / WSL2 CUDA）",
        "policy_flags": [
            "--policy.type=smolvla",
            "--policy.chunk_size=16",
            "--policy.n_action_steps=8",
            "--policy.push_to_hub=false",
        ],
        "pipeline_flags": [
            "--trackio.enable=false",
            "--env_eval_freq=0",
        ],
        "supports_policy_warmup": True,
        "supports_policy_decay": True,
        "compile_flag": "--policy.compile_model",
    },
}


def load_asterworm_catalog(catalog_path: Path | None = None) -> dict[str, Any]:
    """读取仓库沉淀的 ``AsterWorm`` 模型系列规格清单。"""
    target = Path(catalog_path) if catalog_path is not None else MODEL_CATALOG_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    if data.get("schema") != "wormlab.model_catalog/1" or data.get("brand") != MODEL_BRAND:
        raise ValueError(f"无效的 AsterWorm 模型规格清单：{target}")
    return data


def resolve_device(device: str = "auto") -> str:
    """在不导入 ``torch`` 的前提下快速判定目标计算设备。"""
    choice = (device or "auto").strip().lower()
    if choice in ("cuda", "mps", "cpu"):
        return choice
    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return "mps"
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return "cpu"
    if shutil.which("nvidia-smi") or Path("/dev/nvidia0").exists():
        return "cuda"
    return "cpu"


def default_batch_size_for_device(resolved_device: str) -> int:
    if resolved_device == "cuda":
        return 128
    if resolved_device == "mps":
        return 64
    return 16


def default_num_workers_for_device(resolved_device: str) -> int:
    if resolved_device == "cuda":
        return 2 if sys.platform == "win32" else 6
    if resolved_device == "mps":
        return 4
    return 0


def default_epochs_for_batch_size(batch_size: int) -> float:
    if batch_size <= 64:
        return 28.0
    if batch_size <= 128:
        return 30.0
    return 32.0


def find_lerobot_train_bin(train_py: Path | None = None) -> Path:
    """定位 ``.venv-train`` 中的 ``lerobot-train`` 可执行文件路径。"""
    py_path = train_py or find_venv_python(train=True)
    exe_name = "lerobot-train.exe" if sys.platform == "win32" else "lerobot-train"
    return py_path.parent / exe_name


def inspect_dataset_root(dataset_root: str | Path | None) -> dict[str, Any]:
    """解析本地 LeRobot 数据集目录并读取 ``meta/info.json`` 中的 ``total_frames``。"""
    if not dataset_root:
        return {"root": None, "resolved_path": None, "exists": False, "total_frames": None, "episodes": None, "repo_id": None}
    raw = Path(dataset_root)
    cand = raw if raw.is_absolute() or raw.exists() else (ROOT / raw)
    info_file = cand / "meta" / "info.json"
    if not info_file.is_file() and (cand / "train" / "meta" / "info.json").is_file():
        cand = cand / "train"
        info_file = cand / "meta" / "info.json"
    rel_display = str(cand.relative_to(ROOT)) if cand.is_absolute() and cand.is_relative_to(ROOT) else str(cand)
    if not info_file.is_file():
        return {
            "root": rel_display,
            "resolved_path": str(cand),
            "exists": False,
            "total_frames": None,
            "episodes": None,
            "repo_id": _derive_repo_id(cand),
        }
    try:
        info = json.loads(info_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}
    repo_id = _derive_repo_id(cand)
    wormlab_meta = cand / "meta" / "wormlab.json"
    if wormlab_meta.is_file():
        try:
            wm = json.loads(wormlab_meta.read_text(encoding="utf-8"))
            ds = wm.get("dataset") or {}
            part = wm.get("part") or cand.name
            if ds.get("name") and ds.get("version"):
                repo_id = f"wormlab/{ds['name']}-{ds['version']}-{part}"
        except (OSError, ValueError):
            pass
    return {
        "root": rel_display,
        "resolved_path": str(cand),
        "exists": True,
        "total_frames": int(info["total_frames"]) if "total_frames" in info else None,
        "episodes": int(info["total_episodes"]) if "total_episodes" in info else None,
        "fps": info.get("fps"),
        "repo_id": repo_id,
    }


def _derive_repo_id(cand: Path) -> str:
    if cand.name in ("train", "val", "test") and cand.parent.name:
        return f"wormlab/{cand.parent.name}-{cand.name}"
    return f"wormlab/{cand.name or 'dataset'}"


def compute_scaling(
    *,
    preset: str = "diffusion_slim",
    total_frames: int = DEFAULT_DRY_FRAMES,
    batch_size: int | None = None,
    device: str = "auto",
    epochs: float | None = None,
    steps: int | None = None,
    lr: float | None = None,
    warmup_steps: int | None = None,
    num_workers: int | None = None,
    use_amp: bool = True,
    compile_model: bool | None = None,
) -> dict[str, Any]:
    """按 ``docs/训练规模化规划.md`` 4.2 节四参数联动法则计算推荐超参。"""
    if preset not in PRESETS:
        raise ValueError(f"未知训练预设：{preset}（可选：{', '.join(PRESETS)}）")
    spec = PRESETS[preset]
    resolved_device = resolve_device(device)
    bs = int(batch_size) if batch_size is not None else default_batch_size_for_device(resolved_device)
    if bs <= 0:
        raise ValueError("batch_size 必须为正整数")
    frames = int(total_frames)
    if frames <= 0:
        raise ValueError("total_frames 必须为正整数")

    target_epochs = float(epochs) if epochs is not None else default_epochs_for_batch_size(bs)
    if target_epochs <= 0:
        raise ValueError("epochs 必须大于 0")

    scale_k = bs / float(BASE_BATCH_SIZE)
    base_lr = float(spec.get("base_lr", BASE_LR))
    scaled_lr = float(lr) if lr is not None else round(base_lr * math.sqrt(scale_k), 8)
    computed_steps = int(steps) if steps is not None else max(100, round(target_epochs * frames / bs))
    effective_epochs = round(computed_steps * bs / frames, 2)

    raw_warmup = (
        max(200, round(BASE_WARMUP_STEPS / math.sqrt(scale_k)))
        if scale_k >= 1.0
        else round(BASE_WARMUP_STEPS / math.sqrt(max(scale_k, 0.25)))
    )
    computed_warmup = (
        int(warmup_steps)
        if warmup_steps is not None
        else min(raw_warmup, max(50, computed_steps // 2))
    )
    workers = int(num_workers) if num_workers is not None else default_num_workers_for_device(resolved_device)
    auto_compile = resolved_device == "cuda" and sys.platform.startswith("linux")
    resolved_compile = auto_compile if compile_model is None else bool(compile_model)

    return {
        "preset": preset,
        "policy_type": spec["policy_type"],
        "parameters_million": spec["parameters_million"],
        "device": resolved_device,
        "total_frames": frames,
        "base_batch_size": BASE_BATCH_SIZE,
        "batch_size": bs,
        "scale_factor_k": round(scale_k, 4),
        "base_lr": base_lr,
        "optimizer_lr": scaled_lr,
        "target_epochs": target_epochs,
        "effective_epochs": effective_epochs,
        "steps": computed_steps,
        "scheduler_warmup_steps": computed_warmup,
        "scheduler_warmup_flag": "--policy.scheduler_warmup_steps" if spec["supports_policy_warmup"] else None,
        "num_workers": workers,
        "use_amp": bool(use_amp),
        "compile_model": resolved_compile,
        "compile_flag": spec["compile_flag"],
    }


def _merge_flag_list(base_flags: list[str], extra_flags: list[str]) -> list[str]:
    """合并 ``--key=value`` 形式的参数列表，后续同名 ``--key`` 覆盖前值以防 draccus 重复参数冲突。"""
    merged = list(base_flags)
    index_by_key: dict[str, int] = {}
    for idx, token in enumerate(merged):
        if token.startswith("--") and "=" in token:
            index_by_key[token.split("=", 1)[0]] = idx

    i = 0
    while i < len(extra_flags):
        tok = extra_flags[i]
        if tok.startswith("--") and "=" in tok:
            key = tok.split("=", 1)[0]
            if key in index_by_key:
                merged[index_by_key[key]] = tok
            else:
                index_by_key[key] = len(merged)
                merged.append(tok)
            i += 1
        elif tok.startswith("--") and i + 1 < len(extra_flags) and not extra_flags[i + 1].startswith("--"):
            combined = f"{tok}={extra_flags[i + 1]}"
            if tok in index_by_key:
                merged[index_by_key[tok]] = combined
            else:
                index_by_key[tok] = len(merged)
                merged.append(combined)
            i += 2
        else:
            merged.append(tok)
            i += 1
    return merged


def build_lerobot_train_command(
    *,
    preset: str,
    dataset_root: str,
    repo_id: str,
    output_dir: str,
    scaling: dict[str, Any],
    save_freq: int = 5000,
    log_freq: int = 200,
    seed: int | None = None,
    resume: bool = False,
    extra_args: list[str] | None = None,
    train_py: Path | None = None,
) -> list[str]:
    """生成可直接传给 ``subprocess`` 的 ``lerobot-train`` 命令参数列表（无 shell 通配风险）。"""
    spec = PRESETS[preset]
    py_path = train_py or find_venv_python(train=True)
    lerobot_bin = find_lerobot_train_bin(py_path)
    launcher = [str(lerobot_bin)] if lerobot_bin.is_file() else [str(py_path), "-m", "lerobot.scripts.lerobot_train"]

    flags: list[str] = [
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={dataset_root}",
        *spec["policy_flags"],
        f"--policy.device={scaling['device']}",
        f"--policy.use_amp={'true' if scaling['use_amp'] else 'false'}",
        f"--policy.optimizer_lr={scaling['optimizer_lr']}",
    ]
    if spec["policy_type"] == "act":
        # ACT keeps a learning rate of its own for the image backbone. Left at its default it would stay behind when
        # the batch is scaled up, and a run would no longer be the one this preset names.
        flags.append(f"--policy.optimizer_lr_backbone={scaling['optimizer_lr']}")
    if spec["supports_policy_warmup"]:
        flags.append(f"--policy.scheduler_warmup_steps={scaling['scheduler_warmup_steps']}")
    if spec["supports_policy_decay"]:
        flags.append(f"--policy.scheduler_decay_steps={scaling['steps']}")
    if scaling["compile_model"]:
        flags.append(f"{spec['compile_flag']}=true")
    elif spec["compile_flag"] == "--policy.compile_model":
        flags.append("--policy.compile_model=false")

    flags.extend(
        [
            f"--steps={scaling['steps']}",
            f"--batch_size={scaling['batch_size']}",
            f"--num_workers={scaling['num_workers']}",
            "--save_checkpoint=true",
            f"--save_freq={int(save_freq)}",
            f"--log_freq={int(log_freq)}",
            *spec["pipeline_flags"],
            f"--output_dir={output_dir}",
        ]
    )
    if seed is not None:
        flags.append(f"--seed={int(seed)}")
    if resume:
        flags.append("--resume=true")
        cfg_candidate = (ROOT / output_dir / "checkpoints" / "last" / "pretrained_model" / "train_config.json")
        if cfg_candidate.is_file():
            flags.append(f"--config_path={cfg_candidate}")

    if extra_args:
        flags = _merge_flag_list(flags, extra_args)
    return [*launcher, *flags]


# ---------------------------------------------------------------------------
# 训练日志解析与健康诊断（check-log）
# ---------------------------------------------------------------------------

_TQDM_STEP_RE = re.compile(r"\|\s*(\d+)\s*/\s*(\d+)\s*\[")
_TQDM_RATE_RE = re.compile(r"([0-9.]+)\s*step/s")
_STEP_LINE_RE = re.compile(r"(?<![A-Za-z0-9_])step:([0-9.]+)([KMBkmb]?)\b")
_KV_FLOAT_RE = {
    "epoch": re.compile(r"(?<![A-Za-z0-9_])epch:([0-9.eE+-]+|nan|inf|-inf)", re.IGNORECASE),
    "loss": re.compile(r"(?<![A-Za-z0-9_])loss:([0-9.eE+-]+|nan|inf|-inf)", re.IGNORECASE),
    "grad_norm": re.compile(r"(?<![A-Za-z0-9_])grdn:([0-9.eE+-]+|nan|inf|-inf)", re.IGNORECASE),
    "lr": re.compile(r"(?<![A-Za-z0-9_])lr:([0-9.eE+-]+|nan|inf|-inf)", re.IGNORECASE),
    "step_s": re.compile(r"(?<![A-Za-z0-9_])step_s:([0-9.eE+-]+)", re.IGNORECASE),
    "updt_s": re.compile(r"(?<![A-Za-z0-9_])updt_s:([0-9.eE+-]+)", re.IGNORECASE),
    "data_s": re.compile(r"(?<![A-Za-z0-9_])data_s:([0-9.eE+-]+)", re.IGNORECASE),
    "samples_per_s": re.compile(r"(?<![A-Za-z0-9_])smp/s:([0-9.eE+-]+)", re.IGNORECASE),
    "l1_loss": re.compile(r"(?<![A-Za-z0-9_])l1_loss:([0-9.eE+-]+|nan|inf|-inf)", re.IGNORECASE),
    "kld_loss": re.compile(r"(?<![A-Za-z0-9_])kld_loss:([0-9.eE+-]+|nan|inf|-inf)", re.IGNORECASE),
}
_SUFFIX_SCALE = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}


def _parse_scaled_int(num_str: str, suffix: str) -> int:
    return int(round(float(num_str) * _SUFFIX_SCALE.get(suffix.lower(), 1)))


def analyze_training_log(log_path: str | Path, *, policy_type: str = "auto", tail: int = 8) -> dict[str, Any]:
    """解析 LeRobot 训练日志并按 ``docs/模型训练与评测指南.md`` 5.4 节输出健康诊断字典。"""
    path = Path(log_path)
    if not path.is_absolute() and not path.is_file():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"训练日志文件不存在：{log_path}")

    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    output_dir_m = re.search(r"Output dir:\s*(\S+)", text)
    cfg_steps_m = re.search(r"cfg\.steps=(\d+)", text)
    frames_m = re.search(r"dataset\.num_frames=(\d+)", text)
    episodes_m = re.search(r"dataset\.num_episodes=(\d+)", text)
    eff_bs_m = re.search(r"Effective batch size:.*?=\s*(\d+)", text)
    params_m = re.search(r"num_learnable_params=(\d+)", text)
    ckpts_saved = [int(m) for m in re.findall(r"Checkpoint policy after step (\d+)", text)]
    completed = "End of training" in text

    records: list[dict[str, Any]] = []
    for raw_line in lines:
        # 同一行若因回车刷新叠加了多段 tqdm 输出，优先取最后一段包含 step: 的记录
        segments = [seg for seg in raw_line.split("\r") if "step:" in seg]
        if not segments:
            continue
        seg = segments[-1]
        step_m = _STEP_LINE_RE.search(seg)
        if not step_m:
            continue
        tqdm_m = _TQDM_STEP_RE.search(seg[: step_m.start()])
        step_val = int(tqdm_m.group(1)) if tqdm_m else _parse_scaled_int(step_m.group(1), step_m.group(2))

        entry: dict[str, Any] = {"step": step_val}
        for field, pattern in _KV_FLOAT_RE.items():
            found = pattern.search(seg)
            if found:
                entry[field] = float(found.group(1))
        if "step_s" not in entry:
            rate_m = _TQDM_RATE_RE.search(seg)
            if rate_m and float(rate_m.group(1)) > 0:
                entry["step_s"] = round(1.0 / float(rate_m.group(1)), 4)
        if "loss" in entry or "l1_loss" in entry:
            records.append(entry)

    detected_type = (policy_type or "auto").lower()
    if detected_type == "auto":
        if any("l1_loss" in r or "kld_loss" in r for r in records) or "'type': 'act'" in text:
            detected_type = "act"
        elif "'type': 'smolvla'" in text or "smolvla" in text.lower():
            detected_type = "smolvla"
        elif "'type': 'pi05'" in text or "pi05" in text.lower():
            detected_type = "pi05"
        elif "'type': 'diffusion'" in text or "diffusion" in text.lower():
            detected_type = "diffusion"
        else:
            detected_type = "unknown"

    issues: list[str] = []
    notes: list[str] = []
    if not records:
        return {
            "schema": "wormlab.train_log_report/1",
            "log_file": str(path),
            "policy_type": detected_type,
            "healthy": False,
            "status": "no_metrics",
            "records_count": 0,
            "issues": ["日志中未解析到任何训练步指标（step / loss）"],
            "notes": [],
        }

    first = records[0]
    last = records[-1]
    window = records[-min(5, len(records)) :]

    has_nonfinite = any(
        not math.isfinite(r.get(k, 0.0))
        for r in records
        for k in ("loss", "grad_norm", "l1_loss", "kld_loss")
        if k in r
    )
    if has_nonfinite:
        issues.append("检测到 NaN 或 Inf 指标，训练已发散")

    max_step = int(last["step"])
    mean_step_s = (
        round(sum(r["step_s"] for r in records if "step_s" in r) / max(1, sum(1 for r in records if "step_s" in r)), 4)
        if any("step_s" in r for r in records)
        else None
    )
    learnable_params = int(params_m.group(1)) if params_m else None

    if detected_type == "act":
        final_l1 = last.get("l1_loss", last.get("loss"))
        trailing_l1 = sum(r.get("l1_loss", r.get("loss", 0.0)) for r in window) / len(window)
        final_kld = last.get("kld_loss")
        if max_step < 3000:
            issues.append(f"当前步数 {max_step} < 3000：ACT 步数不足易导致锁紧维 clamp_free_end 置信度低于 0.5（到位不锁紧）")
        if final_l1 is not None and min(final_l1, trailing_l1) > 0.08:
            issues.append(f"ACT 末段 l1_loss={final_l1:.4f} > 0.08（健康目标 <= 0.04~0.08）")
        elif final_l1 is not None:
            notes.append(f"ACT l1_loss 已收敛至 {final_l1:.4f}（<= 0.08）")
        if final_kld is not None and final_kld > 0.15:
            notes.append(f"ACT kld_loss={final_kld:.4f} 偏高（常规稳定区间 0.01~0.05）")
    elif detected_type == "diffusion":
        final_loss = last.get("loss")
        trailing_loss = sum(r.get("loss", 0.0) for r in window) / len(window)
        final_grdn = last.get("grad_norm")
        final_epoch = last.get("epoch")
        if learnable_params is not None and learnable_params > 100_000_000:
            issues.append(
                f"可学习参数量高达 {learnable_params / 1e6:.1f}M（疑似未指定 --policy.down_dims=[128,256,512] 41M 瘦身配置）"
            )
        if final_loss is not None and min(final_loss, trailing_loss) > 0.02:
            issues.append(f"Diffusion 去噪损失 loss={final_loss:.4f} > 0.02（健康收敛目标 <= 0.015~0.02）")
        elif final_loss is not None:
            notes.append(f"Diffusion 去噪损失已收敛至 {final_loss:.4f}（<= 0.02）")
        if final_grdn is not None and final_grdn > 1.5:
            issues.append(f"末尾梯度范数 grad_norm={final_grdn:.3f} 偏大（健康收敛区间 0.2~0.5）")
        if final_epoch is not None and final_epoch < 15.0:
            notes.append(f"当前训练轮次 {final_epoch:.2f} Epoch 偏低（规模化指南建议 28~50 Epoch 以保障毫米级收敛）")
    else:
        if "loss" in first and "loss" in last and last["loss"] >= first["loss"] and len(records) >= 3:
            issues.append(f"损失未显著下降（初始 {first['loss']:.4f} -> 末尾 {last['loss']:.4f}）")

    if cfg_steps_m and not completed and max_step < int(cfg_steps_m.group(1)):
        notes.append(f"训练尚未打印 End of training（进度 {max_step}/{int(cfg_steps_m.group(1))} 步）")

    healthy = len(issues) == 0
    return {
        "schema": "wormlab.train_log_report/1",
        "log_file": str(path),
        "output_dir": output_dir_m.group(1) if output_dir_m else None,
        "policy_type": detected_type,
        "healthy": healthy,
        "status": "healthy" if healthy else "warning",
        "completed": completed,
        "configured_steps": int(cfg_steps_m.group(1)) if cfg_steps_m else None,
        "dataset_frames": int(frames_m.group(1)) if frames_m else None,
        "dataset_episodes": int(episodes_m.group(1)) if episodes_m else None,
        "effective_batch_size": int(eff_bs_m.group(1)) if eff_bs_m else None,
        "learnable_params": learnable_params,
        "records_count": len(records),
        "first_step": first["step"],
        "last_step": max_step,
        "last_epoch": last.get("epoch"),
        "initial_loss": first.get("loss"),
        "final_loss": last.get("loss"),
        "final_l1_loss": last.get("l1_loss"),
        "final_kld_loss": last.get("kld_loss"),
        "final_grad_norm": last.get("grad_norm"),
        "final_lr": last.get("lr"),
        "mean_step_s": mean_step_s,
        "mean_steps_per_s": round(1.0 / mean_step_s, 2) if mean_step_s and mean_step_s > 0 else None,
        "checkpoints_saved": ckpts_saved,
        "issues": issues,
        "notes": notes,
        "curve_tail": records[-max(1, int(tail)) :],
    }


# ---------------------------------------------------------------------------
# 检查点扫描与契约兼容性核验（check-ckpt）
# ---------------------------------------------------------------------------


def _discover_checkpoint_dirs(target: Path, *, explicit: bool) -> list[Path]:
    """发现待核验的 ``pretrained_model`` 目录列表。"""
    if (target / "config.json").is_file() or (target / "model.safetensors").is_file() or target.name == "pretrained_model":
        return [target]
    if (target / "pretrained_model").is_dir():
        return [target / "pretrained_model"]
    if (target / "checkpoints").is_dir():
        found = []
        for cfg in sorted((target / "checkpoints").glob("*/pretrained_model/config.json")):
            step_dir = cfg.parent.parent
            if step_dir.is_symlink():
                continue
            found.append(cfg.parent)
        if found:
            return found
        if (target / "checkpoints" / "last" / "pretrained_model").is_dir():
            return [target / "checkpoints" / "last" / "pretrained_model"]

    found_all = []
    if target.is_dir():
        for cfg in sorted(target.glob("*/checkpoints/*/pretrained_model/config.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            if cfg.parent.parent.is_symlink():
                continue
            found_all.append(cfg.parent)
    is_single_ckpt = (
        target.is_file()
        or target.name == "pretrained_model"
        or target.parent.name == "checkpoints"
        or any((target / f).exists() for f in ("config.json", "model.safetensors", "train_config.json", "policy_preprocessor.json"))
    )
    if not found_all and explicit and target.exists() and is_single_ckpt:
        return [target]
    return found_all


def _flat_state_numbers(ckpt_dir: Path, names: list[str]) -> list[str]:
    """Names of the numbers of gravity, host and tag reading that the model's own normalizer holds a standard deviation near zero for. Read straight from the safetensors file: a JSON header, then the numbers."""
    import struct

    for held in sorted(Path(ckpt_dir).glob("policy_preprocessor*normalizer*.safetensors")):
        try:
            raw = held.read_bytes()
            (size,) = struct.unpack("<Q", raw[:8])
            entry = json.loads(raw[8 : 8 + size]).get("observation.state.std")
            if not entry or entry.get("dtype") != "F32" or entry.get("shape") != [len(names)]:
                continue
            start, end = entry["data_offsets"]
            spread = struct.unpack(f"<{len(names)}f", raw[8 + size + start : 8 + size + end])
        except (OSError, ValueError, struct.error):
            continue
        return [name for name, value in list(zip(names, spread))[SETTING_FROM:] if value < STATE_STD_FLOOR]
    return []


def inspect_checkpoint_dir(ckpt_dir: Path) -> dict[str, Any]:
    """核验单个 ``pretrained_model`` 检查点目录的文件完整性、策略参数陷阱与导出契约。"""
    cfg_file = ckpt_dir / "config.json"
    weights_file = ckpt_dir / "model.safetensors"
    pre_file = ckpt_dir / "policy_preprocessor.json"
    post_file = ckpt_dir / "policy_postprocessor.json"
    train_cfg_file = ckpt_dir / "train_config.json"

    step_dir = ckpt_dir.parent
    run_dir = step_dir.parent.parent if step_dir.parent.name == "checkpoints" else step_dir
    step_num = int(step_dir.name) if step_dir.name.isdigit() else None

    errors: list[str] = []
    warnings: list[str] = []

    if not cfg_file.is_file():
        errors.append("缺少 config.json")
        parsed: dict[str, Any] = {}
    else:
        try:
            parsed = json.loads(cfg_file.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                errors.append("config.json 顶层不是 JSON 对象")
                parsed = {}
        except (OSError, ValueError) as exc:
            errors.append(f"config.json 解析失败：{exc}")
            parsed = {}

    has_weights = weights_file.is_file() and weights_file.stat().st_size > 0
    weights_mb = round(weights_file.stat().st_size / (1024 * 1024), 2) if weights_file.is_file() else 0.0
    if not has_weights:
        errors.append("缺少有效权重文件 model.safetensors")

    policy_type = str(parsed.get("type", "unknown")) if parsed else "unknown"

    # 校验导出契约：现行 /3，或仍可推理的 /2
    from wormlab import exporting

    contract = None
    contract_errors: list[str] = []
    if isinstance(parsed.get("input_features"), dict) and isinstance(parsed.get("output_features"), dict):
        try:
            contract = exporting.checkpoint_contract(parsed, exporting.checkpoint_renames(ckpt_dir))
        except ValueError as mismatch:
            contract_errors.append(str(mismatch))
    elif parsed:
        warnings.append("config.json 未声明 input_features 或 output_features，需在推理加载时复核特征契约")
    if contract is not None:
        flat = _flat_state_numbers(ckpt_dir, exporting.STATE_NAMES[: contract.state])
        if flat:
            warnings.append(
                f"状态量 {'、'.join(flat)} 在训练集里几乎不变（标准差低于 {STATE_STD_FLOOR}）；模型用到这些量会变化的环境（另一种重力或朝向、浮动基座）前，须用含这些变化的数据重训"
            )

    errors.extend(contract_errors)

    # 排查已知训练超参陷阱
    if policy_type == "diffusion":
        down_dims = parsed.get("down_dims")
        if isinstance(down_dims, list) and (down_dims == [512, 1024, 2048] or max(down_dims, default=0) >= 1024):
            warnings.append(
                f"检测到未瘦身 UNet 通道 down_dims={down_dims}（约 279M 参数、推理延迟高），强烈建议使用 [128, 256, 512]（41.01M）"
            )
        if parsed.get("crop_shape") is not None:
            warnings.append(
                f"crop_shape={parsed.get('crop_shape')} 非空，会对 160x160 中心靶心画面做二次裁剪，建议设为 null"
            )
    elif policy_type == "act":
        n_act = parsed.get("n_action_steps")
        if isinstance(n_act, int) and n_act > 32:
            warnings.append(f"ACT n_action_steps={n_act} 偏大，漏斗近距闭环建议设为 4~8 步以维持高频视觉纠偏")
    if policy_type in DROPS_LAST_FRAMES:
        drop_last = parsed.get("drop_n_last_frames")
        if isinstance(drop_last, int) and drop_last > 0:
            warnings.append(
                f"检测到 drop_n_last_frames={drop_last} > 0：每条片段最后 {drop_last} 帧不作为训练起点，导出末尾保留的 {exporting.HOLD} 帧锁紧信号学得少，模型可能到位不锁紧；训练时须加 --policy.drop_n_last_frames=0"
            )
    n_act = parsed.get("n_action_steps")
    if policy_type != "act" and isinstance(n_act, int) and n_act > OPEN_LOOP_STEPS:
        warnings.append(
            f"n_action_steps={n_act}：每次推理开环执行 {n_act} 步（{n_act / exporting.FPS:.1f} s）；评测时用服务的 --steps 设成与对照模型相近的步数"
        )
    sized = parsed.get("max_state_dim")
    if contract is not None and isinstance(sized, int) and sized < contract.state:
        warnings.append(
            f"模型把状态截到前 {sized} 维（max_state_dim={sized}），看不到 {'、'.join(exporting.STATE_NAMES[sized:contract.state])}"
        )

    if has_weights and (not pre_file.is_file() or not post_file.is_file()):
        warnings.append("缺少 policy_preprocessor.json 或 policy_postprocessor.json 归一化处理器配置")

    train_meta: dict[str, Any] = {}
    if train_cfg_file.is_file():
        try:
            tc = json.loads(train_cfg_file.read_text(encoding="utf-8"))
            train_meta = {
                "batch_size": tc.get("batch_size"),
                "configured_steps": tc.get("steps"),
                "dataset_repo_id": (tc.get("dataset") or {}).get("repo_id"),
            }
        except (OSError, ValueError):
            pass

    rel_path = str(ckpt_dir.relative_to(ROOT)) if ckpt_dir.is_absolute() and ckpt_dir.is_relative_to(ROOT) else str(ckpt_dir)
    contract_ok = contract is not None
    valid = len(errors) == 0
    return {
        "run": run_dir.name,
        "step": step_num if step_num is not None else step_dir.name,
        "path": rel_path,
        "policy_type": policy_type,
        "valid": valid,
        "contract": contract.format if contract else None,
        "contract_ok": contract_ok,
        # 旧字段名，4090 队列脚本仍按它判断；含义与 contract_ok 相同
        "contract_v2_ok": contract_ok,
        "weights_present": has_weights,
        "weights_size_mb": weights_mb,
        "down_dims": parsed.get("down_dims") if policy_type == "diffusion" else None,
        "drop_n_last_frames": parsed.get("drop_n_last_frames") if policy_type in DROPS_LAST_FRAMES else None,
        "n_action_steps": parsed.get("n_action_steps"),
        "train_meta": train_meta,
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 子命令处理器
# ---------------------------------------------------------------------------


def _cmd_presets(args: argparse.Namespace) -> int:
    ds_info = inspect_dataset_root(args.dataset_root) if args.dataset_root else None
    frames = args.frames or (ds_info["total_frames"] if ds_info and ds_info["total_frames"] else DEFAULT_DRY_FRAMES)
    chosen_names = [args.preset] if args.preset else list(PRESETS)

    items = []
    for name in chosen_names:
        spec = PRESETS[name]
        scaling = compute_scaling(
            preset=name,
            total_frames=frames,
            batch_size=args.batch_size,
            device=args.device,
            epochs=args.epochs,
        )
        items.append(
            {
                "name": name,
                "title": spec["title"],
                "policy_type": spec["policy_type"],
                "parameters_million": spec["parameters_million"],
                "summary": spec["summary"],
                "mandatory_flags": [*spec["policy_flags"], *spec["pipeline_flags"]],
                "scaling": scaling,
            }
        )

    payload = {
        "schema": "wormlab.train_presets/1",
        "device": resolve_device(args.device),
        "frames": frames,
        "dataset": ds_info,
        "presets": items,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"WormLab 训练预设与四参数联动缩放计算（frames={frames}, device={payload['device']}）")
    print("=" * 84)
    print(f"{'预设名':<16} {'类型':<10} {'参数量':<8} {'batch':<6} {'optimizer_lr':<12} {'steps':<8} {'warmup':<8}")
    print("-" * 84)
    for item in items:
        sc = item["scaling"]
        warmup_disp = str(sc["scheduler_warmup_steps"]) if sc["scheduler_warmup_flag"] else "N/A(常量)"
        print(
            f"{item['name']:<16} {item['policy_type']:<10} {item['parameters_million']:>5.2f}M  "
            f"{sc['batch_size']:<6d} {sc['optimizer_lr']:<12g} {sc['steps']:<8d} {warmup_disp:<8}"
        )
    print("-" * 84)
    for item in items:
        print(f"\n[{item['name']}] {item['title']}")
        print(f"  说明: {item['summary']}")
        print(f"  固定参数: {' '.join(item['mandatory_flags'])}")
    return 0


_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")


def _split_extra_item(item: str, *, use_posix: bool) -> list[str]:
    if use_posix:
        return shlex.split(item, posix=True)
    lex = shlex.shlex(item, posix=True)
    lex.whitespace_split = True
    lex.escape = ""
    return list(lex)


def _flatten_extra_args(
    raw_extras: list[str] | None,
    trailing: list[str] | None = None,
    *,
    posix: bool | None = None,
) -> list[str]:
    tokens: list[str] = []
    for item in raw_extras or ():
        if posix is None:
            use_posix = (os.name != "nt") and not bool(_WIN_DRIVE_RE.search(item))
        else:
            use_posix = bool(posix)
        tokens.extend(_split_extra_item(item, use_posix=use_posix))
    if trailing:
        tokens.extend(trailing)
    return tokens


def _format_shell_preview(cmd: list[str], *, platform_name: str | None = None) -> str:
    plat = sys.platform if platform_name is None else platform_name
    if plat == "win32":
        return subprocess.list2cmdline(cmd)
    return shlex.join(cmd)


def _run_with_optional_tee(cmd: list[str], *, log_file: Path | None, env: dict[str, str]) -> int:
    if log_file is None:
        res = subprocess.run(cmd, cwd=str(ROOT), env=env)
        return int(res.returncode)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w", encoding="utf-8") as sink:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                sink.write(line)
                sink.flush()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            return 130
        return int(proc.wait())


def _cmd_run(args: argparse.Namespace) -> int:
    ds_info = inspect_dataset_root(args.dataset_root)
    frames = args.frames or ds_info.get("total_frames")

    if frames is None:
        if args.dataset_root and not ds_info["exists"]:
            print(
                tr("错误：数据集目录不存在或缺少 meta/info.json：{dataset_root}（预演可传入 --frames <N>）。", dataset_root=args.dataset_root),
                file=sys.stderr,
            )
            return 2
        if args.dry_run:
            frames = DEFAULT_DRY_FRAMES
        else:
            print(tr("错误：正式启动训练须通过 --dataset-root 指定有效 LeRobot 数据集目录。"), file=sys.stderr)
            return 2

    if not args.dry_run and not ds_info["exists"] and not args.resume:
        print(
            tr("错误：未找到有效本地数据集（缺少 meta/info.json）：{value}。", value=args.dataset_root or tr('<未指定>')),
            file=sys.stderr,
        )
        return 2

    dataset_root_str = ds_info["root"] or "outputs/lerobot/dry_run/train"
    repo_id = args.repo_id or ds_info["repo_id"] or f"wormlab/{args.preset}-train"
    output_dir = args.output_dir or f"outputs/train/{args.preset}"

    scaling = compute_scaling(
        preset=args.preset,
        total_frames=int(frames),
        batch_size=args.batch_size,
        device=args.device,
        epochs=args.epochs,
        steps=args.steps,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        num_workers=args.num_workers,
        use_amp=args.use_amp,
        compile_model=args.compile,
    )

    train_py = find_venv_python(train=True)
    lerobot_bin = find_lerobot_train_bin(train_py)
    extra_tokens = _flatten_extra_args(args.extra, getattr(args, "_trailing_extra", None))

    cmd = build_lerobot_train_command(
        preset=args.preset,
        dataset_root=dataset_root_str,
        repo_id=repo_id,
        output_dir=output_dir,
        scaling=scaling,
        save_freq=args.save_freq,
        log_freq=args.log_freq,
        seed=args.seed,
        resume=args.resume,
        extra_args=extra_tokens,
        train_py=train_py,
    )

    log_path: Path | None = None
    if args.log_file:
        raw_log = Path(args.log_file)
        log_path = raw_log if raw_log.is_absolute() else (ROOT / raw_log)

    plan = {
        "schema": "wormlab.train_plan/1",
        "dry_run": bool(args.dry_run),
        "preset": args.preset,
        "environment": {
            "train_python": str(train_py),
            "train_python_exists": train_py.is_file(),
            "lerobot_train_bin": str(lerobot_bin),
            "lerobot_train_exists": lerobot_bin.is_file(),
        },
        "dataset": {
            "root": dataset_root_str,
            "repo_id": repo_id,
            "exists": bool(ds_info["exists"]),
            "total_frames": int(frames),
        },
        "output_dir": output_dir,
        "log_file": str(log_path) if log_path else None,
        "scaling": scaling,
        "command": cmd,
        "shell_preview": _format_shell_preview(cmd),
    }

    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    if not train_py.is_file():
        print(tr("错误：未找到训练环境解释器 .venv-train，请按 requirements-train.txt 配置训练环境。"), file=sys.stderr)
        return 1

    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return _run_with_optional_tee(cmd, log_file=log_path, env=env)


def _cmd_check_log(args: argparse.Namespace) -> int:
    try:
        report = analyze_training_log(args.log_file, policy_type=args.policy_type, tail=args.tail)
    except FileNotFoundError as exc:
        print(tr("错误：{exc}", exc=tr(exc)), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        badge = "健康 (HEALTHY)" if report["healthy"] else "需关注 (WARNING)"
        print(f"训练日志诊断: {badge}  [{report['policy_type']}]  {report['log_file']}")
        if report["records_count"] > 0:
            step_rate = f"{report['mean_steps_per_s']} step/s" if report.get("mean_steps_per_s") else "未知"
            print(
                f"  步数范围: {report['first_step']} -> {report['last_step']} "
                f"(Epoch={report.get('last_epoch')}, 平均速率={step_rate}, 已完成={report['completed']})"
            )
            print(
                f"  关键指标: loss={report.get('final_loss')}  l1_loss={report.get('final_l1_loss')}  "
                f"grad_norm={report.get('final_grad_norm')}  lr={report.get('final_lr')}"
            )
        for issue in report.get("issues", ()):
            print(f"  [警示] {issue}")
        for note in report.get("notes", ()):
            print(f"  [说明] {note}")

    if report["status"] == "no_metrics":
        return 1
    if args.strict and not report["healthy"]:
        return 1
    return 0


def _cmd_check_ckpt(args: argparse.Namespace) -> int:
    explicit = args.path is not None
    raw_target = Path(args.path) if explicit else (ROOT / "outputs" / "train")
    target = raw_target if raw_target.is_absolute() or raw_target.exists() else (ROOT / raw_target)

    if explicit and not target.exists():
        print(tr("错误：指定的检查点或目录不存在：{path}", path=args.path), file=sys.stderr)
        return 2

    ckpt_dirs = _discover_checkpoint_dirs(target, explicit=explicit)
    results = [inspect_checkpoint_dir(d) for d in ckpt_dirs]

    summary = {
        "schema": "wormlab.ckpt_audit/1",
        "target": str(target),
        "total": len(results),
        "valid_count": sum(1 for r in results if r["valid"] and r["contract_ok"]),
        # 旧字段名，4090 队列脚本仍按它判断；含义与 valid_count 相同
        "valid_v2_count": sum(1 for r in results if r["valid"] and r["contract_ok"]),
        "warning_count": sum(len(r["warnings"]) for r in results),
        "checkpoints": results,
    }

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        if not results:
            print(f"未在 {target} 下发现已保存的检查点（共 0 项）。")
            return 0
        print(f"检查点核验结果：共扫描 {summary['total']} 项，契约兼容且完整 {summary['valid_count']} 项")
        for item in results:
            tag = "通过" if item["valid"] else "不兼容/缺失"
            print(
                f"  - [{tag}] {item['run']} · {item['policy_type']} · step={item['step']} · {item['contract'] or '无契约'} "
                f"({item['weights_size_mb']} MB) -> {item['path']}"
            )
            for err in item["errors"]:
                print(f"      [错误] {err}")
            for warn in item["warnings"]:
                print(f"      [警示] {warn}")

    if explicit and results and any(not r["valid"] for r in results):
        return 1
    if args.strict and any((not r["valid"]) or r["warnings"] for r in results):
        return 1
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    ckpt = args.checkpoint_opt or args.checkpoint
    if ckpt and args.policy:
        print(tr("错误：检查点路径与内置脚本策略 --policy 不能同时指定。"), file=sys.stderr)
        return 2
    if not ckpt and not args.policy:
        print(tr("错误：请传入检查点目录（如 outputs/train/.../pretrained_model）或指定 --policy servo。"), file=sys.stderr)
        return 2

    if args.policy:
        port = 8765 if args.port is None else int(args.port)
        from wormlab.cli._train_server import ensure_sim_python, serve_scripted_policy

        reexec_args = ["train", "serve-scripted", "--policy", args.policy, "--host", args.host, "--port", str(port)]
        ensure_sim_python(reexec_args, module="wormlab.cli")
        return serve_scripted_policy(args.policy, host=args.host, port=port)

    port = 8766 if args.port is None else int(args.port)
    reexec_args = ["train", "serve", str(ckpt), "--host", args.host, "--port", str(port), "--ddim-steps", str(args.ddim_steps), "--lock-above", str(args.lock_above)]
    if args.device:
        reexec_args.extend(["--device", args.device])
    if args.steps is not None:
        reexec_args.extend(["--steps", str(args.steps)])
    if args.fp16:
        reexec_args.append("--fp16")
    from wormlab.cli._train_server import ensure_train_python as _ensure_train_server_py, serve_lerobot_checkpoint

    _ensure_train_server_py(reexec_args)

    return serve_lerobot_checkpoint(
        ckpt,
        host=args.host,
        port=port,
        device=args.device,
        steps=args.steps,
        fp16=args.fp16,
        ddim_steps=args.ddim_steps,
        lock_above=args.lock_above,
    )


#: Settings a serving check is tried in: the first of the seeds every evaluation starts with, in its first category.
SERVE_CHECK_SEED = 3000


def serve_check(checkpoint: Path, *, attempts: int = 2, steps: int | None = None, robot: str | None = None, patience_s: float = 600.) -> dict[str, Any]:
    """Serve a checkpoint as an evaluation would and try it a few times: whether it loads, answers, and its answers are actions the robot takes.

    Docking is not asked for: a model smoke-trained for a few minutes will not dock, and what is checked is everything between it and the robot.
    """
    import time

    from wormlab import evaluation, serving

    report: dict[str, Any] = {"checkpoint": str(checkpoint), "loaded": False, "attempts": [], "problems": []}
    started, log, rows = time.perf_counter(), serving.ROOT / "outputs" / "serving" / "serve_check.log", []
    try:
        with serving.served(checkpoint, ("--steps", steps) if steps else (), log=log.name, patience_s=patience_s) as host:
            report["loaded"], report["load_s"] = True, round(time.perf_counter() - started, 1)
            rows = evaluation.evaluate(range(SERVE_CHECK_SEED, SERVE_CHECK_SEED + attempts), host.address, baseline=False, robot=robot)["attempts"]
    except serving.Refused as failure:
        report["problems"].append(str(failure))
    for row in rows:
        kept = {key: row.get(key) for key in ("seed", "success", "queries", "actions", "refused", "latency_ms", "failure")}
        report["attempts"].append(kept)
        if not row.get("queries") or not row.get("actions"):
            report["problems"].append(f"种子 {row['seed']}：策略没有给出动作（{row.get('failure') or '无失败原因'}）")
        elif str(row.get("failure") or "").startswith("策略未给出可用动作"):
            report["problems"].append(f"种子 {row['seed']}：{row['failure']}")
    if report["loaded"] and len(rows) < attempts:
        report["problems"].append(f"只完成了 {len(rows)} 局，应为 {attempts} 局")
    report["passed"] = report["loaded"] and not report["problems"]
    if not report["passed"] and log is not None and log.is_file():
        report["log"] = str(log.relative_to(ROOT)) if log.is_relative_to(ROOT) else str(log)
        report["log_tail"] = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-30:]
    return report


def _cmd_serve_check(args: argparse.Namespace) -> int:
    from wormlab.cli._train_server import ensure_sim_python, resolve_checkpoint_path

    raw = ["train", "serve-check", args.checkpoint, "--attempts", str(args.attempts), "--patience", str(args.patience)]
    raw += (["--steps", str(args.steps)] if args.steps else []) + (["--robot", args.robot] if args.robot else []) + (["--json"] if args.json else [])
    ensure_sim_python(raw, module="wormlab.cli")
    checkpoint = resolve_checkpoint_path(args.checkpoint)
    report = serve_check(checkpoint, attempts=args.attempts, steps=args.steps, robot=args.robot, patience_s=args.patience)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"服务校验{'通过' if report['passed'] else '未通过'}：{checkpoint}")
        if report["loaded"]:
            print(f"  加载用时 {report['load_s']} s")
        for row in report["attempts"]:
            latency = row["latency_ms"]["mean"] if row["latency_ms"] else "—"
            print(f"  种子 {row['seed']}：{row['queries']} 次推理、{row['actions']} 个动作、{row['refused']} 个被拒，平均延迟 {latency} ms，{'对接成功' if row['success'] else '未对接'}")
        for problem in report["problems"]:
            print(f"  问题：{problem}")
        if report.get("log_tail"):
            print(f"  服务日志 {report['log']} 末尾：")
            print("\n".join("    " + line for line in report["log_tail"]))
    return 0 if report["passed"] else 1


def _cmd_serve_scripted(args: argparse.Namespace) -> int:
    from wormlab.cli._train_server import ensure_sim_python, serve_scripted_policy

    ensure_sim_python(
        ["train", "serve-scripted", "--policy", args.policy, "--host", args.host, "--port", str(args.port)],
        module="wormlab.cli",
    )
    return serve_scripted_policy(args.policy, host=args.host, port=args.port)


# ---------------------------------------------------------------------------
# 参数解析器与统一入口
# ---------------------------------------------------------------------------


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN}",
        description=tr("{summary}。", summary=tr(SUMMARY)),
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    # 1. presets
    p_presets = subparsers.add_parser(
        "presets",
        help=tr("列出 ACT / Diffusion / SmolVLA 预设详情并计算四参数联动缩放超参"),
        description=tr("列出内置策略训练预设详情及四参数联动缩放计算器。"),
    )
    p_presets.add_argument("--preset", choices=tuple(PRESETS), help=tr("仅查看指定预设"))
    p_presets.add_argument("--dataset-root", help=tr("本地 LeRobot 数据集目录（自动读取 meta/info.json 中的 total_frames）"))
    p_presets.add_argument("--frames", type=int, help=tr("总有效帧数（默认读取数据集或取 {default_dry_frames}）", default_dry_frames=DEFAULT_DRY_FRAMES))
    p_presets.add_argument("--batch-size", type=int, help=tr("批大小（默认按设备自动推荐：CPU=16, MPS=64, CUDA=128）"))
    p_presets.add_argument("--epochs", type=float, help=tr("目标训练轮数（默认 28~32）"))
    p_presets.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"), help=tr("目标计算设备"))
    p_presets.add_argument("--json", action="store_true", help=tr("以 JSON 格式输出完整预设与超参推导结果"))
    p_presets.set_defaults(_handler=_cmd_presets)

    # 2. run / start
    p_run = subparsers.add_parser(
        "run",
        aliases=["start"],
        help=tr("启动 LeRobot 模型训练（支持四参数自动缩放、--dry-run 预演与日志同步落盘）"),
        description=tr("使用内置预设与四参数联动缩放法则启动 .venv-train 训练进程。"),
    )
    p_run.add_argument("--preset", default="diffusion_slim", choices=tuple(PRESETS), help=tr("训练预设（默认 diffusion_slim）"))
    p_run.add_argument("--dataset-root", help=tr("导出的 LeRobot 训练集目录（如 outputs/lerobot/funnel-2.1/train）"))
    p_run.add_argument("--repo-id", help=tr("数据集标识 repo_id（默认根据数据集目录自动推导）"))
    p_run.add_argument("--output-dir", help=tr("训练产物输出目录（默认 outputs/train/<preset>）"))
    p_run.add_argument("--frames", type=int, help=tr("显式指定数据集帧数（配合 --dry-run 可无盘预演超参）"))
    p_run.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"), help=tr("训练设备（默认 auto）"))
    p_run.add_argument("--batch-size", type=int, help=tr("批大小（放大 k=B/16 倍时自动按 sqrt(k) 缩放学习率）"))
    p_run.add_argument("--epochs", type=float, help=tr("目标训练轮数（用于反推总训练步数 steps）"))
    p_run.add_argument("--steps", type=int, help=tr("显式覆盖总训练步数"))
    p_run.add_argument("--lr", type=float, help=tr("显式覆盖 --policy.optimizer_lr"))
    p_run.add_argument("--warmup-steps", type=int, help=tr("显式覆盖学习率预热步数"))
    p_run.add_argument("--save-freq", type=int, default=5000, help=tr("检查点保存间隔步数（默认 5000）"))
    p_run.add_argument("--log-freq", type=int, default=200, help=tr("日志打印间隔步数（默认 200）"))
    p_run.add_argument("--num-workers", type=int, help=tr("DataLoader 进程数（默认按平台与设备自动选择）"))
    p_run.add_argument(
        "--use-amp",
        "--amp",
        dest="use_amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=tr("启用或关闭混合精度训练（--use-amp / --no-amp，默认开启）"),
    )
    p_run.add_argument(
        "--compile",
        dest="compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=tr("启用或关闭 torch.compile（默认在 Linux CUDA 上自动开启）"),
    )
    p_run.add_argument("--seed", type=int, help=tr("随机种子"))
    p_run.add_argument("--resume", action="store_true", help=tr("从已有检查点断点续训"))
    p_run.add_argument("--log-file", help=tr("同步 tee 写入的训练日志文件路径"))
    p_run.add_argument("--extra", action="append", default=[], metavar="FLAG", help=tr("透传给 lerobot-train 的额外参数覆盖项"))
    p_run.add_argument("--dry-run", action="store_true", help=tr("仅校验环境与参数并输出完整命令 JSON，不实际启动训练"))
    p_run.set_defaults(_handler=_cmd_run)

    # 3. check-log
    p_log = subparsers.add_parser(
        "check-log",
        help=tr("解析训练日志并按 5.4 节标准诊断 Loss、梯度范数与收敛健康度"),
        description=tr("解析 LeRobot 训练日志，提取步数序列、损失、梯度范数与步速并输出健康诊断。"),
    )
    p_log.add_argument("log_file", help=tr("训练日志文件路径"))
    p_log.add_argument("--policy-type", default="auto", choices=("auto", "diffusion", "act", "smolvla"), help=tr("策略类型（默认自动识别）"))
    p_log.add_argument("--tail", type=int, default=8, help=tr("JSON 报告中附带的末尾曲线采样点数（默认 8）"))
    p_log.add_argument("--strict", action="store_true", help=tr("存在健康度警示时返回退出码 1"))
    p_log.add_argument("--json", action="store_true", help=tr("以 JSON 格式输出完整诊断报告"))
    p_log.set_defaults(_handler=_cmd_check_log)

    # 4. check-ckpt
    p_ckpt = subparsers.add_parser(
        "check-ckpt",
        help=tr("扫描或校验检查点完整性、参数陷阱与导出契约（wormlab.lerobot_export/3，兼容 /2）"),
        description=tr("扫描 outputs/train 或核验指定检查点目录的文件完整性、瘦身配置与契约兼容性。"),
    )
    p_ckpt.add_argument("path", nargs="?", help=tr("待检查的目录或检查点路径（默认扫描 outputs/train）"))
    p_ckpt.add_argument("--strict", action="store_true", help=tr("存在参数配置警示或旧契约检查点时返回退出码 1"))
    p_ckpt.add_argument("--json", action="store_true", help=tr("以 JSON 格式输出核验结果"))
    p_ckpt.set_defaults(_handler=_cmd_check_ckpt)

    # 5. serve
    p_serve = subparsers.add_parser(
        "serve",
        help=tr("启动策略推理 HTTP 服务（支持 LeRobot 检查点或 --policy 内置脚本替身）"),
        description=tr("在独立进程中启动 wormlab.policy/3 推理服务（检查点自动转发至 .venv-train）。"),
    )
    p_serve.add_argument("checkpoint", nargs="?", help=tr("LeRobot 检查点 pretrained_model 目录"))
    p_serve.add_argument("--checkpoint", dest="checkpoint_opt", help=tr("LeRobot 检查点目录（与位置参数等价）"))
    p_serve.add_argument("--policy", help=tr("启动内置脚本替身策略（如 servo、teacher，在 .venv 运行）"))
    p_serve.add_argument("--host", default="127.0.0.1", help=tr("监听地址（默认 127.0.0.1）"))
    p_serve.add_argument("--port", type=int, default=None, help=tr("监听端口（检查点默认 8766，脚本替身默认 8765）"))
    p_serve.add_argument("--device", help=tr("推理设备（如 cuda、mps、cpu，默认沿用训练配置）"))
    p_serve.add_argument("--steps", type=int, help=tr("单次请求返回的动作步数（默认取模型 n_action_steps）"))
    p_serve.add_argument("--fp16", action="store_true", help=tr("在 CUDA 或 MPS 上开启 float16 混合精度低延迟推理"))
    p_serve.add_argument("--ddim-steps", type=int, default=12, help=tr("Diffusion 推理 DDIM 采样步数（默认 12，推荐加速设为 8）"))
    p_serve.add_argument("--lock-above", type=float, default=0.5, help=tr("触发锁紧动作的第 7 维阈值（默认 0.5）"))
    p_serve.set_defaults(_handler=_cmd_serve)

    p_check = subparsers.add_parser(
        "serve-check",
        help=tr("起服务并试跑几局，确认检查点能加载、能推理、动作能执行（不要求对接成功）"),
        description=tr("新模型冒烟训练后、完整评测前用它把关：按评测的方式起服务，在新位置试跑几局，任何一局没有给出动作即不通过。"),
    )
    p_check.add_argument("checkpoint", help=tr("LeRobot 检查点 pretrained_model 目录或训练输出目录"))
    p_check.add_argument("--attempts", type=int, default=2, help=tr("试跑局数（默认 2，种子从 {serve_check_seed} 起）", serve_check_seed=SERVE_CHECK_SEED))
    p_check.add_argument("--steps", type=int, help=tr("服务每次返回的动作步数，与评测时一致（默认取模型 n_action_steps）"))
    p_check.add_argument("--robot", help=tr("机器人型号 ID（默认型号）"))
    p_check.add_argument("--patience", type=float, default=600., help=tr("等待模型加载的秒数（默认 600）"))
    p_check.add_argument("--json", action="store_true", help=tr("以 JSON 格式输出"))
    p_check.set_defaults(_handler=_cmd_serve_check)

    # 6. serve-scripted
    p_scripted = subparsers.add_parser(
        "serve-scripted",
        help=tr("启动内置脚本替身策略服务（兼容原 tools/policy_server.py）"),
        description=tr("将 wormlab/policies.py 中的内置脚本替身运行为 HTTP 策略服务。"),
    )
    p_scripted.add_argument("--policy", default="servo", help=tr("内置脚本替身名称（如 servo、teacher，默认 servo）"))
    p_scripted.add_argument("--host", default="127.0.0.1", help=tr("监听地址（默认 127.0.0.1）"))
    p_scripted.add_argument("--port", type=int, default=8765, help=tr("监听端口（默认 8765）"))
    p_scripted.set_defaults(_handler=_cmd_serve_scripted)

    return parser


def _normalize_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    """预处理 ``--extra < --flag >`` 与 ``--`` 尾随透传参数，防止 argparse 误判以 ``--`` 开头的值。"""
    if "--" in argv:
        sep = argv.index("--")
        head, tail = argv[:sep], argv[sep + 1 :]
    else:
        head, tail = list(argv), []

    normalized: list[str] = []
    i = 0
    while i < len(head):
        tok = head[i]
        if tok == "--extra" and i + 1 < len(head) and head[i + 1] not in ("-h", "--help"):
            normalized.append(f"--extra={head[i + 1]}")
            i += 2
        else:
            normalized.append(tok)
            i += 1
    return normalized, tail


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not raw:
        parser.print_help()
        return 0

    norm_args, trailing_extra = _normalize_argv(raw)
    try:
        args = parser.parse_args(norm_args)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return int(exc.code) if isinstance(exc.code, int) else 1

    handler = getattr(args, "_handler", None)
    if handler is None:
        parser.print_help()
        return 0
    setattr(args, "_trailing_extra", trailing_extra)

    try:
        rc = handler(args)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        print(str(exc.code), file=sys.stderr)
        return 1
    return 0 if rc is None else int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
