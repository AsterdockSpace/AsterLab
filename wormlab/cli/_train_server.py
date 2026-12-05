"""``wormlab.policy/3`` 策略推理服务实现（供 ``wormlab.cli.train`` 与 ``tools/*policy_server.py`` 共用）。

注意：
- 模块顶层仅导入标准库、``numpy`` 与双环境共用的 ``wormlab.exporting`` / ``wormlab.policy``，
  延迟导入 ``torch``、``lerobot``（仅在实例化 :class:`Trained` 时加载）与 ``wormlab.policies``
  （仅在启动脚本替身策略时加载），保证在 ``.venv`` 与 ``.venv-train`` 双环境下执行 ``--help`` 均可毫秒级退出。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from wormlab import exporting
from wormlab.cli import (
    DOMAINS,
    ROOT,
    _TRAIN_REEXEC_ENV,
    _can_import_train_stack,
    _same_python_env,
    find_venv_python,
)
from wormlab.policy import HOLD_ABOVE, LOCAL, Policy, serve, unpack, unpack_depth
from wormlab.i18n import tr

_SIM_REEXEC_ENV = "WORMLAB_CLI_SIM_REEXEC"
DEFAULT_SCRIPTED_CHOICES = ("servo", "teacher")


def _try_register_local_policies() -> tuple[str, ...]:
    """返回已注册与内置默认脚本替身策略名称，避免在构建参数解析器时急切导入 ``scipy``。"""
    return tuple(sorted(set(LOCAL) | set(DEFAULT_SCRIPTED_CHOICES)))


def _prepare_reexec_env(marker_var: str) -> dict[str, str]:
    env = dict(os.environ)
    env[marker_var] = "1"
    root_str = str(ROOT)
    existing = env.get("PYTHONPATH", "")
    if not existing:
        env["PYTHONPATH"] = root_str
    elif root_str not in existing.split(os.pathsep):
        env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing}"
    return env


def _reexec_python(target_py: Path, cmd: list[str], env: dict[str, str]) -> None:
    """在 POSIX 下使用 ``os.execve`` 原地替换进程镜像；在 Windows 下使用 ``subprocess.run`` 并捕获中断。"""
    if sys.platform != "win32":
        sys.stdout.flush()
        sys.stderr.flush()
        os.execve(str(target_py), cmd, env)
    try:
        res = subprocess.run(cmd, env=env)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    raise SystemExit(res.returncode)


def ensure_train_python(argv: list[str] | None = None, *, module: str = "wormlab.cli") -> None:
    """确保 LeRobot 推理服务运行在具备 ``torch`` 与 ``lerobot`` 的 ``.venv-train`` 环境中。"""
    if os.environ.get(_TRAIN_REEXEC_ENV) == "1":
        return
    if _can_import_train_stack():
        return

    train_py = find_venv_python(train=True)
    if not train_py.is_file() or _same_python_env(train_py):
        return

    if argv is not None:
        args = list(argv)
        if args and args[0] in DOMAINS:
            cmd = [str(train_py), "-m", "wormlab.cli", *args]
        else:
            cmd = [str(train_py), "-m", module, *args]
    else:
        argv0 = Path(sys.argv[0]).resolve() if sys.argv else None
        cli_main = (ROOT / "wormlab" / "cli" / "__main__.py").resolve()
        if argv0 == cli_main:
            cmd = [str(train_py), "-m", "wormlab.cli", *sys.argv[1:]]
        elif argv0 is not None and argv0.is_file() and ROOT in argv0.parents:
            rel_mod = ".".join(argv0.relative_to(ROOT).with_suffix("").parts)
            cmd = [str(train_py), "-m", rel_mod, *sys.argv[1:]]
        else:
            cmd = [str(train_py), "-m", "wormlab.cli", "train", "serve", *sys.argv[1:]]

    env = _prepare_reexec_env(_TRAIN_REEXEC_ENV)
    _reexec_python(train_py, cmd, env)


def ensure_sim_python(argv: list[str] | None = None, *, module: str = "wormlab.cli") -> None:
    """确保内置脚本替身策略运行在具备 ``scipy`` 的 ``.venv`` 仿真环境中。"""
    if os.environ.get(_SIM_REEXEC_ENV) == "1":
        return
    try:
        import wormlab.policies  # noqa: F401
        return
    except ImportError:
        pass

    sim_py = find_venv_python(train=False)
    if not sim_py.is_file() or _same_python_env(sim_py):
        return

    args = list(sys.argv[1:] if argv is None else argv)
    cmd = [str(sim_py), "-m", module, *args]
    env = _prepare_reexec_env(_SIM_REEXEC_ENV)
    _reexec_python(sim_py, cmd, env)


def resolve_checkpoint_path(checkpoint: str | Path) -> Path:
    """解析检查点路径（自动兼容直接传入 ``pretrained_model``、步骤目录或相对仓库根目录路径）。"""
    raw = Path(checkpoint)
    cand = raw if raw.is_absolute() or raw.exists() else (ROOT / raw)
    if (cand / "pretrained_model" / "config.json").is_file() and not (cand / "config.json").is_file():
        return cand / "pretrained_model"
    if (cand / "checkpoints" / "last" / "pretrained_model" / "config.json").is_file() and not (cand / "config.json").is_file():
        return cand / "checkpoints" / "last" / "pretrained_model"
    return cand


class Trained(Policy):
    """A LeRobot policy behind WormLab's ``wormlab.policy/3`` wire.

    A model trained under the earlier export format is served too: it is shown the first numbers of the state it knows,
    with the depth picture it was trained on, and its answers have no word on standing off.
    """

    def __init__(self, checkpoint, device=None, steps=None, lock_above=.5, *, fp16=False, ddim_steps=12):
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        try:
            import torch
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        except ImportError:
            raise SystemExit(
                "这个工具要在训练环境里运行：.venv-train/bin/python -m wormlab.cli train serve <checkpoint> …"
            ) from None

        self._torch = torch
        resolved_ckpt = resolve_checkpoint_path(checkpoint)
        checkpoint_str = str(resolved_ckpt)
        config = PreTrainedConfig.from_pretrained(checkpoint_str)
        if device:
            config.device = device
        self.model = get_policy_class(config.type).from_pretrained(checkpoint_str, config=config)
        if getattr(config, "type", "") == "diffusion":
            from diffusers.schedulers.scheduling_ddim import DDIMScheduler

            self.model.diffusion.noise_scheduler = DDIMScheduler.from_config(
                self.model.diffusion.noise_scheduler.config
            )
            self.model.diffusion.num_inference_steps = min(
                max(2, int(ddim_steps)),
                int(getattr(config, "num_train_timesteps", 100)),
            )
        self.model.eval()
        self.fp16 = bool(fp16)
        self.before, self.after = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=checkpoint_str,
            preprocessor_overrides={"device_processor": {"device": str(config.device)}},
        )
        try:
            saved = json.loads((resolved_ckpt / "config.json").read_text(encoding="utf-8"))
            self.contract = exporting.checkpoint_contract(saved, exporting.checkpoint_renames(resolved_ckpt))
        except (OSError, ValueError) as mismatch:
            raise SystemExit(f"这个检查点不符合任何导出契约：{mismatch}") from None
        self.depth = self.contract.depth
        self.name = f"{config.type}:{Path(checkpoint_str).parent.parent.parent.name}"
        self.device = str(config.device)
        if self.device.startswith(("cuda", "mps")) and not os.environ.get("OMP_NUM_THREADS") and torch.get_num_threads() > 2:
            torch.set_num_threads(2)
        self.n_obs = max(1, int(getattr(config, "n_obs_steps", 1)))
        self._queued = self._observation_queues(self.model)
        if self.n_obs > 2 or (self.n_obs > 1 and not self._queued):
            raise SystemExit(f"{config.type} 要 {self.n_obs} 帧观测；服务只会把相邻两帧交给自己排队观测的模型")
        self.earlier = self.n_obs > 1
        self.steps = int(steps or getattr(config, "n_action_steps", 1))
        self.lock_above = float(lock_above)

    @staticmethod
    def _observation_queues(model):
        """Whether the model reads its observations from queues of its own (LeRobot's diffusion and multi-task DiT do, as ``select_action`` fills them)."""
        from lerobot.utils.constants import OBS_STATE

        return OBS_STATE in (getattr(model, "_queues", None) or {})

    def reset(self, task):
        self.model.reset()

    def _frame(self, view, task):
        """One instant of a packet (its observation, picture and history) as the model's preprocessing hands it on."""
        from lerobot.utils.constants import ACTION, OBS_IMAGES

        torch = self._torch
        sent = view["images"].get("active_end")
        if sent is None:
            raise ValueError("观测包里没有末端相机画面，模型需要它")
        rgb_roi = exporting.crop_roi(unpack(sent))
        given = {
            "observation.state": torch.from_numpy(exporting.state(view["observation"], view.get("history"))[: self.contract.state]),
            exporting.IMAGE: torch.from_numpy(rgb_roi).permute(2, 0, 1).float() / 255.0,
            "task": task["instruction"],
        }
        if self.depth:
            depth_sent = view["images"].get("active_end_depth")
            depth_roi = exporting.encode_depth_rgb(unpack_depth(depth_sent) if depth_sent is not None else None)
            given[exporting.DEPTH_IMAGE] = torch.from_numpy(depth_roi).permute(2, 0, 1).float() / 255.0
        frame = dict(self.before(given))
        # LeRobot's preprocessing leaves an empty action in the batch; a model with an action queue would try to stack it.
        frame.pop(ACTION, None)
        images = list(self.model.config.image_features)
        if self._queued and images and OBS_IMAGES in self.model._queues:
            # The cameras stacked into one key, as the model's select_action does before it queues a frame.
            frame[OBS_IMAGES] = torch.stack([frame[key] for key in images], dim=-4)
        return frame

    def chunk(self, shown):
        """The next actions the model gives for this packet, as numbers: ``steps`` rows, the first for now."""
        from lerobot.utils.constants import ACTION

        torch = self._torch
        prepared = self._frame(shown, shown["task"])
        if self._queued:
            # A model that looks at two instants in a row was trained on frames one action apart: it is given the instant the packet
            # carries from one action before, and where there is none, this one twice, as its select_action does at the start.
            earlier = self._frame(shown["earlier"], shown["task"]) if self.earlier and shown.get("earlier") else prepared
            frames = [earlier, prepared][-self.n_obs:]
            for key, queue in self.model._queues.items():
                if key != ACTION:
                    queue.clear()
                    queue.extend(frame[key] for frame in frames)

        device_kind = (
            "cuda"
            if self.device.startswith("cuda")
            else ("mps" if self.device.startswith("mps") else "cpu")
        )
        use_amp = self.fp16 and device_kind in ("cuda", "mps")
        with torch.no_grad(), torch.autocast(device_type=device_kind, dtype=torch.float16, enabled=use_amp):
            # A copy: the multi-task DiT writes the stacked window back into the batch it is given.
            # Models that look at several frames already start their chunk at the newest one.
            raw_chunk = self.model.predict_action_chunk(dict(prepared))
            return self.after(raw_chunk)[0, : self.steps].float().cpu().numpy()

    def act(self, shown):
        free = shown["observation"]["free_end"]
        actions = []
        for action in self.chunk(shown):
            if action[6] > self.lock_above:
                actions.append({"ee_delta_local": None, "clamp_wanted": {free: True}, "comply_scale": 1.2})
                break
            stand_off = float(min(max(action[7], 0.), 1.)) if self.contract.action > 7 else 0.
            actions.append({"ee_delta_local": action[:6].astype(float), "clamp_wanted": {}, "comply_scale": 1.0, "retract_or_hold": stand_off})
            if stand_off >= HOLD_ABOVE:
                break
        return actions


def build_lerobot_server_parser(prog: str | None = None, description: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=description or tr("加载 LeRobot 检查点并提供 wormlab.policy/3 闭环推理服务。"),
    )
    parser.add_argument("checkpoint", nargs="?", help=tr("检查点里的 pretrained_model 目录"))
    parser.add_argument("--checkpoint", dest="checkpoint_opt", help=tr("检查点里的 pretrained_model 目录（与位置参数等价）"))
    parser.add_argument("--host", default="127.0.0.1", help=tr("监听地址（默认 127.0.0.1）"))
    parser.add_argument("--port", type=int, default=8766, help=tr("监听端口（默认 8766）"))
    parser.add_argument("--device", help=tr("推理设备，默认沿用训练时配置"))
    parser.add_argument("--steps", type=int, help=tr("每次返回的动作步数，默认使用模型的 n_action_steps"))
    parser.add_argument("--fp16", action="store_true", help=tr("在 CUDA 或 MPS 上启用 float16 混合精度推理加速"))
    parser.add_argument("--ddim-steps", type=int, default=12, help=tr("Diffusion 模型推理时的 DDIM 去噪步数，默认 12"))
    parser.add_argument("--lock-above", type=float, default=0.5, help=tr("触发活动端锁紧的第 7 维阈值（默认 0.5）"))
    return parser


def serve_lerobot_checkpoint(
    checkpoint: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
    device: str | None = None,
    steps: int | None = None,
    fp16: bool = False,
    ddim_steps: int = 12,
    lock_above: float = 0.5,
) -> int:
    policy = Trained(
        checkpoint,
        device=device,
        steps=steps,
        lock_above=lock_above,
        fp16=fp16,
        ddim_steps=ddim_steps,
    )
    server = serve(policy, host, port)
    print(
        f"策略 {policy.name}（{policy.device}，每次 {policy.steps} 个动作）在 {server.address} 提供服务，Ctrl+C 结束",
        flush=True,
    )
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()
    return 0


def run_lerobot_server_cli(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parser = build_lerobot_server_parser(prog=prog)
    args = parser.parse_args(raw_args)
    ckpt = args.checkpoint_opt or args.checkpoint
    if not ckpt:
        parser.error("必须提供检查点路径（位置参数 checkpoint 或 --checkpoint）")
    ensure_train_python(None if argv is None else ["train", "serve", *raw_args])
    return serve_lerobot_checkpoint(
        ckpt,
        host=args.host,
        port=args.port,
        device=args.device,
        steps=args.steps,
        fp16=args.fp16,
        ddim_steps=args.ddim_steps,
        lock_above=args.lock_above,
    )


def build_scripted_server_parser(prog: str | None = None, description: str | None = None) -> argparse.ArgumentParser:
    choices = _try_register_local_policies()
    parser = argparse.ArgumentParser(
        prog=prog,
        description=description or tr("将内置脚本替身策略以独立进程运行为 wormlab.policy/3 网络服务。"),
    )
    parser.add_argument("--policy", default="servo", choices=choices, help=tr("内置脚本替身名称（默认 servo）"))
    parser.add_argument("--host", default="127.0.0.1", help=tr("监听地址（默认 127.0.0.1）"))
    parser.add_argument("--port", type=int, default=8765, help=tr("监听端口（默认 8765）"))
    return parser


def serve_scripted_policy(
    policy_name: str = "servo",
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> int:
    from wormlab import policies as _policies  # noqa: F401

    if policy_name not in LOCAL:
        raise SystemExit(f"未知的内置脚本策略：{policy_name}（可选：{', '.join(sorted(LOCAL))}）")
    server = serve(LOCAL[policy_name](), host, port)
    print(f"策略 {policy_name} 在 {server.address} 提供服务，Ctrl+C 结束", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()
    return 0


def run_scripted_server_cli(
    argv: list[str] | None = None,
    *,
    prog: str | None = None,
    reexec_module: str = "tools.policy_server",
) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parser = build_scripted_server_parser(prog=prog)
    args = parser.parse_args(raw_args)
    if reexec_module == "wormlab.cli":
        ensure_sim_python(["train", "serve-scripted", *raw_args], module="wormlab.cli")
    else:
        ensure_sim_python(raw_args, module=reexec_module)
    return serve_scripted_policy(args.policy, host=args.host, port=args.port)
