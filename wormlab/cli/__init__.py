"""WormLab 统一模块化命令行入口（``python -m wormlab.cli``）。

设计约束与子域模块契约
----------------------
1. **零重型顶层依赖**：
   ``wormlab/cli/__init__.py``、``wormlab/cli/__main__.py`` 及各子域模块
   ``wormlab/cli/<domain>.py`` 严禁在模块顶层导入 ``mujoco``、``PySide6``、
   ``torch``、``lerobot``、``OCP`` 等环境受限依赖（须延迟至具体子命令执行函数内导入），
   确保在 ``.venv`` 与 ``.venv-train`` 双环境下执行 ``--help`` 均能快速以退出码 ``0`` 返回。

2. **各领域模块 ``wormlab/cli/<domain>.py`` 统一接口契约**：
   - ``DOMAIN: str``：领域标识（如 ``"asset"``，须属于 :data:`DOMAINS`）。
   - ``SUMMARY: str``：一句话中文领域简介（用于在根级 ``--help`` 中展示，显示时经 ``i18n.tr`` 翻译）。
   - ``build_parser(prog: str | None = None) -> argparse.ArgumentParser``：
     构建并返回该领域的参数解析器（``prog`` 默认为 ``f"python -m wormlab.cli {DOMAIN}"``）。
   - ``main(argv: list[str] | None = None) -> int``：
     接收去掉 ``<domain>`` 后的参数列表 ``argv``（``None`` 时默认读取 ``sys.argv[1:]``），
     返回整数退出码（返回 ``None`` 视为 ``0``）。
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from ..i18n import N_

# WormLab 运动学与姿态求解均为小规模矩阵，默认限制 OpenBLAS 单线程避免多进程自旋争用。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[2]
_VENV_ROOT_ENV = "WORMLAB_VENV_ROOT"
_TRAIN_REEXEC_ENV = "WORMLAB_CLI_TRAIN_REEXEC"

DOMAINS: dict[str, str] = {
    "asset": N_("航天器与机械臂资产构建、STEP 导入、跨表面锚点排布与巡检"),
    "data": N_("自动示范录制、片段库索引校验、数据集划分与 LeRobot 导出"),
    "train": N_("ACT / Diffusion 策略模型训练、检查点校验与策略推理服务"),
    "eval": N_("策略与专项技能评测、规划耗时基准与整星多任务基准"),
    "ops": N_("无头任务执行、实验台标定、分级回归验收、文档配图与发布打包"),
}

__all__ = [
    "DOMAINS",
    "ROOT",
    "ensure_train_python",
    "find_venv_python",
]


def _resolve_worktree_main_root(root: Path) -> Path | None:
    """当 ``root/.git`` 为 Git worktree 指针文件时，纯路径解析推导主仓库根目录。"""
    dot_git = root / ".git"
    if not dot_git.is_file():
        return None
    try:
        lines = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if not lines:
        return None
    first = lines[0].strip()
    if not first.startswith("gitdir:"):
        return None
    raw_target = first[len("gitdir:") :].strip()
    if not raw_target:
        return None
    gitdir = Path(raw_target)
    if not gitdir.is_absolute():
        gitdir = (root / gitdir).resolve()
    if gitdir.parent.name == "worktrees":
        common_dir = gitdir.parent.parent
        return common_dir.parent if common_dir.name == ".git" else common_dir
    commondir_file = gitdir / "commondir"
    if commondir_file.is_file():
        try:
            rel = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
            if rel:
                common_dir = (gitdir / rel).resolve()
                return common_dir.parent if common_dir.name == ".git" else common_dir
        except OSError:
            pass
    return None


def find_venv_python(train: bool = False) -> Path:
    """查找仿真环境（``.venv``）或训练环境（``.venv-train``）的 Python 解释器路径。

    查找优先级：
    1. 环境变量 ``WORMLAB_VENV_ROOT`` 指定根目录下的对应虚拟环境；
    2. 当前工作区 ``ROOT`` 下的对应虚拟环境；
    3. 当 ``ROOT`` 位于 Git worktree 时，通过 ``.git`` 文件推导出的主仓库根目录；
    4. 回退返回 ``Path(sys.executable)``。
    """
    env_dir = ".venv-train" if train else ".venv"
    rel_bins = ("Scripts/python.exe",) if sys.platform == "win32" else ("bin/python",)

    search_roots: list[Path] = []
    env_root = os.environ.get(_VENV_ROOT_ENV, "").strip()
    if env_root:
        search_roots.append(Path(env_root))
    if ROOT not in search_roots:
        search_roots.append(ROOT)
    worktree_main = _resolve_worktree_main_root(ROOT)
    if worktree_main is not None and worktree_main not in search_roots:
        search_roots.append(worktree_main)

    for base in search_roots:
        for rel in rel_bins:
            candidate = base / env_dir / rel
            if candidate.is_file():
                return candidate
    return Path(sys.executable)


def _same_python_env(candidate: Path) -> bool:
    """判断 ``candidate`` 是否与当前运行解释器处于同一虚拟环境。"""
    if os.path.abspath(str(candidate)) == os.path.abspath(sys.executable):
        return True
    try:
        cand_prefix = candidate.parent.parent.resolve()
        curr_prefix = Path(sys.prefix).resolve()
        if cand_prefix == curr_prefix:
            return True
    except OSError:
        pass
    return False


def _can_import_train_stack() -> bool:
    try:
        import lerobot  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def ensure_train_python(argv: list[str] | None = None) -> None:
    """确保当前命令运行在具备 ``torch`` 与 ``lerobot`` 的 ``.venv-train`` 环境中。

    若当前解释器无法导入 ``lerobot`` 或 ``torch``，且找到了不同于当前解释器的
    ``.venv-train`` Python：在 POSIX 下使用 ``os.execve`` 原地替换当前进程镜像，
    在 Windows 下通过 ``subprocess.run`` 转发执行并透传退出码。
    通过环境变量 ``WORMLAB_CLI_TRAIN_REEXEC=1`` 防止递归死循环。
    """
    if os.environ.get(_TRAIN_REEXEC_ENV) == "1":
        return
    if _can_import_train_stack():
        return

    train_py = find_venv_python(train=True)
    if not train_py.is_file() or _same_python_env(train_py):
        return

    caller_mod = ""
    try:
        caller_mod = str(sys._getframe(1).f_globals.get("__name__", ""))
    except ValueError:
        pass

    if argv is not None:
        args = list(argv)
        if args and args[0] in DOMAINS:
            cmd = [str(train_py), "-m", "wormlab.cli", *args]
        elif caller_mod.startswith("wormlab.cli.") and caller_mod.rsplit(".", 1)[-1] in DOMAINS:
            domain = caller_mod.rsplit(".", 1)[-1]
            cmd = [str(train_py), "-m", "wormlab.cli", domain, *args]
        elif caller_mod and caller_mod != "__main__":
            cmd = [str(train_py), "-m", caller_mod, *args]
        else:
            cmd = [str(train_py), "-m", "wormlab.cli", *args]
    else:
        argv0 = Path(sys.argv[0]).resolve() if sys.argv else None
        cli_main = (ROOT / "wormlab" / "cli" / "__main__.py").resolve()
        if argv0 == cli_main:
            cmd = [str(train_py), "-m", "wormlab.cli", *sys.argv[1:]]
        elif caller_mod.startswith("wormlab.cli.") and caller_mod.rsplit(".", 1)[-1] in DOMAINS:
            domain = caller_mod.rsplit(".", 1)[-1]
            rest = sys.argv[2:] if (len(sys.argv) > 1 and sys.argv[1] == domain) else sys.argv[1:]
            cmd = [str(train_py), "-m", "wormlab.cli", domain, *rest]
        elif argv0 is not None and argv0.is_file() and ROOT in argv0.parents:
            rel_mod = ".".join(argv0.relative_to(ROOT).with_suffix("").parts)
            cmd = [str(train_py), "-m", rel_mod, *sys.argv[1:]]
        else:
            cmd = [str(train_py), "-m", "wormlab.cli", *sys.argv[1:]]

    env = dict(os.environ)
    env[_TRAIN_REEXEC_ENV] = "1"
    existing_py_path = env.get("PYTHONPATH", "")
    root_str = str(ROOT)
    if not existing_py_path:
        env["PYTHONPATH"] = root_str
    elif root_str not in existing_py_path.split(os.pathsep):
        env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_py_path}"

    if sys.platform != "win32":
        sys.stdout.flush()
        sys.stderr.flush()
        os.execve(str(train_py), cmd, env)

    try:
        res = subprocess.run(cmd, env=env)
    except KeyboardInterrupt:
        raise SystemExit(130)
    raise SystemExit(res.returncode)
