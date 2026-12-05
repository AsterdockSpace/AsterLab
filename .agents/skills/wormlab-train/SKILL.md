---
name: wormlab-train
description: WormLab 策略模型训练、批大小联动缩放、日志健康判读、检查点契约核验与低延迟推理服务。当需要配置 .venv-train 训练环境、使用 ACT v2 / 41M 瘦身版 Diffusion Policy / SmolVLA 预设启动或预演训练、按批大小缩放学习率与步数、诊断训练日志收敛度、核验检查点参数陷阱与 wormlab.lerobot_export/2 契约、或启动检查点/脚本替身策略 HTTP 推理服务（含 Windows 4090 + WSL2 联调）时使用。
---

# WormLab 策略模型训练与推理服务技能

统一入口：`python -m wormlab.cli train <command> [options]`（实现位于 `wormlab/cli/train.py` 与 `wormlab/cli/_train_server.py`）。

## 1. 两套环境

- **依赖分开安装**：
  - `.venv` 负责 MuJoCo 物理仿真、Qt 控制台与闭环评测，不安装 `torch` 或 `lerobot`。
  - `.venv-train`（依赖清单见 `requirements-train.txt`）负责 LeRobot 数据集导出、策略模型训练与检查点推理服务，不安装 `mujoco`。
- **统一 CLI 双环境直通**：
  - `python -m wormlab.cli train --help`、`presets`、`run --dry-run`、`check-log`、`check-ckpt` 零顶层重型导入，在 `.venv` 与 `.venv-train` 下均可毫秒级直接运行。
  - 执行真实训练（`train run`）时，CLI 自动定位 `.venv-train/bin/lerobot-train`（Windows 为 `.venv-train\Scripts\lerobot-train.exe`）并以 `subprocess` 参数列表启动，避免 `zsh` 把方括号当通配符展开。
  - 执行策略服务（`train serve`）时，传入检查点会自动经 `ensure_train_python` 转发至 `.venv-train`；传入 `--policy servo` 等脚本替身则自动在 `.venv` 运行。

## 2. 内置训练预设与当前取值

查看内置预设与实时超参缩放结果：

```bash
./.venv/bin/python -m wormlab.cli train presets --frames 14000 --batch-size 64
./.venv/bin/python -m wormlab.cli train presets --dataset-root outputs/lerobot/funnel-2.1/train --device cuda --json
```

下面是三套预设的当前取值及其来由，依据见 `docs/模型训练与评测指南.md`。有实验依据时可以改预设，改后在该文档里记下新取值与对比结果。三套预设均对接 `wormlab.lerobot_export/2`：朝外末端对接系 32 维状态 + `160×160` 中心 RGB + `160×160` 三量程结构光深度 + 7 维局部动作）：

1. **`diffusion_slim`（41.01M 参数，当前主力）**：
   - `--policy.down_dims=[128,256,512]`：LeRobot 默认 `[512, 1024, 2048]` 通道高达 279.3M 参数（单检查点 3.1 GB、MPS 延迟 > 270 ms），瘦身至 `[128, 256, 512]` 后参数量降至 41.01M，训练与推理提速 3–6 倍。这是对 7 维动作和当前数据规模的取舍，数据或任务变复杂时可以重新比较通道宽度。
   - `--policy.drop_n_last_frames=0`（与导出方式绑定的正确性设置，只要导出仍按 `--trim lock` 截断就要保留）：`wormlab/exporting.py` 默认 `--trim lock` 在首次锁紧请求后仅保留 `HOLD = 5` 帧，而 LeRobot 默认 `drop_n_last_frames=7` 会把末尾 5 帧锁紧正样本全部裁空，导致模型到位却不触发锁紧。
   - 其余当前取值：`--policy.horizon=16`、`--policy.n_obs_steps=2`、`--policy.n_action_steps=8`、`--policy.crop_shape=null`（不再二次裁剪 `160×160` 画面）、`--policy.noise_scheduler_type=DDIM`、`--policy.num_inference_steps=10`。
2. **`act`（51.6M 参数，轻量高速基线）**：
   - `--policy.type=act`、`--policy.chunk_size=16`、`--policy.n_action_steps=8`，单次前向推理直接输出整段动作块（RTX 4090 `< 5 ms`，Apple MPS `24–31 ms`），适合新数据集快速验证。
3. **`smolvla`（450M 参数，阶段 S3 多技能扩展）**：
   - `--policy.type=smolvla`、`--policy.chunk_size=16`、`--policy.n_action_steps=8`，面向锚定、盲插、抓放、推翼四类接触技能统一语言条件微调（需在 4090 / WSL2 环境安装 `lerobot[smolvla]`）。

## 3. 批大小联动缩放与启动命令

`train run` 默认按 `docs/训练规模化规划.md` 4.2 节的经验规则联动缩放：改 `batch_size` 时一起调整学习率、总步数与预热步数，避免只改一项导致训练不足或发散。规则可以用实验结果修订，修订后同步该节。以 `batch_size = 16`、`optimizer_lr = 1.0e-4`、`warmup = 500` 为基准，当批大小放大 $k = \text{batch\_size} / 16$ 倍时：

- **学习率缩放**：`--policy.optimizer_lr` 按 $1.0\times 10^{-4} \times \sqrt{k}$ 自动放大（`64 -> 2.0e-4`，`128 -> 2.83e-4`，`256 -> 4.0e-4`）。
- **总步数反推**：读取数据集 `meta/info.json` 的 `total_frames`（或 `--frames`），按目标轮数 `E`（`batch <= 64` 默认 `28`，`<= 128` 默认 `30`，`>= 256` 默认 `32`）计算 `steps = max(100, round(E * total_frames / batch_size))`。
- **预热步数联动**：Diffusion / SmolVLA 自动设置 `--policy.scheduler_warmup_steps = max(200, round(500 / sqrt(k)))`（ACT 使用常量学习率，自动跳过该参数避免 `draccus` 报错）。
- **硬件加速项**：默认开启 `--policy.use_amp=true`；Linux CUDA 环境自动追加 `--policy.compile_model=true`（可用 `--compile / --no-compile` 显式控制）。

常用训练预演与正式启动命令：

```bash
# 1. 不读数据集或指定数据集，预演完整命令与缩放超参（不启动 GPU，秒级退出）
./.venv/bin/python -m wormlab.cli train run \
  --preset diffusion_slim \
  --frames 14000 \
  --batch-size 64 \
  --dry-run

# 2. MacBook MPS 正式启动 41M 瘦身版 Diffusion 训练并同步 tee 写入日志
./.venv/bin/python -m wormlab.cli train run \
  --preset diffusion_slim \
  --dataset-root outputs/lerobot/funnel-2.1/train \
  --output-dir outputs/train/diffusion_slim_2.1 \
  --device mps \
  --batch-size 64 \
  --log-file outputs/logs/train_diffusion_slim_2.1.log

# 3. RTX 4090 / WSL2 启动大规模混合精度编译训练（支持 --extra 透传任意 LeRobot 参数）
./.venv/bin/python -m wormlab.cli train start \
  --preset diffusion_slim \
  --dataset-root outputs/lerobot/funnel-2.2/train \
  --output-dir outputs/train/diffusion_slim_2.2 \
  --device cuda \
  --batch-size 128 \
  --compile \
  --log-file outputs/logs/train_diffusion_slim_2.2.log \
  --extra "--save_freq=5000"
```

## 4. 训练日志健康判读与检查点核验

参照 `docs/模型训练与评测指南.md` 5.4 节标准检查训练收敛情况与模型产物契约：

```bash
# 解析训练日志（提取精确步数、Loss、Grad Norm、LR、单步耗时并做健康诊断）
./.venv/bin/python -m wormlab.cli train check-log outputs/logs/train_diffusion_slim_2.1.log
./.venv/bin/python -m wormlab.cli train check-log outputs/logs/train_act_funnel_2.0.log --json

# 扫描全部检查点或核验指定检查点（排查 v1 维度不兼容、279M 未瘦身与 drop_n_last_frames>0 陷阱）
./.venv/bin/python -m wormlab.cli train check-ckpt
./.venv/bin/python -m wormlab.cli train check-ckpt outputs/train/diffusion_slim_2.1/checkpoints/last/pretrained_model --strict
```

核心健康判据：
- **Diffusion Policy（瘦身版）**：去噪 `loss <= 0.02`（理想 `<= 0.015`），末尾 `grad_norm` 收敛于 `0.2–0.5`，可学习参数量约 `41.01M`。
- **ACT v2**：`steps >= 3000`（低于 3000 步易导致第 7 维 `clamp_free_end < 0.5` 到位不锁紧），`l1_loss <= 0.08`（理想 `0.04–0.08`），`kld_loss` 稳定在 `0.01–0.05`。
- **检查点契约**：`config.json` 与非空 `model.safetensors` 齐全，输入为 `[32]` 状态 + 双路 `[3, 160, 160]` 视觉深度特征，输出为 `[7]` 动作。

## 5. 低延迟推理服务与 Windows 4090 + WSL2 联调

### 5.1 启动检查点推理服务或脚本替身服务

```bash
# 启动 LeRobot 检查点低延迟推理服务（默认端口 8766，推荐开启 --fp16 --ddim-steps 8 --steps 4）
./.venv/bin/python -m wormlab.cli train serve \
  outputs/train/diffusion_slim_2.1/checkpoints/last/pretrained_model \
  --port 8766 --fp16 --ddim-steps 8 --steps 4

# 启动内置特权脚本替身策略服务用于链路联调（默认端口 8765，运行于 .venv）
./.venv/bin/python -m wormlab.cli train serve --policy servo --port 8765
./.venv/bin/python -m wormlab.cli train serve-scripted --policy teacher --port 8765
```

旧脚本 `tools/lerobot_policy_server.py`（供 `wormlab/serving.py` 窗口策略面板后台拉起）与 `tools/policy_server.py` 均已收敛为上述服务的兼容转发入口。

### 5.2 原生 Windows 3D 窗口 + WSL2 Ubuntu CUDA 黄金联调流程

在带 RTX 4090 的 Windows 11 工作站上，避免使用 WSLg 软渲染跑 3D 窗口，采用 HTTP 回环双端解耦架构：

1. **WSL2 Ubuntu 端（CUDA 训练与推理服务）**：
   - 在 WSL2 建立 `.venv-train`，安装 Linux CUDA 版 PyTorch 与 `requirements-train.txt`。
   - 训练完成后，在 WSL2 启动推理服务：
     ```bash
     .venv-train/bin/python -m wormlab.cli train serve \
       outputs/train/diffusion_slim_2.2/checkpoints/last/pretrained_model \
       --host 127.0.0.1 --port 8766 --device cuda --fp16 --ddim-steps 8 --steps 4
     ```
2. **原生 Windows 端（满帧 OpenGL 窗口 + 原生 Xbox 手柄 + 无辅助闭环评测）**：
   - 双击 `START.bat` 运行原生三维仿真窗口，或运行闭环评测直连共享回环地址 `http://127.0.0.1:8766`（不开 `--assist`，这样测到的才是模型独立闭环的成功率）。
   - 联调中如遇边缘偏离，按住手柄 `RT` 键人工接管拉回对准并录制（自动标记 `takeover=true`），回流并入下一版数据集完成 DAgger 闭环迭代。
