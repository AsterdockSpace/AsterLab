---
name: wormlab-data
description: WormLab 数据采集、片段库索引校验、录后回看与 DAgger 接管标注、防泄漏数据集划分及 LeRobot v3 导出核验规范。当需要批量录制漏斗纠偏示范、检查或标注 outputs/episodes 片段、构建 train/val/test 清单、在 .venv-train 下导出或核验 LeRobot 数据集、或治理 outputs/ 历史产物时使用。
---

# WormLab 数据工程与 LeRobot 导出流水线

统一命令行入口为 `python -m wormlab.cli data <command>`（实现在 `wormlab/cli/data.py`，底层核心位于 `wormlab/demonstrations.py`、`wormlab/library.py` 与 `wormlab/exporting.py`；旧脚本 `tools/generate_demos.py`、`tools/dataset.py`、`tools/export_lerobot.py` 作为向后兼容转发入口保留）。

## 底线

下面四条来自 AGENTS.md，保护数据的可信度，不随实验调整：

1. **两套环境**：`record`（`generate`）、`index`（`stats`）、`review`（`annotate`）、`split`（`build`）在仿真环境 `./.venv/bin/python` 运行；`export` 在训练环境 `.venv-train/bin/python` 运行。从 `.venv` 调用 `python -m wormlab.cli data export` 时，CLI 经 `ensure_train_python` 自动切到 `.venv-train`。
2. **录下的数据不改写**：废弃标记（`discarded`）、原因、标签、人工接管区间（`takeover`）与阶段分段（`segments`）只写入片段旁的 `labels.json`（`wormlab.labels/1`），不改 `observations.jsonl`、`metadata.json` 或图像文件。
3. **按整条片段划分**：训练、验证、测试集以整条片段为最小单位，不按帧切分，否则相邻时间步会泄漏。评估泛化时优先用 `--by target`（30 mm 目标位置网格隔离）或 `--by scene`（跨表面隔离）。
4. **内容变了就升版本**：清单用 `fingerprint_sha256` 阻止同版本号覆盖不同内容，改了内容就升 `--version`。

## 当前默认值

以下是 S1 阶段的做法，依据见 `docs/训练规模化规划.md`。有实验依据时可以调整，调整后在该文档里记下新取值和原因。

- **紧凑录制（`--compact`，默认开启）**：直接保存 `160×160` 中心裁剪 RGB 与 `400 / 120 / 40 mm` 三量程 8 位深度图，锁紧门控触发后保留 `HOLD = 5` 帧即停止仿真，跳过约 44 秒的静止交接。单条约 3.3 MB，导出的训练样本与全量模式逐位一致。需要全幅画面或完整交接过程时传 `--full`（单条约 52 MB）。
- **多场景配比（`--mix s1`）**：20 个槽位确定性分配，`01_ground` 40%、`02_wall` 30%、`03_transition` 15%、`09_cylinder` 15%，A/B 两端支撑均衡。规模化规划约定不在单一场景、无扰动轨迹上录超过约 300 条同质片段；扩大规模时同步引入多表面、光照等随机化（见该文档第 3 章）。

## 标准工作流与命令速查

### 1. 多场景紧凑并行录制（`record` / `generate`）

```bash
# S1 跨场景双端紧凑并行录制（--workers 按性能核数选，M3 Pro 约 4–6，i9-13900K 约 8–12）
./.venv/bin/python -m wormlab.cli data record \
  --count 200 --first-seed 0 --mix s1 --workers 4 \
  --out outputs/episodes/funnel_s1

# 指定特定场景列表、双端交替与机器人型号采集
./.venv/bin/python -m wormlab.cli data record \
  --count 8 --base 01_ground,02_wall --support AB --robot anchor_05m \
  --out outputs/episodes/anchor05_smoke
```

### 2. 片段库索引、筛选统计与完整性校验（`index` / `stats`）

```bash
# 重建 index.json 并逐帧打开图像校验 SHA-256 与流完整性
./.venv/bin/python -m wormlab.cli data index outputs/episodes/funnel_s1 --check

# 按键值条件筛选统计（逗号表示多值或关系）
./.venv/bin/python -m wormlab.cli data index outputs/episodes/funnel_s1 \
  outcome=success scene_base=01_ground,02_wall --list
```

### 3. 回看元数据与 DAgger 接管标注（`review` / `annotate`）

在窗口中按住手柄 `RT` 或点击“人工接管”拉回偏离轨迹时，录制帧自动带 `takeover=true`；也可在录后通过 `review` / `annotate` 检视样本数、时长、支撑端、接管帧数与控制器阶段，或补充区间标注（供 S2 阶段对纠偏帧赋予 3–5 倍训练权重）：

```bash
# 查看单条片段回看元数据（样本数、时长、支撑端、接管统计与控制器阶段切分）
./.venv/bin/python -m wormlab.cli data review outputs/episodes/funnel_s1/dock_to_anchor_00000

# 标记人工接管区间、业务分段与标签（仅写 labels.json）
./.venv/bin/python -m wormlab.cli data annotate outputs/episodes/funnel_s1/dock_to_anchor_00003 \
  --takeover 42:68 --segment 0:41:接近 --tag dagger,wall_edge

# 按控制器运行阶段自动生成分段，或弃用/恢复异常片段
./.venv/bin/python -m wormlab.cli data annotate outputs/episodes/funnel_s1/dock_to_anchor_00004 --auto-stages
./.venv/bin/python -m wormlab.cli data annotate outputs/episodes/funnel_s1/dock_to_anchor_00005 --discard --reason 遮挡超限
./.venv/bin/python -m wormlab.cli data annotate outputs/episodes/funnel_s1/dock_to_anchor_00005 --keep
```

### 4. 按目标网格防泄漏划分清单（`split` / `build`）

```bash
./.venv/bin/python -m wormlab.cli data split outputs/episodes/funnel_s1 outcome=success \
  --name funnel --version 2.2 --by target --shares 0.8 0.1 0.1 \
  --note "S1 四场景双端紧凑示范，按 30mm 目标网格隔离"
```

生成的版本化清单位于 `outputs/episodes/funnel_s1/datasets/funnel-2.2.json`（`wormlab.dataset/1`）。

### 5. LeRobot v3 导出与回读一致性核验（`export`）

导出契约为 `wormlab.lerobot_export/2`（10 Hz，`observation.images.active_end` 与 `observation.images.active_end_depth` 双路 `160×160` H.264 `crf=18` 视频、朝外末端对接系 32 维物理不变 `observation.state`、7 维局部 `action`），采用进程内内存流式编码（`streaming_encoding=True`）与多线程异步预解码（`--threads`）。默认 `--trim lock` 在首次请求锁紧后保留 `HOLD = 5` 帧截断（配套训练 Diffusion Policy 时要传 `--policy.drop_n_last_frames=0`，否则 LeRobot 默认会裁掉末尾的锁紧样本）：

```bash
# 导出并自动通过 LeRobotDataset + DataLoader 执行首中尾帧回读误差校验（状态/动作误差 < 1e-6）
./.venv/bin/python -m wormlab.cli data export \
  outputs/episodes/funnel_s1/datasets/funnel-2.2.json --out outputs/lerobot

# 秒级核验已有导出目录的 export.json、meta/wormlab.json、meta/info.json 与分片文件完整性
./.venv/bin/python -m wormlab.cli data export --verify-only outputs/lerobot/funnel-2.2
```

## `outputs/` 产物生命周期治理规范

遵循 `docs/训练规模化规划.md` 第 4.3 节维护磁盘健康：

- **受保护基线（被新版本替代前不删）**：当前最新验收通过的 `outputs/lerobot/<名称>-<版本>/` 导出包、对应的 `datasets/<名称>-<版本>.json` 清单、当前各路线最优模型检查点，以及 `outputs/evaluation/` 与 `outputs/logs/` 下的正式评测与训练日志；正在后台导出或训练的目录不要动。
- **验证后瘦身与历史清理**：新一版数据集完成 `export` 并通过 `export.json` 回读校验（`--verify-only` 返回 `valid: true`）及无辅助闭环评测验收后，及时清理已被替代的旧版中间导出目录与试验存档。如需对已完成导出的紧凑片段归档瘦身，可清理图像子目录，仅保留 `metadata.json`、`scene.json`、`robot_config.json`、`observations.jsonl` 与 `labels.json`（窗口回看依靠关节角三维实时重绘，无需磁盘 PNG 原图）。
- **跨机同步**：在开发机与 4090 训练机之间同步数据时，仅传输 `outputs/lerobot/<名称>-<版本>/` 压缩包与数据集清单 JSON，不传输原始 PNG 片段目录。
