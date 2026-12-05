# WormLab 工具资产与分级验证速查表

完整机器可读定义见仓库 `tools/manifest.json`（`wormlab.tools-catalog/1`，每个条目含正式 `cli` 命令与兼容 `tools/*.py` 路径）。

## 1. 改动文件 → 验证范围映射（遵循 `AGENTS.md`）

统一调度命令：`./.venv/bin/python -m wormlab.cli ops checks --scope <范围>`

| 改动模块 | `ops checks --scope` | 核心执行内容 |
| --- | --- | --- |
| `wormlab/anchor_layout.py`、`wormlab/cli/asset.py`、`wormlab/cli/_asset_*.py` | `anchors` | `test_import_step.py`、`test_anchor_layout.py`、`test_assets.py`、`test_catalog.py` + `wormlab.cli asset audit` 快速校核 |
| `wormlab/catalog.py`、`wormlab/workbench_library.py`、`config/robots/*` | `assets` | `test_catalog.py`、`test_import_step.py`、`test_assets.py` + `ops verify library-entry` |
| `wormlab/kinematics.py`、`wormlab/posture.py`、`wormlab/planning.py`、`wormlab/scene.py` | `planning` | `test_kinematics.py`、`test_planning.py`、`test_docking_v034.py` |
| `wormlab/assist.py`、`wormlab/gamepad.py`、`wormlab/workbench_input.py` | `assist` | `test_assist.py` + `ops verify assist-entry`（改参数再跑 `eval assist`） |
| `wormlab/skills/*`、`wormlab/tasks.py`、`wormlab/templates.py`、`wormlab/workbench_tasks.py` | `tasks` | `test_skills.py`、`test_scenarios_stage.py`、`test_wing.py` + `ops verify task-entry`（并跑相关 `eval benchmark --only`） |
| `wormlab/calibration.py`、`wormlab/space.py`、`wormlab/backend/bench.py`、`wormlab/workbench_calibration.py` | `calibration` | `test_calibration.py`、`test_space.py`、`ops calibrate` + `ops verify calibration-entry` |
| `wormlab/recording.py`、`wormlab/demonstrations.py`、`wormlab/library.py`、`wormlab/exporting.py`、`wormlab/cli/data.py` | `data` | `test_demonstrations.py`、`test_episode_v3.py`、`test_exporting.py` + `ops verify review-entry`（改数据页跑 `ops verify data-entry`） |
| `wormlab/policy.py`、`wormlab/policies.py`、`wormlab/serving.py`、`wormlab/evaluation.py`、`wormlab/cli/train.py`、`wormlab/cli/eval.py` | `policy` | `test_policy.py`、`eval policy --policy local:servo --privileged --seeds 100-103` + `ops verify policy-entry` |
| `wormlab/hud.py`、`wormlab/workbench.py`、界面文案或样式 | `ui` | `ops verify hud-text-layout`、`ops verify ui-controls`、`ops verify manual-controls` |
| `docs/*.md` | `docs` | `ops docs --check` + `test_docs.py` |
| `wormcontrol/*`、`config/wormcontrol/*` | `wormcontrol` | `pytest tests/wormcontrol` + `tools/wormcontrol/smoke_ui.py` |

## 2. 技能与能力专项评测命令（`wormlab.cli eval`）

| 能力域 | 统一 CLI 命令 | 输出位置 |
| --- | --- | --- |
| 多星故障基准 | `./.venv/bin/python -m wormlab.cli eval benchmark [--list \| --only <前缀>]` | `outputs/benchmark/report.md` |
| 手动对接辅助对比 | `./.venv/bin/python -m wormlab.cli eval assist` | `outputs/evaluation/assist.json` |
| 抵近观察几何遍历 | `./.venv/bin/python -m wormlab.cli eval observe` | `outputs/evaluation/observe.json` |
| 模块抓取摆放遍历 | `./.venv/bin/python -m wormlab.cli eval grasp` | `outputs/evaluation/grasp.json` |
| 插座偏移柔顺插拔 | `./.venv/bin/python -m wormlab.cli eval insert` | `outputs/evaluation/insert.json` |
| 太阳翼卡滞推展遍历 | `./.venv/bin/python -m wormlab.cli eval wing` | `outputs/evaluation/wing.json` |
| 规划耗时串行基准 | `./.venv/bin/python -m wormlab.cli eval planning` | `outputs/performance_v036/` |
| 策略闭环对比规划基线 | `./.venv/bin/python -m wormlab.cli eval policy --policy local:servo --privileged --seeds 100-111` | `outputs/evaluation/` |

## 3. 录制与训练参数速查（S1 阶段的当前默认值）

取值来源：`docs/训练规模化规划.md` 与 `docs/模型训练与评测指南.md`。这些是当前阶段的默认值，不是不变量；有实验依据时可以调整，并在上述文档里记下新取值与依据。

### 3.1 `python -m wormlab.cli data record` 核心参数

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `--count` / `--first-seed` | `20` / `0` | 录制条数与起始随机种子（种子决定场景槽位、锚点偏置、初偏角、光照、相机偏置与温差阻尼） |
| `--mix` | `none` | 设为 `s1` 时启用 20 槽位确定性跨场景双端配比（`01_ground` 40%、`02_wall` 30%、`03_transition` 15%、`09_cylinder` 15%，覆盖 A/B 支撑） |
| `--base` / `--support` | `01_ground` / `A` | 未设 `--mix` 时按逗号分隔场景列表与 `A` / `B` / `AB` 轮询 |
| `--robot` | `default` | 机器人型号 ID（如 `default`、`anchor_05m`、`worm_2_0_077`） |
| `--workers` | `1` | `spawn` 多进程并发采集数（Mac 推荐 `4`，24 核 4090 主机推荐 `8~12`），完成后主进程统一写 `index.json` |
| `--compact` / `--full` | `--compact` | 紧凑模式直存 `160×160` 中心 RGB + `400/120/40 mm` 三量程 uint8 可视深度 PNG，锁紧触发留 `HOLD = 5` 帧立停（单条约 `3.3 MB`，与全量导出样本逐位一致） |

### 3.2 四参数联动训练超参表（`python -m wormlab.cli train presets / run`）

| 硬件平台 | `batch_size` | `optimizer_lr` | `steps` 公式 | `scheduler_warmup_steps` | 默认附加参数 |
| --- | --- | --- | --- | --- | --- |
| 参考小批 | `16`（`1×`） | `1.0e-4` | `28 × N_frames / 16` | `500` | `--policy.use_amp=true` |
| Apple MPS | `64`（`4×`） | `2.0e-4` | `28 × N_frames / 64` | `250` | `--policy.use_amp=true --num_workers=4` |
| RTX 4090 | `128`（`8×`） | `2.83e-4` | `30 × N_frames / 128` | `200` | `--policy.use_amp=true --policy.compile_model=true --num_workers=6` |
