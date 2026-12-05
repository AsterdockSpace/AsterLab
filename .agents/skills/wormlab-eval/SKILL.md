---
name: wormlab-eval
description: WormLab 评测基准、策略模型无辅助闭环评测、五项机构专项技能指标与整星多任务基准调度。当需要评测 ACT / Diffusion 策略的独立表现（不开 --assist）、对比规划器基线、运行机构与技能评测（对接辅助/抵近观察/模块抓放/柔顺插拔/太阳翼推展）、复测规划耗时或运行整星多任务基准（含末态静止校核）时使用。
---

# WormLab 统一评测与基准领域指南 (eval)

目标：统一调度策略模型闭环对照评测、五项机构专项技能指标评测、规划耗时基准以及占位卫星上的整星多任务基准。入口是 `python -m wormlab.cli eval <subcommand>`，`tools/*.py` 是兼容入口。

## 两套环境

- **仿真评测环境**：所有涉及 MuJoCo 动力学仿真、控制器、视觉渲染与规划器的评测，在仿真环境 `./.venv/bin/python` 下运行。
- **训练/推理环境**：LeRobot / ACT / Diffusion 策略服务进程（`tools/lerobot_policy_server.py`）运行在独立 `.venv-train/bin/python` 环境中。
- **轻量的 `--help`**：`wormlab/cli/eval.py` 及其兼容入口在模块顶层不导入 `mujoco`、`PySide6`、`scipy`，所以 `--help` 与 `benchmark --list` 在两套环境下都能立即返回；重型依赖放在函数内部按需导入。

---

## 统一 CLI 与兼容入口映射

| 子命令 (`python -m wormlab.cli eval <cmd>`) | 兼容旧脚本 (`tools/<script>.py`) | 评测范围与核心职责 |
|---|---|---|
| `policy` | `tools/evaluate_policy.py` | 策略与规划基线闭环对照评测（记录成功率、末端偏差、用时、被拒数） |
| `assist` | `tools/evaluate_assist.py` | 脚本操作员有无对接辅助对比与整轮路线行走完成度评测 |
| `observe` | `tools/evaluate_observe.py` | 内置场景逐锚点抵近观察可达性与相机画面成像像素误差校验 |
| `grasp` | `tools/evaluate_grasp.py` | 多位姿与偏航角下模块夹取、提起、保持与放回偏差评测 |
| `insert` | `tools/evaluate_insert.py` | 插座偏差下刚性 vs 柔顺（力控让位）插拔能力与接触力评测 |
| `wing` | `tools/evaluate_wing.py` | 多卡滞角与脱开力矩下太阳翼自主展开 vs 机械臂背面推展评测 |
| `planning` | `tools/benchmark_planning.py` | 固定规划输入集串行耗时基准复测（无轨迹缓存） |
| `benchmark` | `tools/run_benchmark.py` | 占位卫星整星并行基准与末态静止校核（`--list` 列出全部用例） |

---

## 1. 策略闭环评测与对照基线 (`policy`)

评测策略模型在未见布置下的对接能力，由规划器在完全相同布置下执行作为基线对照。

### 评测时不开对接辅助

> [!IMPORTANT]
> 评估模型能力时不开 `--assist`。对接辅助会在末端进入对接通道后纠正姿态与速度，掩盖策略自身的漂移与位姿偏差；开着辅助得到的结果不能算作策略独立完成的成绩。

### 测试类别与命令示例

评测类别（`--category`）：
- `new_position`（默认）：地面场景已见技能在新随机位置。
- `unseen_scene`：墙面场景未见布置。
- `support_b`：换支撑至 B 端后的反向对接。

```bash
# 规划器基线单独评测（无策略）
./.venv/bin/python -m wormlab.cli eval policy --seeds 100-111

# 策略模型与规划器对照评测（指定种子范围）
./.venv/bin/python -m wormlab.cli eval policy --policy http://127.0.0.1:8765 --seeds 100-111

# 策略模型与规划器对照评测（指定数据集测试分区）
./.venv/bin/python -m wormlab.cli eval policy --policy http://127.0.0.1:8765 --dataset outputs/episodes/dock_demos/datasets/dock-0.1.json

# 墙面场景测试（训练集含墙面时不算未见场景）
./.venv/bin/python -m wormlab.cli eval policy --policy http://127.0.0.1:8765 --seeds 100-103 --category unseen_scene

# 评测推演同时录制片段（用于错题回流与下轮训练）
./.venv/bin/python -m wormlab.cli eval policy --policy http://127.0.0.1:8765 --seeds 100-111 --record outputs/episodes/rollouts
```

评测产物输出至 `outputs/evaluation/policy_<name>.json`。

---

## 2. 五项机构专项技能评测

### 2.1 对接辅助与行走完成度 (`assist`)
评测操作员模型在有无对接辅助下的对接成功率、耗时与拒绝数，以及全场景整轮行走路线完成度：
```bash
./.venv/bin/python -m wormlab.cli eval assist --hands 2 --only 01_ground 02_wall
```
输出报告至 `outputs/evaluation/assist.json`。

### 2.2 抵近观察可达性与成像质量 (`observe`)
逐锚点行走至前序工位并执行抵近观察，校核目标插座在渲染图像中的像素定位误差：
```bash
# 全部内置场景
./.venv/bin/python -m wormlab.cli eval observe

# 针对指定场景或特定目标
./.venv/bin/python -m wormlab.cli eval observe 01_ground 04_obstacles
./.venv/bin/python -m wormlab.cli eval observe 07:t4 08:m04
```
输出报告至 `outputs/evaluation/observe.json`（局部运行保存至 `observe_partial.json`）。

### 2.3 模块抓取、提起与放回 (`grasp`)
在多种安装位置与偏航角（0°, 45°, 90°, 135°）下，评测夹爪的夹持力、提起滑移量与放回定位偏差：
```bash
./.venv/bin/python -m wormlab.cli eval grasp
```
输出报告至 `outputs/evaluation/grasp.json`。

### 2.4 插座偏移柔顺插拔 (`insert`)
在 0~6 mm 径向偏移与多个角度方向下，评测刚性插拔 vs 力控柔顺让位插拔的成功率与接触力峰值：
```bash
./.venv/bin/python -m wormlab.cli eval insert
```
输出报告至 `outputs/evaluation/insert.json`。

### 2.5 太阳翼展开与推展辅助 (`wing`)
在不同卡滞角度（20°, 35°, 50°, 65°）与阻力矩（0.3~4.8 N·m）下，评测太阳翼自主展开与机械臂推展展开能力：
```bash
./.venv/bin/python -m wormlab.cli eval wing
```
输出报告至 `outputs/evaluation/wing.json`。

---

## 3. 规划耗时基准复测 (`planning`)

基于固定规划输入集（`docs/records/planning_benchmark_v036/inputs.json`）执行串行耗时基准测量，不使用轨迹缓存，确保算法改进的耗时对比公正有效：
```bash
./.venv/bin/python -m wormlab.cli eval planning --name optimized --repeats 3
```
输出报告至 `outputs/performance_v036/<name>.json`。

---

## 4. 整星多任务基准 (`benchmark`)

覆盖占位卫星资产（如 `leo_flat`、`geo_box`、`ir_scope`、`compute_large`）上的典型无人值守任务，用例清单以 `eval benchmark --list` 为准。

### 4.1 毫秒级免仿真清单速查 (`--list`)
无需启动 MuJoCo 仿真即可列出全部用例 ID、星体资产、任务类型、注入故障及预期判定：
```bash
./.venv/bin/python -m wormlab.cli eval benchmark --list
```

### 4.2 判定标准

> [!IMPORTANT]
> **末态静止判据 (动量守恒)**：
> 机器人任务停止后，航天器姿态残余角速度低于 **`0.05 °/s`（`REST_DEG_S`）** 才判为通过。
> 机器人已停下而卫星还在转，说明仿真里有不该有的外力或动量没有平衡，先查原因，不放宽判据。

> [!NOTE]
> **故障注入与预期停机**：
> - 失效锚点用例（`walk_geo_box_anchor_failed`, `patrol_geo_box_anchor_failed`）：机械臂遇到失效锚点只允许进入一次保持，随后自动识别失效并重规划避让。
> - 重度卡滞用例（`deploy_leo_flat_wing_jammed`）：注入 4.8 N·m 阻力矩，机械臂触力超限后预期安全停机并报告“无法推动”，结果判为通过。

### 4.3 运行基准与进程并行

```bash
# 快速运行指定前缀的用例（如巡检类或行走类）
./.venv/bin/python -m wormlab.cli eval benchmark --only patrol
./.venv/bin/python -m wormlab.cli eval benchmark --only walk --workers 3

# 运行太阳翼展开类用例
./.venv/bin/python -m wormlab.cli eval benchmark --only deploy

# 运行全量整星基准（耗时十余分钟）
./.venv/bin/python -m wormlab.cli eval benchmark --workers 3
```
基准测试报告输出至 `outputs/benchmark/report.md` 与 `outputs/benchmark/report.json`。

---

## 5. 代码位置

1. 评测本身的逻辑在 `wormlab/evaluation.py`（策略闭环）与 `wormlab/benchmark.py`（整星基准）；`wormlab/cli/eval.py` 负责命令行参数、调度与报告输出。
2. `tools/*.py` 只转发到 `wormlab.cli eval`，不在里面另写逻辑。
3. 调整参数或扩展报告字段时，保持与 `wormlab/workbench_evaluation.py` 窗口界面的解析一致。
