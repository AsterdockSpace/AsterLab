---
name: wormlab-dev-toolkit
description: WormLab 统一模块化 CLI 总览调度、跨领域技能导航、离屏场景诊断、无头任务与基准评测、VLA 数据策略流水线及分级回归验证。当需要在 WormLab 或 wormControl 中查找可复用 CLI 命令或工具脚本、路由至五大领域技能、诊断规划/逆解/碰撞原因、或按 AGENTS.md 选择改动范围执行回归验证时使用。
---

# WormLab 统一 CLI 导航与分级验证工具箱

目标：通过统一命令行 `python -m wormlab.cli <domain> <command>` 与 `tools/manifest.json` 登记的工具，完成资产构建巡检、数据工程、策略训练服务、闭环评测与按改动范围的回归验证。本技能只做导航，各领域的细节以对应技能为准。

## 领域专项 Skills 索引与按需加载参考

遇到具体领域深度工作流时，按需读取对应领域 Skill；查阅改动范围映射表与超参速查表时读取 [tools_and_verification.md](./references/tools_and_verification.md)：

| 领域 | 统一 CLI 入口 | 专项 Skill | 适用场景 |
| --- | --- | --- | --- |
| `asset` | `python -m wormlab.cli asset ...` | [wormlab-asset](../wormlab-asset/SKILL.md) / [wormlab-spacecraft-anchors](../wormlab-spacecraft-anchors/SKILL.md) | 2.0 多缩比机械臂 STEP 网格、卫星 STEP 导入、跨表面锚点重排、80 mm 通道校核与六面八宫格巡检 |
| `data` | `python -m wormlab.cli data ...` | [wormlab-data](../wormlab-data/SKILL.md) | 多场景紧凑录制、片段索引校验、DAgger 接管旁挂标注、防泄漏划分与 LeRobot v3 导出 |
| `train` | `python -m wormlab.cli train ...` | [wormlab-train](../wormlab-train/SKILL.md) | ACT / 瘦身版 Diffusion / SmolVLA 预设与批大小联动缩放训练、日志与检查点核验、策略 HTTP 服务 |
| `eval` | `python -m wormlab.cli eval ...` | [wormlab-eval](../wormlab-eval/SKILL.md) | 策略无辅助闭环评测、五项机构专项技能评测、规划耗时基准与整星多任务基准 |
| `ops` | `python -m wormlab.cli ops ...` | [wormlab-ops](../wormlab-ops/SKILL.md) | 无头任务执行与故障注入、实验台标定、分级回归检查、窗口分项验收、文档配图与离线源码打包 |
| 写作 | — | [wormlab-writing](../wormlab-writing/SKILL.md) | 对外报告、白皮书与独立展示网页的写作与排版 |

## 工作约定

- **先找现成命令**：视角截图、逆解探测、路线试跑等常见诊断已有 `python -m wormlab.cli <domain> <cmd>` 子命令（`tools/*.py` 是兼容入口），先查 `ops checks --list` 和各领域 `--help`。现有命令不够用时，可以在仓库外或 `outputs/scratch/` 写临时脚本，不入库；同类探测反复用到时再整理成子命令。
- **两套环境**：仿真、规划、界面与评测用 `./.venv/bin/python`；LeRobot 导出、训练与检查点服务用 `.venv-train/bin/python`（经 `wormlab.cli data export` 与 `wormlab.cli train` 调用时自动转发）。不往 `.venv` 装 PyTorch 或 LeRobot。
- **按范围验证**：日常改动按受影响模块运行对应测试与分项检查；全量各内置场景双轮验收只在用户要求发版或整体验收时运行。
- **清单与文档同步**：增删 `tools/` 下的脚本时同步 `tools/manifest.json` 与 `tools/README.md`；改了 `DOCUMENTS` 登记的内部规范 Markdown 后运行 `python -m wormlab.cli ops docs` 更新同名 `.html`。对外报告的写作见 [wormlab-writing](../wormlab-writing/SKILL.md)。

## 1. 自动识别改动并执行分级预检

根据当前工作区 `git status` 自动推导受影响的检查范围、校验工具清单完整性并执行对应回归：

```bash
# 预览推荐执行的检查范围与命令
./.venv/bin/python .agents/skills/wormlab-dev-toolkit/scripts/preflight.py --plan

# 执行推导出的分级回归检查与文档/清单一致性校验
./.venv/bin/python .agents/skills/wormlab-dev-toolkit/scripts/preflight.py --run
```

也可直接通过 `ops checks` 按范围运行：

```bash
./.venv/bin/python -m wormlab.cli ops checks --list
./.venv/bin/python -m wormlab.cli ops checks --validate-manifest
./.venv/bin/python -m wormlab.cli ops checks --scope planning,anchors,docs
./.venv/bin/python -m wormlab.cli ops checks --copy-audit
```

## 2. 高频诊断与无头执行命令速查

- **查询全部可用机器人缩比档位 / 基准用例 / 验收目标**：
  ```bash
  ./.venv/bin/python -m wormlab.cli asset robot-step --list-scales
  ./.venv/bin/python -m wormlab.cli eval benchmark --list
  ./.venv/bin/python -m wormlab.cli ops verify --list
  ```
- **场景/卫星六面视觉巡检、第一视角与初始碰撞体检**：
  ```bash
  ./.venv/bin/python -m wormlab.cli asset inspect assets/satellites/geo_box --robot worm_2_0_077
  ```
- **锚点 80 mm 对接通道、碰撞几何对与路线可规划性诊断**：
  ```bash
  ./.venv/bin/python -m wormlab.cli asset audit assets/satellites/geo_box --robot default,worm_2_0_077 --fast
  ```
- **无窗口运行任务或一句话指令（支持任意型号与故障注入）**：
  ```bash
  ./.venv/bin/python -m wormlab.cli ops run-task "走到 向阳面中，观察 大口径红外相机" --scene assets/imported/t5_envelope --robot worm_2_0_077
  ```
- **运行多卫星基准用例（校验末态卫星静止 `< 0.05 °/s`）**：
  ```bash
  ./.venv/bin/python -m wormlab.cli eval benchmark --only patrol
  ```

## 3. 数据、训练与评测

这条流水线（录制 → 划分 → 导出 → 训练 → 服务 → 无辅助评测）的命令与当前默认值分别在 [wormlab-data](../wormlab-data/SKILL.md)、[wormlab-train](../wormlab-train/SKILL.md) 与 [wormlab-eval](../wormlab-eval/SKILL.md)；做法与依据见 `docs/训练规模化规划.md` 和 `docs/模型训练与评测指南.md`。

