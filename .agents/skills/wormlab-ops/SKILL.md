---
name: wormlab-ops
description: 无头任务执行、故障注入与容错验证、实验台巡测标定平差、按 AGENTS.md 范围分级回归验证、窗口分项验收调度、核心技术文档 HTML 编译同步、窗口截屏与矢量配图生成以及源码离线发布打包。当需要无窗口运行任务 JSON / 自然语言指令、模拟太阳翼卡死等故障注入、解算带偏差实验台并生成保守避障场景、执行分级回归测试、审计 tools 清单与文案、生成技术文档网页与配图、或构建 Windows / macOS 离线发布包时使用。
---

# WormLab 统一运维与验证体系 (wormlab-ops)

目标：通过统一模块化 CLI `python -m wormlab.cli ops <command>` 提供全套自动化运维与工程化交付能力，涵盖无头任务与故障注入、实验台标定平差、分级回归检查与分项验收调度、技术文档与配图同步、以及跨平台源码发布打包。跨领域分级验证映射详见 [tools_and_verification.md](../wormlab-dev-toolkit/references/tools_and_verification.md)。

统一入口契约：`python -m wormlab.cli ops <command> [options]`，兼容对应 `tools/*.py` 转发入口。

---

## 设计约定

1. **轻量的 `--help`**：`wormlab/cli/ops.py` 与 `wormlab/cli/_ops/*.py` 在模块顶层不导入 `mujoco`、`PySide6`、`torch`、`scipy` 等重型依赖，`--help` 在 `.venv` 与 `.venv-train` 下都能立即返回；重型依赖在函数内部按需导入。
2. **单一实现**：运维与验证脚本的逻辑在 `wormlab/cli/_ops/`，对应的 `tools/*.py` 只做转发并重导出测试用到的符号。
3. **按范围验证**：日常小改动不跑全量双轮验收或无关的窗口脚本，按改动模块用 `ops checks --scope <scope>` 选择检查（多个范围的 `pytest` 目标会合并去重）。
4. **文档**：`build_tech_doc.py` 的 `DOCUMENTS` 登记的内部规范网页由 `docs/*.md` 编译生成，与 Markdown 保持一致。对外报告、白皮书与展示网页（如 `docs/2.0演示.html`、`docs/AsterWorm*.html`）是独立设计的 HTML，不在 `DOCUMENTS` 里，`ops docs --pdf` 只负责把它们渲染成 PDF；写这类文档时读 [wormlab-writing](../wormlab-writing/SKILL.md)。操作手册配图用窗口自身画面合成，技术方案与研发规划配图由矢量绘制脚本生成。

---

## 1. 无头任务执行与故障注入 (`ops run-task`)

用于在无图形界面（如 CI/CD 或远程无头环境）下加载场景或航天器资产与机器人型号，解析并执行任务文件（JSON）或自然语言一句话指令，并支持注入结构性故障（如太阳翼卡滞、锚点失效等）。

### 命令行语法
```bash
# 执行自然语言任务指令
python -m wormlab.cli ops run-task "走到 地面 3，然后走到 地面 1" --scene scenes/01_ground.json

# 执行任务 JSON 文件并指定默认机器人型号
python -m wormlab.cli ops run-task tasks/取回展示牌.json --scene scenes/03_transition.json --robot default

# 在占位卫星资产上指定 2.0 缩比机械臂型号执行副翼展开，并注入太阳翼卡滞故障（卡在 35°，阻力力矩 0.6 N·m）
python -m wormlab.cli ops run-task tasks/卫星上展开副翼.json --scene assets/satellites/leo_flat \
  --robot worm_2_0_077 \
  --faults '[{"kind":"wing_stuck","wing":"w1","at_deg":35,"torque_nm":0.6}]' \
  --out outputs/task_run.json
```

### 选项说明
- `task`：位置参数，任务 JSON 路径（如 `tasks/卫星上展开副翼.json`、`tasks/展开太阳翼.json`、`tasks/抓取模块.json`、`tasks/插拔.json`）或自然语言一句话（如“走到 地面 3”）。
- `--scene`：场景文件路径（如 `scenes/01_ground.json`、`scenes/examples/solar_wing.json`）或航天器资产目录（如 `assets/satellites/leo_flat`、`assets/satellites/geo_box`）。
- `--robot`：机器人型号 ID（`default`、`worm_2_0`、`worm_2_0_077`、`worm_2_0_062`、`worm_2_0_047`、`anchor_05m`）或配置 JSON 路径（如 `config/robots/worm_2_0_077.json`）。
- `--faults`：注入故障 JSON 列表字符串。
- `--out`：可选，将执行事件与结构化结果保存为 JSON 文件。

---

## 2. 实验台标定解算与未观测空间保守避障 (`ops calibrate`)

用于在带锚点安装偏差（位置/姿态毫米/度级偏移）与未标记未知障碍物（如未在图纸标出的横梁）的仿真实验台上，通过脚本操作员闭环巡测、测距网格记录与最小二乘平差解算，输出带未观测空间保守避障盒的校准场景。

### 命令行语法
```bash
# 默认基准场景标定
python -m wormlab.cli ops calibrate --base ground_rectangle --seed 3

# 禁用未知横梁对比测试
python -m wormlab.cli ops calibrate --no-beam

# 禁用末端测距传感器（仅以机械臂本体扫描包络作为已知安全空间）
python -m wormlab.cli ops calibrate --no-range-sensor
```

### 标定产物与工作流
1. 输出校准场景至 `outputs/calibration/<bench>/scene.json`（未看过的空间自动列为 `unseen` 避障包围盒，初始间隙加倍）。
2. 输出空间离散占用网格至 `outputs/calibration/<bench>/space.npz`。
3. 详细平差与对比报告输出至 `outputs/calibration/<bench>/report.json`（包含测距击中数、闭环平差残差、真值对比等）。

---

## 3. 分级回归检查与资产/文案审计 (`ops checks`)

依据 `AGENTS.md` 与 `tools/manifest.json` 的范围约定调度针对性测试与静态校验；当同时指定多个范围时自动将全部 `pytest` 目标保序去重合并为单次调用，消除重复测试与冷启动开销。

### 常用命令
```bash
# 1. 查看工具资产目录与分级检查范围 (可选分类：asset, task, data_policy, evaluation, verification, docs_release, wormcontrol)
python -m wormlab.cli ops checks --list
python -m wormlab.cli ops checks --list --category docs_release

# 2. 校验 tools/ 下全部脚本与 tools/manifest.json 一致性
python -m wormlab.cli ops checks --validate-manifest

# 3. 审计界面中文硬编码分布并校验核心文档 HTML 同步状态
python -m wormlab.cli ops checks --copy-audit

# 4. 按改动范围执行分级检查 (支持 --dry-run 仅查看合并后的执行计划)
python -m wormlab.cli ops checks --scope docs --dry-run
python -m wormlab.cli ops checks --scope planning,anchors,assets,docs
```

### 检查范围 (`--scope`) 完整映射速查
- `anchors`：多表面锚点重排、STEP 资产导入与多型号对接通道校验。
- `assets`：资源页、型号切换、场景列表与 STEP 导入入口。
- `planning`：运动学、碰撞间隙、姿态代价与轨迹规划。
- `assist`：手动操控、对接辅助与手柄输入。
- `tasks`：技能、成套任务模板、作业部与太阳翼展开（`tests/test_skills.py`、`tests/test_scenarios_stage.py`、`tests/test_wing.py` 及 `tools/verify_task_entry.py`）。
- `calibration`：实验台标定、未观测空间与支撑交接（`tests/test_calibration.py`、`tests/test_space.py`、`tools/calibrate_bench.py` 及 `tools/verify_calibration_entry.py`）。
- `data`：录制、自动示范、片段库与 LeRobot 导出。
- `policy`：策略客户端、替身服务与闭环评测。
- `ui`：窗口样式、HUD 文本宽度、暂停与手动交互。
- `docs`：核心文档与同名 HTML 网页一致性及链接完整性（`tools/build_tech_doc.py --check` + `tests/test_docs.py`）。
- `wormcontrol`：真机手柄上位机单测与离屏界面冒烟。

---

## 4. 统一分项验收调度 (`ops verify`)

把各窗口分项验收模块收在一个入口下，用短名调度并透传参数；完整清单以 `ops verify --list` 为准。

### 查看所有分项验收目标
```bash
python -m wormlab.cli ops verify --list
```

### 分项验收目标
| 短名目标 | 对应底层模块 | 核心检验内容 |
| :--- | :--- | :--- |
| `ui-controls` | `verify_ui_controls` | 空格键暂停/恢复在规划、运动与换支撑状态下的行为一致性 |
| `manual-controls` | `verify_manual_controls` | 键盘末端点动、关节滑条拖拽与双端锁定状态 |
| `hud-text-layout` | `verify_hud_text_layout` | 左侧面板文案不裁切、无多余空行、无横向滚动条 |
| `hud-v040` | `verify_hud_v040` | 多分辨率原生 HUD 透明度、收起与多窗口渲染无时序伪影 |
| `scene-refinements` | `verify_scene_refinements` | 矩形表面几何尺寸、各内置场景闭环与展示牌背面接口 |
| `assist-entry` | `verify_assist_entry` | 对接辅助通道轴向约束、手柄辅助下压、Back 长按急停 |
| `task-entry` | `verify_task_entry` | 任务页模板清单、自然语言任务解析与作业部抓放 |
| `library-entry` | `verify_library_entry` | 场景分组列表、换型号起始姿态重摆与 STEP 模型导入 |
| `calibration-entry` | `verify_calibration_entry` | 窗口标定页实验台加载、实测登记、未观测空间保守避障 |
| `data-entry` | `verify_data_entry` | 数据/评测/状态页后台子进程调度与结果回显 |
| `policy-entry` | `verify_policy_entry` | 策略面板替身/检查点加载、对齐种子布置与对接闭环 |
| `review-entry` | `verify_review_entry` | 录制片段历史回放、接管段标注与废弃标记 |
| `camera-v038` | `verify_camera_v038` | 观察视角平滑跟随速率上限与双段对接整机入画 (0.3.8 基线) |
| `lighting-v037` | `verify_lighting_v037` | 物理/控制哈希签名下轨道日出与场景光照渲染回归 (0.3.7 基线) |

### 执行分项验收示例
```bash
# 执行 HUD 布局检查
python -m wormlab.cli ops verify hud-text-layout

# 执行场景与模型物理回归
python -m wormlab.cli ops verify scene-refinements

# 执行相机响应速率测试并透传参数
python -m wormlab.cli ops verify camera-v038 --speed 4
```

---

## 5. 文档 HTML 转换与一致性校验 (`ops docs`)

将 `DOCUMENTS` 登记的内部规范与规划 Markdown 文件编译为带侧栏树状目录和亮暗色自适应风格的同名 HTML 网页。
同一条命令也把 `build_report.REPORTS` 登记的报告编译为报告版式的同名网页；报告的配图用 `ops figures strategy` 这类目标生成。行业与技术调研用侧栏版式，登记在 `DOCUMENTS`，配图用 `ops figures research`。
它还把文档索引 `docs/README.md` 写成 `docs/index.html`，索引里的链接指向已有的网页；新增或删去带网页的文档后改 `docs/README.md` 再运行即可。

```bash
# 检查文档 HTML 是否与 Markdown 严格一致（静态校验，不写文件）
python -m wormlab.cli ops docs --check

# 全量重新编译并生成 HTML 网页
python -m wormlab.cli ops docs
```

当前登记的文档：
- `docs/技术方案.md` → `docs/技术方案.html`
- `docs/2.0研发规划.md` → `docs/2.0研发规划.html`
- `docs/2.0接口规范.md` → `docs/2.0接口规范.html`
- `docs/操作手册.md` → `docs/操作手册.html`
- `docs/模型训练与评测指南.md` → `docs/模型训练与评测指南.html`
- `docs/训练规模化规划.md` → `docs/训练规模化规划.html`
- `docs/文案修订记录.md` → `docs/文案修订记录.html`
- `docs/待办.md` → `docs/待办.html`

---

## 6. 文档配图与矢量图生成 (`ops figures`)

统一生成用户手册窗口截屏图、占位资产示意图、以及技术方案与规划中的算法与架构矢量 SVG 图。

```bash
# 查看所有配图目标
python -m wormlab.cli ops figures --list

# 生成技术方案矢量架构图 (输出至 docs/images/技术方案/)
python -m wormlab.cli ops figures tech

# 生成研发规划阶段路线图 (输出至 docs/images/2.0研发规划/)
python -m wormlab.cli ops figures plan

# 渲染航天器资产示意图 (输出至 docs/images/2.0接口规范/)
python -m wormlab.cli ops figures asset

# 生成操作手册窗口截屏图 (需要 PySide6 离屏/真实窗口支持)
python -m wormlab.cli ops figures manual --only pages channel

# 依次生成全部图集
python -m wormlab.cli ops figures all
```

---

## 7. 离线源码发布打包 (`ops package`)

在完成整体验收后，根据当前工作区源码状态与 `outputs/acceptance_report.json` 验收结果，构建独立的离线发布源码包（Windows `.zip` 与 macOS/Linux `.tar.gz`，含根目录 `AGENTS.md` 与 `.agents/skills/`），包内自动注入 SHA-256 清单并支持在无 `.git` 的解压环境下校验文件列表。

```bash
# 快速冒烟测试：仅校验待打包文件数与状态，不实际打大包
python -m wormlab.cli ops package --dry-run

# 列出全部进入源码包的文件清单
python -m wormlab.cli ops package --list-files

# 正式构建离线发布包（输出至 release/wormlab/）
python -m wormlab.cli ops package
```
