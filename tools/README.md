# WormLab 模块化 CLI 与工具资产目录（`wormlab.cli` / `tools/`）

WormLab 将全部研发、资产、数据、训练、评测与运维工具收敛至五大领域统一命令行入口 `python -m wormlab.cli <domain> <command>`（实现在 `wormlab/cli/`），`tools/` 根目录下的脚本均保留为向后兼容的轻量转发垫片，连同 `tools/wormcontrol/` 下的真机上位机脚本统一登记在 [`tools/manifest.json`](manifest.json)（`wormlab.tools-catalog/1`）。由 `python -m wormlab.cli ops checks --validate-manifest` 与单元测试保证磁盘文件与清单严格一一对应，不在 `outputs/tmp/` 或仓库根目录堆放一次性临时脚本。

查看统一 CLI 领域总览与完整工具清单：

```bash
./.venv/bin/python -m wormlab.cli --help
./.venv/bin/python -m wormlab.cli ops checks --list
./.venv/bin/python -m wormlab.cli ops checks --validate-manifest
```

领域入口与配套 Agent Skills：

| 领域 (`<domain>`) | 统一 CLI 入口 | 配套领域 Skill | 核心职责 |
| --- | --- | --- | --- |
| `asset` | `python -m wormlab.cli asset <cmd>` | `wormlab-asset`、`wormlab-spacecraft-anchors` | 航天器与机械臂资产构建、STEP 导入、跨表面锚点排布与六面巡检 |
| `data` | `python -m wormlab.cli data <cmd>` | `wormlab-data` | 自动示范紧凑录制、片段库索引标注、防泄漏划分与 LeRobot v3 导出 |
| `train` | `python -m wormlab.cli train <cmd>` | `wormlab-train` | ACT / Diffusion 策略预设缩放训练、日志与检查点核验、策略推理服务 |
| `eval` | `python -m wormlab.cli eval <cmd>` | `wormlab-eval` | 策略无辅助闭环评测、五项专项技能评测、规划耗时与整星多任务基准 |
| `ops` | `python -m wormlab.cli ops <cmd>` | `wormlab-ops`、`wormlab-dev-toolkit` | 无头任务执行、实验台标定、分级回归、窗口分项验收、文档配图与发布打包 |
| — | — | `wormlab-writing` | 对外报告、白皮书与独立展示网页的写作与排版（不涉及 CLI） |

## 1. 航天器与机器人资产、多表面锚点布设（`asset`）

| 正式 CLI 命令 | 兼容转发脚本 | 环境 | 说明 |
| --- | --- | --- | --- |
| `python -m wormlab.cli asset import-step` | `tools/import_step.py` | `.venv` + `requirements-tools.txt` | 将航天器 STEP 模型导入为四文件资产（光学材质、双面法线 STL 网格、安全包络方盒），默认按 `--robot` 跨多表面自动布设锚点并校核 80 mm 对接通道，`--anchors-at` 给出人工指定的锚点位置时只在那些位置布设（`--robot` 可写多个型号，逐步都须走通）；也接受公开发布的 `.glb` 模型（可带 Draco、Meshopt 压缩），按模型自身颜色绘制（贴图归并成几种颜色），`--scale` 改尺寸、`--credit` 写来源与许可 |
| `python -m wormlab.cli asset layout` / `audit` | `tools/layout_anchors.py` | `.venv` | 对已有航天器资产或场景执行多型号 80 mm 对接通道与全路线规划校核（`audit`），或按指定机器人型号跨多表面自动重排锚点与闭环路线（`layout`） |
| `python -m wormlab.cli ops links` | — | `.venv` | 打印链路预设（JSON）：各档的时延与抖动、通联与间隔时长、下行速率 |
| `python -m wormlab.cli ops rehearse` | — | `.venv` | 起一个星地演练回路的本地服务（星上端、链路仿真、地面端），`GET /state` 取地面所见，`POST /link`、`POST /clock` 换链路与控制时钟，`POST /preview` 上注前预演，`POST /uplink`、`/approve`、`/stop`、`/resume` 上注与处置，`GET /snapshot` 取驻留快照，`POST /refine` 由快照上的两点反算锚点偏差，`POST /fault` 注入故障，供运控台作界面 |
| `python -m wormlab.cli ops telemetry` | — | `.venv` | 打印遥测帧 `wormlab.telemetry/1` 的字段表、状态序号表与场景名单（JSON），供不引用本仓模块的一方解码 |
| `python -m wormlab.cli asset twin` | — | `.venv` | 导出窗口所画的模型（`wormlab.twin_model/1`），目标是片段时另写逐样本刚体位姿（`wormlab.twin_motion/1`），供没有仿真的查看器按帧摆放 |
| `python -m wormlab.cli asset inspect` | `tools/inspect_asset.py` | `.venv` | 离屏渲染八宫格多视角巡检图（总览、六主向表面 `-Y/+Z/+X/+Y/-X/-Z`、活动端第一视角），检查初始穿入与安全间隙并输出 `report.json` |
| `python -m wormlab.cli asset placeholder-satellites` | `tools/build_placeholder_satellites.py` | `.venv` | 生成 `assets/satellites/` 下的四型演示用占位航天器资产 |
| `python -m wormlab.cli asset environments` | `tools/build_environments.py` | `.venv` | 生成 `assets/environments/` 下的三套环境资产：地面实验室、在轨、月面，各含天空盒、地面贴图、光照与重力设置；地面与月面的画面是按种子绘制的占位 |
| `python -m wormlab.cli asset robot-step` | `tools/build_robot_step_assets.py` | `.venv` + `requirements-tools.txt` | 由 2.0 机械臂与三爪底座 STEP 生成凸包碰撞 STL、解析法线多材质视觉 MSH 及三级锁紧齿轮网格；带杆大关节的碰撞体沿杆长分三段各取凸包（单个凸包会把杆旁的空当填实，末端折回时被误判为碰撞）；支持 `--list-scales` 秒查全部缩比机型，`--collision-only` 不读 STEP、仅由现有显示网格重建分段碰撞体 |
| `python -m wormlab.cli asset fetch-sky` | `tools/fetch_sky_sources.py` | `.venv` | 检查（`--check`）或拉取轨道天空盒烘焙所需的 NASA 地球与深空星图源图像 |
| `python -m wormlab.cli asset build-sky` | `tools/build_orbit_sky.py` | `.venv` | 离线烘焙带大气散射与地球弧面的轨道天空盒贴图 |

常用示例：

```bash
# 秒级查看全部已登记机器人缩比档位
./.venv/bin/python -m wormlab.cli asset robot-step --list-scales

# 导入未知卫星 STEP 并按 2.0 机械臂（0.77 缩比）自动生成多表面锚点
./.venv/bin/python -m wormlab.cli asset import-step path/to/sat.stp --id custom_sat --name "某型卫星" --robot worm_2_0_077

# 校核已有资产在多个机械臂型号下的起始姿态、80mm 通道与路线规划
./.venv/bin/python -m wormlab.cli asset audit assets/imported/t5_envelope --robot default,worm_2_0_077

# 将单面占位资产重排为适配 0.77 缩比机械臂的多表面跨平面锚点布局
./.venv/bin/python -m wormlab.cli asset layout assets/satellites/geo_box --robot worm_2_0_077 --out outputs/geo_box_v2

# 生成六面体方位 + 第一视角八宫格巡检图与体检报告
./.venv/bin/python -m wormlab.cli asset inspect assets/imported/t5_envelope --robot worm_2_0_077
```

## 2. 示范采集、数据集划分与 LeRobot 导出（`data`）

| 正式 CLI 命令 | 兼容转发脚本 | 环境 | 说明 |
| --- | --- | --- | --- |
| `python -m wormlab.cli data record` | `tools/generate_demos.py` | `.venv` | 在多表面场景（`--base` / `--mix s1`）、A/B 双端支撑与多机型（`--robot`）下多进程（`--workers`）录制紧凑型漏斗纠偏示范片段（窗口“数据”页共用入口）；`--tag-lost` 按占比丢失二维码读数，改由读不到码就请求驻留的教师示范 |
| `python -m wormlab.cli data mine` | — | `.venv` | 错题回流：扫描评测 `--record` 录下的目录，对失败或被拒不少于 `--refused` 次的尝试，按原布置把机器人摆到受阻前还在漏斗内的最后一刻（至少提前 `--back-s`），由教师完成对接并录成示范片段，输出 `wormlab.mined/1` 报告 |
| `python -m wormlab.cli data teleop` | — | `.venv` | 起一个遥操作采集的本地服务（`wormlab.teleop/1`）：布置同自动示范（`--base`、`--support`、`--seed`、`--robot`），`POST /device` 收浏览器读到的空间鼠标读数并按 `config/spacemouse.json` 变成意图（没有设备时收界面控件的读数，或由 `POST /lead` 拖动活动端），`GET /state`、`/camera.jpg`、`/model/…`、`/mapping` 供界面显示，`POST /record` 录成示范片段落到 `--library`，`POST /reset`、`/settings`、`/dock`、`/stop`、`/resume` 换布置与处置 |
| `python -m wormlab.cli data index` / `review` / `annotate` / `split` | `tools/dataset.py` | `.venv` | 片段库索引校验（`--check`）、回看元数据、旁挂 `labels.json` 接管标注与按整条片段防泄漏划分清单 |
| `python -m wormlab.cli data export` | `tools/export_lerobot.py` | `.venv-train`（支持从 `.venv` 自动转发） | 将数据集清单导出为 LeRobot v3 数据集并回读校验，支持 `--verify-only` 快速核验导出目录（窗口“数据”页共用入口） |

常用规模化造数与导出示例（详见 [`../docs/训练规模化规划.md`](../docs/训练规模化规划.md)）：

```bash
# 按 S1 配比（40% 地面 + 30% 墙面 + 15% 折角 + 15% 圆柱，覆盖 A/B 双端）4 进程紧凑录制 200 条
./.venv/bin/python -m wormlab.cli data record --count 200 --first-seed 0 --mix s1 --workers 4 --out outputs/episodes/funnel_s1

# 按目标空间网格防泄漏切分数据集清单并自动切入 .venv-train 导出 LeRobot v3 训练包
./.venv/bin/python -m wormlab.cli data split outputs/episodes/funnel_s1 outcome=success --name funnel --version 2.2 --by target --shares 0.8 0.1 0.1
./.venv/bin/python -m wormlab.cli data export outputs/episodes/funnel_s1/datasets/funnel-2.2.json
```

## 3. 策略模型训练、检查点校验与推理服务（`train`）

| 正式 CLI 命令 | 兼容转发脚本 | 环境 | 说明 |
| --- | --- | --- | --- |
| `python -m wormlab.cli train presets` | — | 双环境通用 | 查看 `diffusion_slim`（41M）、`act`（51.6M）、`smolvla`（450M）预设与四参数联动缩放超参 |
| `python -m wormlab.cli train run` | — | 双环境通用（自动调 `.venv-train`） | 按帧数与批大小自动组装 LeRobot 训练参数拉起训练（支持 `--dry-run` 无盘预演与 `--log-file`） |
| `python -m wormlab.cli train check-log` / `check-ckpt` | — | 双环境通用 | 解析训练日志收敛度，或校验检查点的导出契约（`wormlab.lerobot_export/3`，兼容 `/2`）与参数陷阱 |
| `python -m wormlab.cli train serve` | `tools/lerobot_policy_server.py` | `.venv-train`（自动转发） | 加载 LeRobot 训练检查点（支持 `--fp16` 与 `--ddim-steps`）提供闭环策略推理服务（`serving.py` 共用入口） |
| `python -m wormlab.cli train serve-scripted` | `tools/policy_server.py` | `.venv` | 启动内置脚本替身策略网络服务 |

```bash
./.venv/bin/python -m wormlab.cli train presets --frames 14000 --batch-size 64
./.venv/bin/python -m wormlab.cli train run --preset diffusion_slim --frames 14000 --batch-size 64 --dry-run
./.venv/bin/python -m wormlab.cli train serve outputs/train/diffusion_slim_2.1/checkpoints/last/pretrained_model --port 8766 --fp16 --ddim-steps 8 --steps 4
```

## 4. 基准测试与技能专项评测（`eval`）

| 正式 CLI 命令 | 兼容转发脚本 | 环境 | 说明 |
| --- | --- | --- | --- |
| `python -m wormlab.cli eval benchmark` | `tools/run_benchmark.py` | `.venv` | 四型占位卫星 13 用例并行基准评测及末态静止校核，支持 `--list` 免仿真速查（窗口“评测”页共用入口） |
| `python -m wormlab.cli eval policy` | `tools/evaluate_policy.py` | `.venv` | 未见布置下策略与规划基线无辅助闭环对照评测（窗口“评测”页共用入口） |
| `python -m wormlab.cli eval assist` | `tools/evaluate_assist.py` | `.venv` | 脚本操作员有无对接辅助的手动对接与整轮行走评测 |
| `python -m wormlab.cli eval observe` | `tools/evaluate_observe.py` | `.venv` | 内置场景抵近观察可达性与成像评测 |
| `python -m wormlab.cli eval grasp` | `tools/evaluate_grasp.py` | `.venv` | 多位姿模块抓取与放回评测 |
| `python -m wormlab.cli eval insert` | `tools/evaluate_insert.py` | `.venv` | 插座位置偏差下柔顺插拔评测 |
| `python -m wormlab.cli eval wing` | `tools/evaluate_wing.py` | `.venv` | 不同卡滞角与脱开力矩下的太阳翼辅助展开评测 |
| `python -m wormlab.cli eval planning` | `tools/benchmark_planning.py` | `.venv` | 固定规划输入集串行耗时基准复测 |

## 5. 无头任务、标定、分级回归与发布运维（`ops`）

| 正式 CLI 命令 | 兼容转发脚本 | 环境 | 说明 |
| --- | --- | --- | --- |
| `python -m wormlab.cli ops run-task` | `tools/run_task.py` | `.venv` | 无窗口执行任务 JSON 或自然语言指令，支持 `--scene`、`--robot` 与 `--faults` 故障注入 |
| `python -m wormlab.cli ops calibrate` | `tools/calibrate_bench.py` | `.venv` | 仿真实验台手动巡测平差、未观测空间保守避障与规划复验 |
| `python -m wormlab.cli ops checks` | `tools/run_checks.py` | `.venv` | 按 `AGENTS.md` 改动范围执行分级回归（`--scope`）、清单校验（`--validate-manifest`）与文案审计（`--copy-audit`） |
| `python -m wormlab.cli ops i18n` | `tools/i18n_coverage.py` | `.venv` | 统计界面中文接入翻译的情况：分命令行帮助、主窗口、运行时消息与 wormcontrol 界面四层，列出经 `tr` 接入、已有英文译文与剩余的文案（`--missing` 逐条列出，`--check` 有缺译时以 1 退出） |
| `python -m wormlab.cli ops verify` | `tools/verify_*.py` | `.venv` | 统一调度窗口与基线回归检查（支持 `--list` 查看全部短名） |
| `python -m wormlab.cli ops docs` | `tools/build_tech_doc.py` | `.venv` | 核心 Markdown 文档转同名 HTML 网页及 `--check` 一致性校验 |
| `python -m wormlab.cli ops figures` | `tools/build_*_figures.py` | `.venv` | 统一生成操作手册窗口截图与资产/技术方案/研发规划矢量配图（支持 `--list`） |
| `python -m wormlab.cli ops package` | `tools/package_release.py` | `.venv` | 校验当前版本验收报告后构建跨平台离线源码发布包（支持 `--dry-run` 与 `--list-files`） |

## 6. 真机手柄上位机工具（`wormcontrol`）

位于 `tools/wormcontrol/`：`smoke_ui.py`、`smoke_3d_gl.py`、`ping_readonly.py`、`hw_probe.py`、`bandwidth.py`、`make_touch_shortcut.py`。
