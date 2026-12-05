<p align="right"><a href="README.md">English</a> | 简体中文</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/asterdock-light.png">
    <img src="docs/images/readme/asterdock-dark.png" alt="ASTERDOCK" width="340">
  </picture>
</p>

<h1 align="center">AsterLab</h1>

<p align="center"><b>每一个在轨动作出发之前，都先在地面走完全程。</b></p>

<p align="center">
  ASTERDOCK SPACE 开源计划 · 空间机器人的仿真、分层控制与数据引擎<br>
  配套的训练、评测与星地运控平台见 <a href="https://github.com/AsterdockSpace/AsterStudio">AsterStudio</a>
</p>

![尺蠖机械臂在轨](docs/images/readme/cover-arm.jpg)

AsterLab 是七自由度尺蠖机器人的仿真控制台：两端各一副锁紧机构，靠交替锚定在航天器表面行走。物理由 MuJoCo 计算，其上是一套六层受控自主的控制栈，以及把资产、数据、训练、评测、运行收敛成命令行契约的工具链——窗口里能做的事，无窗口也能做，人能做的事，AI Agent 也能做。

![控制栈与工具链](docs/images/readme/stack-cn.svg)

---

## 在轨

![TESS 星体表面：自由漂浮基座上的任务执行](docs/images/readme/orbit-tess.jpg)

微重力、自由漂浮的宿主航天器：机械臂的每一次加速都会把反力矩注入星体。AsterLab 把基座的角动量与偏移一并算出来，规划时按最小扰动取姿态。

| | |
| :-: | :-: |
| ![80 mm 预对准后沿轴线对接](docs/images/readme/docking.jpg) | ![少扰动姿态与基座偏移监测](docs/images/readme/free-floating.jpg) |
| 80 mm 预对准，再沿轴线直线对接 | 少扰动姿态，实时监测角动量与基座偏移 |

## 月面

![玉兔号月球车表面作业](docs/images/readme/lunar-rover.jpg)

六分之一重力，基座固定，太阳平行光。环境是一份配置：同一条机械臂、同一套控制，换个环境就是另一类任务。

## 技能与任务

![太阳翼卡滞与辅助展开](docs/images/readme/task-solar-wing.jpg)

行走、抵近观察、取放工具、抓取模块、力控插拔、太阳翼卡滞时辅助展开。技能排成任务，每一步写明前置条件、成功判据与失败处置；一句话或一个任务文件都能执行。

---

## 本地部署与运行

**环境**：Python 3.12 或更新的版本（Windows 需 64 位），macOS、Linux、Windows 均可；首次安装需要联网，之后离线可用。不需要 GPU，仿真与控制都在 CPU 上跑；只有训练模型才用到另一套环境（见下文）。

**1. 取代码**

```bash
git clone https://github.com/AsterdockSpace/AsterLab.git
cd AsterLab
```

**2. 安装**：在仓库里建 `.venv` 并装好锁定版本的依赖，只需一次。

| macOS / Linux | Windows |
| --- | --- |
| `./setup.sh` | 双击 `SETUP.bat` |

系统默认的 `python3` 低于 3.12 时，用 `PYTHON=/path/to/python3.12 ./setup.sh` 指定解释器。

**3. 启动窗口**

| macOS / Linux | Windows |
| --- | --- |
| `./start.sh` | 双击 `START.bat` |

窗口打开后加载“01 地面往复行走”场景，机器人一端已锁紧在地面上。界面默认是中文，点标题栏右端的按钮可切换到英文，也可以用 `./start.sh --lang en`（或环境变量 `WORMLAB_LANG=en`）启动。

**4. 自检（可选）**：`./check.sh`（Windows 双击 `CHECK.bat`）跑一遍离线验收，报告写到 `outputs/acceptance_report.html`。

第一次用，建议对照 [操作手册](docs/操作手册.md) 从第 1 章“启动与界面总览”看起。

## 命令行

窗口里能做的事都有对应的命令，入口只有一个：

```bash
./.venv/bin/python -m wormlab.cli <领域> <命令> [选项]
```

Windows 上把 `./.venv/bin/python` 换成 `.venv\Scripts\python.exe`。每一级都可以加 `--help` 查看用法，`--lang en` 换成英文：

```bash
./.venv/bin/python -m wormlab.cli --help                 # 五个领域
./.venv/bin/python -m wormlab.cli ops --help             # 某个领域下的全部命令
./.venv/bin/python -m wormlab.cli ops run-task --help    # 某条命令的参数
```

| 领域 | 管什么 | 常用命令 |
| --- | --- | --- |
| `asset` | 航天器与机械臂资产 | `import-step` 导入 STEP / GLB 模型，`audit` 校核锚点与对接通道，`inspect` 出巡检图 |
| `data` | 示范与数据集 | `record` 批量录示范，`index` 查片段库，`split` 划分数据集，`export` 导出 LeRobot |
| `train` | 模型训练与推理服务 | `presets` 列预设，`run` 训练，`check-ckpt` 核验检查点，`serve` 起策略服务 |
| `eval` | 评测与基准 | `benchmark` 整星基准，`policy` 策略闭环评测，`grasp` / `insert` / `wing` 等专项 |
| `ops` | 运行与维护 | `run-task` 无窗口执行任务，`calibrate` 实验台标定，`checks` 分级回归检查 |

几条可以直接跑的命令：

```bash
# 不开窗口执行一个任务：给一个任务文件，或者一句话
./.venv/bin/python -m wormlab.cli ops run-task tasks/取回展示牌.json --scene scenes/03_transition.json
./.venv/bin/python -m wormlab.cli ops run-task "走到地面 2" --scene scenes/01_ground.json

# 整星基准：先列出四个占位卫星上的 13 个用例，再全部跑一遍，报告写到 outputs/benchmark/
./.venv/bin/python -m wormlab.cli eval benchmark --list
./.venv/bin/python -m wormlab.cli eval benchmark

# 批量录 20 条示范到片段库，再查看片段库并逐条校验
./.venv/bin/python -m wormlab.cli data record --count 20 --out outputs/episodes/demo
./.venv/bin/python -m wormlab.cli data index outputs/episodes/demo --check

# 导入自己的航天器模型（先装一次导入用的依赖）
./.venv/bin/python -m pip install -r requirements-tools.txt
./.venv/bin/python -m wormlab.cli asset import-step path/to/sat.step --id my_sat --name "我的卫星"
```

`tools/` 下的同名脚本（`tools/run_task.py`、`tools/run_benchmark.py`、`tools/generate_demos.py` 等）是这些命令的转发入口，两种写法等价。全部命令与参数的对照表见 [tools/README.md](tools/README.md)。

**训练环境**与仿真环境分开，装在 `.venv-train`，只在导出 LeRobot 数据集和训练模型时需要；安装步骤写在 [requirements-train.txt](requirements-train.txt) 开头和 [模型训练与评测指南](docs/模型训练与评测指南.md) 第 3 章。

**真机手柄上位机** wormControl 是独立程序：`./start_wormcontrol.sh`（Windows 双击 `START_WORMCONTROL.bat`），不接硬件也能先在内置仿真里走一遍，见 [wormControl 使用手册](docs/wormcontrol/使用手册.md)。

## 文档在哪

文档都在 [`docs/`](docs/) 下，目前只有中文版。

| 文档 | 什么时候看 |
| --- | --- |
| [操作手册](docs/操作手册.md) | **第一次使用先看这份。** 按界面逐页说明：视角与键鼠、手动操控、任务、策略、标定、录制、数据、评测；第 17 章是常见情况，第 18 章是各类文件的位置 |
| [tools/README.md](tools/README.md) | 命令行的全部命令、参数与示例 |
| [模型训练与评测指南](docs/模型训练与评测指南.md) | 训练环境、数据集、训练与闭环评测 |
| [技术方案](docs/技术方案.md) | 六层控制栈与整体设计 |
| [2.0 接口规范](docs/2.0接口规范.md) | 数据格式与接口定义 |
| [wormControl 使用手册](docs/wormcontrol/使用手册.md) | 真机手柄上位机，同目录下还有接线与排障、手柄说明等 |

## 仓库里有什么

| 随仓库提供 | 不随仓库提供 |
| --- | --- |
| 一代机（`config/robot.json`）：七轴、两端锁紧 | 二代机与星上载荷的构型（按代际开放） |
| 六个内置场景、六个示例场景、两个实验台 | 由 CAD 模型导入的航天器（TESS、Landsat 8、玉兔号等，用 `asset` 命令自行导入） |
| 四个占位卫星、在轨 / 月面 / 地面三种环境 | 训练好的模型权重与数据集 |
| 控制栈、技能库、工具链与测试 | |
| 真机手柄上位机 `wormcontrol/` | |

上面的画面取自内部版本：带 ASTERDOCK 标识的白色机械臂是二代机，TESS 与玉兔号是由公开模型导入的场景。Python 包名与界面上的名称仍是 `wormlab` / WormLab。

## 许可

代码以 [Apache-2.0](LICENSE) 开源。品牌标识不在许可之内；地球、星空等影像的来源见 `assets/` 下各目录的 `SOURCES.md`。

© 2026 星坞空间（北京）科技有限公司 · <contact@asterdock.com>
