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

## 开始

需要 Python 3.12 或更新的版本。Windows 双击 `SETUP.bat` 再双击 `START.bat`；macOS 与 Linux：

```bash
./setup.sh
./start.sh
```

界面默认是中文。点标题栏右端的按钮可切换到英文，也可以用 `./start.sh --lang en`（或环境变量 `WORMLAB_LANG=en`）启动；`python -m wormlab.cli` 同样支持这个参数。

不开窗口执行一个任务：

```bash
./.venv/bin/python tools/run_task.py tasks/取回展示牌.json --scene scenes/03_transition.json
```

在四个占位卫星上跑 13 个用例的整星基准：

```bash
./.venv/bin/python tools/run_benchmark.py
```

批量生成示范，并写成带版本的数据集：

```bash
./.venv/bin/python tools/generate_demos.py --count 20
```

全部命令见 `./.venv/bin/python -m wormlab.cli --help`（`asset`、`data`、`train`、`eval`、`ops` 五个领域）。用法详见 [操作手册](docs/操作手册.md)，设计见 [技术方案](docs/技术方案.md) 与 [接口规范](docs/2.0接口规范.md)，训练与评测见 [模型训练与评测指南](docs/模型训练与评测指南.md)。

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
