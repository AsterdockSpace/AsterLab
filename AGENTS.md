# WormLab 项目协作约定

## 仓库范围

- 当前仓库根目录即 WormLab 应用运行目录，Python 应用源码位于 `wormlab/`。
- 真机手柄上位机 wormControl 的源码位于 `wormcontrol/`，与 `wormlab/` 并列。它的配置和程序库在 `config/wormcontrol/`，测试、工具、文档分别在 `tests/wormcontrol/`、`tools/wormcontrol/`、`docs/wormcontrol/`，运行数据写到 `local/wormcontrol/`。
- 版本控制保留源码、场景、配置、运行所需资产和来源说明、测试夹具、工具（`tools/manifest.json` 登记目录全部脚本，Agent 技能包位于 `.agents/skills/`）及文档源码。

## 实现

### 平台与入口

- Windows 使用 PowerShell 与通过 `SETUP.bat` 配置的 Python 环境，用户入口为仓库根目录的 `START.bat`。macOS 使用仓库根目录 `.venv` 中的 Python，入口为 `./.venv/bin/python -m wormlab`。平台差异集中在 `wormlab/qt_runtime.py`，其余代码保持跨平台。
- wormcontrol 的入口为 `START_WORMCONTROL.bat` 和 `./.venv/bin/python -m wormcontrol`，与 WormLab 共用 `.venv`。Qt 启动和界面字体复用 `wormlab/qt_runtime.py`，手柄后端的平台选择集中在 `wormcontrol/input/pad.py`（Windows 用 XInput，其余平台用 SDL）。
- 工具的统一入口是 `python -m wormlab.cli <领域> <命令>`，实现在 `wormlab/cli/`；`tools/*.py` 是同一实现的兼容入口，下文写的 `tools/` 路径与对应子命令等价。

### 安全与运动约束

- 真机相关改动保持急停为刹停并保持、不松力矩。
- 维护七轴绝对限位（一代机 ±190°；二代机经滑环过线、可连续旋转，配置里该关节的限位写 `null`，整圈等价的姿态经 `RobotConfig.nearest` 取离当前最近的一圈，不在别处另写取模）、支撑端约束、运动执行前碰撞复检和对接门控。换支撑按夹紧、承载确认、松开原支撑三步进行；锁紧轴 L0、L8 的夹紧流程复用 `wormcontrol/core/clamp.py`，参数在 `config/robot.json` 的 `clamp`，不另写一套。按内部 m/rad、界面 mm/° 的约定处理单位。

### 单一实现路径

- 每件事只保留一条实现路径。发现更好的做法时替换原实现，不并存两套。
- 画面由 `rendering.View` 一处绘制，窗口直接呈现，录制与无窗口检查读回同一结果。修改视图时保持点选、拖拽和观察器投影一致。录制中的总览、末端原始图像和状态共用采样时间。界面遮罩和准星属于显示层。
- 碰撞由 `scene.CollisionChecker` 按 `motion_clearance_m` 一条规则连续检查，规划、执行前复检和实时拖拽共用。逆解从 `posture.Posture` 按姿态代价取解。

### 控制器与意图

- 控制器只经 `wormlab/backend/` 读状态、写指令、开关夹具，`controller.py` 不直接引用 MuJoCo；`physics` 是显示用的模型。
- 界面、路线和以后的设备、技能、策略都以意图经 `Controller.submit` 提出请求，不另开入口。
- 手柄读取复用 `wormcontrol/input/`，键位含义是 `config/gamepad.json` 里的数据，Back 长按急停固定在 `wormlab/gamepad.py` 里、不进改键表。手持设备的按键能有哪些含义、各含义提什么意图、速度档和操控坐标系只在 `wormlab/handheld.py` 一处，手柄和空间鼠标都从它来；空间鼠标的轴向、死区、曲线和键位是 `config/spacemouse.json` 里的数据，读设备的一方（浏览器、上位机）只交原始读数，不各存一份映射。对接辅助只在 `wormlab/assist.py` 里改写手动给出的目标，改写后的目标照常经过安全检查。
- 给数采人员用的遥操作是 `wormlab/teleop.py` 的操作台，经 `data teleop` 起的本地服务工作，界面只起停进程、转发读数、画画面。布置用 `demonstrations.prepare`，录制用自动示范的同一段代码，录下的就是普通示范片段；读数一断就不再带动这一条在服务里，不靠界面。本地服务的线程与时钟复用 `wormlab/cli/_service.py`。实验台标定经浏览器做时用的是同一张操作台（`wormlab/surveying.py` 的 `BenchDesk`，`ops bench`），不另写带动、检查和门。
- 机器人能做的事写成 `wormlab/skills/` 里的技能，由 `skills.Runner` 执行；任务是 `wormlab/tasks.py` 里的技能列表。技能只调用控制器的查询和 `submit`，不引用后端和 `physics`；新流程写成技能或任务，不另写状态机。

### 星地链路

- 跨越星地边界的只有字节：下行是遥测帧（`wormlab/telemetry.py`，字段表 `LAYOUT` 是唯一定义）和驻留快照，上行是带前置状态的指令包。时延、限速和通断由 `wormlab/link.py` 的 `LinkEmulator` 加在两端之间，它不碰控制器，也不带时钟。
- 地面侧只凭收到的字节重画和判断，不读星上的内存；星上的闭环不依赖链路。演练回路在 `wormlab/mission.py`：星上端就是控制器加任务执行，地面端摆放显示模型复用回看片段的那段代码（`backend.replay.stand`），运控台经 `ops rehearse` 起的本地服务工作，不在别处另搭回路。
- 地面发上去的是带前置状态的剧本（`wormlab.uplink_plan/1`，步骤就是任务的步骤），不是运动指令；前置状态在地面发出前和星上执行前各核对一次。需要人批准才能往下走的地方写成任务里的一步 `gate`，由 `Runner.approve` 放行。剧本失败或超时一律刹停保持。
- 驻留快照的画面只在进入保持的那一刻渲染，平时只记数值。
- 影子（`wormlab/shadow.py`）只用真机量得到的量：关节角、角速度、关节力矩、关节指令、支撑关系、相机读数和基座姿态，不读仿真内部；它的模型取控制器的环境设置（重力、基座）。控制器经 `watch_shadow` 每个控制周期看一次：力矩或滞后越界先沿来路退回再刹停保持，视觉或角动量越界原地刹停保持；退回只在 `Controller._parted` 一处，途中仍可被要求停止。限值在真机实测前是占位值。
- 上注前的预演在 `wormlab/preview.py`：从最新一帧的状态起（`Controller.stand`），用地面自己的一份控制器把剧本走完并量出间隙、基座偏转、功率与日光夹角。没有数据支撑的限值不编：只报不判。

### 策略、训练与评测

- 策略（模型）在独立进程里，WormLab 只有 `wormlab/policy.py` 一个客户端；策略的动作由技能 `follow_policy` 逐个变成意图提交，不为模型另开通道，被拒的动作不执行。脚本替身放在 `wormlab/policies.py` 并写明没有学过。检查点的查找和策略服务进程的起停在 `wormlab/serving.py`，窗口的策略面板只经它和 `follow_policy` 工作。
- 训练框架装在另一个环境 `.venv-train/` 里（`requirements-train.txt`），不往仿真环境 `.venv` 里装 PyTorch 或 LeRobot。
- 导出契约的各版本定在 `exporting.CONTRACTS`，旧版是新版截短的结果；检查点属于哪一版只由 `exporting.checkpoint_contract` 判断，旧版检查点靠截取同一份状态来推理，不为它另留一套特征代码。
- 导出用 LeRobot 自己的库写并读回（`tools/export_lerobot.py`），不手写 LeRobot 的文件格式。样本内容定在只依赖 NumPy 的 `wormlab/exporting.py`，它和 `wormlab/policy.py` 的服务端两个环境共用、不引入仿真环境才有的库；模型的策略服务 `tools/lerobot_policy_server.py` 用同一个 `exporting.state` 得到状态。
- 评测在 `wormlab/evaluation.py`，与自动示范共用 `demonstrations.prepare` 准备布置（哪个场景、哪一端支撑都是它的参数）。测试的类别定在 `evaluation.CATEGORIES`，指标和类别定下后不随模型结果调整。
- 训练数据的规模化采集、存储、场景配比、超参缩放、错题回流与旧产物清理的现行做法见 `docs/训练规模化规划.md`，环境配置与训练评测命令见 `docs/模型训练与评测指南.md`。其中的配比、超参和条数是当前阶段的默认值，有实验依据时可以调整，调整后在这两份文档里记下取值和依据。

### 示范与片段库

- 规划器的自动示范在 `wormlab/demonstrations.py`，随机化的内容都经数据进入仿真（场景的 `lighting`、配置的 `camera_mount`、锚点位姿），不在仿真模型上临时改动。
- 驻留的分工：策略逐帧说这一帧能否继续（动作的 `retract_or_hold`，只由当前观测决定），`follow_policy` 记着它连续说了多久，满 `policy.STAND_OFF_AFTER_S` 才真停；策略和教师都不自己数时间。每个动作的这一项经 `Controller.stand_off` 记入样本（观测的 `stand_off`），示范、评测录制和导出都从这一处读，不另记一份。
- 错题回流在 `wormlab/mining.py`：按原种子经 `demonstrations.prepare` 重摆、`Controller.stand` 摆到接手的姿态、`demonstrations.teach` 录制，不另写一套布置和录制；片段的来源写在 `demonstration.generator`。人带动的片段里犹豫的样本在 `exporting.samples` 一处留在导出之外，不改写片段。
- 片段的列出、挑选、划分和数据集清单在 `wormlab/library.py`，划分只按整条片段，录后标注写在片段旁的 `labels.json`、不改写录下的数据。
- 留出舱（`exporting.HELD_OUT`）的片段只进它自己的部分，不进训练：这一条在写清单和导出时各查一次，不靠划分方式保证，也不因模型结果调整。
- 录制器写文件经 `recording.whole`，一个文件名下要么是完整的文件要么没有。
- 观测字段、片段和任务格式带版本号，改动含义、单位或坐标系时升版本并同步 `docs/2.0接口规范.md`。

### 标定与未观测空间

- 标定在 `wormlab/calibration.py`：只有图纸位姿的锚点在场景里标为 `surveyed: false`，规划、技能和策略都不对接它，只能手动放好后经意图 `Survey` 按实测登记。
- 带误差的实验台由后端 `wormlab/backend/bench.py` 仿真，它像真机一样只凭关节角和控制器认定的支撑位姿报告末端位姿。标定结果写到 `outputs/calibration/`，由人确认，不自动替换场景。
- 手动走一圈时对空间的了解（机械臂经过的、末端测距看穿的）记在 `wormlab/space.py` 的网格里，由 `Controller.watch_space` 打开后在步进时记入。标定写出的场景把够得着而没看过的空间放进 `unseen`、首次运行间隙加倍（`clearance_factor`），仍由 `scene.CollisionChecker` 按同一条间隙规则检查，不为它另写一套；放开没看过的空间只能由人确认（`calibration.vouched`），程序不替人放开。
- 测距读数经后端的 `ranges` 得到，仿真里是射线代替的占位，别的功能不依赖它。二代真机两端是单目相机加双层二维码，没有测距和深度：二维码读数经后端的 `fiducial` 得到（仿真里由 `wormlab/fiducial.py` 按检测器的误差给出），控制器只在被要求寻找（`Controller.seek`）时把它写进观测；据此更新锚点位置仍只经 `Controller.anchor_seen` 进入。标定停在现有范围，接真机时再扩展。

### 窗口模块归属

- 窗口里的手动输入放在 `workbench_input.py`，规划与任务驱动放在 `workbench_tasks.py`，暂停与回溯、片段的回看与标注放在 `workbench_history.py`，标定放在 `workbench_calibration.py`，选用机器人型号和场景、导入模型、所在环境与光照来向放在 `workbench_library.py`，自动示范和数据集放在 `workbench_data.py`，评测放在 `workbench_evaluation.py`，只读的实时状态放在 `workbench_state.py`。新设备和任务的界面入口加在对应模块，不回填到 `workbench.py`。
- 要跑几分钟的事是 `tools/` 下的工具，窗口经 `workbench_jobs.py` 在另一个进程里运行它（一次一个），不在窗口进程里另写一遍。
- 左侧面板的页面和 SYS 菜单的顺序定在 `hud.HudDeck.PAGES` 与 `RAIL`，新页面加在页号末尾（存下来的窗口设置按页号记页面）。

### 型号、场景与资产

- 机器人型号和场景不在代码里登记：型号是 `config/robots/` 下的配置文件，场景按所在目录分组，都由 `wormlab/catalog.py` 列出；换了型号的场景由 `catalog.stand` 重新摆起始姿态。
- 环境（地面实验室、在轨、月面）是 `assets/environments/` 下的资产，天空、地面、重力、本体是否漂浮和光照是一整套，读取在 `wormlab/environment.py`；占位的画面由 `tools/build_environments.py` 生成，改它们时改脚本后重新生成。场景用 `environment` 一项写明所在环境；运行中换环境或转光只经 `Controller.set_surroundings`，它先改场景数据再改模型，不在模型上另改一份。光照来向是方位角和高度角两个数，经 `environment.light` 变成场景的 `lighting`。
- `scenes/` 根目录只放六个内置场景，示例场景放在 `scenes/examples/`；标定实验台的图纸放在 `scenes/benches/`，不在场景库里列出。场景文件名里的编号不重排，数据集和评测按文件名记场景。
- 航天器资产放在 `assets/satellites/`，每份资产的四个文件各自写明 `status` 和 `source`；占位资产由 `tools/build_placeholder_satellites.py` 生成，改它们时改脚本后重新生成。
- 航天器的 CAD 模型用 `tools/import_step.py` 导入到 `assets/imported/`（不进仓库，客户的模型由客户决定是否共享），画出来的是 `meshes`，避让仍只看方盒障碍物，不为网格另写一套碰撞。公开发布的 GLB 模型走同一个工具（读取在 `wormlab/cli/_asset_read_glb.py`，可带 Draco 或 Meshopt 压缩），按模型自身的颜色绘制（带贴图的表面按各面在贴图上的颜色归并成几种颜色，不带入贴图），外形标为 `placeholder`：展示用的模型尺寸没有与实物核对。
- 跨表面锚点布设、外折棱桥接与多型号对接通道校核在 `wormlab/anchor_layout.py`（入口 `tools/layout_anchors.py`），离屏多面巡检用 `tools/inspect_asset.py`。
- 作业部是 `config/tools.json` 里的数据，换成真实资产时只改数据；占位值保留 `placeholder` 标记。
- 给没有仿真的查看器（网页回放、运控台）的模型与逐样本刚体位姿由 `wormlab/twin.py` 导出（入口 `asset twin`）：模型取自仿真编译出的显示模型，位姿取自窗口回看片段的同一条摆放路径。查看器只按帧摆放，不另算运动学，也不另写一遍装配。

### 工具与临时脚本

- 复用现有控制器、规划器、场景格式和工具入口。涉及路径和临时文件时使用明确的工作区相对路径。
- 分级检查与工具清单校验用 `tools/run_checks.py`；`tools/manifest.json` 登记 `tools/` 下全部脚本，增删脚本时同步它和 `tools/README.md`。
- 排查和测量可以写临时脚本，放在仓库外或 `outputs/scratch/` 下，不入库；同一类探测反复用到时，再整理成 `wormlab.cli` 的子命令。

### 界面文案与文档

- 本条只管软件界面控件（窗口按钮、选项、表单说明与状态提示）：用正式、精炼的书面表达；按钮与选项用动宾或名词短语写明对象与动作，说明与提示先写结论再写条件或处置；不用口语和比喻，不用内部术语，同一概念只用一个词（统一用语见 `docs/文案修订记录.md`）。
- 界面语言默认中文，可切换为英文：显示出来的中文经 `wormlab/i18n.py` 的 `tr` 显示（模块级表格里的写 `N_`，在显示处 `tr`），英文在 `wormlab/locale/en.json`，以中文原文为键，用语以其中的 `glossary` 为准。录制、事件、报告与写入文件的内容只写中文，显示时再译，代码不按界面上显示的文字做判断。增改界面文案、命令行帮助或运行时消息后运行 `python -m wormlab.cli ops i18n --check` 补齐英文。
- 界面有改动时同步 `docs/操作手册.md`，配图由 `tools/build_manual_figures.py` 从窗口重新截取。
- 对外发布的报告、白皮书和展示网页不受上一条约束，写作时读 `.agents/skills/wormlab-writing/SKILL.md`。

## 验证

- 按改动范围选择检查，小改动不跑全量测试。只跑覆盖所改模块的测试和直接受影响的界面或场景检查。
- 样式、布局、文案改动检查受影响的实际界面；`tools/verify_hud_text_layout.py` 同时检查各页内容不超出面板宽度（不出现横向滑动条）。窗口截图用窗口自身的画面合成（见 `tools/build_manual_figures.py` 的 `picture`），不做屏幕级截图。
- 单项修复先复现问题，再验证修复及直接受影响的操作。
- 规划、碰撞、物理或录制改动优先运行对应测试和代表性场景，根据失败或交叉影响扩大范围。
- wormcontrol 的改动运行 `tests/wormcontrol/` 中对应的测试，界面装配用 `tools/wormcontrol/smoke_ui.py` 离屏检查。测试默认离屏并使用假手柄，不接触真机。
- 手动带动的目标只由控制器写：界面提请求（`EndPose(led=True)`、`EndTwist`），显示控制器采纳的目标，不自己存一份、不直接 `set_target`。对接通道（已标定锚点轴线上 100 mm 内）里只沿轴线进出，规则在 `Controller.within_reach`。
- 手动操控、对接辅助、手柄或 `handheld.py` 的改动运行 `tests/test_assist.py` 和 `tools/verify_assist_entry.py`；空间鼠标映射或遥操作服务的改动运行 `tests/test_teleop.py`，动了服务时用 `data teleop` 实际起一次、发几帧读数并录一条；动了 `wormlab/surveying.py` 时再跑 `tests/test_surveying.py`；动了辅助的参数或实时跟随时再跑 `tools/evaluate_assist.py`，它用的是脚本操作员，结论只用于对比和回归。
- 录制、自动示范或片段库的改动运行 `tests/test_demonstrations.py` 和 `tests/test_episode_v3.py`，并用 `tools/generate_demos.py --count 2` 实际录两条；划分、留出舱或落盘方式的改动另运行 `tests/test_pods.py`；回看与标注的改动运行 `tools/verify_review_entry.py`。
- 错题回流的改动运行 `tests/test_mining.py`，并对一份真实策略的评测录制实际回流一次（脚本替身的失败方式和模型的不一样）。
- 导出的改动运行 `tests/test_exporting.py`（没有 `.venv-train` 时其中的读回测试会跳过，要说明），并实际导出一份清单。推理服务加载检查点的那段代码单测覆盖不到，动了导出契约或 `wormlab/cli/_train_server.py` 时用一个真实检查点起服务并跑几局评测。
- 二维码读数的改动运行 `tests/test_fiducial.py`；遥测帧、链路仿真、演练回路、考题或影子的改动运行 `tests/test_telemetry.py`、`tests/test_link.py`、`tests/test_mission.py`、`tests/test_drills.py` 和 `tests/test_shadow.py`，动了演练服务时用 `ops rehearse` 实际起一次并取几次状态；模型构建、回放摆放或 `wormlab/twin.py` 的改动运行 `tests/test_twin.py`。
- 策略接口、策略执行或评测的改动运行 `tests/test_policy.py`，并用 `tools/evaluate_policy.py --policy local:servo --privileged --seeds 100-103` 实际跑几次；策略面板的改动运行 `tools/verify_policy_entry.py`。
- 标定、实验台后端、未观测空间或 `Survey` 的改动运行 `tests/test_calibration.py` 和 `tests/test_space.py`，并用 `tools/calibrate_bench.py` 实际标定一个实验台；窗口里的标定入口在 `workbench_calibration.py`，改它时运行 `tools/verify_calibration_entry.py`；动了换支撑流程时再跑 `tests/test_lock_handover.py`。
- 数据页、评测页、状态页或从窗口运行工具的改动运行 `tools/verify_data_entry.py`（它实际录三条示范、跑巡检的三个基准用例和一次脚本替身评测，要几分钟）。
- 环境资产、场景所属环境或运行中切换的改动运行 `tests/test_environment.py`，并用 `tools/inspect_asset.py --environment … --sun …` 实际出一张图看。
- 资源页、型号切换、场景列表、导入入口或光照的改动运行 `tests/test_catalog.py` 和 `tools/verify_library_entry.py`；资产导入的改动运行 `tests/test_import_step.py`，并实际导入一个 STEP 文件在窗口里打开。任务页的清单、成套任务和故障注入由 `tools/verify_task_entry.py` 覆盖；清单的内容定在 `templates.offers`，场景里新增一类可操作的东西时在那里加一条，不在窗口里另写。
- 技能、规划、资产或故障的改动运行 `tools/run_benchmark.py` 里相关的用例（`--only`）；用例要求结束时卫星静止，机器人停下后卫星还在转说明仿真里有不该有的外力，先查原因。
- 用户明确要求发版或整体验收时再运行全量测试、各内置场景双轮验收和打包。交付说明写明实际运行的检查及尚未覆盖的范围。

## 提交

- 提交信息不带 `Co-Authored-By` 等署名行。
- 提交按可审查的逻辑变化组织。提交前检查暂存差异，确认缓存、环境、录制、包文件和本机凭据均未入库。
- 已恢复的版本标签代表发布包或当前工作区的源码快照。保留现有历史和标签的来源说明。
- 用户授权新建本地仓库与提交时，使用本地 Git。远端配置和推送以用户明确指示为准。
