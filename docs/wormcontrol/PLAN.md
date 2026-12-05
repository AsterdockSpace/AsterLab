# wormControl 重构计划 v2（已批准）

> 这是 wormControl 0.1.0 的设计记录，写于它还是独立的 Windows 程序时。文中的目录、启动脚本和依赖安装方式是当时的；现在的位置和用法见 [`使用手册.md`](使用手册.md)。设计取舍、协议和安全约定仍然有效。

> 状态：**已批准，正在实施**（进度表见文末 §13）。
> 本文档就是施工依据；实现与本文件不一致时，以**经用户确认的新决定**为准，并回写本文件。

# wormControl 重构计划 v2（Windows · candleLight · 手柄 · **7 关节 + 2 锚点** · 位置示教）

> v1 → v2 的修订原因（来自用户补充）：L0/L8 是**锚点电机**、这是 **7DOF 臂**、**松开力矩会直接砸下来**、**回放要顺滑且只示教位置**。

## 0. 一句话目标

在仓库新开一棵树 `wormControl/`（`host/`、`host2/` 一行不改），做一套 **Windows 双击即用**的七轴臂上位机：

> 插上 → 程序自己说清连不上是哪一环 → 手柄扶着臂、一个关节一个关节地掰到目标姿态 → 每个点写备注 → 一键**平滑**回放。

---

## 1. 因为"会砸下来"，安全模型整个换了（最重要的一节）

### 1.1 旧版语义在这里是错的

旧版 `急停 = 0x81 刹停 → 0x80 松力矩`（对达妙是零速→失能）。设计假设是"松掉才安全"。
对一台**重力负载、松力矩直接砸**的臂，这条语义**会让急停本身变成事故**。

**修正（会改变手感）**：

| 动作 | 新语义 | 说明 |
|---|---|---|
| **急停 E-STOP**（Back 长按 / Esc / 界面红键） | **停发运动 + 全部进入"保持"**（鑫械技 `0x81` 周期重发，达妙 `POS_VEL` 锁当前位置） | **不松力矩**，臂留在原地 |
| **恢复** | 必须点"确认恢复"（红条消失）才允许再动 | 防止急停后误触又动起来 |
| **强制卸载**（单独按钮，红色描边 + 长按 2s + 二次确认） | `0x80` / 失能 | 文案："会掉臂！只有卡死/过温必须脱力时才按" |
| **解锁手掰 RELEASE**（示教用） | 见 §1.2 三档，**按住才松、松手立即回锁** | 不做"按一次一直松" |

### 1.2 解锁手掰的三档（默认最保守）

| 档 | 怎么做 | 默认 | 风险 |
|---|---|---|---|
| **A. 单轴示教**（默认） | 只松**一个**关节，其余保持锁定；按住 RB 松、松开立即回锁 | ✅ 默认 | 低：一次只有一个关节能掉 |
| **B. 全松示教** | **同时按住 LB+RB 1 秒** → 2 秒红色倒计时 + 手柄震动 → 全部松开；**松开任一键立刻全部回锁** | 可用，需明确确认 | 高：整臂失去支撑 |
| **C. 全松且不回锁** | 高级设置里才开放，文案写明"必须两人操作" | 关闭 | 极高 |

### 1.3 三道护栏

1. **防坠守卫（Drop Guard）**：释放状态下每拍用位置差分估角速度；**>90°/s**（可配，远高于正常手掰）或单拍跳变 >8° → 立刻全轴回锁（目标 = 回锁前一拍的位置，不往回拽）+ 红条 + 手柄长震 + 记日志。
   - 鑫械技松力矩期间若**不回包**（见 §10 R1），该轴无法守；此时界面明确标"该轴松手期间无法监测，请扶稳"。
2. **failsafe 回锁**：手柄掉线 / 窗口失焦 / 程序退出 / 总线掉线 / 任何未捕获异常 → **立刻全轴保持**。退出流程固定为"全轴锁 → 停线程 → 关适配器"。
3. **逐轴示范顺序提示**：单轴示教时界面常驻"当前可动：J3（按住 RB）；其余 6 轴已锁定"。

### 1.4 示教读数不依赖"松力矩时的回包"（重要）

**回锁后再读角**：按住 RB 松 → 手掰 → 松手回锁 → 从缓存/查询读角度。回锁状态下 `0x92` 必回包，所以**单轴示教和全松示教都不需要在释放状态读位置**。这直接消掉了"松力矩后电机不理人"这个最大不确定性。

### 1.5 重力带来的长期隐患：保持电流与温升

7 轴臂靠通电保持 = 常态大电流。新增（必做）：
- 每轴显示**保持电流 iq**（鑫械技 `0x9C`）与**力矩/温度**（达妙反馈），>阈值黄灯、>更高阈值红条 + 提示。
- 顶部一行汇总："最热关节 J3 52℃ / 最大保持电流 J2 3.1A"。
- 文档写明：**长时间保持后要落在支撑/锚点上再断电；断电 = 掉臂**。

### 1.6 一键"安全位"

任意一个录制点可标记为 **安全位**；界面一个按钮「回安全位并保持」。断电/收工前点一下，把臂放到有支撑的低位。

---

## 2. 机械模型：joint 与 anchor

`config.json` 里每轴加 `role`：

| role | 谁 | 手柄 | 行为 |
|---|---|---|---|
| `joint` | J1–J7 | 双摇杆 4 个 + 方向键 3 个 | 连续点动、参与示教与回放、受软限位 |
| `anchor` | L0、L8 | LB / RB | 默认"夹紧/松开"两态；**可切成点动** |

**锚点两种模式（设置里切，默认 clamp）**：
- `clamp`：界面/手柄两个按钮"夹紧 / 松开"，位置由用户**学习**：把臂摆好 → 点"记录为夹紧位" → 点"记录为松开位"。之后夹紧 = 走到夹紧位并保持，松开 = 走到松开位。带位置容差判定与超时告警。
- `jog`：按点动处理（带软限位、很低的默认速度）。

**锚点互锁**：就绪检查里必须"锚点已达夹紧位（容差可配）"，否则播放与点动按钮置灰，状态栏说明原因；锚点动作期间禁止关节运动。

**逻辑角与标定**：每轴 `dir: ±1`、`zero_deg`、`limit_deg:[min,max]`；内部一律用**逻辑角(°)** = `dir * (raw_deg - zero_deg)`，下发改回 raw。默认 `dir=1, zero=0` 即原行为。设置页带"点动一下验证正方向对不对"的助手 + "慢慢推到机械极限，点一下记录为限位"（软限位学习）。

---

## 3. 录制：只记位置，回放自己算顺滑

### 3.1 数据形态

```json
{
  "format": "wormcontrol/2", "title": "抓取演示", "created": "2026-03-01T10:22:00",
  "caps": {"J1": {"v_deg_s": 20, "a_deg_s2": 60}},
  "waypoints": [
    {"note": "起点：全部贴地", "speed_scale": 0.6, "safe": true,
     "pose": {"J1": 12.3, "J2": -40.0}},
    {"note": "抓取位", "speed_scale": 0.3, "pose": {"J1": 20.0}}
  ]
}
```

- `note`：**每个录制点一段备注**；列表显示 `#3 [抓取位]`，回放状态栏显示 `正在走到 #3：抓取位`。
- `speed_scale`：**每段单独限速**。
- `safe`：安全位标记。
- 旧档 `host2/motion_program.json` 直接可读，自动升级。
- 原子写 + 每 5 秒自动草稿 + 打开时提示"发现未保存草稿，恢复？"。

### 3.2 回放规划器（要"顺"，这是核心）

`record/planner.py`（纯函数，可单测）：

1. 点位连成关节空间折线，按各轴 `v_deg_s` 做"同步归一化"。
2. 折线按固定步长（每轴单步 ≤0.25°）重采样。
3. 前向/后向速度限制扫描 + 转角限速 → 全程速度曲线。
4. `sample(t) -> {axis: 逻辑角°}`，S 形缓起缓停，**段间不硬停**。

播放前**预检**：预计时长、各轴最大速度/加速度、每点限位检查、锚点是否夹紧、各轴是否在线/无错误位。任一项不绿 → 播放键置灰并说明。

### 3.3 播放执行

- 独立播放线程按 `playback.stream_hz`（默认 30 Hz）取 `sample(t)`，只给"目标变化 >0.02°"的轴下发。
- 中止条件：急停 / 用户停止 / 断开 / 掉线 / 相关轴离线 >300ms / Drop Guard → **全轴保持**并报原因。
- **逐步执行**、**循环/往返**。
- 回放从"当前姿态"起算：若差得远，先插一段直线过去（可关）。

### 3.4 示教流程（手柄）

| 场景 | 手柄 | 说明 |
|---|---|---|
| 选关节 | 点动页 或 录制页 D-pad ←→ | 界面高亮"当前关节" |
| 单轴松动 | **按住 RB** | 松手即回锁；橙条 + 短震 |
| 全松（可选） | **按住 LB+RB 1s** → 2s 倒计时 → 松 | 松开任一键立刻全部回锁 |
| 记录当前姿态 | **A** | 弹备注输入，回车保存 |
| 覆盖选中点 | **按住 Y 1s** | "用当前姿态覆盖 #3"，二次确认 |
| 上一/下一步 | **D-pad ↑ / ↓** | 选中并**移动到该点** |
| 播放 / 停止 | **Y / B** | — |
| 删除选中点 | **X** | 可 Ctrl+Z 撤销 |
| 急停 | **Back 长按 0.8s** | 任何页面 |

编辑能力：增/删/复制/上下移/重命名 + Ctrl+Z / Ctrl+Y；点位微调（掰到更好 → 覆盖此点 / 另存为新点）。

---

## 4. 手柄（XInput via ctypes，零依赖）

- `input/xinput.py`：ctypes 调 `XInput1_4 → 1_3 → 9_1_0`，100 Hz 轮询，`1167` = 掉线（→ 立即全轴保持）；`XInputSetState` 做震动。
- `input/router.py`：纯逻辑（死区/边沿/长按/模式过滤）。
- `input/backend_pygame.py`：可选兜底。
- 页面实时显示按键/摇杆状态；映射可改并存 `gamepad.json`。

**点动页映射（默认，可改）**：左摇杆 X/Y → J1/J2，右摇杆 X/Y → J3/J4，D-pad ↑↓← → J5/J6/J7，D-pad → 全轴锁定，LB/RB → 锚点 L0/L8 夹紧·松开，A 全轴锁定 / B 全轴松开 / Y 清故障，LT·RT 速度倍率，Start 切页。

**吞吐**：`bus: {tick_hz: 30, max_tx_per_tick: 9, tx_min_interval_s: 0.002}`，优先级 **estop > control > stream > teach > keep**，保留"control 不被 keep 饿死"；丢弃 >0 时黄灯提示降档；`tools/bandwidth.py` 实测后再调。

---

## 5. 诊断与 Windows

**本机实测**：Python 3.13.2 / PySide6 6.11.1 / python-can 4.6.1 / pyusb 1.3.1 已装；**`libusb1.get_backend()` 返回 None、site-packages 里没有 `libusb-1.0.dll`** ⇒ 这台 Windows 现在连不上 candleLight。

- `link/usb_dll.py`：启动依次 `os.add_dll_directory()`（`libs/` → `%LOCALAPPDATA%\wormControl\libs\` → 安装目录）再 `import usb.core`；缺 DLL **不崩**。
- `tools/fetch_libusb.py` + GUI 同款按钮。
- **诊断页 12 项体检**：依赖 / libusb / USB 枚举 / WinUSB 驱动 / 打开总线 / 听 3 秒总线 / 120Ω 提示 / 逐轴点名 / 波特率扫描 / ID 盘点 / 错误帧翻译 / 达妙量程核对。
- 英文报错中文翻译表、一键诊断报告、三色健康灯。
- `START.bat`；日志与崩溃栈默认写 `%LOCALAPPDATA%`；便携包（`portable.flag`）
  改写到 `<程序目录>\data`。**不做单文件 exe**；2026-10 增加**内置 Python 运行时的
  便携文件夹**（`BUILD_PORTABLE.bat` / `tools/build_portable.py`）。

---

## 6. 目录结构

```text
wormControl/
├─ START.bat  CHECK.bat  BUILD_PORTABLE.bat  requirements.txt  README.md  config.json  gamepad.json
├─ portable.flag（仅便携包）  runtime/（构建生成）  data/（便携包数据）
├─ libs/  programs/  logs/
├─ docs/  PLAN.md  接线与排障.md  手柄说明.md  拖动示教与安全.md  验收清单.md
├─ wormcontrol/
│  ├─ __main__.py app.py envcheck.py models.py config.py paths.py
│  ├─ core/    units.py diag.py health.py
│  ├─ link/    gs_usb.py txqueue.py usb_dll.py
│  ├─ bus/     can_bus.py contracts.py
│  ├─ sim/     motors.py frames.py fleet.py bus.py
│  ├─ protocol/ xinxieji.py damiao.py
│  ├─ drivers/ base.py xinxieji.py damiao.py
│  ├─ hub/     hub.py scheduler.py state.py
│  ├─ record/  document.py planner.py player.py
│  ├─ teach/   session.py probe.py
│  ├─ safety/  dropguard.py interlocks.py readiness.py
│  ├─ diag/    translate.py checks.py scan.py report.py
│  ├─ input/   xinput.py backend_pygame.py fake.py router.py mapping.py
│  ├─ axis_map.py id_check.py id_probe.py
│  └─ ui/      main_window.py page_record.py page_jog.py page_diag.py page_settings.py
├─ tools/  build_portable.py bootstrap.py find_python.bat verify_install.py
│          run_tests.py smoke_ui.py hw_probe.py bandwidth.py fetch_libusb.py
└─ tests/
```

---

## 7. 分阶段（每阶段独立可验）

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P0 骨架** | 目录/PLAN/config/START.bat；迁移 protocol+drivers+hub+bus+sim；仿真能连；迁移测试全绿 | 离屏冒烟过；旧协议/调度/sim 测试全绿 |
| **P1 传输+环境** | `usb_dll`、`envcheck`、gs_usb 开/关/探活、日志落 LOCALAPPDATA | 本机"缺 libusb"能准确说清；插板能连并见 TX/RX |
| **P2 诊断页** | translate/checks/scan/report + 健康灯 | 无 DLL / 无设备 / 有设备 三态结论正确 |
| **P3 手柄+点动** | xinput/router/mapping + 点动页 + 震动 + 热插拔 + 键盘等价键 | 假手柄跑通映射；真手柄 7 关节 + 2 锚点都能动、松手即停 |
| **P4 安全外壳** | 状态机、急停=保持、强制卸载、failsafe、就绪检查、锚点互锁、标定/软限位学习、Drop Guard | 仿真里逐条过 |
| **P5 录制+平滑回放** | document/planner/player + 点位编辑/备注/撤销/每段限速/逐步/循环/CSV+曲线 | 记 5 点带备注→存→重开→回放；规划器单测全绿；旧档可读 |
| **P6 示教+真机** | 单轴/全松示教、覆盖此点、`hw_probe`、真机调参 | 仿真"掰→回锁→记点"闭环；真机按 `hw_probe` 确认未知项 |
| **P7 打磨** | 文案/文档/性能、验收清单逐条跑 | 新机器按 README ≤15 分钟录第一段 |

---

## 8. 测试

- **迁移**：协议帧、TX 管道、调度、九轴饥饿回归、ID 读写、映射落盘、仿真总线、gs_usb 枚举/线上行为/真库契约。
- **新增**：`test_planner.py`、`test_dropguard.py`、`test_safety_state.py`、`test_teach_session.py`、`test_anchor.py`、`test_record_document.py`、`test_gamepad_router.py`、`test_gamepad_mapping.py`、`test_readiness.py`、`test_diagnostics.py`、`test_ui_smoke.py`。

---

## 9. 真机验收清单

1. 诊断页：无适配器 → 缺 libusb/无设备文案正确；插上 → PASS 或给 Zadig 步骤。
2. 连接 → 听总线见各 ID 帧；拔电机强电再听 → 0 帧 + "查强电/电阻"。
3. `hw_probe` 确认：鑫械技 `0x80` 后是否回 `0x92`、达妙寄存器读。
4. 点动：7 关节 + 2 锚点逐一动；软限位拦；松手即停并保持。
5. **安全**：急停 = 原地保持（臂不下落）；强制卸载长按 2s 才生效；拔手柄 / 切窗口 / 关程序 → 臂立即保持。
6. 单轴示教：按住 RB 松 → 掰 → 松手回锁 → A 记点；Drop Guard 用"快速推一下"验证。
7. 全松示教：双键 1s → 倒计时 → 松 → 松开即回锁。
8. 录制 5 点（含备注、每段限速）→ 存 → 重开 → **平滑回放** → 逐步执行 → 循环/往返 → 导出 CSV。
9. 点位微调覆盖。
10. 断 USB：1~2 秒内"适配器已掉线" + 停发 + 全轴保持。

---

## 10. 风险与明确不确定项

| 项 | 说明 | 回退 |
|---|---|---|
| **松力矩期间不回包** | 只影响 Drop Guard；示教读角在回锁后进行 | 该轴标"无法监测"，提示扶稳 |
| 达妙锚点两态/点动 | 做成可选（clamp/jog），学习两个位置 | 设置里切 |
| 保持电流/温升 | 7 轴臂靠电保持 | 显示 + 告警 + "回安全位再断电" |
| 平滑回放手感 | 规划器有单测，真机可能有差异 | 设置里"加速度上限/转角减速强度"旋钮 |
| 0x81 保持是否缓慢下沉 | 现场已知"锁定变硬"，重载未知 | `hold_strategy: brake | position` |
| 吞吐 | 默认 30 Hz 保守 | 实测后调，丢帧自动降档 |

## 11. 明确不做（v1）

运动学/IK、刷固件、slcan 串口后端、`简控/联控/档位` 三个旧对话框、操作审计日志、单文件 exe、锚点拖动示教、连续时间轴录制。

> **例外（2026-10-25，用户批准）**：3D 仿真页允许“**仅显示用**正运动学（FK）”，
> 只放在 `wormcontrol/sim3d/`，只读 `SessionSnapshot`、不下发运动、不做逆解、不参与规划/安全。
> 控制用运动学/IK 仍然不做。见 [`docs/3D仿真.md`](3D仿真.md)。

## 12. 假设

1. 设备 = **7 关节（鑫械技 J1–J7）+ 2 锚点（达妙 L0/L8）**，1 Mbps，ID 表沿用 `config.json`。
2. 只支持 candleLight(gs_usb)；删 `pyserial` 与串口分支。
3. 手柄为一台有线 Xbox（XInput）；摇杆↔关节映射可改。
4. 备注粒度 = 每个录制点一段；`config.json` 另留可选轴标签字段（`desc`）。
5. 急停语义改为"保持"。
6. 开发机做离屏/仿真验收；§9 真机项需用户插板子，`hw_probe.py` 引导。

---

## 13. 实施进度

> 施工时逐条勾。**"已完成"必须同时写明验收方式**（哪条命令/哪个测试跑绿）。

- [x] **P0 骨架** —— 目录 / PLAN / config / START.bat / 迁移 protocol·drivers·hub·bus·sim / 仿真开窗 / 迁移测试全绿
  - 验收：`python tools\run_tests.py tests --each`；`python tools\smoke_ui.py`
- [x] **P1 传输+环境** —— `link/usb_dll.py`（DLL 目录注册 + 后端判定）、`envcheck`、日志落 `%LOCALAPPDATA%`（可用 `WORMCONTROL_DATA_DIR` 覆盖）
  - 验收：`python -m wormcontrol.envcheck` 在本机准确报出"缺 libusb 且系统里没有 DLL"
- [x] **P2 诊断** —— 13 类报错中文翻译 + 六项环境体检 + **听总线 / 逐轴点名 / 鑫械技 ID 盘点 / 波特率扫描** + 诊断报告 + 三色健康灯
  - 验收：`tests/test_scan.py`（12）、`tests/test_diag_and_document.py`（23）
- [x] **P3 手柄+点动** —— XInput（ctypes，零依赖）+ 纯逻辑路由 + 映射 JSON + 震动 + 热插拔即停 + 界面分发
  - 验收：`tests/test_gamepad_router.py`（43）、`test_gamepad_mapping.py`（35）、`test_ui_dispatch.py`（11）
- [x] **P4 安全外壳** —— 急停=保持（无反馈不发锁定帧）、掉线即保持、就绪检查表、锚点互锁（松着必拦 / 未学习只提醒）、防坠守卫、强制卸载
  - 验收：`tests/test_session_safety.py`（10，含"急停不许出现松力矩帧"）、`tests/test_safety.py`（25）
- [x] **P5 录制+平滑回放** —— 文档 v2 + 备注 + 段限速 + 安全位 + 撤销重做 + 草稿 + CSV；规划器（同步归一化 + TOPP 扫描 + S 形时间参数化）+ 流式播放（一次/循环/往返/逐步/暂停）+ 段间不停顿
  - 验收：`test_planner.py`（45）、`test_player.py`（9）、`test_diag_and_document.py`（23）；冒烟里跑完整"记 3 点 → 回放 → 回就绪"
- [x] **P6 示教+真机工具** —— 单轴按住松手（回锁后读角）、全松 1.5 秒确认、能否手掰探测、`tools/hw_probe.py`（含"松力矩是否回包"实测）、`tools/bandwidth.py`
  - 验收：`test_safety.py` 的 probe 用例；冒烟覆盖 TEACH 相位切换（`test_ui_dispatch.py`）
- [x] **P7 文档与打磨** —— README / 接线与排障 / 手柄说明 / 拖动示教与安全 / 验收清单
  - 待上机：周期频率与加速度上限的实测调参（`bandwidth.py`）、软限位与方向的标定

### 测试总量

`python tools\run_tests.py tests --each` → **31/31 文件全绿**；
`python tools\smoke_ui.py` → **18/18 项通过**（含完整回放与急停恢复）；
`python tools\smoke_ui.py --touch` → **27/27 项通过**（触屏布局 + 安全区 + 两段式松手）。

### 实施过程中对计划的增补（都是为了让依赖方向更干净）

| 增补 | 原因 |
|---|---|
| `wormcontrol/bus/contracts.py` | 计划里 `TickWant/PlannedTx` 放在 `hub/scheduler`，会让 `drivers/` 反向依赖 `hub/`。下沉到总线层后依赖单向：`drivers → bus`。`hub/scheduler` 继续 re-export，旧导入不受影响。 |
| `wormcontrol/hub/axes.py`（`AxisRuntime`） | 计划里逻辑角换算散落在各处；集中成一个门面：原生↔度↔逻辑角 + 软限位 + 点动（含"无反馈就减半"）。 |
| `wormcontrol/hub/session.py`（`RigSession`） | 界面不该直接指挥 hub/bus；会话层负责相位机、急停语义、保持重试、防坠守卫、就绪检查、帧分发。 |
| `wormcontrol/paths.py` / `config.py` | 便携配置 + 可写用户数据分离；完整配置读写（轴表 + bus/motion/teaching + 原子写）。 |
| `drivers.base.hold()/release()` | 让"急停=保持""松手=示教"成为驱动层一等语义（而不是界面里临时拼帧）。 |
| `wormcontrol/safety/{dropguard,readiness}.py` | 计划把它们放在安全外壳里；实现时独立成纯函数模块（可单测、不碰 Qt/总线）。 |
| `wormcontrol/ui/gamepad_bridge.py` | 计划没写这一层；实际需要"Qt 定时器 ↔ 纯逻辑路由"的唯一桥接点。 |
| `wormcontrol/teach/probe.py` 而非 `teach/session.py` | 单轴/全松示教的状态机已被 `session.release_* / leave_teach` 覆盖，再建一个 `TeachSession` 会形成两份状态；只保留"能力探测"这个真正独立的部分。 |
| 删除 `position_slots` / `simple_control` / `multi_jog` / `serial_ports` 与其测试 | 计划 §11 已确认：被点动页与录制页覆盖。 |

### 施工中发现并修掉的真实缺陷

| 缺陷 | 表现 | 修法 |
|---|---|---|
| 达妙无反馈时 `enter_lock` 以 `0 rad` 为目标 | 急停时可能把轴**指到零位** | `DamiaoDriver.hold()`：没反馈就一帧不发，并把错误写进状态 |
| 播放线程直接改 Qt 控件 | 冒烟直接 **0xC0000005 崩溃**（`QBackingStore::endPaint` 告警） | 播放器回调只存值，UI 在 `poll_async()` 里更新 |
| 松杆后相位一直显示"点动中" | 状态栏文案错 | `hold_axis` 里检查"是否还有轴在速度环"再回 READY |
| 防坠守卫的 `_blind` 同时承担"监视名单"与"无反馈" | 第一拍有反馈后过滤条件失效，没绑定的轴也会被监视 | 拆成 `_armed_axes` 与 `_blind` |
| 锚点未学习就彻底拦住播放 | 第一次用的人被卡在播放按钮前 | 未学习 → 只提醒；**松着**才拦（互锁的本意） |
| 界面预检时长偏乐观 | 段限速没传给 preflight | `build_path` 把 `segment_speed_scale` 一起传给 `preflight` |
| **总线扫描占着 GUI 线程 3~8 秒** | 听总线/点名/波特率扫描期间窗口"未响应"，**急停按不动**（安全相关） | 全部改到工作线程 + Qt 信号回主线程渲染；扫描期间按钮置灰防重入；结果对象在 GUI 线程格式化 |
| **达妙点名会把邻居的反馈当成自己的回包** | 一台没接的达妙也显示"在线"（假阳性） | 判据改成"数据域回显 ESC_ID + `0x33`"，并加回归用例 |
| **断开顺序反了** | 先断总线再停播放器，播放线程还在往关掉的总线发帧 | 先 `stop_playback`（join 线程）再 `disconnect`；关窗同理 |
| **告警回调可能从工作线程碰控件** | 一旦有非 GUI 线程调 `estop` 就会崩 | 会话告警改为发 Qt 信号，由 GUI 线程执行 `_on_alert` |
| **连上总线时体检还会去 open 设备** | 与 python-can 抢设备，可能把在用的连接搞坏 | 已连接时跳过 `check_device_openable` |
| 扫描到一半关窗口 | 工作线程 emit 到已删除的 QObject → `Signal source has been deleted` | worker 不挂父对象 + emit 包 try/except |
| **一帧 USB 写能卡 1000 ms，急停跟着迟到** | 总线没 ACK / 端点 stall 时 TX 线程被按在 write 里 | 打开后把 pyusb `default_timeout` 压到 250 ms；`_io_lock` 带超时；急停帧抢不到锁就重排 |
| **持锁调 `_link_diag()` 自死锁**（施工时真踩到） | 总线"慢写"判定路径把自己锁死，整个 TX 线程永久卡住 | 诊断调用一律移到放锁之后，并在两处注释"持锁禁止调用" |
| 写失败被误判成"回压无事" | 发送通路坏了却永远判不出掉线 | 写失败一律计入掉线连击；探活只补充诊断信息，不改变判据 |
| 日志写不进去时刷屏 | 沙箱/只读盘下一条日志变两行、几百行噪声 | `DiagLog` 连续失败 3 次后彻底停用文件日志 |

### 线程与阻塞现状（审计结论）

| 路径 | 线程 | 会不会卡 | 说明 |
|---|---|---|---|
| `bus.send` | 任意 | **不会** | 只入有界优先队列；满了直接丢并计数，不做 I/O |
| 点动 / 保持 / 走位 / 锚点 / 松手 | GUI | 不会 | 全是入队，不等 ACK |
| 急停 | GUI（也可跨线程） | 不会（入队）/ 受 USB 上限约束（见下） | 绕过节流，但与普通帧共用同一个 TX 线程 |
| 环境体检 | GUI | ≤ 数百 ms | 已连接时跳过"打开设备"；有等待光标 |
| 听总线 / 点名 / ID 盘点 / 波特率 | **工作线程** | GUI 不卡 | 3~8 秒都在后台；急停随时可用 |
| 回放 | **播放线程** | GUI 不卡 | 回调只存值，UI 每 50 ms 取一次 |
| 规划（播放前） | GUI | 200 点约 5 ms | >500 点会先弹确认 |
| 连接（打开 USB） | GUI | **0.2~1 s** | 有意的同步：先画"正在连接…"再阻塞 |
| 断开 / 关窗 | GUI | 通常 ~100 ms，上限数秒 | 逐个 join 线程（2 s 上限），已先停播放器 |

### 总线级阻塞（candleLight 是我们自己控制收发）

这一节是"USB 设备由我们全权驱动"带来的、**串口时代不存在**的问题。事实（读
site-packages 源码确认）：

1. `python-can` 的 `GsUsbBus.send()` 不传 timeout → pyusb 用
   `Device.default_timeout`，默认 **1000 ms**（`usb.core._DEFAULT_TIMEOUT`）；
2. 设备 TX FIFO 满 / 端点 stall 时，这次 bulk 写会一直等，**最多 1 秒**；
3. 我们的 TX 线程是**唯一**写者，且 `estop` 帧和普通帧走同一个线程 ⇒ 一帧卡住，
   急停最多迟到 1 秒；
4. 我们的 `_io_lock` 同时被 RX 线程持有（每次 `recv` 约 10 ms）⇒ 写阻塞时 RX 也拿不到锁，
   反馈/掉线判定一起被饿住。

对策（每条都有测试，见 `tests/test_bus_blocking.py`）：

| 措施 | 作用 |
|---|---|
| 打开设备后把 `Device.default_timeout` 改成 **250 ms** | 把"一帧最多卡 1000 ms"压到 250 ms；仍远大于真实需要的 ~1 ms |
| `_io_lock` 一律 `acquire(timeout=…)`（普通 150 ms / 急停 500 ms） | **永不无限等**；抢不到就计数，急停帧重排下一拍再试 |
| TX 写失败**一律**计入掉线连击；超时时额外做一次只读探活 | 探活只用于**诊断与回压计数**，不改变掉线判据 —— 探活走 control 端点，bulk 端点 stall 时它照样通，若据此"不判"就永远发现不了发送通路坏了 |
| 观测并暴露：`tx_ms_avg/max`、`tx_slow`、`tx_stall`、`tx_timeouts`、`tx_lock_timeouts`、`estop_count/late/latency_max` | 诊断页有一行"总线时序"实时显示；状态栏在回压/急停迟到时直接报警 |
| `TxQueue` 有界 + 丢弃计数 | 队列满时宁可丢帧也不无限堆积（旧帧本来也过期了） |

> 施工时这里真的踩了一次：`_wire_send` 持着 `_io_lock` 调了会取同一把锁的
> `_link_diag()` → **自死锁**（由 `faulthandler` 抓到的栈定位）。现在所有诊断调用
> 都严格放在放锁之后，并在两处写了"持锁禁止调用"的注释。

---

## 14. T 阶段：掌机 / 触屏适配（后补）

目标机器：Windows 掌机，1280×720 逻辑分辨率，无实体键盘。桌面档保持原样。

| 阶段 | 内容 | 验收 |
|---|---|---|
| **T0 主题/配置** | `ui.touch/scale/fullscreen`、`motion.max_release_s`、`ui/theme.py`（UiProfile/QSS/自动判定/命令行）、高 DPI PassThrough、`pythonw` 无 stderr 保护 | `test_ui_theme.py`；旧配置缺字段仍能读 |
| **T1 布局** | `FlowLayout`、`ui/touch.py`（QScroller/OSK）、顶栏两行、点动滚动区、录制四标签页、诊断三标签页、设置页放大 | `smoke_ui.py --touch` 无横向滚动；安全按钮不在滚动区 |
| **T2 触点** | `HoldButton`、滑条触摸、`JoystickSlider` 手指拖动、QScroller 去回弹 | `test_touch_ui.py`；真机手滑出/取消即回锁 |
| **T3 输入** | 触屏备注框（快捷备注 + `⌨ 键盘`）、`open_touch_keyboard` | 掌机上能不起实体键盘记点 |
| **T4 安全** | 全部松手改成"先确认 → 再按住 1.5 秒"；失焦/触摸取消/弹窗前全轴保持；松手超时回锁 | `test_session_safety.py` 超时用例（无松力矩帧）；`test_touch_ui.py` 失焦/两段式 |
| **T5 测试/文档** | `test_ui_theme.py`、`test_touch_ui.py`、`test_shortcut.py`、smoke `--touch/--shots`、README/排障/验收/PLAN | 31 个测试文件全绿；双档冒烟全绿 |
| **T6 快捷方式** | `wormcontrol/shortcut.py`、`tools/make_touch_shortcut.py`、`MAKE_TOUCH_SHORTCUT.bat`、`START_TOUCH.bat`、设置页按钮；交付桌面 `wormControl 触屏版.lnk` | 双击无控制台进触屏档；COM 读回 target=`pythonw.exe`、args=`-m wormcontrol --touch` |

### T 阶段验收命令

```bat
python tools\run_tests.py tests --each
python tools\smoke_ui.py
python tools\smoke_ui.py --touch
python tools\make_touch_shortcut.py
```

### 施工中发现并修掉的真实缺陷

- **全部松手顺序错误**：旧实现"先按 1.5 秒 → 弹确认框 → 松手"。为了点确认必须先松开
  按钮，`released` 在 `_teach_all_active` 置位之前到达；确认后调用
  `release_all_for_teach()`，但再也不会有 `released` 来回收 → 整条臂可能一直松着。
  已改成"先确认 → 重新按住 1.5 秒 → 松手回锁"。
- **`teach_all_begin` 被重复定义**：后一个无参版本覆盖了前一个，手柄 LT 传
  `confirm=False` 会抛 `TypeError`。已合并为一个带默认参数的实现。
- **`main_window` 文档说"窗口失焦 → 保持"，但代码里没有**：本次补上
  `WindowDeactivate / ApplicationStateChange / TouchCancel` 的保持与停播。
- **`QScrollerProperties` 没有 `OvershootPolicy` 这个 metric**：实际是
  `VerticalOvershootPolicy` / `HorizontalOvershootPolicy`，注册失败会被 try/except
  静默吞掉；已修正并用测试断言注册成功。
