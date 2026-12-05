---
name: wormlab-spacecraft-anchors
description: 复杂航天器跨 90° 外折棱零扭转多表面锚点拓扑设计、80 mm 对接通道受阻排障与 spacecraft_pipeline.py 一键接入适配编排。当需要为特定臂展机型规划跨越多个星体结构面的闭环行走路线、消除外折棱翻越碰撞或腕部扭转干涉、通过网格射线剔除光学开孔与薄太阳翼禁区、执行 onboard/adapt 全链路自动重排，或在星体上增配太阳翼铰链、工具座与探伤点后验证闭环行走冒烟时使用。
---

# WormLab 航天器资产接入与多表面锚点布设

目标：将任意航天器 STEP 包络或既有卫星资产转化为多表面可达、跨 90° 外折棱零扭转过渡、通过 80 mm 轴向对接通道与碰撞复检的可执行仿真资产。

标准链路：`Inspect → Import / Layout → Corridor Audit → Six-Face Visual Check → Smoke Task`

## 按需加载参考

- 涉及外折棱边距计算、零扭转 `forward` 轴向推导、开孔射线剔除或 2.0 碰撞豁免细节时，读取 [anchor_corridor_spec.md](./references/anchor_corridor_spec.md)。

## 工作约定

- **单一实现路径**：锚点表面发现、外折棱桥接、网格射线贴合与通道校核统一调用 `wormlab/anchor_layout.py` 与 `python -m wormlab.cli asset`（`import-step`、`layout`、`audit`、`inspect`），不另写一套。排查时的临时脚本写在仓库外或 `outputs/scratch/`，不入库。
- **数据来源透明**：资产四文件（`shape.json`、`mass.json`、`interfaces.json`、`moving.json`）均须标明 `status`（`measured` 或 `placeholder`）与真实 `source`，自动生成的锚点、估算质量与演示弹簧阻尼一律标 `placeholder`。
- **客户模型隔离**：由外部 STEP 导入的资产默认输出至仓库忽略的 `assets/imported/<id>/`，不复制原始 `.stp` 文件。
- **视觉与物理双重确认**：排查星体姿态（如对地 `-Z` 大口径镜头、天顶 `+Z` 对接环、`±X/±Y` 太阳翼与散热面）要看 `python -m wormlab.cli asset inspect` 生成的八宫格图 `contact_sheet.png`，只看包围盒坐标容易判断错。

## 1. 新航天器 STEP 一键接入与多表面布点

选型前可先用 `./.venv/bin/python -m wormlab.cli asset robot-step --list-scales` 查看可用机械臂缩比档位。当输入为 `.stp` / `.step` 文件时，优先运行本技能编排脚本完成导入、多表面锚点生成、通道校核与八宫格六面巡检图渲染：

```bash
./.venv/bin/python .agents/skills/wormlab-spacecraft-anchors/scripts/spacecraft_pipeline.py onboard \
  path/to/model.stp \
  --id custom_sat \
  --name "某型遥感卫星" \
  --robot worm_2_0_077
```

或分步调用统一领域 CLI：

```bash
./.venv/bin/python -m wormlab.cli asset import-step path/to/model.stp --id custom_sat --name "某型遥感卫星" --anchors multi --robot worm_2_0_077
./.venv/bin/python -m wormlab.cli asset audit assets/imported/custom_sat --robot default,worm_2_0_077
./.venv/bin/python -m wormlab.cli asset inspect assets/imported/custom_sat --robot worm_2_0_077
```

## 2. 既有卫星资产或场景适配新机械臂型号（重排锚点）

当已有资产（如 `assets/satellites/*` 或 `assets/imported/*`）只布设了单面锚点，或切换机械臂型号（`worm_2_0`、`worm_2_0_077`、`worm_2_0_062`、`worm_2_0_047`、`anchor_05m`）后出现跨棱干涉或步距超限时：

1. **先做多型号通道体检**，定位具体受阻锚点、碰撞几何对或超限路段：
   ```bash
   ./.venv/bin/python -m wormlab.cli asset audit <资产目录或场景JSON> --robot default,worm_2_0_077,worm_2_0_047
   ```
2. **执行跨平面多表面自动重排、通道复检与六面巡检**：
   ```bash
   ./.venv/bin/python .agents/skills/wormlab-spacecraft-anchors/scripts/spacecraft_pipeline.py adapt \
     <资产目录或场景JSON> \
     --robot worm_2_0_077 \
     --out outputs/adapted_sat \
     --walk-legs 4
   ```
   确认无误后再使用 `--in-place` 写回目标资产（注意：内置演示占位资产 `assets/satellites/*` 归 `python -m wormlab.cli asset placeholder-satellites` 维护，修改前确认需求范围）。

## 3. 增配太阳翼、工具座与关键模块探伤点

在 `interfaces.json` 与 `moving.json` 中补充业务接口后：

1. 核对 `templates.offers` 自动生成的任务清单（通过 `python -m wormlab.cli asset inspect` 输出的 `task_offers` 字段确认）；
2. 指定目标机械臂型号执行无头闭环冒烟（结束时若为在轨自由漂浮，确认无异常外力导致星体持续自旋）：
   ```bash
   ./.venv/bin/python -m wormlab.cli ops run-task "巡检关键模块" --scene assets/imported/t5_envelope --robot worm_2_0_077
   ./.venv/bin/python -m wormlab.cli ops run-task tasks/卫星上展开副翼.json --scene assets/imported/t5_envelope --robot worm_2_0_077 \
     --faults '[{"kind":"wing_stuck","wing":"w1","at_deg":35,"torque_nm":0.6}]'
   ```
