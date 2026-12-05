---
name: wormlab-asset
description: WormLab 通用资产构建 CLI（asset 领域）：机械臂冻结 STEP 网格重建与多缩比机型档位查询、单步卫星 STEP 四文件转换、离屏视角渲染、四型演示占位卫星生成及 NASA 轨道天空盒贴图拉取与烘焙。当需要调用 asset 命令行构建机械臂碰撞/视觉网格、列出机型缩比参数、执行单命令资产转换、生成内置占位卫星或更新轨道天空盒时使用；复杂星体多表面跨棱锚点拓扑设计与受阻排障请转用 wormlab-spacecraft-anchors。
---

# WormLab 资产构建、导入与巡检（`asset` 领域）

目标：通过统一模块化命令行 `python -m wormlab.cli asset <command>` 管理机械臂多缩比 STEP 网格、航天器四文件资产、跨表面锚点通道与轨道环境贴图，保持单一实现路径与来源透明。

## 按需加载参考

- 查阅资产四文件结构、机型缩比参数、子命令完整参数表与环境依赖边界时，读取 [asset_reference.md](./references/asset_reference.md)。

## 工作约定

- **单一入口**：资产构建、STEP 导入、锚点排布校核与离屏巡检统一调用 `python -m wormlab.cli asset ...`（`tools/*.py` 是兼容入口）。现有子命令不够用时，临时脚本写在仓库外或 `outputs/scratch/`，不入库。
- **环境边界**：日常巡检、锚点排布校核、占位卫星生成与天空盒烘焙使用 `./.venv/bin/python`；涉及 `.stp` / `.step` 几何转换的 `robot-step`（无 `--list-scales`）与 `import-step` 需在具备 `cascadio` 与 `trimesh`（`requirements-tools.txt`）的环境中运行。
- **来源标记与隔离**：航天器资产的四份文件（`shape.json`、`mass.json`、`interfaces.json`、`moving.json`）均须写明 `status`（`measured` 或 `placeholder`）与 `source`；外部客户 STEP 导入结果默认写至不入库的 `assets/imported/<id>/`，内置演示卫星 `assets/satellites/*` 仅经 `placeholder-satellites` 统一生成。

## 1. 机器人多缩比机型查询与 2.0 STEP 网格构建

1. **快速查看全部已登记机型与缩比档位**（零重型依赖，双虚拟环境均秒回）：
   ```bash
   ./.venv/bin/python -m wormlab.cli asset robot-step --list-scales
   ./.venv/bin/python -m wormlab.cli asset robot-step --list-scales --json
   ```
   列出 `default`（1.0 胶囊包络）、`worm_2_0`（1.0×）、`worm_2_0_077`（0.77× 标准适配）、`worm_2_0_062`（0.62× 轻巧适配）、`worm_2_0_047`（0.47× 紧凑缩比）与 `anchor_05m`（星上载荷 150 N·m）的臂展、力矩上限与底座包络。

2. **从冻结 STEP 重建凸包碰撞 STL、解析法线多材质 MSH 与三级锁紧齿轮网格**：
   ```bash
   ./.venv/bin/python -m wormlab.cli asset robot-step --source <冻结STEP目录> --out assets/robot_step
   ```

## 2. 航天器 STEP 导入、跨表面锚点排布与六面巡检

1. **导入航天器 STEP 模型为四文件资产**（自动映射航天器光学材质、导出双面法线 STL、生成保守包络避障方盒与跨表面锚点并校核 80 mm 通道）：
   ```bash
   ./.venv/bin/python -m wormlab.cli asset import-step path/to/model.stp \
     --id custom_sat \
     --name "某型遥感卫星" \
     --anchors multi \
     --robot worm_2_0_077
   ```

2. **多型号 80 mm 轴向对接通道与路线可规划性校核**（未通过时返回非 0 退出码）：
   ```bash
   ./.venv/bin/python -m wormlab.cli asset audit assets/satellites/geo_box --robot default,worm_2_0_077 --fast
   ./.venv/bin/python -m wormlab.cli asset audit assets/imported/custom_sat --all-robots --max-legs 6
   ```

3. **既有资产或场景的跨表面锚点自动重排**（含跨 90° 外折棱零扭转桥接与闭环路线生成）：
   ```bash
   ./.venv/bin/python -m wormlab.cli asset layout assets/satellites/geo_box \
     --robot worm_2_0_077 \
     --surfaces multi \
     --out outputs/geo_box_077
   ```

4. **离屏六面八宫格巡检与穿入/间隙体检**（输出 `contact_sheet.png`、`overview.png`、`eye_A.png`、`eye_B.png` 与 `report.json`）：
   ```bash
   ./.venv/bin/python -m wormlab.cli asset inspect assets/satellites/geo_box --robot worm_2_0_077 --environment orbit --sun 200 15
   ```

## 3. 内置占位航天器与轨道天空盒烘焙

- **重新生成四型内置演示占位卫星**（`leo_flat`、`geo_box`、`ir_scope`、`compute_large`）：
  ```bash
  ./.venv/bin/python -m wormlab.cli asset placeholder-satellites
  ```
- **检查/下载 NASA 高清地表与深空星图源，并离线烘焙轨道大气散射天空盒**：
  ```bash
  ./.venv/bin/python -m wormlab.cli asset fetch-sky --check
  ./.venv/bin/python -m wormlab.cli asset fetch-sky
  ./.venv/bin/python -m wormlab.cli asset build-sky --size 1536
  ```
