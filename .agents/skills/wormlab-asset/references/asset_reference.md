# WormLab `asset` 领域命令、机型档位与资产格式参考

## 1. 子命令总览（`python -m wormlab.cli asset`）

| 子命令 | 兼容旧入口 | 运行环境 | 作用与关键参数 |
| :--- | :--- | :--- | :--- |
| `robot-step --list-scales` | — | `.venv` / `.venv-train` | 读取 `config/robot.json` 与 `config/robots/*.json`，列出机型 ID、缩比、运动学臂展、峰值力矩与底座尺寸（可加 `--json`） |
| `robot-step` | `tools/build_robot_step_assets.py` | `.venv` + `requirements-tools.txt` | 从冻结 STEP 提取凸包碰撞 STL、解析法线多材质视觉 MSH、三级联动锁紧齿轮 MSH，并同步更新 `worm_2_0*.json` 四档缩比配置 |
| `import-step` | `tools/import_step.py` | `.venv` + `requirements-tools.txt` | 将卫星 `.stp`/`.step` 转为四文件资产（支持 `--id`、`--name`、`--class`、`--out`、`--faces`、`--mass-kg`、`--tolerance-mm`、`--profile {auto,generic,t5}`、`--anchors {multi,single}`、`--robot`、`--max-anchors`） |
| `audit` / `anchors audit` | `tools/layout_anchors.py audit` | `.venv` | 校核起始就位、全部已标定锚点 80 mm 轴向通道与闭环路线规划（支持 `--robot`、`--all-robots`、`--fast`、`--max-legs`、`--out`；不通过返回退出码 `1`） |
| `layout` / `anchors layout` | `tools/layout_anchors.py layout` | `.venv` | 自动发现可站立表面、剔除薄太阳翼与深光学腔开孔、布设 90° 外折棱零扭转桥接并输出闭环路线（需显式指定 `--out` 或 `--in-place`） |
| `inspect` | `tools/inspect_asset.py` | `.venv` | 离屏渲染默认总览、六主向（`-Y/+Z/+X/+Y/-X/-Z`）与活动端第一视角八宫格图，检查初始穿入与间隙并写出 `report.json` |
| `placeholder-satellites` | `tools/build_placeholder_satellites.py` | `.venv` | 生成 `leo_flat`、`geo_box`、`ir_scope`、`compute_large` 四份占位卫星资产（默认写至 `assets/satellites`，支持 `--out`） |
| `fetch-sky` | `tools/fetch_sky_sources.py` | `.venv` | 下载或校验（`--check`）NASA Blue Marble、Black Marble 与 Deep Star Map 16K 源图像 SHA-256 |
| `build-sky` | `tools/build_orbit_sky.py` | `.venv` | 离线烘焙单次大气散射、地球昼夜云层与银河星图立方体贴图 `assets/orbit_skybox.png` 及 `assets/orbit_skybox_manifest.json`（`--size` 默认 `1536`） |

## 2. 航天器四文件资产契约（`wormlab.asset/1`）

每份位于 `assets/satellites/<id>/` 或 `assets/imported/<id>/` 的航天器资产包含 `manifest.json` 及四份独立说明数据来源的子文件：

1. `shape.json`：视觉网格 `meshes`（双面顶点法线 STL + 航天器物理光学材质 `specular`/`shininess`/`reflectance`，不参与碰撞）与避障包络 `parts`（只包多不包少的方盒/圆柱，碰撞检查唯一依据）。
2. `mass.json`：整星质量 `mass_kg`、质心 `com_m` 与主惯量 `inertia_kg_m2`。
3. `interfaces.json`：表面锚点 `anchors`（`surface_point`、`normal`、`forward`）、起始锚点 `start`、闭环路线 `route`、工具座 `holders`、模块槽位 `slots`、插座 `sockets` 与探伤测点 `inspections`。
4. `moving.json`：可展开太阳翼 `wings`（铰链轴、展开角、弹簧阻尼、辅助推点及网格）与可抓取模块 `objects`。

## 3. 多缩比机型档位选型速查

- `default`（`config/robot.json`）：770 mm 运动学臂展，胶囊碰撞包络，六个内置基准场景默认机型。
- `worm_2_0`（1.0×，1175 mm 臂展，底座 Ø164 mm 支撑半径包络）：原尺寸冻结 STEP 构型，适合大步距桁架与大型算力星。
- `worm_2_0_077`（0.77×，905 mm 臂展）：标准适配构型，无需缩放场景即可运行全部内置场景并支持星体跨 90° 外折棱零扭转桥接。
- `worm_2_0_062`（0.62×，728 mm 臂展）：轻巧适配构型，适配 500 mm 标准锚点间距场景。
- `worm_2_0_047` / `anchor_05m`（0.47×，552 mm 臂展，60 / 150 N·m）：紧凑星载构型，适配 300–400 mm 窄距面板。
