"""WormLab ``asset`` 领域命令行：机械臂与航天器资产构建、STEP 导入、跨表面锚点排布与巡检。"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

from . import DOMAINS, ROOT
from ..i18n import tr

DOMAIN = "asset"
SUMMARY = DOMAINS[DOMAIN]

ROBOT_STEP_SOURCE_ENV = "WORMLAB_ROBOT_STEP_SOURCE"
_DEFAULT_ROBOT_STEP_OUT = ROOT / "assets" / "robot_step"


def list_robot_scale_entries() -> list[dict]:
    """读取 ``config/robot.json`` 与 ``config/robots/*.json`` 中的全部机型档位摘要（纯标准库）。"""
    robots_dir = ROOT / "config" / "robots"
    paths = [ROOT / "config" / "robot.json", *sorted(robots_dir.glob("*.json"))]
    entries: list[dict] = []
    for path in paths:
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        rid = "default" if path.parent != robots_dir else path.stem
        pts = raw.get("zero_points_mm", [])
        reach_mm = sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])) if len(pts) >= 2 else 0.0
        limits = [pair for pair in raw.get("joint_limits_deg", []) if pair is not None]  # a joint written without limits turns without end
        lim_range = (
            [min(float(lo) for lo, _ in limits), max(float(hi) for _, hi in limits)]
            if limits
            else []
        )
        cad = raw.get("cad_model")
        support_diameter_mm = None
        if isinstance(cad, dict) and isinstance(cad.get("anchor_base"), dict):
            sr = cad["anchor_base"].get("support_radius_m")
            if sr is not None:
                support_diameter_mm = round(float(sr) * 2000.0, 1)
        entries.append(
            {
                "id": rid,
                "name": raw.get("name", rid),
                "path": path.relative_to(ROOT).as_posix(),
                "geometry_scale": float(raw.get("geometry_scale", 1.0)),
                "reach_mm": round(reach_mm, 1),
                "torque_limit_nm": float(raw.get("torque_limit_nm", 0.0)),
                "cad_model": bool(cad),
                "support_diameter_mm": support_diameter_mm,
                "limits_deg": lim_range,
                "note": raw.get("note", ""),
            }
        )

    def _sort_key(item: dict) -> tuple[int, float, str]:
        rid = item["id"]
        if rid == "default":
            return (0, -item["geometry_scale"], rid)
        if rid.startswith("worm_2_0"):
            return (1, -item["geometry_scale"], rid)
        return (2, -item["geometry_scale"], rid)

    entries.sort(key=_sort_key)
    return entries


def _cmd_robot_step(args: argparse.Namespace) -> int:
    if args.list_scales:
        entries = list_robot_scale_entries()
        if args.json:
            print(json.dumps(entries, ensure_ascii=False, indent=2))
            return 0
        print("可用机器人机型与缩比档位：")
        for item in entries:
            kind = "STEP 网格" if item["cad_model"] else "胶囊包络"
            base_info = (
                f"，底座包络 Ø{item['support_diameter_mm']:g} mm"
                if item["support_diameter_mm"] is not None
                else ""
            )
            print(
                f"  {item['id']:<14}  比例 {item['geometry_scale']:<5g}×  "
                f"臂展 {item['reach_mm']:>6.1f} mm  峰值力矩 {item['torque_limit_nm']:>5g} N·m  "
                f"[{kind}{base_info}]  {item['name']} ({item['path']})"
            )
            if item["note"]:
                print(f"                  {item['note']}")
        return 0

    if args.collision_only:
        from . import _asset_robot_step

        named = _asset_robot_step.refresh_collision_pieces(Path(args.out))
        print("已由现有显示网格重建分段碰撞体：" + "；".join(f"{part} 分为 {len(pieces)} 段" for part, pieces in named.items()))
        return 0

    raw_source = args.source
    if raw_source is None:
        env_source = os.environ.get(ROBOT_STEP_SOURCE_ENV, "").strip()
        raw_source = Path(env_source) if env_source else None
    if raw_source is None:
        print(
            tr("错误：未指定机械臂 STEP 源文件目录。请通过 --source <目录> 或环境变量 {robot_step_source_env} 提供包含冻结 STEP 源文件的目录（仅查看机型档位请加 --list-scales）。", robot_step_source_env=ROBOT_STEP_SOURCE_ENV),
            file=sys.stderr,
        )
        return 2
    source_dir = Path(raw_source)
    if not source_dir.is_dir():
        print(
            tr("错误：机械臂 STEP 源文件目录不存在或不可访问：{source_dir}", source_dir=source_dir),
            file=sys.stderr,
        )
        return 2

    from . import _asset_robot_step

    try:
        _asset_robot_step.validate_step_sources(source_dir)
    except (FileNotFoundError, PermissionError, ValueError, OSError) as exc:
        print(tr("错误：{exc}", exc=tr(exc)), file=sys.stderr)
        return 2

    result = _asset_robot_step.build_assets(source_dir, Path(args.out))
    _asset_robot_step.sync_robot_scale_tiers(
        result["visual_map"], result["lock_gears"], result["logo_decal"], result["collision_pieces"]
    )
    _asset_robot_step.record_collision_pieces(result["collision_pieces"])
    total_col = sum(m["collision_faces"] for m in result["manifest"]["meshes"])
    total_vis = sum(
        sum(v["faces"] for v in m["visual_submeshes"])
        + sum(g["faces"] for g in m.get("articulated_gears", ()))
        for m in result["manifest"]["meshes"]
    )
    print(
        f"Built {len(result['manifest']['meshes'])} collision hulls ({total_col} faces), "
        f"visual+gear submeshes ({total_vis} faces), and "
        f"{len(_asset_robot_step.SCALE_TIERS)} robot scale tiers."
    )
    return 0


def _cmd_import_step(args: argparse.Namespace) -> int:
    from wormlab.anchor_layout import resolve_robot_config
    from wormlab.assets import load_asset, scene_from_asset
    from . import _asset_import_step

    out_dir = Path(args.out) if args.out else ROOT / "assets" / "imported" / args.id
    report = _asset_import_step.build(
        args.source,
        out_dir,
        args.id,
        args.name,
        args.kind,
        args.faces,
        args.mass_kg,
        args.tolerance_mm,
        args.profile,
        args.anchors,
        args.robot,
        args.max_anchors,
        args.scale,
        args.credit,
        args.environment,
        json.loads(Path(args.anchors_at).read_text(encoding="utf-8")) if args.anchors_at else None,
    )
    scene = scene_from_asset(
        load_asset(report["asset"]),
        config=resolve_robot_config(args.robot.split(",")[0]),
    )
    report["start_pose_found"] = True
    report["obstacles"] = len(scene.obstacles)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_layout(args: argparse.Namespace) -> int:
    from . import _asset_layout

    return int(_asset_layout._cmd_layout(args))


def _cmd_audit(args: argparse.Namespace) -> int:
    from . import _asset_layout

    return int(_asset_layout._cmd_audit(args))


def _cmd_inspect(args: argparse.Namespace) -> int:
    from . import _asset_inspect

    report = _asset_inspect.inspect_target(
        args.target,
        robot=args.robot,
        environment=args.environment,
        sun=tuple(args.sun) if args.sun else None,
        out_dir=args.out,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["start_clearance_valid"] and not report["penetration"] else 1


def _cmd_twin(args: argparse.Namespace) -> int:
    from wormlab import catalog, twin

    target = Path(args.target) if Path(args.target).is_absolute() else ROOT / args.target
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    if (target / "observations.jsonl").is_file():
        motion = twin.write_motion(target, out)
        print(json.dumps({"written": str(out), "model": twin.MODEL, "motion": twin.MOTION, **{key: motion[key] for key in ("episode", "samples")}, "bodies": len(motion["bodies"])}, ensure_ascii=False, indent=2))
        return 0
    from wormlab.anchor_layout import resolve_robot_config
    from wormlab.scenarios import load_scene
    from wormlab.scene import Physics

    config = resolve_robot_config(args.robot)
    physics = Physics(config, catalog.stand_if_needed(load_scene(target, config=config), config))
    described = twin.write_model(physics, out, args.robot)
    print(json.dumps({"written": str(out), "model": twin.MODEL, "scene_id": described["scene_id"], "robot": args.robot, "bodies": len(described["bodies"]), "geoms": len(described["geoms"]), "meshes": len(described["meshes"])}, ensure_ascii=False, indent=2))
    return 0


def _cmd_placeholder_satellites(args: argparse.Namespace) -> int:
    from . import _asset_placeholder_satellites

    _asset_placeholder_satellites.build_all(args.out)
    return 0


def _cmd_environments(args: argparse.Namespace) -> int:
    from . import _asset_environments

    _asset_environments.build_all(args.out, args.only or None)
    return 0


def _cmd_fetch_sky(args: argparse.Namespace) -> int:
    from . import _asset_fetch_sky

    if args.check:
        missing = []
        for name, (_url, expected, _size) in _asset_fetch_sky.SOURCES.items():
            path = ROOT / "assets" / name
            if path.is_file() and _asset_fetch_sky.digest(path) == expected:
                print(f"已就绪 {name}")
            else:
                print(f"缺失或校验不符 {name}")
                missing.append(name)
        return 0 if not missing else 1
    return int(_asset_fetch_sky.fetch() or 0)


def _cmd_build_sky(args: argparse.Namespace) -> int:
    from . import _asset_orbit_sky

    _asset_orbit_sky.build(size=args.size)
    return 0


def _configure_audit_parser(p: argparse.ArgumentParser) -> None:
    p.add_argument("target", help=tr("场景 JSON 文件，或航天器资产文件夹 / manifest.json"))
    p.add_argument(
        "--robot",
        default="default",
        help=tr("机器人型号 ID 或配置路径，多个用逗号分隔（如 default,worm_2_0_077）"),
    )
    p.add_argument(
        "--all-robots",
        action="store_true",
        help=tr("对目录中登记的全部机器人型号逐一校核"),
    )
    p.add_argument(
        "--fast",
        action="store_true",
        help=tr("仅校核起始姿态、80mm 通道与选路连通性，跳过全路线轨迹规划"),
    )
    p.add_argument(
        "--max-legs",
        type=int,
        default=0,
        help=tr("全路线规划最多检查前若干段（0 为全部）"),
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help=tr("多机型并行校核工作进程数（默认 1）"),
    )
    p.add_argument(
        "--json",
        action="store_true",
        help=tr("在标准输出仅打印完整结构化 JSON（含 robots 明细），进度信息改输出至标准错误"),
    )
    p.add_argument("--out", help=tr("将完整 JSON 报告写入指定路径"))
    p.set_defaults(_handler=_cmd_audit)


def _configure_layout_parser(p: argparse.ArgumentParser) -> None:
    p.add_argument("target", help=tr("场景 JSON 文件，或航天器资产文件夹 / manifest.json"))
    p.add_argument(
        "--robot",
        default="default",
        help=tr("目标机器人型号 ID 或配置路径（默认 default）"),
    )
    p.add_argument(
        "--surfaces",
        choices=("multi", "single"),
        default="multi",
        help=tr("多表面跨平面布设或单最大面布设"),
    )
    p.add_argument(
        "--max-anchors",
        type=int,
        default=20,
        help=tr("锚点数量上限（2–32，默认 20）"),
    )
    p.add_argument("--out", help=tr("输出资产文件夹或场景 JSON 路径"))
    p.add_argument(
        "--in-place",
        action="store_true",
        help=tr("原地覆盖目标资产的 interfaces.json 或目标场景 JSON"),
    )
    p.add_argument(
        "--no-verify",
        action="store_true",
        help=tr("仅按几何规则生成，跳过运动学通道复检"),
    )
    p.add_argument(
        "--max-legs",
        type=int,
        default=8,
        help=tr("生成后抽检路线规划的段数（默认 8）"),
    )
    p.set_defaults(_handler=_cmd_layout)


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN}",
        description=tr(SUMMARY),
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # 1. robot-step
    p_robot = sub.add_parser(
        "robot-step",
        help=tr("从冻结 STEP 构建 2.0 机械臂/底座碰撞 STL、多材质与齿轮 MSH，或列出多缩比机型档位"),
        description=tr("由 2.0 机械臂与三爪底座 STEP 模型提取凸包碰撞 STL、解析法线多材质视觉 MSH 与三级锁紧齿轮网格，并同步多缩比机型配置。"),
    )
    p_robot.add_argument(
        "--source",
        type=Path,
        default=None,
        help=tr("冻结机械臂 STEP 源文件目录（未指定时读取环境变量 WORMLAB_ROBOT_STEP_SOURCE）"),
    )
    p_robot.add_argument(
        "--out",
        type=Path,
        default=_DEFAULT_ROBOT_STEP_OUT,
        help=tr("网格资产输出目录（默认 assets/robot_step）"),
    )
    p_robot.add_argument(
        "--list-scales",
        action="store_true",
        help=tr("列出 config/robot.json 与 config/robots/ 下的全部机型及缩比档位摘要"),
    )
    p_robot.add_argument(
        "--collision-only",
        action="store_true",
        help=tr("不读 STEP 源文件，仅由现有显示网格重建分段碰撞体并写入各机型配置"),
    )
    p_robot.add_argument(
        "--json",
        action="store_true",
        help=tr("配合 --list-scales 输出结构化 JSON"),
    )
    p_robot.set_defaults(_handler=_cmd_robot_step)

    # 2. import-step
    p_imp = sub.add_parser(
        "import-step",
        help=tr("将航天器 STEP 模型或公开发布的 GLB 模型导入为四文件资产并自动生成跨表面锚点与 80 mm 通道校核"),
        description=tr("把航天器的 STEP 模型或 GLB 模型导入成资产（shape/mass/interfaces/moving 四文件 + 双面 STL 网格 + 避障包络方盒 + 跨表面锚点）。GLB 可带 Draco 或 Meshopt 压缩。"),
    )
    p_imp.add_argument("source", help=tr("航天器模型文件路径（.stp / .step / .glb）"))
    p_imp.add_argument("--id", required=True, help=tr("资产 ID（目录名）"))
    p_imp.add_argument("--name", required=True, help=tr("资产中文显示名称"))
    p_imp.add_argument("--class", dest="kind", default="", help=tr("航天器类别标识"))
    p_imp.add_argument("--out", help=tr("资产文件夹，默认 assets/imported/<id>（不进仓库）"))
    p_imp.add_argument(
        "--faces",
        type=int,
        default=30000,
        help=tr("画出来的面数上限，默认 30000"),
    )
    p_imp.add_argument("--mass-kg", type=float, default=0.0, help=tr("给定整星质量（kg，0 为估算占位）"))
    p_imp.add_argument(
        "--tolerance-mm",
        type=float,
        default=2.0,
        help=tr("曲面离散的弦高，毫米"),
    )
    p_imp.add_argument(
        "--profile",
        choices=("auto", "generic", "t5"),
        default="auto",
        help=tr("按整星工程布局生成，默认按模型自动匹配"),
    )
    p_imp.add_argument(
        "--anchors",
        choices=("multi", "single"),
        default="multi",
        help=tr("未知包络的锚点布设方式：跨多表面（默认）或最大单平面"),
    )
    p_imp.add_argument(
        "--robot",
        default="default",
        help=tr("锚点布设与通道校核所用的机器人型号 ID 或配置路径"),
    )
    p_imp.add_argument(
        "--max-anchors",
        type=int,
        default=20,
        help=tr("未知包络自动布设的锚点数量上限（默认 20）"),
    )
    p_imp.add_argument("--scale", type=float, default=1.0, help=tr("GLB 模型的尺寸倍数，模型不是按实际尺寸做的时候用（默认 1）"))
    p_imp.add_argument("--credit", default="", help=tr("GLB 模型的来源与许可，写入资产的来源说明"))
    p_imp.add_argument("--environment", default="", help=tr("资产默认所在的环境 ID（ground、orbit、moon），不给时按航天器在轨处理"))
    p_imp.add_argument("--anchors-at", default="", help=tr("人工指定锚点位置的 JSON 文件：一个列表，每项给 near（大致位置，米）、normal（表面朝向），可加 name 与 forward；给了就只在这些位置布设"))
    p_imp.set_defaults(_handler=_cmd_import_step)

    # 3 & 4. layout / audit (top-level) + anchors {layout,audit}
    p_layout = sub.add_parser(
        "layout",
        help=tr("按指定机器人型号在航天器资产或场景上自动重排多表面跨平面锚点"),
        description=tr("发现可站立结构表面、布设跨 90° 外折棱零扭转桥接锚点并写出经通道校核的闭环路线。"),
    )
    _configure_layout_parser(p_layout)

    p_audit = sub.add_parser(
        "audit",
        help=tr("校核场景或航天器资产上的多表面锚点 80 mm 对接通道与路线可达性"),
        description=tr("校核一个或多个机器人型号在目标场景/资产上的起始就位、80 mm 轴向对接通道及路线轨迹规划。"),
    )
    _configure_audit_parser(p_audit)

    p_anchors = sub.add_parser(
        "anchors",
        help=tr("跨表面锚点排布（layout）与多型号 80 mm 对接通道校核（audit）分组入口"),
        description="Synthesize multi-surface spacecraft anchor layouts and audit 80 mm docking corridors.",
    )
    anchors_sub = p_anchors.add_subparsers(dest="anchors_command", required=True)
    p_anc_audit = anchors_sub.add_parser(
        "audit",
        help=tr("校核场景或航天器资产上的多表面锚点通道与路线可达性"),
    )
    _configure_audit_parser(p_anc_audit)
    p_anc_layout = anchors_sub.add_parser(
        "layout",
        help=tr("按指定机器人型号在航天器资产或场景上自动重排多表面跨平面锚点"),
    )
    _configure_layout_parser(p_anc_layout)

    # 5. inspect
    p_insp = sub.add_parser(
        "inspect",
        help=tr("离屏渲染八宫格六面巡检图、末端第一视角并输出穿入/间隙体检报告"),
        description=tr("离屏渲染默认总览、星体六主向表面与活动端第一视角图像，检查初始穿入与安全间隙并写出 report.json。"),
    )
    p_insp.add_argument("target", help=tr("场景 JSON 文件，或航天器资产文件夹 / manifest.json"))
    p_insp.add_argument("--robot", default="default", help=tr("机器人型号 ID 或配置路径（默认 default）"))
    p_insp.add_argument("--environment", default=None, help=tr("换到这个环境里看（ground、orbit、moon），不给时用场景自己的环境"))
    p_insp.add_argument("--sun", nargs=2, type=float, default=None, metavar=(tr("方位角"), tr("高度角")), help=tr("光照来向：方位角与高度角，度"))
    p_insp.add_argument("--out", default=None, help=tr("输出目录，默认 outputs/inspect/<scene>_<robot>"))
    p_insp.set_defaults(_handler=_cmd_inspect)

    p_twin = sub.add_parser(
        "twin",
        help=tr("导出窗口所画的模型，或一条片段的模型与逐样本刚体位姿，供没有仿真的查看器按帧摆放"),
        description=tr("目标是片段目录时写出 model.json、meshes.glb、textures/ 与 motion.json、motion.f32；目标是场景 JSON 或航天器资产文件夹时只写模型。"),
    )
    p_twin.add_argument("target", help=tr("片段目录，或场景 JSON 文件、航天器资产文件夹 / manifest.json"))
    p_twin.add_argument("--robot", default="default", help=tr("机器人型号 ID 或配置路径；目标是片段时用片段自带的配置（默认 default）"))
    p_twin.add_argument("--out", required=True, help=tr("输出目录"))
    p_twin.set_defaults(_handler=_cmd_twin)

    # 6. placeholder-satellites
    p_ph = sub.add_parser(
        "placeholder-satellites",
        help=tr("生成四型内置演示占位航天器资产（leo_flat / geo_box / ir_scope / compute_large）"),
        description=tr("在 assets/satellites/（或 --out 指定目录）下生成四型带明确占位来源标记的演示航天器资产。"),
    )
    p_ph.add_argument(
        "--out",
        type=Path,
        default=None,
        help=tr("输出目录（默认 assets/satellites）"),
    )
    p_ph.set_defaults(_handler=_cmd_placeholder_satellites)

    p_env = sub.add_parser(
        "environments",
        help=tr("生成地面实验室、在轨、月面三套环境资产（天空盒、地面贴图、光照与重力设置）"),
        description=tr("在 assets/environments/（或 --out 指定目录）下生成三套环境资产；地面与月面的天空盒和月壤贴图为按种子绘制的占位画面，在轨沿用 orbit_skybox.png。"),
    )
    p_env.add_argument("--out", type=Path, default=None, help=tr("输出目录（默认 assets/environments）"))
    p_env.add_argument("--only", nargs="*", default=[], help=tr("只生成这几个环境（ground、orbit、moon）"))
    p_env.set_defaults(_handler=_cmd_environments)

    # 7. fetch-sky
    p_fetch = sub.add_parser(
        "fetch-sky",
        help=tr("拉取并校验轨道天空盒烘焙所需的 NASA 地球与深空星图源图像"),
        description=tr("从 NASA 下载烘焙轨道天空盒所需的高分辨率源图像并校验 SHA-256。"),
    )
    p_fetch.add_argument(
        "--check",
        action="store_true",
        help=tr("仅检查本地源图像是否齐全且 SHA-256 匹配，不发起网络请求"),
    )
    p_fetch.set_defaults(_handler=_cmd_fetch_sky)

    # 8. build-sky
    p_sky = sub.add_parser(
        "build-sky",
        help=tr("离线烘焙带单次大气散射与深空星图的轨道天空盒贴图（orbit_skybox.png）"),
        description=tr("使用 NASA 昼夜地表、云层与深空星图离线烘焙轨道立方体天空盒贴图及 manifest。"),
    )
    p_sky.add_argument(
        "--size",
        type=int,
        default=1536,
        help=tr("立方体贴图单面像素尺寸（默认 1536）"),
    )
    p_sky.set_defaults(_handler=_cmd_build_sky)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not args:
        parser.print_help()
        return 0
    try:
        ns = parser.parse_args(args)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else 1

    handler = getattr(ns, "_handler", None)
    if handler is None:
        parser.print_help()
        return 0
    try:
        rc = handler(ns)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        print(exc.code, file=sys.stderr)
        return 1
    return 0 if rc is None else int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
