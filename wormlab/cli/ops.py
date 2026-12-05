"""WormLab ops 统一命令行入口（无头任务执行、实验台标定、分级回归验收、文档配图与发布打包）。"""
from __future__ import annotations

import argparse
import importlib
import sys
from typing import Sequence
from wormlab.i18n import N_, tr

DOMAIN = "ops"
SUMMARY = N_("无头任务执行、实验台标定、分级回归验收、文档配图与发布打包")

VERIFY_TARGETS: dict[str, tuple[str, str]] = {
    "ui-controls": ("verify_ui_controls", N_("检查真实窗口在规划、运动与支撑交接过程中的空格暂停与继续控制")),
    "manual-controls": ("verify_manual_controls", N_("检查键盘末端点动、底部关节条拖拽、双端锁定状态与按钮样式")),
    "hud-text-layout": ("verify_hud_text_layout", N_("检查左侧面板各页面文案不裁切、无空行且不超出面板宽度（无横向滚动条），中文与英文界面各查一遍")),
    "hud-v040": ("verify_hud_v040", N_("离线整体验收调用的多分辨率原生 HUD 透明混合、收起与全屏检查")),
    "scene-refinements": ("verify_scene_refinements", N_("检查矩形表面尺寸、内置场景闭环与展示牌背面接口对接")),
    "assist-entry": ("verify_assist_entry", N_("检查窗口内键盘/坐标轴进出对接通道、脚本手柄辅助下压对接、Back 急停与策略 RT 接管")),
    "task-entry": ("verify_task_entry", N_("检查窗口任务页清单、成套任务模板、自然语言解析执行、取放作业部与故障注入")),
    "library-entry": ("verify_library_entry", N_("检查场景库分组筛选、机器人型号切换与归档恢复、光照切换及窗口内导入 STEP 模型")),
    "calibration-entry": ("verify_calibration_entry", N_("检查窗口标定页的实验台加载、实测锚点登记、平差写出保守场景与人工确认放开未观测空间")),
    "data-entry": ("verify_data_entry", N_("检查窗口数据页、评测页与状态页通过后台进程调用自动示范、基准用例与替身策略评测")),
    "policy-entry": ("verify_policy_entry", N_("检查窗口策略面板选择替身或检查点、对齐评测种子布置并闭环完成对接")),
    "review-entry": ("verify_review_entry", N_("检查窗口录制片段回看、接管段与分段标注、弃用标记及结束后恢复原场景")),
    "camera-v038": ("verify_camera_v038", N_("测量观察视角平滑跟随响应速率上限与双段物理对接全程整机入画（0.3.8 基线复验）")),
    "lighting-v037": ("verify_lighting_v037", N_("比对物理与控制数组哈希签名下的轨道日出与场景光照渲染回归（0.3.7 基线复验）")),
}

FIGURE_TARGETS: dict[str, tuple[str, str]] = {
    "manual": ("build_manual_figures", N_("由窗口自身画面合成截取 docs/images/操作手册/ 下的各页配图")),
    "asset": ("build_asset_figures", N_("渲染四型占位航天器部署机器人的示意图至 docs/images/2.0接口规范/")),
    "tech": ("build_tech_figures", N_("生成 docs/images/技术方案/ 下的架构与算法矢量 SVG 配图")),
    "plan": ("build_plan_figures", N_("生成 docs/images/2.0研发规划/ 下的阶段路线矢量 SVG 配图")),
    "asterworm": ("build_asterworm_figures", N_("由实测归档确定性绘制 docs/images/AsterWorm/ 下的模型收敛与评测矢量图")),
    "strategy": ("build_strategy_figures", N_("生成 docs/images/战略规划/ 下的战略与研发规划矢量 SVG 配图")),
    "research": ("build_research_figures", N_("生成 docs/images/行业调研/ 下的行业与技术调研矢量 SVG 配图")),
    "simsurvey": ("build_simsurvey_figures", N_("生成 docs/images/开源仿真实测/ 下的开源空间仿真软件实测矢量 SVG 配图")),
    "all": ("all", N_("依次调用并生成全部图集")),
}


def normalize_verify_target(target: str) -> str | None:
    norm = target.strip().lower().replace("_", "-")
    if norm.startswith("verify-"):
        norm = norm[7:]
    if norm in VERIFY_TARGETS:
        return norm
    return None


def format_verify_list() -> str:
    lines = [tr("可用分项验收目标 (ops verify <target>):"), ""]
    max_len = max(len(k) for k in VERIFY_TARGETS)
    for target, (mod, desc) in VERIFY_TARGETS.items():
        lines.append(f"  {target:<{max_len}}  {tr(desc)} ({mod})")
    lines.append("")
    lines.append(tr("用法示例:"))
    lines.append("  python -m wormlab.cli ops verify ui-controls")
    lines.append("  python -m wormlab.cli ops verify hud-v040")
    return "\n".join(lines)


def format_figures_list() -> str:
    lines = [tr("可用文档配图生成目标 (ops figures <target>):"), ""]
    max_len = max(len(k) for k in FIGURE_TARGETS)
    for target, (mod, desc) in FIGURE_TARGETS.items():
        lines.append(f"  {target:<{max_len}}  {tr(desc)}")
    lines.append("")
    lines.append(tr("用法示例:"))
    lines.append("  python -m wormlab.cli ops figures tech")
    lines.append("  python -m wormlab.cli ops figures all")
    return "\n".join(lines)


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m wormlab.cli {DOMAIN}",
        description=tr("WormLab {domain} 领域：{summary}", domain=DOMAIN, summary=tr(SUMMARY)),
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    # run-task
    p_run_task = subparsers.add_parser(
        "run-task",
        aliases=["run_task"],
        help=tr("无窗口运行任务 JSON 或自然语言指令"),
        description=tr("无窗口运行任务 JSON 或自然语言指令，支持场景、型号与故障注入"),
    )
    p_run_task.add_argument("task", nargs="?", default="", help=tr("任务文件路径 (.json) 或自然语言指令"))
    p_run_task.add_argument("--scene", help=tr("场景文件，或资产文件夹路径"))
    p_run_task.add_argument("--robot", help=tr("机器人型号 ID 或配置路径（默认 default）"))
    p_run_task.add_argument("--faults", help=tr("注入的故障，JSON 列表"))
    p_run_task.add_argument("--out", help=tr("结果保存路径 (JSON)"))

    # telemetry
    p_tel = subparsers.add_parser(
        "telemetry",
        help=tr("打印遥测帧 wormlab.telemetry/1 的字段表（JSON），供不引用本仓模块的一方解码"),
        description=tr("打印遥测帧的长度、各字段的偏移、类型与步长、状态序号表；给出 --scene 时附上该场景的锚点、作业部、太阳翼与插座名单"),
    )
    p_tel.add_argument("--scene", help=tr("场景文件，或资产文件夹路径"))

    # links
    subparsers.add_parser(
        "links",
        help=tr("打印链路预设（JSON）：各档的时延与抖动、通联与间隔时长、下行速率"),
        description=tr("打印 wormlab.link 的全部链路预设，供演练前选择链路和画通视窗时间条"),
    )

    # rehearse
    p_reh = subparsers.add_parser(
        "rehearse",
        help=tr("起一个星地演练回路的本地服务：星上端、链路仿真与地面端，供运控台作界面"),
        description=tr("星上端运行控制器与任务并按 1 或 5 Hz 下发遥测帧，经链路仿真到地面端；地面端只凭收到的帧重建状态。GET /state 取地面当前所见，POST /link 换链路预设，POST /clock 控制时钟，POST /uplink、/approve、/stop、/resume 上注与处置，GET /snapshot 取驻留快照，POST /fault 注入故障。"),
    )
    p_reh.add_argument("--scene", default="scenes/01_ground.json", help=tr("场景文件，或资产文件夹路径（默认 scenes/01_ground.json）"))
    p_reh.add_argument("--robot", default="default", help=tr("机器人型号 ID 或配置路径（默认 default）"))
    p_reh.add_argument("--link", default="LOCAL_BENCH", help=tr("链路预设（默认 LOCAL_BENCH）"))
    p_reh.add_argument("--task", help=tr("星上执行的任务：任务文件路径 (.json) 或自然语言指令；不给则机器人静止"))
    p_reh.add_argument("--host", default="127.0.0.1", help=tr("监听地址（默认 127.0.0.1）"))
    p_reh.add_argument("--port", type=int, default=8790, help=tr("监听端口（默认 8790，0 为自动选取）"))
    p_reh.add_argument("--seed", type=int, default=0, help=tr("链路抖动与丢包的随机种子"))

    # calibrate
    p_cal = subparsers.add_parser(
        "calibrate",
        help=tr("在带安装偏差的仿真实验台上执行标定平差与路线复验"),
        description=tr("在带锚点安装偏差与未知横梁的仿真实验台上完成手动巡测平差、未观测空间保守避障与路线复验"),
    )
    p_cal.add_argument("--base", default="ground_rectangle", help=tr("实验台图纸：scenes/benches 下的名称、内置场景名或场景文件路径（默认 ground_rectangle）"))
    p_cal.add_argument("--seed", type=int, default=0, help=tr("实验台偏差的随机种子（默认 0）"))
    p_cal.add_argument("--no-beam", action="store_true", help=tr("实验台上不挂图纸里没有的横梁"))
    p_cal.add_argument("--no-range-sensor", action="store_true", help=tr("末端没有测距，仅臂身经过的空间算看过"))

    # bench
    p_bench = subparsers.add_parser(
        "bench",
        help=tr("起一个实验台标定的本地服务：操作员经浏览器手动带机器人走一圈、逐个登记锚点，再解算并复验"),
        description=tr("在带锚点安装偏差的仿真实验台上提供标定服务（wormlab.bench_desk/1）。带动方式、安全检查与遥操作服务相同；另有 POST /survey 登记活动端所在锚点、/settle 解算并生成标定场景、/adopt 载入标定场景、/walk 由规划器走路线。"),
    )
    p_bench.add_argument("--base", default="ground_rectangle", help=tr("实验台图纸：scenes/benches 下的名称、内置场景名或场景文件路径（默认 ground_rectangle）"))
    p_bench.add_argument("--seed", type=int, default=0, help=tr("实验台偏差的随机种子（默认 0）"))
    p_bench.add_argument("--robot", default="default", help=tr("机器人型号 ID 或配置路径（默认 default）"))
    p_bench.add_argument("--no-beam", action="store_true", help=tr("实验台上不挂图纸里没有的横梁"))
    p_bench.add_argument("--host", default="127.0.0.1", help=tr("监听地址（默认 127.0.0.1）"))
    p_bench.add_argument("--port", type=int, default=8792, help=tr("监听端口（默认 8792，0 为自动选取）"))

    # checks
    p_checks = subparsers.add_parser(
        "checks",
        help=tr("按 AGENTS.md 执行分级回归检查与清单/文案审计"),
        description=tr("按 AGENTS.md 执行分级回归检查、校验工具资产清单完整性并审计界面中文文案与文档同步"),
    )
    p_checks.add_argument("--list", action="store_true", help=tr("按分类列出全部工具资产与检查范围"))
    p_checks.add_argument("--category", help=tr("配合 --list 仅显示指定分类"))
    p_checks.add_argument("--validate-manifest", action="store_true", help=tr("校验 tools/ 下全部脚本与 manifest.json 一一对应"))
    p_checks.add_argument("--copy-audit", action="store_true", help=tr("审计界面中文字符串分布并校验核心文档 HTML 同步"))
    p_checks.add_argument("--scope", help=tr("按 AGENTS.md 执行指定范围的检查（逗号分隔，如 anchors,docs）"))
    p_checks.add_argument("--dry-run", action="store_true", help=tr("配合 --scope 仅打印待执行命令"))

    # i18n
    subparsers.add_parser(
        "i18n",
        help=tr("统计界面中文接入翻译的情况：各层各文件的文案数、已接入、已有译文与剩余"),
        description=tr("统计界面中文经 i18n.tr 接入翻译的情况，按层（命令行帮助、主窗口、运行时消息、wormcontrol 界面）与文件列出文案数、已接入、已有译文与剩余；选项见 ops i18n --help"),
    )

    # verify
    p_verify = subparsers.add_parser(
        "verify",
        help=tr("统一分项验收调度入口（14 个专项验收目标）"),
        description=tr("统一分项验收调度入口，支持 --list 列出全部分项验收目标，或指定目标调度对应模块"),
    )
    p_verify.add_argument(
        "--list",
        "-l",
        action="store_true",
        help=tr("列出全部 14 个分项验收目标及其说明"),
    )
    p_verify.add_argument(
        "target",
        nargs="?",
        help=tr("分项验收目标名称（如 ui-controls、hud-v040、assist-entry 等）"),
    )
    p_verify.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help=tr("传递给对应验收目标的附加参数"),
    )

    # docs
    p_docs = subparsers.add_parser(
        "docs",
        help=tr("将 docs/ 下核心 Markdown 文档转换为同名 HTML 网页（可选导出 PDF）"),
        description=tr("将 docs/ 下核心 Markdown 文档转换为带侧栏目录的同名 HTML 网页，支持 --check 一致性校验与 --pdf 矢量导出"),
    )
    p_docs.add_argument("--check", action="store_true", help=tr("只检查网页是否与 Markdown 一致，不写文件"))
    p_docs.add_argument("--pdf", nargs="*", metavar="DOC", help=tr("使用本机无头 Chromium/Edge 将指定文档（缺省为 AsterWorm 报告）同步导出为同名 PDF"))

    # figures
    p_figs = subparsers.add_parser(
        "figures",
        help=tr("统一文档配图与矢量图生成入口"),
        description=tr("统一文档配图与矢量图生成入口，支持 manual、asset、tech、plan、asterworm、strategy、research、simsurvey 及 all"),
    )
    p_figs.add_argument(
        "--list",
        "-l",
        action="store_true",
        help=tr("列出全部可用配图生成目标及说明"),
    )
    p_figs.add_argument(
        "figure_target",
        nargs="?",
        choices=["manual", "asset", "tech", "plan", "asterworm", "strategy", "research", "simsurvey", "all"],
        help=tr("配图生成目标名称"),
    )
    p_figs.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help=tr("传递给对应配图脚本的附加参数"),
    )

    # package
    p_pkg = subparsers.add_parser(
        "package",
        help=tr("构建 Windows (.zip) 与 macOS/Linux (.tar.gz) 离线源码发布包"),
        description=tr("校验当前版本验收报告后构建源码发布包，支持 --dry-run / --list-files 快速冒烟测试"),
    )
    p_pkg.add_argument("--dry-run", action="store_true", help=tr("打印待打包文件数与校验状态并退出"))
    p_pkg.add_argument("--list-files", action="store_true", help=tr("列出全部待打包文件并退出"))

    return parser


def _dispatch_run_task(argv: list[str]) -> int:
    from wormlab.cli._ops import run_task
    return run_task.main(argv)


def _dispatch_calibrate(argv: list[str]) -> int:
    from wormlab.cli._ops import calibrate_bench
    return calibrate_bench.main(argv)


def _dispatch_checks(argv: list[str]) -> int:
    from wormlab.cli._ops import run_checks
    return run_checks.main(argv)


def _dispatch_docs(argv: list[str]) -> int:
    from wormlab.cli._ops import build_tech_doc
    return build_tech_doc.main(argv)


def _dispatch_package(argv: list[str]) -> int:
    from wormlab.cli._ops import package_release
    return package_release.main(argv)


def _dispatch_figures(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        p = build_parser()
        p.parse_args(["figures", "--help"])
        return 0

    if any(arg in ("-l", "--list") for arg in argv):
        print(format_figures_list())
        return 0

    target = argv[0].lower().strip()
    extra_args = argv[1:]

    if target not in FIGURE_TARGETS:
        print(tr("错误：未知配图目标 '{target}'。可选：{keys}", target=target, keys=', '.join(sorted(FIGURE_TARGETS.keys()))), file=sys.stderr)
        print(tr("运行 'python -m wormlab.cli ops figures --list' 查看所有目标。"), file=sys.stderr)
        return 2

    if target == "all":
        order = ["manual", "asset", "tech", "plan", "asterworm", "strategy", "research", "simsurvey"]
        for item in order:
            print(f"=== [figures] 执行 {item} ({FIGURE_TARGETS[item][0]}) ===")
            mod = importlib.import_module(f"wormlab.cli._ops.{FIGURE_TARGETS[item][0]}")
            rc = mod.main(extra_args)
            if rc not in (None, 0):
                return int(rc)
        return 0

    mod_name = FIGURE_TARGETS[target][0]
    mod = importlib.import_module(f"wormlab.cli._ops.{mod_name}")
    rc = mod.main(extra_args)
    return 0 if rc is None else int(rc)


def _dispatch_verify(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        p = build_parser()
        p.parse_args(["verify", "--help"])
        return 0

    if any(arg in ("-l", "--list") for arg in argv):
        print(format_verify_list())
        return 0

    target_raw = argv[0]
    norm = normalize_verify_target(target_raw)
    if not norm:
        print(tr("错误：未知分项验收目标 '{target_raw}'。", target_raw=target_raw), file=sys.stderr)
        print(tr("运行 'python -m wormlab.cli ops verify --list' 查看全部可用目标。"), file=sys.stderr)
        return 2

    mod_name, _ = VERIFY_TARGETS[norm]
    extra_args = argv[1:]
    mod = importlib.import_module(f"wormlab.cli._ops.{mod_name}")
    rc = mod.main(extra_args)
    return 0 if rc is None else int(rc)


def _dispatch_rehearse(argv: list[str]) -> int:
    from wormlab.cli._ops import rehearse

    return rehearse.main(build_parser().parse_args(["rehearse", *argv]))


def _dispatch_telemetry(argv: list[str]) -> int:
    import json
    from pathlib import Path

    from wormlab import telemetry
    from wormlab.config import ROOT

    args = build_parser().parse_args(["telemetry", *argv])
    names = None
    if args.scene:
        from wormlab.scenarios import load_scene

        names = telemetry.names(load_scene(args.scene if Path(args.scene).is_absolute() else ROOT / args.scene))
    print(json.dumps(telemetry.describe(names), ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        parser = build_parser()
        parser.print_help()
        return 0

    cmd = args[0]
    rest = args[1:]

    if cmd in ("run-task", "run_task"):
        return _dispatch_run_task(rest)
    elif cmd == "calibrate":
        return _dispatch_calibrate(rest)
    elif cmd == "telemetry":
        return _dispatch_telemetry(rest)
    elif cmd == "rehearse":
        return _dispatch_rehearse(rest)
    elif cmd == "bench":
        from wormlab.cli._ops import bench

        return bench.main(build_parser().parse_args(["bench", *rest]))
    elif cmd == "links":
        import json

        from wormlab import link

        print(json.dumps({"schema": "wormlab.links/1", "links": link.presets()}, ensure_ascii=False, indent=2))
        return 0
    elif cmd == "checks":
        return _dispatch_checks(rest)
    elif cmd == "i18n":
        from wormlab.cli._ops import i18n_coverage

        return i18n_coverage.main(rest)
    elif cmd == "verify":
        return _dispatch_verify(rest)
    elif cmd == "docs":
        return _dispatch_docs(rest)
    elif cmd == "figures":
        return _dispatch_figures(rest)
    elif cmd == "package":
        return _dispatch_package(rest)
    else:
        parser = build_parser()
        print(tr("错误：未知子命令 '{cmd}'（运行 'python -m wormlab.cli ops --help' 查看可用子命令）。", cmd=cmd), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
