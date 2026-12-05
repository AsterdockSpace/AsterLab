"""The plates of docs/开源空间仿真软件实测.md, drawn as SVG files under docs/images/开源仿真实测/.

The run results in them are the ones recorded in the document's test section (macOS, M3 Pro, 2026-12-04/05).
"""
import argparse

from wormlab.cli import ROOT

from .build_strategy_figures import HAIR, INK, MUTED, PAPER, SAGE, STONE, TINT, Plate
from wormlab.i18n import tr

OUT = ROOT / "docs" / "images" / "开源仿真实测"

# Run result on this machine: "ran" = installed and ran, "part" = installed or ran in part, "no" = not run here.
RESULTS: dict[str, str] = {
    "Space ROS": "ran", "Basilisk": "ran", "bsk_rl": "ran", "NASA 42": "ran", "GMAT": "ran", "Orekit": "ran",
    "TudatPy": "ran", "Nyx": "ran", "AstroLib": "ran", "cFS": "ran", "StarPerf": "ran", "CesiumJS": "ran",
    "Mars3D": "ran", "Celestia": "ran", "AsterMind": "ran", "StarryNet": "part",
    "Space Robotics Bench": "part", "OmniLRS": "part", "NOS3": "ran", "OpenSpace": "ran", "Orbiter": "ran",
    "SpaceRobotEnv": "ran", "SpaceOctopus": "ran", "RTPC": "ran", "Astrobee": "ran", "SpaceMind": "ran",
}


def save(plate, name):
    OUT.mkdir(parents=True, exist_ok=True)
    body = "\n".join(plate.parts)
    (OUT / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {plate.w} {plate.h}" role="img" aria-label="{plate.label}">\n{body}\n</svg>\n',
        encoding="utf-8",
    )
    print(f"已写入 {(OUT / name).relative_to(ROOT)}")


def mark(p, x, y, result):
    if result == "ran":
        p.circle(x, y, 4, INK)
    elif result == "part":
        p.circle(x, y, 4, PAPER, INK, 1.2)
        p.parts.append(f'<path d="M{x:.1f},{y - 4:.1f} A4,4 0 0 1 {x:.1f},{y + 4:.1f} z" fill="{INK}"/>')
    else:
        p.circle(x, y, 4, PAPER, MUTED, 1)


def landscape():
    rows = [
        ("星座网络与太空计算", "研究链路、路由和星上算力，不涉及机器人", [("StarPerf", ""), ("StarryNet", ""), ("AsterMind", ""), ("天算", "")]),
        ("轨道设计与任务分析", "算轨道、窗口和光照", [("GMAT", ""), ("Orekit", ""), ("TudatPy", ""), ("Nyx", ""), ("AstroLib", ""), ("SpaceSim", "")]),
        ("航天器姿态与 GNC", "单星或编队的动力学与控制", [("Basilisk", ""), ("bsk_rl", ""), ("NASA 42", "")]),
        ("飞行软件与软件在环", "真实星载软件在仿真里运行", [("cFS", ""), ("NOS3", "")]),
        ("机器人中间件", "通信、规划库与认证流程", [("Space ROS", "focus")]),
        ("在轨机器人与智能体", "自由飞行体由软件或模型驱动", [("Astrobee", ""), ("SpaceMind", "")]),
        ("空间机器人学习环境", "漂浮本体上机械臂的到达与姿态", [("SpaceRobotEnv", ""), ("SpaceOctopus", ""), ("RTPC", "")]),
        ("机器人作业仿真", "机器人在结构或地表上干活", [("Space Robotics Bench", "peer"), ("OmniLRS", ""), ("SOARSpaceLab", ""), ("WormLab", "ours")]),
        ("三维可视化", "只显示，不算动力学", [("CesiumJS", ""), ("Mars3D", ""), ("Celestia", ""), ("OpenSpace", ""), ("Orbiter", "")]),
    ]
    top, step = 62, 50
    p = Plate(840, top + len(rows) * step + 64, "开源空间仿真软件按层的分布，以及每个项目在本机的实测结果")
    p.text(28, 34, "这些项目分属哪一层", 14, weight=700)
    p.text(812, 34, "从上到下，研究对象从整个星座缩小到机器人的一次接触", 10.5, "end", MUTED)
    p.line(28, 46, 812, 46, HAIR)
    for i, (layer, about, items) in enumerate(rows):
        y = top + i * step
        if i:
            p.line(28, y - 6, 812, y - 6, HAIR)
        p.text(28, y + 16, layer, 12.5, "start", INK, 700)
        p.text(28, y + 33, about, 10, "start", MUTED)
        x = 236
        for name, kind in items:
            w = 15 + len(name) * (8.0 if name.isascii() else 12.5) + 24
            fill = {"ours": SAGE, "peer": TINT, "focus": STONE}.get(kind, PAPER)
            p.rect(x, y + 4, w, 28, fill, INK, 1.4 if kind else 1)
            p.text(x + 12, y + 23, name, 11.5, "start", PAPER if kind == "ours" else INK, 700 if kind else 500)
            if kind != "ours":
                mark(p, x + w - 12, y + 18, RESULTS.get(name, "no"))
            x += w + 10
    y = top + len(rows) * step + 8
    p.line(28, y - 6, 812, y - 6, INK)
    legend = [("ran", "本机装好并实际运行"), ("part", "部分运行或只装上"), ("no", "本机未运行")]
    x = 28
    for result, words in legend:
        mark(p, x + 4, y + 14, result)
        p.text(x + 14, y + 18, words, 10.5, "start", INK)
        x += 150
    for fill, words in ((SAGE, "我们"), (TINT, "最接近的同类"), (STONE, "本文重点")):
        p.rect(x, y + 6, 16, 14, fill, INK)
        p.text(x + 22, y + 18, words, 10.5, "start", INK)
        x += 44 + len(words) * 11
    save(p, "landscape.svg")


def layers():
    # (layer, Space ROS, WormLab): each side is (level, words); level 2 = has it, 1 = thin or partial, 0 = absent.
    rows = [
        ("飞行软件质量流程", (2, "静态分析、MC/DC、需求追溯、可复现构建"), (0, "只有单元测试与场景检查")),
        ("通信与进程框架", (2, "ROS 2 核心子集、DDS、iceoryx"), (1, "进程内调用，另有几个本地服务")),
        ("运动规划与控制", (1, "借用 MoveIt2、Nav2，只到演示"), (2, "自研逆解、规划、碰撞与换支撑")),
        ("物理仿真", (1, "借用 Gazebo，资产随演示提供"), (2, "MuJoCo，三种环境、五种型号")),
        ("作业技能与任务", (0, "演示只有摆位、行驶"), (2, "行走、对接、插拔、推翼等技能")),
        ("示范、训练与评测", (0, "无"), (2, "示范录制、导出、训练、评测、回流")),
        ("星地运控", (1, "cFS、Trick 桥接演示"), (2, "遥测帧、链路仿真、剧本、影子、预演")),
        ("真机接入", (0, "不针对具体机器人"), (1, "一代、二代机上位机；闭环尚未完成")),
    ]
    top, step = 96, 40
    p = Plate(840, top + len(rows) * step + 56, "Space ROS 与 WormLab 在各层上的覆盖对照")
    p.text(28, 34, "Space ROS 与 WormLab 各自覆盖了哪几层", 14, weight=700)
    p.line(28, 46, 812, 46, HAIR)
    cols = [(212, "Space ROS"), (520, "WormLab")]
    for x, name in cols:
        p.text(x, 76, name, 13, "start", INK, 700)
    p.line(28, 86, 812, 86, INK)
    fills = {2: SAGE, 1: TINT, 0: PAPER}
    for i, (layer, ros, ours) in enumerate(rows):
        y = top + i * step
        p.text(28, y + 19, layer, 12, "start", INK, 700)
        for (x, _), (level, words) in zip(cols, (ros, ours)):
            p.rect(x, y + 6, 18, 18, fills[level], INK, 1)
            p.text(x + 28, y + 20, words, 11, "start", INK if level else MUTED)
        p.line(28, y + step - 4, 812, y + step - 4, HAIR)
    y = top + len(rows) * step + 14
    x = 28
    for level, words in ((2, "具备"), (1, "部分或借用他人"), (0, "没有")):
        p.rect(x, y + 4, 16, 16, fills[level], INK)
        p.text(x + 24, y + 17, words, 10.5, "start", INK)
        x += 50 + len(words) * 11
    save(p, "layers.svg")


PLATES = {"landscape": landscape, "layers": layers}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=tr("生成 docs/images/开源仿真实测/ 下的矢量 SVG 配图"))
    parser.add_argument("names", nargs="*", help=tr("指定图名；缺省生成全部"))
    args = parser.parse_args(argv)
    for name in args.names or PLATES:
        if name not in PLATES:
            parser.error(f"没有这幅图：{name}（可选：{', '.join(PLATES)}）")
        PLATES[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
