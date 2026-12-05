"""The plates of docs/行业与技术调研.md, drawn as SVG files under docs/images/行业调研/.

The numbers are the ones the document cites from its sources; where a source gives a range the plate shows the range.
"""
import argparse

from wormlab.cli import ROOT

from .build_strategy_figures import HAIR, INK, LIME, MUTED, PAPER, SAGE, STONE, TINT, Plate
from wormlab.i18n import tr

OUT = ROOT / "docs" / "images" / "行业调研"


def save(plate, name):
    OUT.mkdir(parents=True, exist_ok=True)
    body = "\n".join(plate.parts)
    (OUT / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {plate.w} {plate.h}" role="img" aria-label="{plate.label}">\n{body}\n</svg>\n',
        encoding="utf-8",
    )
    print(f"已写入 {(OUT / name).relative_to(ROOT)}")


def platforms():
    groups = [
        ("空间站", [
            ("Starlab", 2026.9, 2029.5, "chosen", "已过关键设计评审；机械臂和接口归 MDA"),
            ("Axiom 首舱", 2026.9, 2028.1, "chosen", "总装中；接口向 MDA 订购"),
            ("Haven-2", 2026.9, 2032.0, "open", "机械臂供应商未公布；NASA 2027 年 4 月选型"),
            ("天宫扩展舱", 2026.9, 2029.0, "unknown", "日期与方案均无公开信息"),
        ]),
        ("大型结构", [
            ("北京太空数据中心", 2028.0, 2035.99, "open", "2028–2030 年攻关在轨组装，2031–2035 年建成"),
            ("兆瓦级空间电站试验", 2026.9, 2030.5, "open", "组装方式未定"),
        ]),
        ("月面", [
            ("NASA 月面基地二期", 2029.0, 2032.99, "open", "24 次着陆、60 吨；已授合同里没有机械臂"),
            ("Argonaut 机器人载荷", 2026.9, 2030.5, "open", "2026 年 4 月招标，中选方未公布；2030 年首飞"),
            ("揽月无人飞行", 2026.9, 2030.0, "unknown", "日期未公布；搭载征集到 2027 年 3 月 1 日"),
        ]),
    ]
    rows = sum(len(items) for _, items in groups)
    bottom = 58 + rows * 40 + len(groups) * 24
    p = Plate(840, bottom + 62, "今后十年计划建造的平台和设施，按机器人一项是否已有着落来分")
    p.text(28, 34, "今后十年要建的平台和设施", 14, weight=700)
    p.text(812, 34, "横条到各方公布的目标年份为止", 10.5, "end", MUTED)
    p.line(28, 46, 812, 46, HAIR)

    def x(year):
        return 250 + (year - 2026.9) * 46

    for year in range(2027, 2036):
        p.line(x(year), 58, x(year), bottom, HAIR, 1, "2 3")
        p.text(x(year), bottom + 18, str(year), 10, "middle", MUTED, mono=True)
    y = 58
    for title, items in groups:
        p.text(28, y + 16, title, 11, "start", MUTED, 700, spacing=1)
        p.line(28, y + 22, 232, y + 22, HAIR)
        y += 24
        for name, a, b, kind, note in items:
            p.text(232, y + 17, name, 12.5, "end", INK, 600)
            fill = {"chosen": STONE, "open": TINT, "unknown": PAPER}[kind]
            p.rect(x(a), y + 4, x(b) - x(a), 18, fill, INK, 1, "5 3" if kind == "unknown" else None)
            p.text(x(a) + 6, y + 36, note, 10.5, "start", MUTED)
            y += 40
    for i, (fill, dash, name) in enumerate(((STONE, None, "机器人供应方已定"), (TINT, None, "尚未选定"), (PAPER, "5 3", "方案或日期未公布"))):
        cx = 250 + i * 160
        p.rect(cx, bottom + 34, 22, 12, fill, INK, 1, dash)
        p.text(cx + 30, bottom + 44.5, name, 11, "start", INK)
    save(p, "platform_status.svg")


def robot_hours():
    p = Plate(840, 300, "一个 1 兆瓦在轨计算集群每年需要的机器人工时")
    p.text(28, 34, "每兆瓦每年的机器人工时", 14, weight=700)
    p.text(812, 34, "解析模型，单一作者，2026 年 8 月", 10.5, "end", MUTED)
    p.line(28, 46, 812, 46, HAIR)
    parts = [("随机维修", 87, 172, TINT), ("计划换代", 422, 422, SAGE), ("巡检等辅助", 50, 100, LIME)]
    x0, scale, y = 60, 1.0, 96
    cursor = x0
    for name, low, high, fill in parts:
        width = (low + high) / 2 * scale
        p.rect(cursor, y, width, 44, fill, INK, 1.2)
        ink = "#FFFFFF" if fill == SAGE else INK
        p.text(cursor + width / 2, y + 20, name, 12, "middle", ink, 600)
        p.text(cursor + width / 2, y + 36, f"{low}–{high}" if low != high else f"约 {low}", 11, "middle", ink, mono=True)
        cursor += width
    p.text(cursor + 14, y + 20, "合计 560–700 小时", 13, "start", INK, 700)
    p.text(cursor + 14, y + 38, "约 400 次标准化操作", 11, "start", MUTED)
    p.line(28, 172, 812, 172, HAIR)
    facts = [("0.16–0.20", "台 / 兆瓦", "按每台每年有效工作 3,500 小时"), ("23–33", "台 / 100 兆瓦", "计入排队"), ("229–333", "台 / 吉瓦", "另需专用机型和冷备份")]
    for i, (number, unit, note) in enumerate(facts):
        cx = 60 + i * 258
        p.text(cx, 214, number, 22, "start", SAGE if i == 2 else INK, 700, mono=True)
        p.text(cx, 236, unit, 11.5, "start", INK, 600)
        p.text(cx, 254, note, 10.5, "start", MUTED)
    save(p, "robot_hours.svg")


def servicing():
    p = Plate(840, 330, "在轨服务的市场估计与一家公司在手订单的客户构成")
    p.text(28, 34, "十年累计市场，亿美元", 14, weight=700)
    p.text(470, 34, "Astroscale 在手订单，2026 年 7 月", 14, weight=700)
    p.line(28, 46, 812, 46, HAIR)
    scale = 1.1  # px per 亿美元
    p.text(28, 84, "Novaspace", 12.5, weight=600)
    p.text(28, 100, "新兴在轨服务", 10.5, fill=MUTED)
    p.rect(150, 72, 30 * scale, 26, SAGE, INK, 1.2)
    p.text(150 + 30 * scale + 10, 90, "约 30", 12.5, "start", INK, 700, mono=True)
    p.text(28, 154, "Analysys Mason", 12.5, weight=600)
    p.text(28, 170, "含轨道转移", 10.5, fill=MUTED)
    last = 260 * .48 * scale
    p.rect(150, 142, 260 * scale - last, 26, TINT, INK, 1.2)
    p.rect(150 + 260 * scale - last, 142, last, 26, LIME, INK, 1.2, "4 3")
    p.text(150 + (260 * scale - last) / 2, 160, "其他", 11, "middle", INK)
    p.text(150 + 260 * scale - last / 2, 160, "最后一公里 48%", 11, "middle", INK)
    p.text(150, 190, "合计约 260", 12.5, "start", INK, 700, mono=True)
    p.text(28, 236, "两者口径不同，不能相加或相减。", 11, fill=MUTED)
    p.text(28, 254, "美国过去十年在演示任务上的政府投入：20 多亿美元。", 11, fill=MUTED)
    p.line(448, 58, 448, 300, HAIR)
    total = 274.42 + 85.20 + 3.91
    x0, width = 470, 330
    cursor = x0
    for name, value, fill in (("民用政府", 274.42, SAGE), ("国防", 85.20, TINT), ("商业", 3.91, INK)):
        w = width * value / total
        p.rect(cursor, 86, w, 44, fill, INK, 1.2)
        if w > 40:
            p.text(cursor + w / 2, 106, name, 12, "middle", "#FFFFFF" if fill == SAGE else INK, 600)
            p.text(cursor + w / 2, 122, f"{value / total:.0%}", 11, "middle", "#FFFFFF" if fill == SAGE else INK, mono=True)
        cursor += w
    p.line(cursor - 2, 130, cursor - 2, 160, INK)
    p.text(cursor, 176, "商业 约 1%", 12.5, "end", INK, 700)
    p.text(cursor, 194, "3.91 亿日元", 11, "end", MUTED, mono=True)
    p.text(470, 236, "合计约 364 亿日元。", 11, fill=MUTED)
    p.text(470, 254, "唯一公开过的延寿价格：每年约 1,300 万美元（2019 年）。", 11, fill=MUTED)
    save(p, "servicing_market.svg")


def contact():
    p = Plate(840, 404, "通用大模型与带力觉的小策略在精密接触任务上的成功率")
    p.text(28, 34, "精密接触任务上的成功率", 14, weight=700)
    p.text(812, 34, "各项出自不同论文和任务，只看量级", 10.5, "end", MUTED)
    p.line(28, 46, 812, 46, HAIR)
    x0, full = 330, 380
    for tick in (0, 25, 50, 75, 100):
        p.line(x0 + full * tick / 100, 58, x0 + full * tick / 100, 366, HAIR, 1, "2 3")
        p.text(x0 + full * tick / 100, 384, f"{tick}%", 10, "middle", MUTED, mono=True)
    groups = [
        ("通用大模型", STONE, [("微调的 π0.5，轴孔装配", 20), ("我们的 π0.5 低秩微调（仿真，7/26）", 27), ("π0.5 系基线，五个接触任务", 41), ("同上，加专门的修正方法", 66)]),
        ("带力觉或触觉的小策略", SAGE, [("视触觉 ACT，轴孔装配", 90), ("本体状态预训练，四个装配任务", 93.3), ("纯仿真强化学习，0.02 毫米间隙", 95), ("人在环真机强化学习", 100)]),
    ]
    y = 62
    for title, fill, rows in groups:
        p.text(28, y + 12, title, 12.5, "start", INK, 700)
        y += 22
        for name, value in rows:
            p.text(x0 - 12, y + 14, name, 11.5, "end", INK)
            p.rect(x0, y + 2, full * value / 100, 17, fill, INK, 1)
            p.text(x0 + full * value / 100 + 8, y + 15, f"{value:g}%", 11.5, "start", INK, 700, mono=True)
            y += 30
        y += 12
    save(p, "contact_success.svg")


def trials():
    p = Plate(840, 330, "连续全部成功的次数与能证明的成功率下限")
    p.text(28, 34, "连续全部成功，能证明成功率不低于多少", 14, weight=700)
    p.text(812, 34, "95% 置信度，Wilson 区间", 10.5, "end", MUTED)
    p.line(28, 46, 812, 46, HAIR)
    x0, full = 250, 420

    def at(percent):  # the axis runs from 60% to 100%
        return x0 + full * (percent - 60) / 40

    for tick in (60, 70, 80, 90, 95, 100):
        p.line(at(tick), 58, at(tick), 284, HAIR, 1, "2 3")
        p.text(at(tick), 302, f"{tick}%", 10, "middle", MUTED, mono=True)
    rows = [(10, ""), (20, "真机评测常见的次数"), (35, ""), (73, "要证明 95% 所需的次数"), (200, "最严格的同行规程里每个任务的仿真局数"), (381, "")]
    for i, (n, note) in enumerate(rows):
        y = 64 + i * 37
        bound = 100 * n / (n + 1.96 ** 2)
        marked = n in (20, 73)
        p.text(x0 - 14, y + 15, f"连续 {n} 次", 12, "end", INK, 700 if marked else 500, mono=True)
        p.rect(x0, y + 3, at(bound) - x0, 17, SAGE if n == 73 else (STONE if n == 20 else TINT), INK, 1)
        p.text(at(bound) + 8, y + 16, f"{bound:.1f}%", 11.5, "start", INK, 700, mono=True)
        if note:
            p.text(x0 + 6, y + 33, note, 10, "start", MUTED)
    p.line(at(95), 58, at(95), 284, INK, 1, "4 3")
    save(p, "trials_needed.svg")


PLATES = {"platform_status": platforms, "robot_hours": robot_hours, "servicing_market": servicing, "contact_success": contact, "trials_needed": trials}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=tr("生成 docs/images/行业调研/ 下的矢量 SVG 配图"))
    parser.add_argument("names", nargs="*", help=tr("指定图名；缺省生成全部五幅"))
    args = parser.parse_args(argv)
    for name in args.names or PLATES:
        if name not in PLATES:
            parser.error(f"没有这幅图：{name}（可选：{', '.join(PLATES)}）")
        PLATES[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
