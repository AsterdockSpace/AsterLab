"""The five plates of docs/战略与研发规划.md, drawn as SVG files under docs/images/战略规划/.

They are drawings of an argument, not plots of measurements: the numbers in them are the ones the document cites.
"""
import argparse

from wormlab.cli import ROOT
from wormlab.i18n import tr

OUT = ROOT / "docs" / "images" / "战略规划"
INK, BODY, MUTED = "#141413", "#262523", "#5C5B56"
HAIR, PAPER, STONE, LIME = "#D8D6CE", "#FAF9F5", "#DDDAD1", "#EFEEE8"
SAGE, TINT = "#5B8C7A", "#D4E3DC"
SANS = "Inter, -apple-system, 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif"
MONO = "'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace"


class Plate:
    def __init__(self, width, height, label):
        self.w, self.h, self.label, self.parts = width, height, label, []
        self.parts.append(
            '<defs><pattern id="dots" width="14" height="14" patternUnits="userSpaceOnUse">'
            '<circle cx="1.5" cy="1.5" r="0.85" fill="#E4E2D9"/></pattern>'
            '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,1 L9,5 L0,9 z" fill="{INK}"/></marker></defs>'
        )
        self.rect(0, 0, width, height, PAPER, None)
        self.rect(0, 0, width, height, "url(#dots)", None)

    def rect(self, x, y, w, h, fill="none", stroke=INK, sw=1, dash=None, rx=0):
        extra = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        if dash:
            extra += f' stroke-dasharray="{dash}"'
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{extra}/>')

    def line(self, x1, y1, x2, y2, stroke=INK, sw=1, dash=None, arrow=False):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if arrow:
            extra += ' marker-end="url(#arrow)"'
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{extra}/>')

    def circle(self, x, y, r, fill=INK, stroke=None, sw=1):
        extra = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"{extra}/>')

    def text(self, x, y, s, size=12, anchor="start", fill=INK, weight=400, mono=False, spacing=None):
        fam = MONO if mono else SANS
        extra = f' letter-spacing="{spacing}"' if spacing else ""
        s = s.replace("&", "&amp;").replace("<", "&lt;")
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{fill}" font-weight="{weight}"{extra}>{s}</text>'
        )

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        body = "\n".join(self.parts)
        (OUT / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{self.label}">\n{body}\n</svg>\n',
            encoding="utf-8",
        )
        print(f"已写入 {(OUT / name).relative_to(ROOT)}")


def assets():
    p = Plate(840, 330, "2026 年 11 月在轨工作卫星按轨道的分布")
    p.text(28, 34, "在轨工作卫星 · 约 16,900 颗", 14, weight=700)
    p.text(812, 34, "2026 年 11 月", 11, "end", MUTED, mono=True)
    p.line(28, 46, 812, 46, HAIR)
    x0, full, top, step, bar = 150, 500, 74, 46, 22
    rows = [("低轨", 16133, "95.3%"), ("地球同步", 556, "3.3%"), ("中轨", 194, "1.1%"), ("大椭圆", 48, "0.3%")]
    for i, (name, count, share) in enumerate(rows):
        y = top + i * step
        p.text(x0 - 14, y + 15.5, name, 12.5, "end", INK, 600)
        width = max(2.0, full * count / 16133)
        if i == 0:
            starlink = full * 11200 / 16133
            p.rect(x0, y, starlink, bar, SAGE, INK)
            p.rect(x0 + starlink, y, full - starlink, bar, TINT, INK)
            p.text(x0 + starlink / 2, y + 15.5, "星链 约 11,200", 11.5, "middle", "#FFFFFF", 600)
            p.text(x0 + starlink + (full - starlink) / 2, y + 15.5, "其他 约 4,900", 11.5, "middle", INK, 500)
        else:
            p.rect(x0, y, width, bar, TINT, INK)
        p.text(x0 + width + 12, y + 15.5, f"{count:,}", 12, "start", INK, 600, mono=True)
        p.text(x0 + width + 12 + 8.2 * len(f"{count:,}"), y + 15.5, share, 11, "start", MUTED, mono=True)
    y = top + 4 * step + 14
    p.line(28, y, 812, y, HAIR)
    p.rect(x0, y + 22, 3, bar, SAGE, None)
    p.text(x0 - 14, y + 37.5, "可站立", 12.5, "end", INK, 600)
    p.text(x0 + 14, y + 37.5, "2", 15, "start", SAGE, 700, mono=True)
    p.text(x0 + 32, y + 37.5, "装有机器人可站立接口的在轨资产：两座空间站", 12.5, "start", INK, 500)
    p.text(x0 + 32, y + 57, "市场取决于今后新建的平台是否把接口设计进去", 11.5, "start", MUTED)
    p.save("assets_in_orbit.svg")


def timeline():
    p = Plate(840, 484, "外部节点、设计窗口与建议的模型版本节奏")

    def x(year):
        return 100 + (year - 2026.0) * 92

    top, axis = 56, 206
    bands = [(2026.88, 2029.0, TINT, "平台设计窗口"), (2029.0, 2032.0, LIME, "商业站与平台上天"), (2032.0, 2033.9, "#F3F2EC", "大结构与月面")]
    for a, b, fill, name in bands:
        p.rect(x(a), top, x(b) - x(a), 240, fill, None)
        p.text(x(a) + 8, top + 16, name, 11.5, "start", INK, 700)
    p.text(28, 32, "外部节点", 14, weight=700)
    p.text(812, 32, "按公开口径；带 ? 的节点口径不一致或未公布", 10.5, "end", MUTED)
    p.line(x(2026.88), axis, x(2033.9), axis, INK, 1.2)
    for year in range(2027, 2034):
        p.line(x(year), axis - 4, x(year), axis + 4, INK)
        p.text(x(year), axis + 18, str(year), 10.5, "middle", MUTED, mono=True)
    # Rows run top to bottom in time order within a cluster, so no leader line crosses an earlier label.
    above = [
        (2027.10, 0, "Haven-1 商业站（不早于一季度）"),
        (2027.50, 1, "巡天望远镜"),
        (2027.92, 2, "商业行走臂首飞"),
        (2029.50, 0, "Starlab 商业站"),
        (2029.70, 1, "国网 1,300 颗期限"),
        (2030.50, 2, "兆瓦级空间电站目标"),
        (2030.95, 3, "国际空间站离轨"),
    ]
    for year, row, name in above:
        y = top + 40 + row * 24
        p.line(x(year), y + 5, x(year), axis, MUTED, 0.8)
        p.circle(x(year), axis, 3.6, INK)
        p.text(x(year) + 5, y, name, 11, "start", INK, 500)
    # Chang'e-8: a span, because reports give 2028 or 2029.
    y = top + 40 + 3 * 24
    p.line(x(2028.5), axis, x(2029.4), axis, SAGE, 4)
    p.line(x(2028.5), y + 5, x(2028.5), axis, MUTED, 0.8)
    p.text(x(2028.5) + 5, y, "嫦娥八号 ?", 11, "start", INK, 500)
    below = [(2027.20, 1, "国内在轨服务公司集中验证"), (2028.15, 0, "Axiom 首舱")]
    for year, row, name in below:
        y = axis + 42 + row * 22
        p.line(x(year), axis, x(year), y - 12, MUTED, 0.8)
        p.circle(x(year), axis, 3.6, INK)
        p.text(x(year) + 5, y, name, 11, "start", INK, 500)

    # Lower panel: the model versions, on a month scale.
    base = 340
    p.line(28, base - 22, 812, base - 22, HAIR)
    p.text(28, base, "模型版本（建议节奏）", 14, weight=700)
    p.text(812, base, "2026 年 11 月 – 2027 年 12 月", 10.5, "end", MUTED, mono=True)
    ax = base + 62

    def m(month):  # months since 2026-11-01
        return 100 + month * 50

    p.line(m(0), ax, m(14), ax, INK, 1.2)
    for i, name in enumerate(["11", "12", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"]):
        p.line(m(i), ax - 3, m(i), ax + 3, INK)
        p.text(m(i) + 25, ax + 22, name + " 月", 9.5, "middle", MUTED, mono=True)
    p.line(m(14), ax - 3, m(14), ax + 3, INK)
    p.text(m(1) + 25, ax + 38, "2026", 9.5, "middle", MUTED, mono=True)
    p.text(m(2) + 25, ax + 38, "2027", 9.5, "middle", MUTED, mono=True)
    marks = [(0.75, "0.0.3", "流程跑通", True, False), (2.0, "0.1", "评测可信", False, False), (3.9, "0.2", "胜过规划器", False, False),
             (5.9, "0.3", "跨尺寸与重力", False, False), (9.5, "0.5", "多技能", False, False), (11.6, "0.8", "真机影子", False, True),
             (13.6, "1.0", "真机闭环", False, True)]
    for month, ver, name, done, soft in marks:
        cx = m(month)
        p.circle(cx, ax, 6, SAGE if done else PAPER, INK, 1.2)
        if soft:
            p.circle(cx, ax, 10, "none", MUTED, 0.8)
        p.text(cx, ax - 30, ver, 13, "middle", SAGE if done else INK, 700, mono=True)
        p.text(cx, ax - 15, name, 10.5, "middle", INK if not soft else MUTED)
    p.text(m(12.6), ax + 58, "双圈：日期取决于原型机接入", 10.5, "middle", MUTED)
    p.save("timeline.svg")


def layered():
    p = Plate(840, 400, "三层控制结构与五项环境和形态条件")
    p.text(28, 34, "分层控制", 14, weight=700)
    p.text(392, 34, "环境与形态条件（新增）", 14, weight=700)
    p.line(28, 46, 812, 46, HAIR)
    lx, lw = 28, 310
    p.rect(lx + 60, 62, lw - 120, 30, PAPER, INK, 1, "4 3")
    p.text(lx + lw / 2, 82, "任务与人的批准（稀疏）", 11.5, "middle", MUTED)
    layers = [("规划器", "大范围转移 · 解析、确定", PAPER), ("学习策略 AsterWorm", "最后一段接触 · 对接、插拔、抓放", TINT), ("安全层", "每个动作的否决权 · 限位、碰撞、承载确认", PAPER)]
    ys = [116, 196, 276]
    for (name, about, fill), y in zip(layers, ys):
        p.rect(lx, y, lw, 56, fill, INK, 1.2)
        p.text(lx + 16, y + 24, name, 13.5, "start", INK, 700)
        p.text(lx + 16, y + 43, about, 11, "start", MUTED)
    p.line(lx + lw / 2, 92, lx + lw / 2, 114, INK, 1, None, True)
    p.line(lx + lw / 2, 172, lx + lw / 2, 194, INK, 1, None, True)
    p.text(lx + lw / 2 + 10, 188, "漏斗入口", 10.5, "start", MUTED)
    p.line(lx + lw / 2, 252, lx + lw / 2, 274, INK, 1, None, True)
    p.text(lx + lw / 2 + 10, 268, "动作意图", 10.5, "start", MUTED)
    p.line(lx + lw / 2, 332, lx + lw / 2, 352, INK, 1, None, True)
    p.rect(lx + 60, 354, lw - 120, 30, LIME, INK)
    p.text(lx + lw / 2, 374, "机器人本体（仿真或真机）", 11.5, "middle", INK)
    cols = [("重力", "0 / 1.62 / 9.81"), ("基座", "行走/固定/浮动"), ("尺寸", "0.5 – 1.2 m"), ("接口", "锚点及其他"), ("时延", "0 – 1.3 s")]
    grid = [(1, 1, 1, 0, 1), (1, 1, 1, 1, 0), (1, 1, 1, 0, 0)]
    xs = [432 + i * 90 for i in range(5)]
    for (name, vals), cx in zip(cols, xs):
        p.text(cx, 74, name, 12.5, "middle", INK, 700)
        p.text(cx, 91, vals, 8.6, "middle", MUTED, mono=True)
        p.line(cx, 104, cx, 344, HAIR, 1, "2 3")
    for row, y in zip(grid, ys):
        p.line(lx + lw, y + 28, 812, y + 28, HAIR, 1)
        for on, cx in zip(row, xs):
            if on:
                p.circle(cx, y + 28, 7, SAGE, INK, 1)
            else:
                p.circle(cx, y + 28, 3, PAPER, MUTED, 1)
    p.circle(398, 368, 6, SAGE, INK, 1)
    p.text(412, 372, "这一层需要按该条件取参数或作为输入", 11, "start", INK)
    p.save("layered_control.svg")


def ladder():
    p = Plate(840, 360, "从 0.0.3 到 1.0 的版本阶梯")
    p.text(28, 34, "AsterWorm 版本阶梯", 14, weight=700)
    p.text(812, 34, "每一级过了出口条件才升版本号", 10.5, "end", MUTED)
    p.line(28, 46, 812, 46, HAIR)
    steps = [("0.0.3", "流程跑通", "已完成", "done"), ("0.1", "评测可信", "2026-12", ""), ("0.2", "胜过规划器", "2027-01~02", ""),
             ("0.3", "跨尺寸与重力", "2027-03~04", ""), ("0.5", "多技能", "2027 Q2–Q3", ""), ("0.8", "真机影子", "待定", "soft"),
             ("1.0", "真机闭环", "待定", "soft")]
    w, base, x0 = 104, 300, 34
    for i, (ver, name, when, kind) in enumerate(steps):
        x = x0 + i * 111
        top = 232 - i * 25
        fill = SAGE if kind == "done" else (PAPER if kind == "soft" else TINT)
        p.rect(x, top, w, base - top, fill, INK, 1.2, "5 3" if kind == "soft" else None)
        ink = "#FFFFFF" if kind == "done" else INK
        p.text(x + w / 2, top + 28, ver, 19, "middle", ink, 700, mono=True)
        p.text(x + w / 2, top + 48, name, 11.5, "middle", ink, 500)
        p.text(x + w / 2, base + 20, when, 10.5, "middle", MUTED, mono=True)
    bx = x0 + 5 * 111 - 3.5
    p.line(bx, 62, bx, base + 34, INK, 1, "3 3")
    p.text(bx - 10, 76, "仿真内可以完成", 11, "end", MUTED)
    p.text(bx + 10, 76, "需要原型机", 11, "start", INK, 600)
    p.line(28, base, 812, base, INK, 1.2)
    p.save("version_ladder.svg")


def flywheel():
    p = Plate(840, 360, "数据与训练的循环")
    p.text(28, 34, "数据与训练循环", 14, weight=700)
    p.text(812, 34, "五千条规模时每轮约 30–40 小时", 10.5, "end", MUTED)
    p.line(28, 46, 812, 46, HAIR)
    w, h = 176, 62
    top = {"录制示范": 52, "导出与划分": 332, "训练": 612}
    bottom = {"挖出失败片段": 192, "闭环评测": 472}
    tags = {"录制示范": "处理器 · 千条约 15 分钟", "导出与划分": "整条片段划分，整组留出", "训练": "显卡 · 主要耗时",
            "挖出失败片段": "失败与多次被拒的片段", "闭环评测": "处理器为主 · 每类 200 局以上"}
    for name, x in top.items():
        p.rect(x, 112, w, h, TINT if name == "训练" else PAPER, INK, 1.2)
        p.text(x + w / 2, 138, name, 13.5, "middle", INK, 700)
        p.text(x + w / 2, 158, tags[name], 10.5, "middle", MUTED)
    for name, x in bottom.items():
        p.rect(x, 248, w, h, PAPER, INK, 1.2)
        p.text(x + w / 2, 274, name, 13.5, "middle", INK, 700)
        p.text(x + w / 2, 294, tags[name], 10.5, "middle", MUTED)
    p.line(52 + w, 143, 332 - 3, 143, INK, 1.2, None, True)
    p.line(332 + w, 143, 612 - 3, 143, INK, 1.2, None, True)
    p.line(700, 112 + h, 600, 248 - 3, INK, 1.2, None, True)
    p.line(472, 279, 192 + w + 3, 279, INK, 1.2, None, True)
    p.line(240, 248, 160, 112 + h + 3, INK, 1.2, None, True)
    p.text(150, 216, "从失败前的状态", 10.5, "end", MUTED)
    p.text(150, 231, "重录纠正示范", 10.5, "end", MUTED)
    p.rect(344, 60, 152, 28, PAPER, MUTED, 1, "4 3")
    p.text(420, 79, "真机影子片段（以后）", 10.5, "middle", MUTED)
    p.line(420, 88, 420, 109, MUTED, 1, "3 3", True)
    p.rect(668, 265, 144, 28, PAPER, MUTED, 1, "4 3")
    p.text(740, 284, "冻结的评测规程", 10.5, "middle", MUTED)
    p.line(668, 279, 651, 279, MUTED, 1, "3 3", True)
    p.save("flywheel.svg")


PLATES = {"assets_in_orbit": assets, "timeline": timeline, "layered_control": layered, "version_ladder": ladder, "flywheel": flywheel}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=tr("生成 docs/images/战略规划/ 下的矢量 SVG 配图"))
    parser.add_argument("names", nargs="*", help=tr("指定图名；缺省生成全部五幅"))
    args = parser.parse_args(argv)
    for name in args.names or PLATES:
        if name not in PLATES:
            parser.error(f"没有这幅图：{name}（可选：{', '.join(PLATES)}）")
        PLATES[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
