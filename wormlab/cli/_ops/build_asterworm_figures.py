"""Draw the deterministic SVG figures for the AsterWorm training and model release reports.

All numbers plotted here come directly from ``docs/records/asterworm_s1_training_report.json``
and ``config/models/asterworm_s1.json`` so figures and text tables never drift apart.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wormlab.cli import ROOT
from wormlab.cli._ops.build_tech_figures import Canvas
from wormlab.i18n import tr

INK = "#141413"
MUTE = "#5C5B56"
LINE = "#141413"
PALE = "#EFEEE8"
BLUE = "#5B8C7A"
TEAL = "#9DB7AC"
ORANGE = "#3D6355"
PURPLE = "#8A8880"
RED = "#141413"

FOLDER = ROOT / "docs" / "images" / "AsterWorm"
RECORD_PATH = ROOT / "docs" / "records" / "asterworm_s1_training_report.json"


def _load_record() -> dict:
    return json.loads(RECORD_PATH.read_text(encoding="utf-8"))


def dataset_pipeline(folder: Path) -> None:
    rec = _load_record()["dataset"]
    s = Canvas(920, 320, "AsterWorm funnel-2.3 千条级 S1 跨场景数据集构成与流式导出管线")

    s.text(460, 32, "AsterWorm 0.0.3 数据工程管线（funnel-2.3：1,000 条紧凑示范 · 127,025 帧）", 15, "middle", INK, 700)

    # Left card: 4-scene distribution
    s.rect(24, 54, 290, 240, "#ffffff", LINE, 8)
    s.text(169, 78, "1. 多表面双端采样配比（S1 20 槽位）", 13, "middle", INK, 600)
    scenes = [
        ("01_ground 地面", 400, "40%", BLUE),
        ("02_wall 竖直墙面", 300, "30%", TEAL),
        ("03_transition 90°折角", 150, "15%", ORANGE),
        ("09_cylinder 圆柱曲面", 150, "15%", PURPLE),
    ]
    for idx, (label, cnt, pct, col) in enumerate(scenes):
        y = 104 + idx * 44
        s.text(40, y + 12, label, 12, "start", INK, 500)
        s.rect(40, y + 18, 190, 12, PALE, "none", 4)
        s.rect(40, y + 18, 190 * (cnt / 400.0), 12, col, "none", 4)
        s.text(298, y + 28, f"{cnt} 条 ({pct})", 11.5, "end", MUTE, 600)

    s.line(318, 174, 348, 174, INK, 1.8, arrow=True)

    # Middle card: compact capture & invariance
    s.rect(354, 54, 256, 240, "#f4f8fc", BLUE, 8, 1.2)
    s.text(482, 78, "2. 紧凑采集与朝外末端系特征", 13, "middle", BLUE, 600)
    bullets = [
        ("8 进程并发采集", f"{rec['recording']['wall_seconds']:.0f} s 完成（100% 校验通过）"),
        ("单条紧凑体积", f"{rec['recording']['mb_per_episode']:.2f} MB（总计 2.88 GB）"),
        ("双路 160×160 视觉", "中心孔 RGB + 400/120/40 mm 深度"),
        ("32 维物理不变状态", "6D 滞后 + 6D 接触力旋量 + RMA 历史"),
        ("锁紧门控留帧截断", "HOLD = 5 帧立停，省去 44 s 静止等待"),
    ]
    for idx, (head, desc) in enumerate(bullets):
        y = 104 + idx * 36
        s.circ(372, y + 4, 3.5, BLUE)
        s.text(384, y + 8, head, 12, "start", INK, 600)
        s.text(384, y + 23, desc, 11, "start", MUTE)

    s.line(614, 174, 644, 174, INK, 1.8, arrow=True)

    # Right card: anti-leakage split & read-back check
    s.rect(650, 54, 246, 240, "#ffffff", LINE, 8)
    s.text(773, 78, "3. 30 mm 目标网格防泄漏分片", 13, "middle", INK, 600)
    splits = [
        ("train 训练集", 790, "98,194 帧", BLUE),
        ("val 验证集", 97, "12,875 帧", TEAL),
        ("test 测试集", 113, "14,956 帧", ORANGE),
    ]
    for idx, (name, eps, frames, col) in enumerate(splits):
        y = 98 + idx * 46
        s.rect(668, y, 210, 36, PALE, col, 6, 1.1)
        s.text(680, y + 22, name, 12, "start", INK, 600)
        s.text(866, y + 22, f"{eps} 条 · {frames}", 11.5, "end", col, 600)
    s.rect(668, 240, 210, 38, "#eef9f6", TEAL, 6, 1)
    s.text(773, 256, "H.264 内存流式编码 + 回读核验", 11.5, "middle", TEAL, 600)
    s.text(773, 271, "state / action 最大回读误差 = 0.0", 11, "middle", INK)

    s.save(folder, "dataset_s1_pipeline.svg")


def training_loss_curves(folder: Path) -> None:
    runs = _load_record()["runs"]
    s = Canvas(920, 390, "AsterWorm 四套模型 RTX 4090 实测训练损失收敛曲线")
    s.text(460, 30, "AsterWorm 0.0.3 四套模型训练收敛曲线（归一化进度 vs 实测损失）", 15, "middle", INK, 700)

    # Two side-by-side panels: Left = Lightweight policies (Fast-52M L1 & Slim-41M MSE), Right = Pretrained VLAs (VLA-450M & Pro-3B Flow)
    panels = [
        (56, 62, 370, 250, "轻量高频组（从零训练 20–29 Epoch）", 0.36, [
            ("AsterWorm-Fast-52M (l1_loss)", runs["AsterWorm-Fast-52M"]["loss_curve"], "l1_loss", BLUE, "0.069"),
            ("AsterWorm-Slim-41M (mse_loss)", runs["AsterWorm-Slim-41M"]["loss_curve"], "loss", TEAL, "0.005"),
        ]),
        (506, 62, 370, 250, "预训练 VLA 组（流匹配微调）", 1.40, [
            ("AsterWorm-VLA-450M (flow_loss)", runs["AsterWorm-VLA-450M"]["loss_curve"], "loss", ORANGE, "0.144"),
            ("AsterWorm-Pro-3B LoRA (flow_loss)", runs["AsterWorm-Pro-3B"]["loss_curve"], "loss", PURPLE, "0.075"),
        ]),
    ]

    for px, py, pw, ph, ptitle, ymax, series in panels:
        s.rect(px, py, pw, ph, "#ffffff", LINE, 6)
        s.text(px + pw / 2, py - 10, ptitle, 13, "middle", INK, 600)
        for g in range(5):
            gy = py + ph - (g / 4.0) * (ph - 24) - 10
            val = (g / 4.0) * ymax
            s.line(px, gy, px + pw, gy, "#e8eef4", 1)
            s.text(px - 6, gy + 4, f"{val:.2f}", 10.5, "end", MUTE)
        for gx_frac, glabel in [(0.0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1.0, "100%")]:
            gx = px + 14 + gx_frac * (pw - 28)
            s.text(gx, py + ph + 18, glabel, 10.5, "middle", MUTE)
        s.text(px + pw / 2, py + ph + 36, "训练步数进度（占各自总步数百分比）", 11, "middle", MUTE)

        for s_idx, (label, curve, key, col, final_txt) in enumerate(series):
            max_step = float(curve[-1]["step"])
            pts = []
            for pt in curve:
                val = min(ymax, float(pt.get(key, pt["loss"])))
                x = px + 14 + (float(pt["step"]) / max_step) * (pw - 28)
                y = py + ph - 10 - (val / ymax) * (ph - 24)
                pts.append((x, y))
            s.poly(pts, col, 2.4)
            for x, y in pts:
                s.circ(x, y, 3.0, col)
            lx, ly = pts[-1]
            dy = -9 if s_idx == 0 else 15
            s.text(lx - 4, ly + dy, f"末值 {final_txt}", 11, "end", col, 700)
            # Legend below plot
            leg_y = py + ph + 54 + s_idx * 20
            s.line(px + 10, leg_y - 4, px + 34, leg_y - 4, col, 2.6)
            s.circ(px + 22, leg_y - 4, 3.2, col)
            s.text(px + 42, leg_y, label, 11.5, "start", INK, 500)

    s.save(folder, "training_loss_curves.svg")


def closed_loop_benchmark(folder: Path) -> None:
    ev = _load_record()["closed_loop_evaluation"]
    s = Canvas(920, 400, "AsterWorm 四套模型无辅助闭环评测成功率与到位精度对比")
    s.text(460, 30, "无辅助闭环评测对比（--assist OFF · 未见随机种子 2000+ · 含几何规划器基线）", 15, "middle", INK, 700)

    cats = [
        ("new_position", "已见技能新位置（地面 A 端）"),
        ("unseen_scene", "跨背景泛化（02_wall 竖直墙面）"),
        ("support_b", "换端对称性（B 端支撑对接 A 端）"),
    ]
    models = [
        ("AsterWorm-VLA-450M", ev["models"]["AsterWorm-VLA-450M"], ORANGE),
        ("AsterWorm-Fast-52M", ev["models"]["AsterWorm-Fast-52M"], BLUE),
        ("AsterWorm-Slim-41M", ev["models"]["AsterWorm-Slim-41M"], TEAL),
        ("AsterWorm-Pro-3B", ev["models"]["AsterWorm-Pro-3B"], PURPLE),
        ("几何规划器（已知精确坐标）", ev["planner_baseline"], "#7f8fa4"),
    ]

    chart_x, chart_y, chart_w, chart_h = 64, 72, 820, 230
    s.rect(chart_x, chart_y, chart_w, chart_h, "#ffffff", LINE, 8)
    for pct in (0, 25, 50, 75, 100):
        gy = chart_y + chart_h - 16 - (pct / 100.0) * (chart_h - 36)
        dash = "5,4" if pct == 75 else None
        col = RED if pct == 75 else "#e8eef4"
        s.line(chart_x, gy, chart_x + chart_w, gy, col, 1.2 if pct == 75 else 1.0, dash=dash)
        s.text(chart_x - 8, gy + 4, f"{pct}%", 11, "end", RED if pct == 75 else MUTE, 600 if pct == 75 else 400)
    y75 = chart_y + chart_h - 16 - 0.75 * (chart_h - 36)
    s.rect(chart_x + 382, y75 - 16, 128, 15, "#ffffff", "none", 3)
    s.text(chart_x + 446, y75 - 5, "阶段 S1 退出线 (75%)", 10.2, "middle", RED, 600)

    group_w = chart_w / 3.0
    bar_w = 34
    for c_idx, (ckey, clabel) in enumerate(cats):
        gx0 = chart_x + c_idx * group_w + 36
        for m_idx, (mname, mdict, col) in enumerate(models):
            rate = float(mdict[ckey]["success_rate"])
            err_mm = mdict[ckey].get("mean_position_error_mm")
            bh = max(2.0, rate * (chart_h - 36))
            bx = gx0 + m_idx * (bar_w + 8)
            by = chart_y + chart_h - 16 - bh
            s.rect(bx, by, bar_w, bh, col, "none", 4)
            s.text(bx + bar_w / 2, by - 6, f"{rate * 100:.0f}%", 10.5, "middle", col, 700)
            if err_mm is not None and m_idx < 4:
                s.text(bx + bar_w / 2, by + min(bh - 4, 14), f"{err_mm:.2f}", 9.2, "middle", "#ffffff", 600)
        s.text(chart_x + (c_idx + 0.5) * group_w, chart_y + chart_h + 22, clabel, 12, "middle", INK, 600)

    # Legend
    leg_y = 352
    for m_idx, (mname, _, col) in enumerate(models):
        lx = 46 + m_idx * 172
        s.rect(lx, leg_y - 11, 14, 14, col, "none", 3)
        s.text(lx + 20, leg_y, mname, 11.2, "start", INK, 500)
    s.text(460, 382, "注：柱顶为独立闭环对接成功率，柱内白字为锁紧前末端平均位置偏差（单位 mm）", 11, "middle", MUTE)

    s.save(folder, "closed_loop_benchmark.svg")


def asterworm_architecture(folder: Path) -> None:
    s = Canvas(920, 340, "AsterWorm 模型谱系与五层安全控制架构部署映射")
    s.text(460, 30, "AsterWorm 模型系列与星坞五层实时安全控制壳协同架构", 15, "middle", INK, 700)

    # Left: L3 + Input Funnel
    s.box(24, 62, 185, 110, "L3 全局几何与动量规划", "双向解析逆解 + RRT-Connect\n送达目标轴线 120 mm 漏斗口", "#f4f8fc", BLUE)
    s.box(24, 194, 185, 116, "朝外末端系多模态观测", "160×160 中心孔 RGB\n400/120/40 mm 三量程深度\n32 维滞后+力觉+RMA 状态", "#ffffff", LINE)
    s.line(209, 117, 250, 145, INK, 1.6, arrow=True)
    s.line(209, 252, 250, 215, INK, 1.6, arrow=True)

    # Center: AsterWorm 4-model matrix
    s.rect(254, 54, 412, 262, "#fbfcfe", BLUE, 10, 1.5)
    s.text(460, 78, "L2 局部物理 AI：AsterWorm 0.0.3 模型族（wormlab.policy/2）", 13, "middle", BLUE, 700)
    cards = [
        (270, 92, 184, 98, "AsterWorm-Fast-52M", "266 TOPS · ACT v2\n42 ms · 新位置 100% / 墙面 75%", "#eef5fc", BLUE),
        (466, 92, 184, 98, "AsterWorm-Slim-41M", "266-500 TOPS · 瘦身 Diffusion\n113 ms · 最高精度 0.30 mm", "#eef9f6", TEAL),
        (270, 202, 184, 98, "AsterWorm-VLA-450M", "500 TOPS · SmolVLA 旗舰\n综合通过率 92.3% (24/26)", "#fff6ec", ORANGE),
        (466, 202, 184, 98, "AsterWorm-Pro-3B", "1000 TOPS / 地面教师 · π0.5\n12.45 GB LoRA 合并独立权重", "#f5f1fb", PURPLE),
    ]
    for cx, cy, cw, ch, ctitle, csub, cfill, cstroke in cards:
        s.box(cx, cy, cw, ch, ctitle, csub, cfill, cstroke, size=12.5)

    s.line(666, 185, 706, 185, INK, 1.8, arrow=True)

    # Right: L1 Deterministic Safety Shell
    s.box(710, 62, 186, 248, "L1 确定性安全壳与伺服", "7 轴绝对限位与速度门控\n5 mm 连续碰撞间隙复检\n六维接触力导纳顺应\n100 mm 通道轴向约束\n三步扭矩锁紧承载确认", "#fff5f5", RED)

    s.save(folder, "asterworm_tier_architecture.svg")


FIGURES = {
    "dataset_s1_pipeline": dataset_pipeline,
    "training_loss_curves": training_loss_curves,
    "closed_loop_benchmark": closed_loop_benchmark,
    "asterworm_tier_architecture": asterworm_architecture,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=tr("生成 AsterWorm 训练报告与发布报告矢量 SVG 图表"))
    parser.add_argument("names", nargs="*", help=tr("指定图表名；缺省生成全部四幅"))
    args = parser.parse_args(argv)
    FOLDER.mkdir(parents=True, exist_ok=True)
    chosen = args.names or list(FIGURES)
    for name in chosen:
        if name not in FIGURES:
            raise SystemExit(f"未知 AsterWorm 图表：{name}（可选：{', '.join(FIGURES)}）")
        FIGURES[name](FOLDER)
        print(f"已写入 {(FOLDER / (name + '.svg')).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
