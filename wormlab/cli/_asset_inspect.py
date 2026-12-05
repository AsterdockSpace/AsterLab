"""Offscreen visual and physical inspection of any scene or spacecraft asset.

    ./.venv/bin/python tools/inspect_asset.py assets/imported/t5_envelope --robot worm_2_0_077
    ./.venv/bin/python tools/inspect_asset.py assets/satellites/geo_box --environment orbit --sun 200 15 --out outputs/inspect/geo_box

Renders the scene through ``wormlab.rendering.View`` into an eight-panel
contact sheet (default overview, six principal spacecraft orientations
-Y/+Z/+X/+Y/-X/-Z, and the active end first-person camera), saves ``overview.png``
and ``eye_A.png`` / ``eye_B.png``, checks penetration and clearance at the
starting posture, and writes ``report.json`` with provenance, surface anchor
distribution and available task offers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from . import ROOT

from wormlab import catalog
from wormlab.anchor_layout import _surface_bucket, resolve_robot_config
from wormlab.controller import Controller
from wormlab.rendering import View
from wormlab.report_font import caption_font
from wormlab.scenarios import SceneSpec, load_scene
from wormlab.scene import CollisionChecker
from wormlab.templates import offers
from ..i18n import tr

#: Six principal camera angles around lookat: (label, azimuth_deg, elevation_deg).
SIX_VIEWS = (
    ("-Y 向阳面", 90.0, 0.0),
    ("+Z 顶面", 90.0, -82.0),
    ("+X 右侧面", 0.0, 0.0),
    ("+Y 背阳/散热面", 270.0, 0.0),
    ("-X 左侧面", 180.0, 0.0),
    ("-Z 对地/底面", 90.0, 82.0),
)


def inspect_target(
    target: str | Path,
    *,
    robot: str = "default",
    environment: str | None = None,
    sun: tuple[float, float] | None = None,
    out_dir: str | Path | None = None,
    width: int = 960,
    height: int = 640,
) -> dict:
    cfg = resolve_robot_config(robot)
    raw_scene = load_scene(target, config=cfg)
    if environment or sun:
        # Looked at in another place than its own, or with the light from another side: put into the scene's data, as the window does it.
        from wormlab import environment as places

        place = places.load(environment) if environment else places.of(raw_scene)
        data = raw_scene.to_dict()
        data["environment"] = place["id"]
        data["lighting"] = places.light(place, *(sun or (None, None)))
        raw_scene = SceneSpec.from_dict(data)

    stood = catalog.stand_if_needed(raw_scene, cfg)
    out = Path(out_dir) if out_dir is not None else ROOT / "outputs" / "inspect" / f"{stood.id}_{cfg.path.stem}"
    out.mkdir(parents=True, exist_ok=True)

    c = Controller(config=cfg, scene=stood)
    checker = CollisionChecker(cfg, c.support, c.anchor, c.scene)
    start_check = checker.check(c.backend.q)
    penetration = c.physics.penetration()

    view = View(c.physics, width, height)
    font = caption_font(18)
    tile_w, tile_h = 480, 320
    panels: list[tuple[str, Image.Image]] = []
    try:
        overview_rgb = view.render()
        Image.fromarray(overview_rgb).save(out / "overview.png")
        panels.append((f"默认总览 | {cfg.raw.get('name', cfg.path.stem)}", Image.fromarray(overview_rgb).resize((tile_w, tile_h))))

        default_az = float(view.camera.azimuth)
        default_el = float(view.camera.elevation)
        for label, az, el in SIX_VIEWS:
            view.camera.azimuth = az
            view.camera.elevation = el
            rgb = view.render()
            panels.append((label, Image.fromarray(rgb).resize((tile_w, tile_h))))
        view.camera.azimuth = default_az
        view.camera.elevation = default_el

        eye_a = view.render_first_person("A")
        eye_b = view.render_first_person("B")
        Image.fromarray(eye_a).save(out / "eye_A.png")
        Image.fromarray(eye_b).save(out / "eye_B.png")
        free_eye = eye_b if c.free_end == "B" else eye_a
        panels.append((f"{c.free_end} 端第一视角（{view.eye_status.get(c.free_end, {}).get('clear', True) and '无遮挡' or '遮挡'}）", Image.fromarray(free_eye).resize((tile_w, tile_h))))
    finally:
        view.close()

    sheet = Image.new("RGB", (tile_w * 4, (tile_h + 34) * 2), (14, 22, 30))
    draw = ImageDraw.Draw(sheet)
    for idx, (caption, img) in enumerate(panels):
        col, row = idx % 4, idx // 4
        x0, y0 = col * tile_w, row * (tile_h + 34)
        sheet.paste(img, (x0, y0 + 34))
        draw.rectangle((x0, y0, x0 + tile_w, y0 + 34), fill=(20, 32, 42))
        draw.text((x0 + 10, y0 + 6), caption, font=font, fill=(220, 236, 242))
    sheet_path = out / "contact_sheet.png"
    sheet.save(sheet_path)

    surfaces: dict[str, list[str]] = {}
    for anc in c.scene.anchors:
        surfaces.setdefault(_surface_bucket(anc.pose[:3, 2]), []).append(anc.id)

    task_offers = [item["title"] for item in offers(c.scene, c.tools, c.object_held, None, c.anchor_ids[c.support])]
    report = {
        "target": str(target),
        "scene_id": c.scene.id,
        "scene_name": c.scene.name,
        "robot": cfg.path.stem,
        "robot_name": cfg.raw.get("name", cfg.path.stem),
        "floating_base": bool(c.environment["floating_base"]),
        "penetration": penetration,
        "start_clearance_valid": bool(start_check.valid),
        "start_clearance_reason": start_check.reason,
        "anchor_count": len(c.scene.anchors),
        "surfaces": {k: len(v) for k, v in sorted(surfaces.items())},
        "anchors_by_surface": surfaces,
        "obstacles": len(c.scene.obstacles),
        "meshes": len(c.scene.meshes),
        "holders": [h["id"] for h in c.scene.holders],
        "wings": [w["id"] for w in c.scene.wings],
        "objects": [o["id"] for o in c.scene.objects],
        "sockets": [s["id"] for s in c.scene.sockets],
        "inspections": [ins["id"] for ins in c.scene.inspections],
        "provenance": (c.scene.host or {}).get("provenance"),
        "task_offers": task_offers,
        "eye_status": {end: view.eye_status.get(end, {}) for end in ("A", "B")},
        "outputs": {
            "overview": str((out / "overview.png").relative_to(ROOT) if out.is_relative_to(ROOT) else out / "overview.png"),
            "contact_sheet": str(sheet_path.relative_to(ROOT) if out.is_relative_to(ROOT) else sheet_path),
            "eye_A": str((out / "eye_A.png").relative_to(ROOT) if out.is_relative_to(ROOT) else out / "eye_A.png"),
            "eye_B": str((out / "eye_B.png").relative_to(ROOT) if out.is_relative_to(ROOT) else out / "eye_B.png"),
        },
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", help=tr("场景 JSON 文件，或航天器资产文件夹 / manifest.json"))
    parser.add_argument("--robot", default="default", help=tr("机器人型号 ID 或配置路径（默认 default）"))
    parser.add_argument("--environment", default=None, help=tr("换到这个环境里看（ground、orbit、moon），不给时用场景自己的环境"))
    parser.add_argument("--sun", nargs=2, type=float, default=None, metavar=(tr("方位角"), tr("高度角")), help=tr("光照来向：方位角与高度角，度"))
    parser.add_argument("--out", default=None, help=tr("输出目录，默认 outputs/inspect/<scene>_<robot>"))
    args = parser.parse_args()
    report = inspect_target(args.target, robot=args.robot, environment=args.environment, sun=tuple(args.sun) if args.sun else None, out_dir=args.out)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["start_clearance_valid"] and not report["penetration"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
