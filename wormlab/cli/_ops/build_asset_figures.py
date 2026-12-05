"""Render each placeholder spacecraft, with the robot standing on it, into docs/images/2.0接口规范.

    ./.venv/bin/python tools/build_asset_figures.py
"""
from __future__ import annotations

import argparse

from wormlab.cli import ROOT

OUT = ROOT / "docs" / "images" / "2.0接口规范"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "Render assets")
    parser.parse_args(argv)

    from PIL import Image
    from wormlab.assets import asset_folders
    from wormlab.controller import Controller
    from wormlab.rendering import View
    from wormlab.scenarios import load_scene

    OUT.mkdir(parents=True, exist_ok=True)
    for folder in (folder for folder in asset_folders() if folder.parent.name == "satellites"):
        scene = load_scene(folder)
        c = Controller(scene=scene)
        view = View(c.physics, 960, 600)
        try:
            camera = scene.camera
            view.camera.lookat[:] = camera["lookat"]
            view.camera.distance = camera["distance"]
            view.camera.azimuth = camera["azimuth"]
            view.camera.elevation = camera["elevation"]
            Image.fromarray(view.render()).save(OUT / f"asset_{folder.name}.jpg", quality=86)
        finally:
            view.close()
        print("已写入", OUT / f"asset_{folder.name}.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
