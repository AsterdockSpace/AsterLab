"""Make the places a scene can be in: the laboratory floor, orbit, the Moon.

    ./.venv/bin/python tools/build_environments.py

Each place is written under ``assets/environments/<id>/`` (see ``wormlab/environment.py``): what it says of itself, and its
pictures. The skies of the laboratory and of the Moon and the Moon's ground are drawn here from a few numbers and a seed; they
are stand-ins, and say so. Orbit keeps the sky that ``tools/build_orbit_sky.py`` bakes from NASA's pictures of the Earth.

To change a place, change this file and run it again.
"""
from __future__ import annotations

import json

import numpy as np
from PIL import Image

from wormlab.environment import FOLDER, GROUND_PX, SCHEMA, SKY_FACE_PX, SKY_FACES

def rays(face, rows):
    """Which way each point of some rows of a face of the sky looks, in the scene's frame: +Z up."""
    across = np.linspace(-1 + 1 / SKY_FACE_PX, 1 - 1 / SKY_FACE_PX, SKY_FACE_PX, dtype=np.float32)
    u, v = np.meshgrid(across, across[rows])
    looks, right, down = (np.asarray(SKY_FACES[face][key], dtype=np.float32) for key in ("looks", "right", "down"))
    ray = looks + u[..., None] * right + v[..., None] * down
    return ray / np.linalg.norm(ray, axis=-1, keepdims=True)


def sky(colour, out):
    """Paint a sky by a rule that gives the colour, 0 to 1, of each direction, and save it."""
    atlas = Image.new("RGB", (SKY_FACE_PX, SKY_FACE_PX * 6))
    for face in range(6):
        for row in range(0, SKY_FACE_PX, 256):
            shown = np.clip(colour(rays(face, slice(row, row + 256))), 0., 1.)
            atlas.paste(Image.fromarray(np.uint8(shown * 255 + .5)), (0, SKY_FACE_PX * face + row))
    atlas.save(out, optimize=True)


def laboratory(ray):
    """A hall with no walls to speak of: dim grey overhead, a little lighter towards the level, and the floor's dark below it."""
    up = ray[..., 2:3]
    above = np.array([.035, .042, .050]) + (np.array([.105, .122, .140]) - np.array([.035, .042, .050])) * (1 - np.clip(up, 0., 1.)) ** 3
    below = np.array([.060, .072, .082]) * (1 - .5 * np.clip(-up, 0., 1.))
    return np.where(up >= 0, above, below)


def stars(seed=7, count=5200):
    """A sky of stars: where each is, and how bright. Stand-ins scattered evenly, not the stars there are."""
    rng = np.random.default_rng(seed)
    where = rng.normal(size=(count, 3))
    where /= np.linalg.norm(where, axis=1, keepdims=True)
    bright = np.clip(rng.pareto(2.2, count) * .22 + .12, 0., 1.)
    tint = 1 + rng.normal(0., .06, (count, 3))
    return where.astype(np.float32), (bright[:, None] * tint).astype(np.float32)


def lunar(ray, where, bright):
    """The sky from the Moon: black, with stars, down to the level; below it the grey of the ground, which the ground itself covers."""
    shown = np.zeros(ray.shape, dtype=np.float32)
    flat = ray.reshape(-1, 3)
    # Each star lights the few points of the sky nearest to it.
    reach = np.cos(np.deg2rad(.05))
    low, high = flat.min(axis=0) - .002, flat.max(axis=0) + .002
    near = np.flatnonzero(((where >= low) & (where <= high)).all(axis=1))
    out = shown.reshape(-1, 3)
    for index in near:
        close = flat @ where[index]
        lit = close > reach
        out[lit] = np.maximum(out[lit], bright[index] * np.clip((close[lit] - reach) / (1 - reach), 0., 1.)[:, None] ** .6)
    return np.where(ray[..., 2:3] >= 0, shown, np.array([.19, .19, .185]) * (1 - .4 * np.clip(-ray[..., 2:3], 0., 1.)))


def regolith(seed=11):
    """The Moon's ground as a picture that repeats: grey dust, mottled at several scales, with small craters. A stand-in drawn from a seed."""
    rng = np.random.default_rng(seed)
    height = np.zeros((GROUND_PX, GROUND_PX), dtype=np.float32)
    for cells, weight in ((4, .5), (8, .28), (16, .16), (32, .1), (64, .07), (128, .05)):
        # Noise that meets itself at the edges, so that the picture can be laid side by side without a seam.
        knots = rng.normal(size=(cells, cells)).astype(np.float32)
        at = np.arange(GROUND_PX) * cells / GROUND_PX
        low, part = at.astype(int) % cells, at - np.floor(at)
        part = part * part * (3 - 2 * part)
        rows = knots[low][:, low] * (1 - part)[None, :] + knots[low][:, (low + 1) % cells] * part[None, :]
        below = knots[(low + 1) % cells][:, low] * (1 - part)[None, :] + knots[(low + 1) % cells][:, (low + 1) % cells] * part[None, :]
        height += weight * (rows * (1 - part)[:, None] + below * part[:, None])
    y, x = np.mgrid[0:GROUND_PX, 0:GROUND_PX].astype(np.float32)
    for _ in range(70):
        cx, cy, radius = rng.uniform(0, GROUND_PX), rng.uniform(0, GROUND_PX), rng.uniform(3, 20)
        dx, dy = (x - cx + GROUND_PX / 2) % GROUND_PX - GROUND_PX / 2, (y - cy + GROUND_PX / 2) % GROUND_PX - GROUND_PX / 2
        far = np.hypot(dx, dy) / radius
        # A bowl, darker inside, with a lighter rim.
        height += np.where(far < 1, -.5 * (1 - far ** 2), 0) + .32 * np.exp(-((far - 1.05) / .16) ** 2)
    grey = np.clip(.30 + .075 * height, .12, .52)
    return np.uint8(np.stack([grey, grey * .99, grey * .965], axis=-1) * 255 + .5)


#: What each place says of itself. The pictures are made beside it.
PLACES = {
    "ground": {"name": "地面实验室", "about": "地面实验室：正常重力，基座固定，顶部照明", "status": "placeholder",
               "source": "天空盒为本工具按灰度渐变绘制的占位画面，地面为实验室方格地板；重力取标准值 9.81 m/s²；灯光取 0.3.5 版起沿用的顶灯与头灯设置",
               "gravity_m_s2": 9.81, "floating_base": False, "sky": {"file": "sky.png"}, "ground": {"terrain": True, "repeat": 10., "reflectance": .05, "haze": [.105, .122, .140]},
               "light": {"parallel": False, "headlight": .75, "ambient": .35, "lamp": .7, "azimuth_deg": 326.30993, "elevation_deg": 70.17297, "elevation_range_deg": [5., 90.]}},
    "orbit": {"name": "在轨", "about": "近地轨道：微重力，航天器自由漂浮，太阳平行光", "status": "placeholder",
              "source": "天空盒为 tools/build_orbit_sky.py 由 NASA 地球影像烘焙的 assets/orbit_skybox.png；没有地面；太阳光强与环境光为占位值，画面里的太阳和地球位置固定，不随光照角度移动",
              "gravity_m_s2": 0., "floating_base": True, "sky": {"file": "../../orbit_skybox.png"}, "ground": {"terrain": False, "repeat": 10., "reflectance": .05, "haze": [0., 0., 0.]},
              "light": {"parallel": True, "headlight": .30, "ambient": .10, "lamp": 1.0, "azimuth_deg": 105., "elevation_deg": 35., "elevation_range_deg": [-90., 90.]}},
    "moon": {"name": "月面", "about": "月球表面：六分之一重力，基座固定，太阳平行光", "status": "placeholder",
             "source": "重力取月面 1.62 m/s²；天空盒的星点与月壤贴图为本工具按随机种子绘制的占位画面，不是实测星图和月面影像；太阳光强、环境光与默认高度角为占位值",
             "gravity_m_s2": 1.62, "floating_base": False, "sky": {"file": "sky.png"}, "ground": {"file": "ground.png", "terrain": True, "repeat": 6., "reflectance": 0., "haze": [.012, .012, .012]},
             "light": {"parallel": True, "headlight": .18, "ambient": .07, "lamp": 1.0, "azimuth_deg": 120., "elevation_deg": 30., "elevation_range_deg": [0., 90.]}},
}


def build_all(out=None, only=None):
    """Write every place, or those named. Returns where each was written."""
    out, written = FOLDER if out is None else out, {}
    where, bright = stars()
    for ident, told in PLACES.items():
        if only and ident not in only:
            continue
        folder = out / ident
        folder.mkdir(parents=True, exist_ok=True)
        if ident == "ground":
            sky(laboratory, folder / "sky.png")
        elif ident == "moon":
            sky(lambda ray: lunar(ray, where, bright), folder / "sky.png")
            Image.fromarray(regolith()).save(folder / "ground.png", optimize=True)
        (folder / "environment.json").write_text(json.dumps({"schema": SCHEMA, "id": ident, **told, "generator": "tools/build_environments.py"}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written[ident] = str(folder)
        print(f"已写入环境 {ident}：{folder}", flush=True)
    return written


if __name__ == "__main__":
    build_all()
