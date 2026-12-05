"""Where the robot is: on the ground in a laboratory, in orbit, on the Moon.

A place is a whole set of things that go together and used to be set one by
one: the sky that is seen behind everything, the ground underfoot or the lack
of one, how the light falls, how hard gravity pulls, and whether what the
robot stands on floats free. Each place is an asset of its own under
``assets/environments/<id>/``: ``environment.json`` (``wormlab.environment/1``)
and the pictures it names. A scene says which place it is in by the place's id;
one that does not say is on the ground, or in orbit if it is a spacecraft.

In every place the light can come from any side. Where it comes from is two
angles: the azimuth of the sun, or of the lamp, round the scene's +Z from its
+X towards its +Y, and its elevation above the scene's XY plane. They are
turned here into the lighting a scene carries (``scenarios.check_lighting``),
so a light chosen this way reaches the simulation, the recordings and the tag
detector's glare as any other lighting does: through the scene's data.

The orbital backdrop keeps the sun and the Earth it was painted with
(``SUN_DIRECTION``, ``EARTH_CENTER``): a backdrop is a picture, and the light
on the scene is set apart from it.
"""
from __future__ import annotations

from functools import lru_cache
import json

import numpy as np

from .config import ROOT

SCHEMA = "wormlab.environment/1"
FOLDER = ROOT / "assets" / "environments"
#: The side of one face of a sky, and of the ground's picture, px. Every place has the same, so that one can be put in another's stead while a scene runs.
SKY_FACE_PX, GROUND_PX = 4096, 512
#: The place of a scene that names none: by whether it is a spacecraft.
UNBOUND = {False: "ground", True: "orbit"}
#: The faces of a sky in the order its picture has them, one under another: which way the middle of each looks, and which way its picture runs to the right and
#: downwards, in the scene frame (+Z up). The point a fraction ``u`` to the right of the middle and ``v`` below it, each from -1 to 1, looks along
#: ``looks + u * right + v * down``.
SKY_FACES = (
    {"looks": (1, 0, 0), "right": (0, 1, 0), "down": (0, 0, -1)},
    {"looks": (-1, 0, 0), "right": (0, -1, 0), "down": (0, 0, -1)},
    {"looks": (0, 0, 1), "right": (1, 0, 0), "down": (0, -1, 0)},
    {"looks": (0, 0, -1), "right": (1, 0, 0), "down": (0, 1, 0)},
    {"looks": (0, -1, 0), "right": (1, 0, 0), "down": (0, 0, -1)},
    {"looks": (0, 1, 0), "right": (-1, 0, 0), "down": (0, 0, -1)},
)

EARTH_CENTER = np.array([-.4, .4, -.82], dtype=float)
EARTH_CENTER *= 1.22 / np.linalg.norm(EARTH_CENTER)
earth_direction = EARTH_CENTER / np.linalg.norm(EARTH_CENTER)
upper = np.array([0., 0., 1.]) - earth_direction[2] * earth_direction
upper /= np.linalg.norm(upper)
side = np.cross(earth_direction, upper)
# Lift the visible disk clear of the densest tangent atmosphere. This direction
# belongs to the backdrop only; workbench illumination uses its stable rig.
angle = np.arcsin(1 / np.linalg.norm(EARTH_CENTER)) + np.deg2rad(.75)
SUN_DIRECTION = earth_direction * np.cos(angle) + (upper * np.cos(.65) + side * np.sin(.65)) * np.sin(angle)
SUN_RADIUS_RAD = np.deg2rad(.266)


def listed():
    """The places there are, by id, in the order they are offered."""
    found = [folder.name for folder in sorted(FOLDER.glob("*")) if (folder / "environment.json").is_file()]
    return sorted(found, key=lambda name: (["ground", "orbit", "moon"].index(name) if name in ("ground", "orbit", "moon") else 99, name))


@lru_cache(maxsize=None)
def load(ident):
    """A place, checked: what its ``environment.json`` says, with the files it names found."""
    folder = FOLDER / str(ident)
    try:
        told = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    except OSError:
        raise ValueError(f"没有这个环境：{ident}（可选：{'、'.join(listed())}）") from None
    if told.get("schema") != SCHEMA or told.get("id") != folder.name:
        raise ValueError(f"环境 {ident} 的 environment.json 须写明 schema 为 {SCHEMA}，id 与文件夹同名")
    if told.get("status") not in ("placeholder", "measured") or not isinstance(told.get("source"), str) or not told["source"]:
        raise ValueError(f"环境 {ident} 须写明 status（placeholder 或 measured）和 source")
    gravity = told.get("gravity_m_s2")
    if not isinstance(gravity, (int, float)) or isinstance(gravity, bool) or not np.isfinite(gravity) or gravity < 0 or not isinstance(told.get("floating_base"), bool):
        raise ValueError(f"环境 {ident} 须给出非负的 gravity_m_s2 和 floating_base")
    sky, ground, light = told.get("sky") or {}, told.get("ground") or {}, told.get("light") or {}
    files = {"sky": (folder / sky.get("file", "")).resolve(), "ground": (folder / ground["file"]).resolve() if ground.get("file") else None}
    if not files["sky"].is_file() or (files["ground"] is not None and not files["ground"].is_file()):
        raise ValueError(f"环境 {ident} 缺少它所指的贴图文件；用 tools/build_environments.py 重新生成")
    for key in ("headlight", "ambient", "lamp", "azimuth_deg", "elevation_deg"):
        if not isinstance(light.get(key), (int, float)) or isinstance(light.get(key), bool):
            raise ValueError(f"环境 {ident} 的 light 须给出 {key}")
    if not isinstance(light.get("parallel"), bool) or not -90 <= light["elevation_deg"] <= 90:
        raise ValueError(f"环境 {ident} 的 light 须给出 parallel，太阳高度角在 -90 到 90 度之间")
    return {"id": folder.name, "name": str(told.get("name") or folder.name), "about": str(told.get("about") or ""), "status": told["status"], "source": told["source"],
            "gravity_m_s2": float(gravity), "floating_base": bool(told["floating_base"]), "files": files,
            # ``haze`` is the colour the ground fades into far off, where it meets the sky.
            "ground": {"terrain": bool(ground.get("terrain", False)), "repeat": float(ground.get("repeat", 10.)), "reflectance": float(ground.get("reflectance", .05)),
                       "haze": [float(value) for value in ground.get("haze", (0., 0., 0.))]},
            "light": {key: (bool(light[key]) if key == "parallel" else float(light[key])) for key in ("parallel", "headlight", "ambient", "lamp", "azimuth_deg", "elevation_deg")},
            "elevation_range_deg": [float(value) for value in light.get("elevation_range_deg", (-90., 90.))]}


def of(scene):
    """The place a scene is in: the one it names, or the one a scene of its kind is in when it names none."""
    return load(scene.environment or UNBOUND[bool(scene.host)])


def physics(place, host_mass_kg):
    """What a place makes of the world the controller steps: how hard gravity pulls and whether the host floats, with the host as heavy as it is."""
    weightless = place["gravity_m_s2"] == 0
    # A controller keeps the pull to go back to when it is told the robot is weightless: a place without any leaves that at the Earth's.
    return {"gravity_m_s2": 9.81 if weightless else place["gravity_m_s2"], "microgravity": weightless, "floating_base": place["floating_base"], "host_mass_kg": float(host_mass_kg)}


def direction(azimuth_deg, elevation_deg):
    """The way light travels when it comes from an azimuth and an elevation: a unit vector in the scene frame."""
    azimuth, elevation = np.deg2rad(float(azimuth_deg)), np.deg2rad(float(elevation_deg))
    return -np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])


def angles(travelling):
    """The azimuth and elevation light comes from, degrees, given the way it travels: the reverse of ``direction``."""
    towards = -np.asarray(travelling, dtype=float)
    towards = towards / np.linalg.norm(towards)
    return float(np.rad2deg(np.arctan2(towards[1], towards[0])) % 360.), float(np.rad2deg(np.arcsin(np.clip(towards[2], -1., 1.))))


def light(place, azimuth_deg=None, elevation_deg=None):
    """The lighting of a place with its light at an azimuth and an elevation, its own where none is given: what a scene carries as ``lighting``."""
    told = place["light"]
    low, high = place["elevation_range_deg"]
    azimuth = told["azimuth_deg"] if azimuth_deg is None else float(azimuth_deg)
    elevation = told["elevation_deg"] if elevation_deg is None else float(elevation_deg)
    if not np.isfinite(azimuth) or not np.isfinite(elevation) or not low - 1e-9 <= elevation <= high + 1e-9:
        raise ValueError(f"{place['name']}的光照高度角须在 {low:g} 到 {high:g} 度之间")
    return {"headlight": told["headlight"], "ambient": told["ambient"], "lamp": told["lamp"], "parallel": told["parallel"],
            "direction": [round(float(value), 6) for value in direction(azimuth % 360., elevation)]}


def sky_pixels(place):
    """The sky of a place as the simulation keeps it: six faces one under another, RGB."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    pixels = np.asarray(Image.open(place["files"]["sky"]).convert("RGB"))
    if pixels.shape != (6 * SKY_FACE_PX, SKY_FACE_PX, 3):
        raise ValueError(f"环境 {place['id']} 的天空盒须为 {SKY_FACE_PX} × {6 * SKY_FACE_PX} 像素")
    return pixels


def ground_pixels(place):
    """The picture laid on the ground of a place, RGB: its own, or the laboratory's chequered floor where it has none."""
    from PIL import Image

    if place["files"]["ground"] is None:
        return chequered()
    pixels = np.asarray(Image.open(place["files"]["ground"]).convert("RGB"))
    if pixels.shape != (GROUND_PX, GROUND_PX, 3):
        raise ValueError(f"环境 {place['id']} 的地面贴图须为 {GROUND_PX} × {GROUND_PX} 像素")
    return pixels


#: The two greys of the laboratory floor.
CHEQUER = ((.13, .16, .18), (.16, .19, .21))


def chequered():
    """The laboratory floor: four squares of two greys, as the simulation's own chequer has them."""
    half = GROUND_PX // 2
    first, second = (np.round(np.asarray(colour) * 255).astype(np.uint8) for colour in CHEQUER)
    pixels = np.empty((GROUND_PX, GROUND_PX, 3), dtype=np.uint8)
    pixels[:half, :half], pixels[half:, half:] = first, first
    pixels[:half, half:], pixels[half:, :half] = second, second
    return pixels
