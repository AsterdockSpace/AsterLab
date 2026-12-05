"""Multi-surface spacecraft anchor layout, convex-edge bridging and corridor verification.

Spacecraft buses present several structural faces meeting at 90° outer ridges,
with solar wings, dishes, thrusters, holders and optical apertures taking up
parts of those faces. Putting anchors on one face alone leaves the rest of the
craft out of reach; putting them too far from a ridge makes the arm's elbow cut
through the corner, while arbitrary tangents twist the wrist rolls across a
handoff.

This module provides one path for:
1. Discovering standable structural surfaces from collision parts and optional
   CAD triangle meshes (rejecting thin solar arrays and open optical cavities);
2. Synthesizing robot-scaled multi-surface (or single-surface) anchor networks
   with 80–130 mm convex-edge bridges and zero-torsion planar ``forward`` axes;
3. Auditing any scene or spacecraft asset against one or more robot models for
   starting posture, 80 mm axial docking corridors, graph connectivity and
   full route handoff planning.
"""
from __future__ import annotations

from collections import deque
import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation

from . import catalog
from .assets import ANCHOR_STAND_HEIGHT_M, _frame, load_asset, scene_from_asset
from .config import ROOT, RobotConfig
from .kinematics import Kinematics, pose_error, transform
from .planning import DOCK_STANDOFF_M, _linear_cartesian, plan_docking
from .posture import Posture, outward
from .scenarios import MAX_ANCHORS, Anchor, SceneSpec, load_scene
from .scene import CollisionChecker
from .skills.walking import navigation_route

#: Six principal spacecraft structural directions: (axis, side, key, Chinese prefix).
FACE_DIRECTIONS = (
    (1, -1, "-Y", "向阳面"),
    (2, +1, "+Z", "顶面"),
    (0, +1, "+X", "右侧面"),
    (1, +1, "+Y", "散热面"),
    (0, -1, "-X", "左侧面"),
    (2, -1, "-Z", "对地底面"),
)


@dataclass
class SurfacePatch:
    """One contiguous flat structural deck on an outer face of a spacecraft."""
    key: str
    title: str
    axis: int
    side: int
    normal: np.ndarray
    level: float
    u_axis: int
    v_axis: int
    points_uv: np.ndarray
    levels: np.ndarray

    @property
    def area_m2(self) -> float:
        return float(len(self.points_uv)) * (GRID_PITCH_M ** 2)

    @property
    def bounds_uv(self) -> tuple[np.ndarray, np.ndarray]:
        return self.points_uv.min(axis=0), self.points_uv.max(axis=0)


GRID_PITCH_M = 0.04


def _robot_entry_paths() -> dict[str, Path]:
    """Map catalogue robot IDs to JSON paths without parsing every robot file."""
    robots_dir = ROOT / "config" / "robots"
    paths: dict[str, Path] = {"default": ROOT / "config" / "robot.json"}
    if robots_dir.is_dir():
        for path in sorted(robots_dir.glob("*.json")):
            paths[path.stem] = path
    return paths


def resolve_robot_config(spec=None, *, _entries: dict[str, Path] | None = None) -> RobotConfig:
    """Resolve None, a RobotConfig, a robot catalogue ID, or a JSON file path."""
    if spec is None:
        return RobotConfig()
    if isinstance(spec, RobotConfig):
        return spec
    text = str(spec).strip()
    if not text or text == "default":
        return RobotConfig()
    entries = _robot_entry_paths() if _entries is None else _entries
    if text in entries:
        return RobotConfig(entries[text])
    candidate = Path(text)
    if not candidate.is_absolute():
        if (ROOT / candidate).is_file():
            return RobotConfig(ROOT / candidate)
        if (ROOT / "config" / "robots" / f"{text}.json").is_file():
            return RobotConfig(ROOT / "config" / "robots" / f"{text}.json")
    if candidate.is_file():
        return RobotConfig(candidate)
    valid = ", ".join(sorted(entries))
    raise ValueError(f"未知机器人型号或配置路径：{spec}（可选型号：{valid}）")


def resolve_robot_configs(specs=None) -> list[tuple[str, RobotConfig]]:
    """Resolve one or more robot specs (or 'all') into [(id, RobotConfig), ...]."""
    entries = _robot_entry_paths()
    resolved_by_path = {p.resolve(): k for k, p in entries.items()}
    if specs is None:
        return [("default", RobotConfig())]
    if isinstance(specs, RobotConfig):
        rid = resolved_by_path.get(specs.path.resolve(), specs.path.stem)
        return [(rid, specs)]
    if isinstance(specs, (str, Path)):
        raw = [item.strip() for item in str(specs).split(",") if item.strip()]
    else:
        raw = [item if isinstance(item, RobotConfig) else str(item).strip() for item in specs if isinstance(item, RobotConfig) or str(item).strip()]
    if not raw:
        return [("default", RobotConfig())]
    if raw == ["all"]:
        return [(rid, RobotConfig(path)) for rid, path in entries.items()]
    cache_by_path: dict[Path, RobotConfig] = {}
    resolved = []
    for item in raw:
        if isinstance(item, RobotConfig):
            cfg = item
        else:
            key = str(item).strip()
            known_path = entries.get(key or "default")
            if known_path is not None:
                rp = known_path.resolve()
                if rp not in cache_by_path:
                    cache_by_path[rp] = RobotConfig(known_path)
                cfg = cache_by_path[rp]
            else:
                cfg = resolve_robot_config(item, _entries=entries)
                cache_by_path.setdefault(cfg.path.resolve(), cfg)
        rid = resolved_by_path.get(cfg.path.resolve(), cfg.path.stem)
        resolved.append((rid, cfg))
    return resolved


def robot_layout_params(config: RobotConfig | None = None) -> dict:
    """Geometric layout rules scaled to the arm's kinematic reach and CAD housing."""
    config = config or RobotConfig()
    reach_m = float(np.linalg.norm(np.diff(config.points, axis=0), axis=1).sum())
    scale = float(config.raw.get("geometry_scale", 1.0))
    is_cad = config.cad_model is not None
    base_radius_m = (0.102 * scale) if is_cad else 0.085
    # In-plane spacing stays comfortably inside the arm's arch with 80 mm hover room.
    spacing_m = float(np.clip(0.44 * reach_m, 0.22, 0.48))
    min_step_m = float(np.clip(0.24 * reach_m, 0.16, 0.30))
    max_inplane_step_m = float(min(0.72, 0.68 * reach_m))
    max_cross_step_m = float(min(0.49, 0.66 * reach_m))
    room_radius_m = float(max(0.095, base_radius_m + 0.018))
    room_height_m = float(np.clip(0.42 * reach_m, 0.28, 0.44))
    # Across a 90° outer ridge, 3D step between 120 mm-tall anchors is sqrt(2)*(0.12 + inset).
    # Keep inset >= max(0.082, base_radius + 0.008) and step <= max_cross_step_m.
    low_inset = max(0.082, base_radius_m + 0.008)
    high_inset = min(0.165, max(low_inset + 0.03, max_cross_step_m / np.sqrt(2) - ANCHOR_STAND_HEIGHT_M - 0.005))
    if high_inset <= low_inset:
        insets = [round(low_inset, 4)]
    else:
        insets = [round(float(v), 4) for v in np.linspace(low_inset, high_inset, 4)]
    return {
        "reach_m": round(reach_m, 4),
        "geometry_scale": scale,
        "base_radius_m": round(base_radius_m, 4),
        "spacing_m": round(spacing_m, 4),
        "min_step_m": round(min_step_m, 4),
        "max_inplane_step_m": round(max_inplane_step_m, 4),
        "max_cross_step_m": round(max_cross_step_m, 4),
        "room_radius_m": round(room_radius_m, 4),
        "room_height_m": round(room_height_m, 4),
        "bridge_insets_m": insets,
    }


def ray_hit_triangles(tris: np.ndarray, origin, direction) -> np.ndarray | None:
    """Nearest forward intersection of a ray with an (N, 3, 3) triangle soup, or None."""
    if tris is None or not len(tris):
        return None
    orig = np.asarray(origin, dtype=float)
    d = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(d))
    if norm < 1e-12:
        return None
    d = d / norm
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    mask = np.abs(a) > 1e-8
    f = np.zeros_like(a)
    f[mask] = 1.0 / a[mask]
    s = orig - v0
    u = f * np.einsum("ij,ij->i", s, h)
    mask &= (u >= 0.0) & (u <= 1.0)
    q = np.cross(s, e1)
    v = f * (q @ d)
    mask &= (v >= 0.0) & (u + v <= 1.0)
    t = f * np.einsum("ij,ij->i", e2, q)
    mask &= t > 1e-4
    return orig + float(t[mask].min()) * d if mask.any() else None


def read_stl_triangles(path: str | Path) -> np.ndarray:
    """Read an STL file (binary or ASCII) into an (N, 3, 3) float64 triangle array using NumPy alone."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if 84 + count * 50 == len(data):
            dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            recs = np.frombuffer(data, dtype=dt, offset=84, count=count)
            return np.asarray(recs["v"], dtype=float)
    verts = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        tok = line.strip().split()
        if len(tok) == 4 and tok[0] == "vertex":
            verts.append([float(tok[1]), float(tok[2]), float(tok[3])])
    if not verts or len(verts) % 3 != 0:
        return np.zeros((0, 3, 3), dtype=float)
    return np.asarray(verts, dtype=float).reshape(-1, 3, 3)


def load_asset_triangles(folder: str | Path, asset_data: dict | None = None) -> np.ndarray | None:
    """Load static body triangles from an asset's STL meshes, if any exist."""
    folder = Path(folder)
    if asset_data is None:
        asset_data = load_asset(folder)
    meshes = asset_data.get("shape", {}).get("meshes") or []
    chunks = []
    for entry in meshes:
        stl = folder / entry["file"]
        if stl.is_file():
            tris = read_stl_triangles(stl)
            if len(tris):
                chunks.append(tris)
    return np.concatenate(chunks, axis=0) if chunks else None


def obstacle_aabb(part: dict) -> np.ndarray:
    """World AABB [xmin, ymin, zmin, xmax, ymax, zmax] of a box or cylinder obstacle."""
    pos = np.asarray(part["position"], dtype=float)
    rot = Rotation.from_euler("xyz", part.get("rotation_deg", [0, 0, 0]), degrees=True).as_matrix()
    if part["type"] == "box":
        half = np.asarray(part["size"], dtype=float)
    else:
        r, h = float(part["size"][0]), float(part["size"][1])
        half = np.array([r, r, h], dtype=float)
    ext = np.abs(rot) @ half
    return np.r_[pos - ext, pos + ext]


def parts_to_boxes(parts: list[dict]) -> np.ndarray:
    """Convert a list of obstacle dicts into an (N, 6) array of world AABBs."""
    if not parts:
        return np.zeros((0, 6), dtype=float)
    return np.asarray([obstacle_aabb(p) for p in parts], dtype=float)


def extract_keepouts(interfaces: dict | None = None, moving: dict | None = None) -> list[tuple[np.ndarray, float]]:
    """Points and lateral exclusion radii (m) around holders, slots, sockets and wing roots."""
    keepouts: list[tuple[np.ndarray, float]] = []
    interfaces = interfaces or {}
    moving = moving or {}
    for holder in interfaces.get("holders") or []:
        pose = np.asarray(holder["pose"], dtype=float)
        keepouts.append((pose[:3, 3], 0.16))
    for slot in interfaces.get("slots") or []:
        pose = np.asarray(slot["pose"], dtype=float)
        keepouts.append((pose[:3, 3], 0.17))
    for socket in interfaces.get("sockets") or []:
        pose = np.asarray(socket["pose"], dtype=float)
        keepouts.append((pose[:3, 3], 0.16))
    for obj in moving.get("objects") or []:
        if "pose" in obj:
            keepouts.append((np.asarray(obj["pose"], dtype=float)[:3, 3], 0.17))
    for wing in moving.get("wings") or []:
        hinge = wing.get("hinge")
        origin = np.asarray(hinge["origin"] if isinstance(hinge, dict) else np.asarray(hinge, dtype=float)[:3, 3], dtype=float)
        keepouts.append((origin, 0.18))
    return keepouts


def project_anchor_to_surface(
    point,
    normal,
    boxes: np.ndarray,
    tris: np.ndarray | None = None,
    *,
    ray_origin=None,
    inward=None,
    max_cavity_m: float | None = 0.085,
    footprint_m: float = 0.055,
) -> np.ndarray | None:
    """Project an anchor onto solid mesh skin (if given) and reconcile with collision boxes.

    Returns None if ``tris`` is provided and the ray misses or plunges deeper than
    ``max_cavity_m`` into an open optical barrel or structural recess.
    """
    nrm = np.asarray(normal, dtype=float)
    nrm = nrm / np.linalg.norm(nrm)
    pt = np.asarray(point, dtype=float).copy()
    axis = int(np.argmax(np.abs(nrm)))
    sign = float(np.sign(nrm[axis]))
    others = [i for i in range(3) if i != axis]
    if tris is not None and len(tris):
        orig = np.asarray(ray_origin, dtype=float) if ray_origin is not None else pt + 0.35 * nrm
        ray_dir = np.asarray(inward, dtype=float) if inward is not None else -nrm
        hit = ray_hit_triangles(tris, orig, ray_dir)
        if hit is None:
            return None
        if max_cavity_m is not None and ray_origin is None and abs(float(hit[axis] - pt[axis])) > max_cavity_m:
            return None
        pt = hit.copy()
    if len(boxes):
        over = boxes[
            (boxes[:, others[0]] <= pt[others[0]] + footprint_m)
            & (boxes[:, 3 + others[0]] >= pt[others[0]] - footprint_m)
            & (boxes[:, others[1]] <= pt[others[1]] + footprint_m)
            & (boxes[:, 3 + others[1]] >= pt[others[1]] - footprint_m)
        ]
        face_vals = over[:, 3 + axis] if sign > 0 else over[:, axis]
        near_b = over[np.abs(face_vals - pt[axis]) < 0.10]
        if len(near_b):
            pt[axis] = float(near_b[:, 3 + axis].max() if sign > 0 else near_b[:, axis].min())
    return pt


def anchors_on_single_face(
    boxes: np.ndarray,
    *,
    spacing_m: float = 0.40,
    inset_m: float = 0.12,
    room_radius_m: float = 0.10,
    room_height_m: float = 0.40,
    tris: np.ndarray | None = None,
):
    """Single-face grid of anchors on the face of the largest box with most clear stations."""
    boxes = np.asarray(boxes, dtype=float)
    vols = np.prod(np.maximum(boxes[..., 3:] - boxes[..., :3], 0.0), axis=-1)
    largest = boxes[int(np.argmax(vols))]
    best = (0, 0.0, None)
    for axis in range(3):
        for side in (1, -1):
            level = largest[3 + axis] if side > 0 else largest[axis]
            others = [i for i in range(3) if i != axis]
            spans = [(largest[i] + inset_m, largest[3 + i] - inset_m) for i in others]
            if any(high < low for low, high in spans):
                continue
            rows = [np.arange(int((high - low) // spacing_m) + 1) * spacing_m for low, high in spans]
            rows = [(low + high) / 2 - row.mean() + row for (low, high), row in zip(spans, rows)]
            found = []
            normal = np.zeros(3)
            normal[axis] = float(side)
            for j, u in enumerate(rows[0]):
                for v in (rows[1] if j % 2 == 0 else rows[1][::-1]):
                    point = np.zeros(3)
                    point[axis] = level
                    point[others[0]] = u
                    point[others[1]] = v
                    low = point.copy()
                    high = point.copy()
                    low[others] -= room_radius_m
                    high[others] += room_radius_m
                    if side > 0:
                        low[axis] += 0.005
                        high[axis] += room_height_m
                    else:
                        high[axis] -= 0.005
                        low[axis] -= room_height_m
                    if ((boxes[:, :3] < high) & (boxes[:, 3:] > low)).all(axis=1).any():
                        continue
                    if tris is not None and len(tris):
                        snapped = project_anchor_to_surface(point, normal, boxes, tris)
                        if snapped is None:
                            continue
                        point = snapped
                    found.append(point)
            area = float(np.prod([high - low for low, high in spans]))
            if (len(found), area) > best[:2]:
                forward = np.zeros(3)
                forward[others[0]] = 1.0
                best = (len(found), area, (found, normal, forward))
    if best[0] < 2:
        raise SystemExit("在最大的那块体上找不到能放两个以上锚点的空面；请手写 interfaces.json")
    return best[2]


def _structural_boxes(boxes: np.ndarray, parts: list[dict] = ()) -> np.ndarray:
    """Filter out thin solar panels, dishes and radiator fins when a thicker bus hull exists."""
    if not len(boxes):
        return boxes
    dims = boxes[:, 3:] - boxes[:, :3]
    min_dim = dims.min(axis=1)
    mid_dim = np.sort(dims, axis=1)[:, 1]
    max_dim = dims.max(axis=1)
    not_wing_sheet = ~((min_dim < 0.14) & (max_dim > 6.0 * np.maximum(min_dim, 1e-4)))
    # Exclude cylindrical hulls (not flat decks), thin sheets (< 75 mm thick or high-aspect solar wing slabs) and named wing/dish/radiator parts.
    panel_names = ("wing", "panel", "solar", "dish", "radiator", "antenna_array", "sunshade")
    not_cyl = np.ones(len(boxes), dtype=bool)
    by_name = np.ones(len(boxes), dtype=bool)
    if len(parts) == len(boxes):
        for idx, part in enumerate(parts):
            if part.get("type") == "cylinder":
                not_cyl[idx] = False
            pname = str(part.get("name", "")).lower()
            if any(tag in pname for tag in panel_names):
                by_name[idx] = False
    allowed = not_cyl & by_name
    if not allowed.any():
        return np.zeros((0, 6), dtype=float)
    thick = (min_dim >= 0.075) & (mid_dim >= 0.18) & not_wing_sheet & allowed
    if thick.any():
        return boxes[thick]
    has_cyl_hull = any(
        p.get("type") == "cylinder" and float(p["size"][0]) >= 0.20 and float(p["size"][1]) >= 0.25
        for p in parts
    )
    if has_cyl_hull:
        return np.zeros((0, 6), dtype=float)
    return boxes[allowed]


def discover_surfaces(
    boxes: np.ndarray,
    *,
    tris: np.ndarray | None = None,
    config: RobotConfig | None = None,
    parts: list[dict] = (),
    keepouts: list[tuple[np.ndarray, float]] = (),
) -> list[SurfacePatch]:
    """Scan all six principal directions for unobstructed flat structural decks."""
    boxes = np.asarray(boxes, dtype=float)
    if not len(boxes):
        return []
    params = robot_layout_params(config)
    struct_boxes = _structural_boxes(boxes, parts)
    if not len(struct_boxes):
        return []
    support_r = max(0.055, 0.78 * params["base_radius_m"])
    room_r = params["room_radius_m"]
    room_h = params["room_height_m"]
    patches: list[SurfacePatch] = []

    for axis, side, key, title in FACE_DIRECTIONS:
        u_axis, v_axis = [i for i in range(3) if i != axis]
        u_min = float(struct_boxes[:, u_axis].min()) + support_r
        u_max = float(struct_boxes[:, 3 + u_axis].max()) - support_r
        v_min = float(struct_boxes[:, v_axis].min()) + support_r
        v_max = float(struct_boxes[:, 3 + v_axis].max()) - support_r
        if u_max - u_min < 0.06 or v_max - v_min < 0.06:
            continue
        nu = max(2, int(np.ceil((u_max - u_min) / GRID_PITCH_M)) + 1)
        nv = max(2, int(np.ceil((v_max - v_min) / GRID_PITCH_M)) + 1)
        us = np.linspace(u_min, u_max, nu)
        vs = np.linspace(v_min, v_max, nv)
        normal = np.zeros(3)
        normal[axis] = float(side)
        valid_uv = []
        valid_lv = []
        offsets = ((-support_r, -support_r), (-support_r, support_r), (support_r, -support_r), (support_r, support_r))
        for u in us:
            for v in vs:
                # Outermost structural box at (u, v)
                hit_b = struct_boxes[
                    (struct_boxes[:, u_axis] <= u) & (struct_boxes[:, 3 + u_axis] >= u)
                    & (struct_boxes[:, v_axis] <= v) & (struct_boxes[:, 3 + v_axis] >= v)
                ]
                if not len(hit_b):
                    continue
                level = float(hit_b[:, 3 + axis].max() if side > 0 else hit_b[:, axis].min())
                # Support footprint must sit on structural surface at consistent height (not straddling a cliff).
                supported = True
                for du, dv in offsets:
                    nb = struct_boxes[
                        (struct_boxes[:, u_axis] <= u + du) & (struct_boxes[:, 3 + u_axis] >= u + du)
                        & (struct_boxes[:, v_axis] <= v + dv) & (struct_boxes[:, 3 + v_axis] >= v + dv)
                    ]
                    if not len(nb):
                        supported = False
                        break
                    nlv = float(nb[:, 3 + axis].max() if side > 0 else nb[:, axis].min())
                    if abs(nlv - level) > 0.03:
                        supported = False
                        break
                if not supported:
                    continue
                pt = np.zeros(3)
                pt[axis] = level
                pt[u_axis] = u
                pt[v_axis] = v
                # Overhead clearance room against ALL boxes (including wings, masts, antennas).
                low = pt.copy()
                high = pt.copy()
                low[[u_axis, v_axis]] -= room_r
                high[[u_axis, v_axis]] += room_r
                if side > 0:
                    low[axis] += 0.008
                    high[axis] += room_h
                else:
                    high[axis] -= 0.008
                    low[axis] -= room_h
                if ((boxes[:, :3] < high) & (boxes[:, 3:] > low)).all(axis=1).any():
                    continue
                # Respect keep-out zones around holders, slots, sockets, wing hinges.
                if any(
                    abs(float(kp[axis] - level)) < 0.28
                    and np.hypot(float(kp[u_axis] - u), float(kp[v_axis] - v)) < rad
                    for kp, rad in keepouts
                ):
                    continue
                valid_uv.append([float(u), float(v)])
                valid_lv.append(level)
        if len(valid_uv) < 4:
            continue
        pts_uv = np.asarray(valid_uv, dtype=float)
        lvs = np.asarray(valid_lv, dtype=float)
        # Group by dominant deck elevation (within +/- 45 mm) so recessed sub-decks don't mix with outer skin.
        rounded = np.round(lvs / 0.05) * 0.05
        vals, counts = np.unique(rounded, return_counts=True)
        # Prefer the largest structural deck rather than small protruding brackets or sensor boxes.
        max_count = int(counts.max())
        order = sorted(
            range(len(vals)),
            key=lambda k: (counts[k] >= max(16, int(0.45 * max_count)), int(counts[k]), side * float(vals[k])),
            reverse=True,
        )
        chosen_lv = vals[order[0]]
        keep = np.abs(lvs - chosen_lv) <= 0.045
        if int(keep.sum()) < 4:
            continue
        # If CAD triangles exist, filter out open optical apertures (e.g. T5 -Z Ø503 mm IR barrel).
        sub_uv = pts_uv[keep]
        sub_lv = lvs[keep]
        if tris is not None and len(tris):
            checked_uv = []
            checked_lv = []
            for (u, v), lv in zip(sub_uv, sub_lv):
                probe = np.zeros(3)
                probe[axis] = lv
                probe[u_axis] = u
                probe[v_axis] = v
                snapped = project_anchor_to_surface(probe, normal, boxes, tris, max_cavity_m=0.085)
                if snapped is not None:
                    checked_uv.append([u, v])
                    checked_lv.append(float(snapped[axis]))
            if len(checked_uv) < 4:
                continue
            sub_uv = np.asarray(checked_uv, dtype=float)
            sub_lv = np.asarray(checked_lv, dtype=float)
        patches.append(
            SurfacePatch(
                key=key,
                title=title,
                axis=axis,
                side=side,
                normal=normal,
                level=float(np.median(sub_lv)),
                u_axis=u_axis,
                v_axis=v_axis,
                points_uv=sub_uv,
                levels=sub_lv,
            )
        )
    return patches


def _nearest_patch_point(patch: SurfacePatch, target_uv: np.ndarray, max_dist: float = 0.065) -> np.ndarray | None:
    dists = np.linalg.norm(patch.points_uv - target_uv[None, :], axis=1)
    idx = int(np.argmin(dists))
    if float(dists[idx]) > max_dist:
        return None
    pt = np.zeros(3)
    pt[patch.axis] = float(patch.levels[idx])
    pt[patch.u_axis] = float(patch.points_uv[idx, 0])
    pt[patch.v_axis] = float(patch.points_uv[idx, 1])
    return pt


def _anchor_obj(aid: str, name: str, point, normal, forward) -> Anchor:
    rot = _frame(normal, forward)
    pos = np.asarray(point, dtype=float) + ANCHOR_STAND_HEIGHT_M * rot[:, 2]
    return Anchor(aid, name, transform(rot, pos), "asset")


def _make_probe_scene(anchors: list[Anchor], obstacles: list[dict], template: dict | None = None) -> SceneSpec:
    template = template or {}
    return SceneSpec(
        "layout_probe",
        "锚点校验",
        "",
        anchors,
        [0.0] * 7,
        [anchors[min(1, len(anchors) - 1)].id] if len(anchors) > 1 else [],
        anchors[0].id,
        obstacles,
        False,
        holders=list(template.get("holders") or []),
        objects=list(template.get("objects") or []),
        sockets=list(template.get("sockets") or []),
        wings=list(template.get("wings") or []),
        slots=list(template.get("slots") or []),
        inspections=list(template.get("inspections") or []),
    )


def _edge_dockable(
    kin: Kinematics,
    base_checker: CollisionChecker,
    from_anchor: Anchor,
    to_anchor: Anchor,
    support: str = "A",
    max_candidates: int = 4,
) -> tuple[bool, str]:
    """Fast check whether the arm supported on ``from_anchor`` can seat and retract 80 mm along ``to_anchor``."""
    end = "B" if support == "A" else "A"
    sup_pose = from_anchor.mate(support)
    target = to_anchor.mate(end)
    hover = target.copy()
    hover[:3, 3] += DOCK_STANDOFF_M * to_anchor.pose[:3, 2]
    checker = base_checker.with_support(support, sup_pose)
    future_checker = base_checker.with_support(end, target)
    posture = Posture(kin, support, sup_pose, kin.config.home, [outward(sup_pose, support), to_anchor.pose[:3, 2]])
    last_reason = "逆解不可达"
    tried = 0
    for cand in posture.solutions(target):
        tried += 1
        if not checker.valid(cand.q):
            last_reason = checker.check(cand.q).reason or "对接姿态干涉"
            if tried >= max_candidates:
                break
            continue
        rev, _, err, _ = _linear_cartesian(kin, checker, cand.q, target, hover, support, sup_pose)
        if rev is None:
            last_reason = err
            if tried >= max_candidates:
                break
            continue
        old_pose = kin.free_pose(cand.q, end, target)
        old_exit = old_pose.copy()
        old_exit[:3, 3] += DOCK_STANDOFF_M * from_anchor.pose[:3, 2]
        fut, _, ferr, _ = _linear_cartesian(kin, future_checker, cand.q, old_pose, old_exit, end, target)
        if fut is None:
            last_reason = "交接后旧端退出受阻：" + ferr
            if tried >= max_candidates:
                break
            continue
        return True, ""
    return False, last_reason


def _step_geometry_ok(a: Anchor, b: Anchor, max_inplane: float, max_cross: float) -> bool:
    cos_n = float(a.pose[:3, 2] @ b.pose[:3, 2])
    if cos_n < -0.2:
        return False
    delta = b.pose[:3, 3] - a.pose[:3, 3]
    dist = float(np.linalg.norm(delta))
    if dist < 0.14:
        return False
    if cos_n < 0.5:
        edge = np.cross(a.pose[:3, 2], b.pose[:3, 2])
        enorm = float(np.linalg.norm(edge))
        if dist > min(max_cross, 0.49):
            return False
        if enorm > 1e-6 and abs(float(delta @ edge) / enorm) > 0.15:
            return False
        return True
    return dist <= min(max_inplane, 0.74)


def _feasible_corner_insets(config: RobotConfig, params: dict) -> list[float]:
    """Return those bridge insets (m) that clear self-collision and joint limits on an obstacle-free 90° corner."""
    kin = Kinematics(config)
    far = _anchor_obj("far", "far", [0.0, 0.0, -50.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    free_checker = CollisionChecker(config, "A", far.mate("A"), _make_probe_scene([far], []))
    n_a = np.array([0.0, -1.0, 0.0])
    n_b = np.array([0.0, 0.0, 1.0])
    good = []
    for inset in params["bridge_insets_m"]:
        for sign in (1.0, -1.0):
            anc_a = _anchor_obj("ba", "ba", [0.0, 0.0, -inset], n_a, sign * n_b)
            anc_b = _anchor_obj("bb", "bb", [0.0, inset, 0.0], n_b, sign * n_a)
            if not _step_geometry_ok(anc_a, anc_b, params["max_inplane_step_m"], params["max_cross_step_m"]):
                continue
            ok_ab, _ = _edge_dockable(kin, free_checker, anc_a, anc_b, "A", max_candidates=5)
            if ok_ab:
                ok_ba, _ = _edge_dockable(kin, free_checker, anc_b, anc_a, "B", max_candidates=5)
                if ok_ba:
                    good.append(inset)
                    break
    return good


def _find_convex_bridges(
    pa: SurfacePatch,
    pb: SurfacePatch,
    params: dict,
    config: RobotConfig,
    shared_checker: CollisionChecker | None,
    insets: list[float] | None = None,
) -> list[tuple[dict, dict]]:
    """Find zero-torsion convex-edge bridge anchor pairs between two orthogonal structural faces."""
    if pa.axis == pb.axis:
        return []
    use_insets = params["bridge_insets_m"] if insets is None else insets
    if not use_insets:
        return []
    shared_axis = 3 - pa.axis - pb.axis
    # Coordinate of the ridge line in (pa.axis, pb.axis) is (pa.level, pb.level).
    # On pa, the coordinate along pb.axis approaches pb.level from the interior (-pb.side).
    pa_b_idx = 0 if pa.u_axis == pb.axis else 1
    pa_s_idx = 1 - pa_b_idx
    pb_a_idx = 0 if pb.u_axis == pa.axis else 1
    pb_s_idx = 1 - pb_a_idx

    # Check that both patches actually reach near the shared outer corner (within 180 mm).
    dist_pa_to_edge = float(np.min(np.abs(pa.points_uv[:, pa_b_idx] - pb.level)))
    dist_pb_to_edge = float(np.min(np.abs(pb.points_uv[:, pb_a_idx] - pa.level)))
    if dist_pa_to_edge > 0.18 or dist_pb_to_edge > 0.18:
        return []

    s_low = max(float(pa.points_uv[:, pa_s_idx].min()), float(pb.points_uv[:, pb_s_idx].min()))
    s_high = min(float(pa.points_uv[:, pa_s_idx].max()), float(pb.points_uv[:, pb_s_idx].max()))
    if s_high < s_low - 0.04:
        return []

    mid = 0.5 * (s_low + s_high)
    span = s_high - s_low
    if span >= 0.40:
        s_candidates = [mid, mid - 0.30 * span, mid + 0.30 * span, s_low + 0.08 * span, s_high - 0.08 * span]
    else:
        s_candidates = [mid, s_low + 0.2 * span, s_high - 0.2 * span]

    # Zero-torsion planar forward vectors: try (+n_b, +n_a) and (-n_b, -n_a), both sharing the ridge-tangent Y axis.
    fwd_pairs = [(pb.normal.copy(), pa.normal.copy()), (-pb.normal.copy(), -pa.normal.copy())]
    kin = Kinematics(config)
    chosen_pairs: list[tuple[dict, dict]] = []

    for s_val in s_candidates:
        if any(abs(s_val - prev_s) < 0.34 for prev_s in [p[0]["_s"] for p in chosen_pairs]):
            continue
        placed = None
        for inset in use_insets:
            uv_a = np.zeros(2)
            uv_a[pa_b_idx] = pb.level - pb.side * inset
            uv_a[pa_s_idx] = s_val
            uv_b = np.zeros(2)
            uv_b[pb_a_idx] = pa.level - pa.side * inset
            uv_b[pb_s_idx] = s_val
            pt_a = _nearest_patch_point(pa, uv_a, max_dist=0.065)
            pt_b = _nearest_patch_point(pb, uv_b, max_dist=0.065)
            if pt_a is None or pt_b is None:
                continue
            for fwd_a, fwd_b in fwd_pairs:
                anc_a = _anchor_obj("ba", "ba", pt_a, pa.normal, fwd_a)
                anc_b = _anchor_obj("bb", "bb", pt_b, pb.normal, fwd_b)
                if not _step_geometry_ok(anc_a, anc_b, params["max_inplane_step_m"], params["max_cross_step_m"]):
                    continue
                if shared_checker is not None:
                    ok_ab, _ = _edge_dockable(kin, shared_checker, anc_a, anc_b, "A", max_candidates=5)
                    if not ok_ab:
                        continue
                    ok_ba, _ = _edge_dockable(kin, shared_checker, anc_b, anc_a, "B", max_candidates=5)
                    if not ok_ba:
                        continue
                placed = (
                    {"surface_point": pt_a, "normal": pa.normal.copy(), "forward": fwd_a.copy(), "face": pa.key, "title": pa.title, "_s": s_val, "bridge": True},
                    {"surface_point": pt_b, "normal": pb.normal.copy(), "forward": fwd_b.copy(), "face": pb.key, "title": pb.title, "_s": s_val, "bridge": True},
                )
                break
            if placed is not None:
                break
        if placed is not None:
            chosen_pairs.append(placed)
            break
    return chosen_pairs


def _populate_face_interior(
    patch: SurfacePatch,
    existing: list[dict],
    interest_points: list[np.ndarray],
    params: dict,
    budget: int,
    hard_cap: int | None = None,
) -> list[dict]:
    """Add well-spaced interior anchors on ``patch`` connecting bridges and functional targets."""
    mst_cap = budget if hard_cap is None else max(budget, hard_cap)
    if mst_cap <= 0:
        return []
    spacing = params["spacing_m"]
    min_sep = max(params["min_step_m"], 0.68 * spacing)
    face_pts = [np.asarray(item["surface_point"], dtype=float) for item in existing if item["face"] == patch.key]

    # Preferred forward tangent on this face: dominant axis of the patch or existing bridge tangent.
    low_uv, high_uv = patch.bounds_uv
    span_uv = high_uv - low_uv
    dom_axis = patch.u_axis if span_uv[0] >= span_uv[1] else patch.v_axis
    default_fwd = np.zeros(3)
    default_fwd[dom_axis] = 1.0

    added: list[dict] = []

    def try_add(pt3: np.ndarray, fwd: np.ndarray | None = None, cap: int | None = None) -> bool:
        limit = budget if cap is None else cap
        if len(added) >= limit:
            return False
        if any(float(np.linalg.norm(pt3 - other)) < min_sep for other in face_pts):
            return False
        face_pts.append(pt3)
        added.append({
            "surface_point": pt3,
            "normal": patch.normal.copy(),
            "forward": (default_fwd if fwd is None else fwd).copy(),
            "face": patch.key,
            "title": patch.title,
            "bridge": False,
        })
        return True

    # 1. Connect distant bridge anchors on this face via a minimal spanning tree so all bridges on the face join one component.
    max_hop = params["max_inplane_step_m"] * 0.88
    if len(face_pts) >= 2 and len(added) < mst_cap:
        snapshot = list(face_pts)
        in_tree = {0}
        mst_edges: list[tuple[int, int]] = []
        while len(in_tree) < len(snapshot):
            best_pair = min(
                ((float(np.linalg.norm(snapshot[i] - snapshot[j])), i, j) for i in in_tree for j in range(len(snapshot)) if j not in in_tree),
                key=lambda x: x[0],
            )
            _, ui, vj = best_pair
            in_tree.add(vj)
            mst_edges.append((ui, vj))
        for i, j in mst_edges:
            delta = snapshot[j] - snapshot[i]
            dist = float(np.linalg.norm(delta))
            if dist <= max_hop:
                continue
            steps = int(np.ceil(dist / max_hop))
            fwd_ij = delta.copy()
            fwd_ij[patch.axis] = 0.0
            fnorm = float(np.linalg.norm(fwd_ij))
            fwd_ij = fwd_ij / fnorm if fnorm > 1e-6 else default_fwd
            for k in range(1, steps):
                if len(added) >= mst_cap:
                    break
                mid = snapshot[i] + (k / steps) * delta
                snapped = _nearest_patch_point(patch, np.array([mid[patch.u_axis], mid[patch.v_axis]]), max_dist=0.16)
                if snapped is not None:
                    try_add(snapped, fwd_ij, cap=mst_cap)

    # 2. Stations near holders, wings, slots, sockets, inspections close to this face.
    for target in interest_points:
        if len(added) >= budget:
            break
        if abs(float(target[patch.axis] - patch.level)) > 0.45:
            continue
        t_uv = np.array([target[patch.u_axis], target[patch.v_axis]], dtype=float)
        dists = np.linalg.norm(patch.points_uv - t_uv[None, :], axis=1)
        ring = np.flatnonzero((dists >= 0.18) & (dists <= 0.40))
        order = ring[np.argsort(np.abs(dists[ring] - 0.28))] if len(ring) else np.argsort(dists)[:6]
        for idx in order:
            cand = np.zeros(3)
            cand[patch.axis] = float(patch.levels[int(idx)])
            cand[patch.u_axis] = float(patch.points_uv[int(idx), 0])
            cand[patch.v_axis] = float(patch.points_uv[int(idx), 1])
            if try_add(cand):
                break

    # 3. Regular centered grid fill across the patch up to budget.
    u_rows = np.arange(int(max(span_uv[0], 0.0) // spacing) + 1) * spacing
    u_rows = 0.5 * (low_uv[0] + high_uv[0]) - u_rows.mean() + u_rows
    v_rows = np.arange(int(max(span_uv[1], 0.0) // spacing) + 1) * spacing
    v_rows = 0.5 * (low_uv[1] + high_uv[1]) - v_rows.mean() + v_rows
    for u in u_rows:
        for v in v_rows:
            if len(added) >= budget:
                break
            snapped = _nearest_patch_point(patch, np.array([float(u), float(v)]), max_dist=0.08)
            if snapped is not None:
                try_add(snapped)
    return added


def _cylindrical_layout(
    part: dict,
    obstacles: list[dict],
    params: dict,
    max_anchors: int,
    *,
    keepouts: list[tuple[np.ndarray, float]] = (),
    tris: np.ndarray | None = None,
) -> list[dict]:
    """Multi-row circumferential + axial layout when the primary hull is a cylinder (e.g. ir_scope, 09_cylinder)."""
    pos = np.asarray(part["position"], dtype=float)
    rot = Rotation.from_euler("xyz", part.get("rotation_deg", [0, 0, 0]), degrees=True).as_matrix()
    radius, half_len = float(part["size"][0]), float(part["size"][1])
    spacing = params["spacing_m"]
    room_r = params["room_radius_m"]
    room_h = params["room_height_m"]
    other_boxes = parts_to_boxes([p for p in obstacles if p is not part])
    end_margin = max(0.12, 1.3 * params["base_radius_m"])
    usable_half = max(0.08, half_len - end_margin)
    axial_n = max(2, min(5, int((2.0 * usable_half) // spacing) + 1))
    span_half = min(usable_half, 0.5 * (axial_n - 1) * spacing)
    zs = np.linspace(-span_half, span_half, axial_n)
    max_arc = min(0.44, 0.85 * params["max_cross_step_m"])
    dtheta = float(np.clip(max_arc / max(radius + ANCHOR_STAND_HEIGHT_M, 0.25), np.deg2rad(25), np.deg2rad(42)))
    angles = [0.0, -dtheta, dtheta, -2.0 * dtheta, 2.0 * dtheta]
    # Pick reference 'up' in cylinder local XY closest to world +Z.
    local_up = rot.T @ np.array([0.0, 0.0, 1.0])
    base_ang = float(np.arctan2(local_up[1], local_up[0])) if np.hypot(local_up[0], local_up[1]) > 1e-3 else 0.0
    fwd_world = rot[:, 2]
    sample_hs = np.linspace(0.03, room_h, 5)
    items: list[dict] = []
    for ang in angles:
        if len(items) >= max_anchors:
            break
        theta = base_ang + ang
        n_local = np.array([np.cos(theta), np.sin(theta), 0.0])
        n_world = rot @ n_local
        for z_local in zs:
            if len(items) >= max_anchors:
                break
            p_world = pos + rot @ np.array([radius * np.cos(theta), radius * np.sin(theta), float(z_local)])
            # Reject open cavities when CAD triangles are present.
            if tris is not None and len(tris):
                hit = ray_hit_triangles(tris, p_world + 0.30 * n_world, -n_world)
                if hit is None or abs(float((hit - p_world) @ n_world)) > 0.085:
                    continue
            # Check overhead clearance column above cylinder skin against all non-hull obstacle boxes.
            if len(other_boxes):
                blocked = False
                for h_step in sample_hs:
                    probe = p_world + float(h_step) * n_world
                    pad = room_r if float(h_step) < 0.10 else max(room_r + 0.12, 0.22)
                    if ((other_boxes[:, :3] < probe + pad) & (other_boxes[:, 3:] > probe - pad)).all(axis=1).any():
                        blocked = True
                        break
                if blocked:
                    continue
            # Respect keep-out zones around wing hinges, holders, slots and sockets.
            if any(float(np.linalg.norm(p_world - kp)) < rad + 0.05 for kp, rad in keepouts):
                continue
            items.append({
                "surface_point": p_world,
                "normal": n_world,
                "forward": fwd_world.copy(),
                "face": "cyl",
                "title": "柱面",
                "bridge": False,
            })
    return items


def _build_closed_tour(adj: dict[int, list[int]], start_idx: int) -> list[int]:
    """Closed walk on connected graph ``adj`` starting at ``start_idx``, visiting every node via single-edge steps, and returning to ``start_idx``."""
    visited = {start_idx}
    walk: list[int] = []

    def bfs_path(src: int, dst: int) -> list[int]:
        if src == dst:
            return []
        q = deque([(src, [])])
        seen = {src}
        while q:
            u, path = q.popleft()
            for v in adj[u]:
                if v == dst:
                    return path + [v]
                if v not in seen:
                    seen.add(v)
                    q.append((v, path + [v]))
        return []

    curr = start_idx
    total = len(adj)
    while len(visited) < total:
        # Prefer an unvisited direct neighbour; otherwise BFS to the nearest unvisited node.
        unvisited_nbrs = [v for v in adj[curr] if v not in visited]
        if unvisited_nbrs:
            nxt = unvisited_nbrs[0]
            walk.append(nxt)
            visited.add(nxt)
            curr = nxt
        else:
            q = deque([(curr, [])])
            seen = {curr}
            hop_path = []
            while q:
                u, p = q.popleft()
                if u not in visited:
                    hop_path = p
                    break
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        q.append((v, p + [v]))
            if not hop_path:
                break
            walk.extend(hop_path)
            visited.update(hop_path)
            curr = hop_path[-1]
    if curr != start_idx:
        walk.extend(bfs_path(curr, start_idx))
    elif len(adj[start_idx]):
        # Degenerate 1-node case handled upstream; ensure non-empty route when >1 node.
        pass
    return walk


def synthesize_layout(
    boxes: np.ndarray,
    *,
    tris: np.ndarray | None = None,
    config: RobotConfig | None = None,
    parts: list[dict] = (),
    scene_template: dict | None = None,
    mode: str = "multi",
    max_anchors: int = 20,
    verify_corridor: bool = True,
) -> dict:
    """Synthesize a verified anchor layout and closed-loop single-step route.

    Returns ``{"anchors": [...], "start": str, "route": [...], "surfaces": [...], "mode_used": str}``.
    """
    config = resolve_robot_config(config)
    params = robot_layout_params(config)
    max_anchors = int(np.clip(max_anchors, 2, MAX_ANCHORS))
    boxes = np.asarray(boxes, dtype=float)
    template = scene_template or {}
    obstacles = list(parts) if parts else [
        {
            "name": f"box_{i:02d}",
            "type": "box",
            "size": ((b[3:] - b[:3]) / 2).tolist(),
            "position": ((b[:3] + b[3:]) / 2).tolist(),
            "rotation_deg": [0, 0, 0],
            "visible": False,
        }
        for i, b in enumerate(boxes)
    ]
    keepouts = extract_keepouts(template, template)
    interest_pts = [kp for kp, _ in keepouts] + [
        np.asarray(ins["point"], dtype=float) for ins in (template.get("inspections") or [])
    ]

    if mode == "single":
        pts, nrm, fwd = anchors_on_single_face(
            boxes,
            spacing_m=params["spacing_m"],
            inset_m=max(0.10, params["room_radius_m"]),
            room_radius_m=params["room_radius_m"],
            room_height_m=params["room_height_m"],
            tris=tris,
        )
        pts = pts[:max_anchors]
        names = [f"a{i + 1}" for i in range(len(pts))]
        anchors_json = [
            {
                "id": aid,
                "name": aid,
                "surface_point": [round(float(v), 4) for v in p],
                "normal": [round(float(v), 4) for v in nrm],
                "forward": [round(float(v), 4) for v in fwd],
            }
            for aid, p in zip(names, pts)
        ]
        return {
            "anchors": anchors_json,
            "start": names[0],
            "route": names[1:] + names[-2::-1],
            "surfaces": ["single"],
            "mode_used": "single",
            "params": params,
        }

    patches = discover_surfaces(boxes, tris=tris, config=config, parts=obstacles, keepouts=keepouts)
    candidates: list[dict] = []
    mode_used = "multi"

    # Check if primary body is a cylinder (e.g. ir_scope, 09_cylinder) when fewer than 2 planar faces exist.
    cyl_parts = [p for p in obstacles if p.get("type") == "cylinder" and float(p["size"][0]) >= 0.20 and float(p["size"][1]) >= 0.25]
    if len(patches) < 2 and cyl_parts:
        main_cyl = max(cyl_parts, key=lambda p: np.pi * float(p["size"][0]) ** 2 * float(p["size"][1]))
        candidates = _cylindrical_layout(main_cyl, obstacles, params, max_anchors, keepouts=keepouts, tris=tris)
        mode_used = "cylindrical"
    elif len(patches) >= 1:
        # 1. Place convex-edge bridge pairs: first connect all reachable faces (spanning tree),
        #    then add up to two cycle-closing ridges so faces can be traversed without backtracking.
        shared_checker = None
        corner_insets = params["bridge_insets_m"]
        if verify_corridor and len(patches) >= 2:
            corner_insets = _feasible_corner_insets(config, params)
            if corner_insets:
                far_anchor = _anchor_obj("far", "far", [0.0, 0.0, -50.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
                shared_checker = CollisionChecker(config, "A", far_anchor.mate("A"), _make_probe_scene([far_anchor], obstacles, template))
        ridge_bridges: list[tuple[int, int, tuple[dict, dict]]] = []
        if corner_insets:
            for i in range(len(patches)):
                for j in range(i + 1, len(patches)):
                    pairs = _find_convex_bridges(patches[i], patches[j], params, config, shared_checker, corner_insets)
                    if pairs:
                        ridge_bridges.append((i, j, pairs[0]))
        parent = list(range(len(patches)))

        def find_root(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        selected_ridges: list[tuple[int, int, tuple[dict, dict]]] = []
        extra_ridges: list[tuple[int, int, tuple[dict, dict]]] = []
        for i, j, pair in ridge_bridges:
            ri, rj = find_root(i), find_root(j)
            if ri != rj:
                parent[ri] = rj
                selected_ridges.append((i, j, pair))
            else:
                extra_ridges.append((i, j, pair))
        face_deg = {k: 0 for k in range(len(patches))}
        for i, j, _ in selected_ridges:
            face_deg[i] += 1
            face_deg[j] += 1
        max_ridges = max(1, min(len(patches) + 1, (max_anchors - len(patches)) // 2 + 2))
        for i, j, pair in extra_ridges:
            if len(selected_ridges) >= max_ridges:
                break
            if face_deg[i] < 2 or face_deg[j] < 2:
                selected_ridges.append((i, j, pair))
                face_deg[i] += 1
                face_deg[j] += 1
        for _, _, (a_item, b_item) in selected_ridges:
            for item in (a_item, b_item):
                if not any(
                    item["face"] == c["face"]
                    and float(np.linalg.norm(item["surface_point"] - c["surface_point"])) < max(0.15, 0.7 * params["min_step_m"])
                    for c in candidates
                ):
                    candidates.append(item)
        # 2. Allocate remaining anchor budget across faces: prioritize bridged faces weighted by bridge count and deck area.
        remaining = max(0, max_anchors - len(candidates))
        if remaining > 0:
            bridged_keys = {c["face"] for c in candidates}
            active_patches = [p for p in patches if p.key in bridged_keys] if bridged_keys else list(patches)
            # Hub faces with >= 2 bridges go first so their MST stepping stones are never starved.
            active_patches.sort(key=lambda p: sum(1 for c in candidates if c["face"] == p.key), reverse=True)
            weights = np.array(
                [max(p.area_m2, 0.05) * max(1, sum(1 for c in candidates if c["face"] == p.key)) for p in active_patches],
                dtype=float,
            )
            shares = np.maximum(1, np.round(remaining * weights / weights.sum()).astype(int))
            for patch, quota in zip(active_patches, shares):
                rem_global = max(0, max_anchors - len(candidates))
                budget = min(int(quota), rem_global)
                candidates.extend(_populate_face_interior(patch, candidates, interest_pts, params, budget, hard_cap=rem_global))
        if len(patches) == 1:
            mode_used = "single_deck"

    if len(candidates) < 2:
        return synthesize_layout(
            boxes,
            tris=tris,
            config=config,
            parts=parts,
            scene_template=scene_template,
            mode="single",
            max_anchors=max_anchors,
            verify_corridor=verify_corridor,
        )

    candidates = candidates[:MAX_ANCHORS]
    temp_anchors = [
        _anchor_obj(f"c{i}", f"c{i}", item["surface_point"], item["normal"], item["forward"])
        for i, item in enumerate(candidates)
    ]

    # Build step graph and optionally filter individual colliding anchors / unwalkable edges.
    kin = Kinematics(config)
    probe_scene = _make_probe_scene(temp_anchors, obstacles, template)
    checker = CollisionChecker(config, "A", temp_anchors[0].mate("A"), probe_scene) if verify_corridor else None

    adj: dict[int, list[int]] = {i: [] for i in range(len(temp_anchors))}
    for i in range(len(temp_anchors)):
        for j in range(i + 1, len(temp_anchors)):
            if not _step_geometry_ok(temp_anchors[i], temp_anchors[j], params["max_inplane_step_m"], params["max_cross_step_m"]):
                continue
            if checker is not None:
                # An arm whose joints turn without end has no limit to rate its postures against, so more of the well-rated ones lie against the surface: six are tried, where four served an arm with limits.
                ok_a, _ = _edge_dockable(kin, checker, temp_anchors[i], temp_anchors[j], "A", max_candidates=6)
                if not ok_a:
                    continue
                ok_b, _ = _edge_dockable(kin, checker, temp_anchors[i], temp_anchors[j], "B", max_candidates=6)
                if not ok_b:
                    continue
            adj[i].append(j)
            adj[j].append(i)

    # Sort neighbours by 3D distance so tours prefer clean short steps.
    for i in adj:
        adj[i].sort(key=lambda j: float(np.linalg.norm(temp_anchors[j].pose[:3, 3] - temp_anchors[i].pose[:3, 3])))

    # Connected components: choose largest component (tie-breaking toward functional interest points).
    seen_nodes: set[int] = set()
    components: list[list[int]] = []
    for i in range(len(temp_anchors)):
        if i in seen_nodes:
            continue
        comp = []
        q = deque([i])
        seen_nodes.add(i)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in seen_nodes:
                    seen_nodes.add(v)
                    q.append(v)
        components.append(comp)

    best_comp = max(
        components,
        key=lambda comp: (
            len({candidates[idx]["face"] for idx in comp}) >= 2 and len(comp) >= 4,
            len(comp),
            -min(
                (
                    float(np.linalg.norm(candidates[idx]["surface_point"] - ip))
                    for idx in comp
                    for ip in (interest_pts or [np.zeros(3)])
                ),
                default=0.0,
            ),
        ),
    )
    if len(best_comp) < 2:
        return synthesize_layout(
            boxes,
            tris=tris,
            config=config,
            parts=parts,
            scene_template=scene_template,
            mode="single",
            max_anchors=max_anchors,
            verify_corridor=False,
        )

    # Trim to max_anchors while keeping connectivity via BFS tree if needed.
    if len(best_comp) > max_anchors:
        root = best_comp[0]
        kept = []
        q = deque([root])
        visited_trim = {root}
        while q and len(kept) < max_anchors:
            u = q.popleft()
            kept.append(u)
            for v in adj[u]:
                if v in best_comp and v not in visited_trim:
                    visited_trim.add(v)
                    q.append(v)
        best_comp = kept

    comp_set = set(best_comp)
    sub_adj = {u: [v for v in adj[u] if v in comp_set] for u in best_comp}

    # Pick start node: near holders/wings if present, and where default RobotConfig can also stand if possible.
    default_cfg = RobotConfig()
    default_kin = Kinematics(default_cfg)
    default_checker = CollisionChecker(default_cfg, "A", temp_anchors[best_comp[0]].mate("A"), probe_scene)

    def start_score(u: int):
        firsts = sub_adj[u]
        default_ok = False
        if firsts:
            v = firsts[0]
            raised = temp_anchors[v].mate("B").copy()
            raised[:3, 3] += ANCHOR_STAND_HEIGHT_M * temp_anchors[v].pose[:3, 2]
            c_def = default_checker.with_support("A", temp_anchors[u].mate("A"))
            default_ok = default_kin.solve(raised, default_cfg.home, "A", temp_anchors[u].mate("A"), valid=c_def.valid, max_attempts=6).success
        near_interest = (
            min(float(np.linalg.norm(candidates[u]["surface_point"] - ip)) for ip in interest_pts)
            if interest_pts
            else 0.0
        )
        # Prefer starting on an interior face anchor with default-robot compatibility near holders/wings.
        return (default_ok, not candidates[u].get("bridge", False), -near_interest)

    start_orig = max(best_comp, key=start_score)
    tour_orig = _build_closed_tour(sub_adj, start_orig)

    # Order anchor IDs starting with a1 = start_orig, then first-appearance order along tour.
    ordered_orig = [start_orig]
    for node in tour_orig:
        if node not in ordered_orig:
            ordered_orig.append(node)
    for node in best_comp:
        if node not in ordered_orig:
            ordered_orig.append(node)

    remap = {orig: f"a{idx + 1}" for idx, orig in enumerate(ordered_orig)}
    face_counts: dict[str, int] = {}
    anchors_out = []
    for orig in ordered_orig:
        aid = remap[orig]
        item = candidates[orig]
        title = item["title"]
        face_counts[title] = face_counts.get(title, 0) + 1
        anchors_out.append({
            "id": aid,
            "name": f"{title} {face_counts[title]}",
            "surface_point": [round(float(v), 4) for v in item["surface_point"]],
            "normal": [round(float(v), 4) for v in item["normal"]],
            "forward": [round(float(v), 4) for v in item["forward"]],
        })

    route_ids = [remap[node] for node in tour_orig]
    surfaces_used = sorted({candidates[orig]["face"] for orig in ordered_orig})
    return {
        "anchors": anchors_out,
        "start": remap[start_orig],
        "route": route_ids,
        "surfaces": surfaces_used,
        "mode_used": mode_used if len(surfaces_used) > 1 else ("cylindrical" if mode_used == "cylindrical" else "single_deck"),
        "params": params,
    }


#: Hand-placed anchors are turned every way together up to this many combinations; past it, one at a time.
TURNS_TRIED = 20000


def place_layout(
    wanted: list[dict],
    *,
    tris: np.ndarray,
    config: RobotConfig | list | None = None,
    parts: list[dict] = (),
    scene_template: dict | None = None,
) -> dict:
    """A layout of anchors where a person has pointed, checked as one laid out by ``synthesize_layout`` is.

    Each of ``wanted`` says about where an anchor is to be (``near``, m) and which way the surface there faces (``normal``); it may give a
    ``name`` and the ``forward`` of the anchor, the way it is turned about its own axis. Each is brought down onto the surface of the model
    along its normal. Where no ``forward`` is given the anchor is turned the way that lets the robot step between most of them: tried are the
    four ways along the surface, up and down it and to either side (on a level surface, along its X and Y). Between which of them the robot can
    step is found by the docking check the automatic layout uses; ``config`` may be several robots, and a step is one every one of them can take.
    The route is a closed walk over all of them from the first. Returns what ``synthesize_layout`` returns, for the first robot; a place that
    cannot be an anchor, or anchors the robots cannot walk between, are refused with the reason.
    """
    configs = [resolve_robot_config(one) for one in config] if isinstance(config, (list, tuple)) else [resolve_robot_config(config)]
    params = robot_layout_params(configs[0])
    template = scene_template or {}
    obstacles = list(parts)
    if not 2 <= len(wanted) <= MAX_ANCHORS:
        raise ValueError(f"指定的锚点须为 2 到 {MAX_ANCHORS} 处")
    points, normals, names, given = [], [], [], []
    for index, item in enumerate(wanted):
        label = str(item.get("name") or f"指定 {index + 1}")
        try:
            near, normal = np.asarray(item["near"], dtype=float), np.asarray(item["normal"], dtype=float)
            if near.shape != (3,) or normal.shape != (3,) or not np.isfinite(near).all() or not np.linalg.norm(normal) > 1e-9:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"锚点“{label}”须给出 near（三个坐标，米）和 normal（表面朝向）") from None
        normal = normal / np.linalg.norm(normal)
        hit = ray_hit_triangles(tris, near + 0.35 * normal, -normal)
        if hit is None or float(np.linalg.norm(hit - near)) > 0.35:
            raise ValueError(f"锚点“{label}”所指之处沿其朝向 350 mm 内没有模型表面")
        points.append(hit)
        normals.append(normal)
        names.append(label)
        given.append(item.get("forward"))

    def across(i, way):
        way = np.asarray(way, dtype=float) - float(np.asarray(way, dtype=float) @ normals[i]) * normals[i]
        return way / np.linalg.norm(way) if np.linalg.norm(way) > 1e-6 else None

    turns = []
    for i in range(len(points)):
        if given[i] is not None:
            told = across(i, given[i])
            if told is None:
                raise ValueError(f"锚点“{names[i]}”的 forward 须与表面朝向不平行")
            turns.append([told])
            continue
        up = across(i, [0.0, 0.0, 1.0] if abs(normals[i][2]) < 0.9 else [0.0, 1.0, 0.0])
        side = np.cross(normals[i], up)
        turns.append([up, side, -up, -side])
    anchor = lambda i, k: _anchor_obj(f"a{i + 1}", names[i], points[i], normals[i], turns[i][k])
    first = [anchor(i, 0) for i in range(len(points))]
    probe = _make_probe_scene(first, obstacles, template)
    robots = [(Kinematics(one), CollisionChecker(one, "A", first[0].mate("A"), probe), str(one.raw.get("name", one.path.stem))) for one in configs]
    reach = min(robot_layout_params(one)["reach_m"] for one in configs)
    # For each two anchors near enough, which ways of turning the two let the robot step from one to the other, either end leading.
    works: dict[tuple[int, int], set[tuple[int, int]]] = {}
    why: dict[tuple[int, int], str] = {}
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            apart = float(np.linalg.norm(first[i].pose[:3, 3] - first[j].pose[:3, 3]))
            if apart > 0.8 * reach:
                why[i, j] = f"相距 {apart * 1000:.0f} mm，超出一步可及"
                continue
            if apart < 0.14:
                why[i, j] = f"相距 {apart * 1000:.0f} mm，过近"
                continue
            works[i, j] = set()
            for a in range(len(turns[i])):
                for b in range(len(turns[j])):
                    here, there, ok, reason = anchor(i, a), anchor(j, b), True, ""
                    for kin, checker, label in robots:
                        for end in "AB":
                            if ok:
                                ok, reason = _edge_dockable(kin, checker, here, there, end, max_candidates=6)
                                reason = f"{label}：{reason}" if not ok and len(robots) > 1 else reason
                    if ok:
                        works[i, j].add((a, b))
                    else:
                        why.setdefault((i, j), reason)

    def steps(chosen):
        return [(i, j) for (i, j), pairs in works.items() if (chosen[i], chosen[j]) in pairs]

    def judged(chosen):
        linked = steps(chosen)
        reached, queue = {0}, deque([0])
        while queue:
            here = queue.popleft()
            for i, j in linked:
                for there in ((j,) if i == here else (i,) if j == here else ()):
                    if there not in reached:
                        reached.add(there)
                        queue.append(there)
        return (len(reached), len(linked))

    if int(np.prod([len(t) for t in turns])) <= TURNS_TRIED:
        chosen = max(itertools.product(*[range(len(t)) for t in turns]), key=judged)
    else:
        chosen = [0] * len(points)
        while True:
            before = judged(chosen)
            for i in range(len(points)):
                chosen[i] = max(range(len(turns[i])), key=lambda k: judged(chosen[:i] + [k] + chosen[i + 1:]))
            if judged(chosen) == before:
                break
    chosen = list(chosen)
    linked = steps(chosen)
    reached = judged(chosen)[0]
    if reached < len(points):
        adj_try = {i: [j for a, b in linked for j in ((b,) if a == i else (a,) if b == i else ())] for i in range(len(points))}
        seen, queue = {0}, deque([0])
        while queue:
            for nxt in adj_try[queue.popleft()]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        cut_off = [i for i in range(len(points)) if i not in seen]
        told = "；".join(f"{names[min(i, j)]} 与 {names[max(i, j)]}：{why.get((min(i, j), max(i, j)), '不可达')}" for i in cut_off for j in sorted(seen))
        raise ValueError(f"指定的锚点之间走不通，{'、'.join(names[i] for i in cut_off)} 自 {names[0]} 到不了（{told}）")
    placed = [anchor(i, chosen[i]) for i in range(len(points))]
    adj: dict[int, list[int]] = {i: [] for i in range(len(points))}
    for i, j in linked:
        adj[i].append(j)
        adj[j].append(i)
    for i in adj:
        adj[i].sort(key=lambda j: float(np.linalg.norm(placed[j].pose[:3, 3] - placed[i].pose[:3, 3])))
    tour = _build_closed_tour(adj, 0)
    return {
        "anchors": [
            {"id": placed[i].id, "name": names[i], "surface_point": [round(float(v), 4) for v in points[i]],
             "normal": [round(float(v), 4) for v in normals[i]], "forward": [round(float(v), 4) for v in turns[i][chosen[i]]]}
            for i in range(len(points))
        ],
        "start": placed[0].id,
        "route": [placed[node].id for node in tour],
        "surfaces": sorted({_surface_bucket(normal) for normal in normals}),
        "mode_used": "placed",
        "params": params,
        "steps": sorted(f"{placed[i].id}-{placed[j].id}" for i, j in linked),
    }


def _surface_bucket(normal: np.ndarray) -> str:
    n = np.asarray(normal, dtype=float)
    idx = int(np.argmax(np.abs(n)))
    if abs(float(n[idx])) >= 0.92:
        sign = "+" if n[idx] > 0 else "-"
        return f"{sign}{'XYZ'[idx]}"
    return "curved"


def _audit_single_robot_worker(task: tuple) -> dict:
    """Audit standing posture, 80 mm docking corridors, and route plans for a single robot config."""
    rid, cfg, base_scene, asset_obj, check_plans, max_plan_legs, prestood_scene = task
    stand_ok = True
    stand_error = ""
    base_checker: CollisionChecker | None = None
    try:
        if prestood_scene is not None:
            stood = prestood_scene.clone()
        elif asset_obj is not None:
            stood = scene_from_asset(asset_obj, config=cfg)
        else:
            stood = catalog.stand_if_needed(base_scene.clone(), cfg)
        base_checker = CollisionChecker(cfg, "A", stood.anchor(stood.start_anchor).mate("A"), stood)
        chk0 = base_checker.check(np.deg2rad(stood.initial_q_deg))
        if not chk0.valid:
            stand_ok = False
            stand_error = chk0.reason
    except Exception as exc:
        stand_ok = False
        stand_error = str(exc)
        stood = base_scene.clone()
        base_checker = CollisionChecker(cfg, "A", stood.anchor(stood.start_anchor).mate("A"), stood)

    kin = Kinematics(cfg)

    # Check every surveyed anchor has at least one neighbour from which it can be docked along its 80 mm corridor.
    corridor_failures = []
    for anc in stood.anchors:
        if not anc.surveyed:
            continue
        nbrs = [
            other for other in stood.anchors
            if other.id != anc.id and other.surveyed and _step_geometry_ok(other, anc, 0.74, 0.49)
        ]
        if not nbrs:
            corridor_failures.append({"anchor": anc.id, "reason": "无几何步距内的相邻锚点"})
            continue
        reasons = []
        ok_any = False
        for other in nbrs:
            for sup in ("A", "B"):
                ok_s, r_s = _edge_dockable(kin, base_checker, other, anc, sup, max_candidates=10)
                if ok_s:
                    ok_any = True
                    break
                reasons.append(f"{other.id}({sup})→{anc.id}: {r_s}")
            if ok_any:
                break
        if not ok_any:
            corridor_failures.append({"anchor": anc.id, "reason": reasons[0] if reasons else "80mm 通道不可达"})

    plan_legs = []
    plans_ok = True
    if check_plans and stand_ok and stood.route:
        q_curr = np.deg2rad(stood.initial_q_deg)
        support = "A"
        sup_id = stood.start_anchor
        legs_to_run = stood.route[:max_plan_legs] if max_plan_legs else stood.route
        for leg_idx, next_id in enumerate(legs_to_run):
            if next_id == sup_id:
                continue
            station = stood.anchor(next_id)
            if not station.surveyed:
                plan_legs.append({"leg": leg_idx + 1, "from": sup_id, "to": next_id, "support": support, "success": True, "skipped": "unsurveyed"})
                break
            sup_pose = stood.anchor(sup_id).mate(support)
            res = plan_docking(cfg, q_curr, station, support, sup_pose, scene=stood)
            plan_legs.append({
                "leg": leg_idx + 1,
                "from": sup_id,
                "to": next_id,
                "support": support,
                "success": bool(res.success),
                "method": res.method,
                "elapsed_s": round(float(res.elapsed_s), 3),
                "message": res.message,
            })
            if not res.success:
                plans_ok = False
                break
            q_curr = res.trajectory.points[-1].copy()
            support = "B" if support == "A" else "A"
            sup_id = next_id

    robot_ok = stand_ok and not corridor_failures and (plans_ok if check_plans else True)
    return {
        "robot": rid,
        "name": cfg.raw.get("name", rid),
        "reach_m": robot_layout_params(cfg)["reach_m"],
        "passed": robot_ok,
        "stand_ok": stand_ok,
        "stand_error": stand_error,
        "corridor_ok_count": sum(1 for a in stood.anchors if a.surveyed) - len(corridor_failures),
        "corridor_failures": corridor_failures,
        "route_legs_checked": len(plan_legs),
        "route_legs_passed": sum(1 for row in plan_legs if row["success"]),
        "route_plans": plan_legs,
    }


def audit_anchor_layout(
    target: str | Path | SceneSpec,
    *,
    configs=None,
    check_plans: bool = True,
    max_plan_legs: int | None = None,
    workers: int = 1,
) -> dict:
    """Audit anchor surface coverage, 80 mm docking corridors, graph connectivity and route handoffs."""
    resolved_configs = resolve_robot_configs(configs)
    asset_obj = None
    first_prestood: SceneSpec | None = None
    if isinstance(target, SceneSpec):
        base_scene = target.clone()
        source_label = target.id
    else:
        target_path = Path(target)
        source_label = str(target_path)
        if target_path.is_dir() or target_path.name == "manifest.json":
            folder = target_path.parent if target_path.is_file() else target_path
            asset_obj = load_asset(folder)
            first_cfg = resolved_configs[0][1]
            try:
                base_scene = scene_from_asset(asset_obj, config=first_cfg)
                first_prestood = base_scene
            except Exception:
                try:
                    base_scene = scene_from_asset(asset_obj)
                except Exception:
                    anchors_raw = [
                        _anchor_obj(a["id"], a.get("name", a["id"]), a["surface_point"], a["normal"], a.get("forward"))
                        for a in asset_obj["interfaces"]["anchors"]
                    ]
                    base_scene = _make_probe_scene(anchors_raw, list(asset_obj["shape"].get("parts") or []))
                    base_scene.id = asset_obj["id"]
                    base_scene.name = asset_obj["name"]
                    base_scene.start_anchor = asset_obj["interfaces"]["start"]
                    base_scene.route = list(asset_obj["interfaces"].get("route", []))
        else:
            base_scene = load_scene(target_path)

    surface_hist: dict[str, list[str]] = {}
    for anc in base_scene.anchors:
        bucket = _surface_bucket(anc.pose[:3, 2])
        surface_hist.setdefault(bucket, []).append(anc.id)

    # Navigation graph connectivity (robot-independent geometric walkability rules).
    unreachable = []
    for anc in base_scene.anchors:
        if anc.id == base_scene.start_anchor or not anc.surveyed:
            continue
        try:
            navigation_route(base_scene, base_scene.start_anchor, anc.id)
        except Exception as exc:
            unreachable.append({"anchor": anc.id, "reason": str(exc)})

    invalid_route_steps = []
    chain = [base_scene.start_anchor, *base_scene.route]
    for prev_id, next_id in zip(chain[:-1], chain[1:]):
        if prev_id == next_id:
            continue
        a_prev = base_scene.anchor(prev_id)
        a_next = base_scene.anchor(next_id)
        if not _step_geometry_ok(a_prev, a_next, 0.74, 0.49):
            dist = float(np.linalg.norm(a_next.pose[:3, 3] - a_prev.pose[:3, 3]))
            cos_n = float(a_prev.pose[:3, 2] @ a_next.pose[:3, 2])
            invalid_route_steps.append({
                "from": prev_id,
                "to": next_id,
                "distance_m": round(dist, 4),
                "cos_normal": round(cos_n, 4),
            })

    tasks = [
        (
            rid,
            cfg,
            base_scene,
            asset_obj,
            check_plans,
            max_plan_legs,
            first_prestood if idx == 0 else None,
        )
        for idx, (rid, cfg) in enumerate(resolved_configs)
    ]
    num_workers = max(1, int(workers))
    if len(tasks) > 1 and num_workers > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(num_workers, len(tasks)), mp_context=mp_ctx) as pool:
            robot_reports = list(pool.map(_audit_single_robot_worker, tasks))
    else:
        robot_reports = [_audit_single_robot_worker(t) for t in tasks]

    overall = (not unreachable) and (not invalid_route_steps) and all(r["passed"] for r in robot_reports)
    return {
        "target": source_label,
        "scene_id": base_scene.id,
        "scene_name": base_scene.name,
        "passed": overall,
        "anchor_count": len(base_scene.anchors),
        "surface_count": len(surface_hist),
        "surfaces": {k: len(v) for k, v in sorted(surface_hist.items())},
        "anchors_by_surface": surface_hist,
        "start": base_scene.start_anchor,
        "route_length": len(base_scene.route),
        "unreachable_anchors": unreachable,
        "invalid_route_steps": invalid_route_steps,
        "robots": robot_reports,
    }


def apply_layout_to_asset(
    asset_folder: str | Path,
    *,
    config=None,
    mode: str = "multi",
    max_anchors: int = 20,
    out_folder: str | Path | None = None,
    verify_corridor: bool = True,
) -> dict:
    """Synthesize and write ``interfaces.json`` for an existing spacecraft asset, preserving non-anchor interfaces."""
    import shutil

    src = Path(asset_folder)
    src = src.parent if src.is_file() else src
    cfg = resolve_robot_config(config)
    asset = load_asset(src)
    parts = list(asset["shape"].get("parts") or [])
    boxes = parts_to_boxes(parts)
    tris = load_asset_triangles(src, asset)
    template = {
        "holders": asset["interfaces"].get("holders", []),
        "slots": asset["interfaces"].get("slots", []),
        "sockets": asset["interfaces"].get("sockets", []),
        "inspections": asset["interfaces"].get("inspections", []),
        "objects": asset["moving"].get("objects", []),
        "wings": [
            {
                **w,
                "hinge": transform(_frame(w["hinge"]["axis"], w["hinge"]["stowed"]), w["hinge"]["origin"]).tolist()
                if isinstance(w.get("hinge"), dict)
                else w["hinge"],
            }
            for w in asset["moving"].get("wings", [])
        ],
    }
    synthesized = synthesize_layout(
        boxes,
        tris=tris,
        config=cfg,
        parts=parts,
        scene_template=template,
        mode=mode,
        max_anchors=max_anchors,
        verify_corridor=verify_corridor,
    )
    dst = Path(out_folder) if out_folder is not None else src
    if dst.resolve() != src.resolve():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    iface_path = dst / manifest["files"]["interfaces"]
    interfaces = json.loads(iface_path.read_text(encoding="utf-8"))
    robot_name = cfg.raw.get("name", cfg.path.stem)
    interfaces["status"] = "placeholder"
    interfaces["source"] = (
        f"自动布设（针对 {robot_name}，臂展 {synthesized['params']['reach_m']*1000:.0f} mm）："
        f"覆盖 {len(synthesized['surfaces'])} 个结构方向（{', '.join(synthesized['surfaces'])}）共 {len(synthesized['anchors'])} 个锚点，"
        "外折棱按零扭转桥接并经碰撞与 80 mm 对接通道校核；真实安装孔位待工程图纸确认"
    )
    interfaces["anchors"] = synthesized["anchors"]
    interfaces["start"] = synthesized["start"]
    interfaces["route"] = synthesized["route"]
    iface_path.write_text(json.dumps(interfaces, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    reloaded = load_asset(dst)
    stood = scene_from_asset(reloaded, config=cfg)
    return {
        "asset": str(dst),
        "robot": cfg.path.stem,
        "mode_used": synthesized["mode_used"],
        "surfaces": synthesized["surfaces"],
        "anchors": len(synthesized["anchors"]),
        "start": synthesized["start"],
        "route_length": len(synthesized["route"]),
        "stand_ok": bool(stood.initial_q_deg),
    }


def apply_layout_to_scene(
    scene_path: str | Path,
    *,
    config=None,
    mode: str = "multi",
    max_anchors: int = 20,
    out_path: str | Path | None = None,
    verify_corridor: bool = True,
) -> dict:
    """Synthesize and write multi-surface anchors and closed-loop route on a declarative ``wormlab.scene/1`` JSON."""
    src = Path(scene_path)
    cfg = resolve_robot_config(config)
    scene = load_scene(src)
    if not scene.obstacles:
        raise ValueError(f"场景 {scene.id} 无结构障碍物体，无法从几何体自动提取多表面锚点")
    boxes = parts_to_boxes(scene.obstacles)
    template = {
        "holders": scene.holders,
        "slots": scene.slots,
        "sockets": scene.sockets,
        "inspections": scene.inspections,
        "objects": scene.objects,
        "wings": scene.wings,
    }
    synthesized = synthesize_layout(
        boxes,
        config=cfg,
        parts=scene.obstacles,
        scene_template=template,
        mode=mode,
        max_anchors=max_anchors,
        verify_corridor=verify_corridor,
    )
    new_anchors = [
        _anchor_obj(item["id"], item["name"], item["surface_point"], item["normal"], item["forward"])
        for item in synthesized["anchors"]
    ]
    data = scene.to_dict()
    data["anchors"] = [a.to_dict() for a in new_anchors]
    data["start_anchor"] = synthesized["start"]
    data["route"] = synthesized["route"]
    updated = catalog.stand(SceneSpec.from_dict(data), cfg)
    dst = Path(out_path) if out_path is not None else src
    dst.parent.mkdir(parents=True, exist_ok=True)
    updated.save(dst)
    return {
        "scene": str(dst),
        "robot": cfg.path.stem,
        "mode_used": synthesized["mode_used"],
        "surfaces": synthesized["surfaces"],
        "anchors": len(synthesized["anchors"]),
        "start": synthesized["start"],
        "route_length": len(synthesized["route"]),
        "stand_ok": True,
    }
