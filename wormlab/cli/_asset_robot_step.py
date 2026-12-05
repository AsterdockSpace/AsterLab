"""Build convex-hull collision STLs, multi-material analytical-normal visual MSHs, and articulated lock-gear MSHs from frozen STEP models."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from . import ROOT
from ..i18n import tr

ROBOT_STEP_SOURCE_ENV = "WORMLAB_ROBOT_STEP_SOURCE"
DEFAULT_SOURCE: Path | None = None
LOGO_SOURCE = ROOT / "assets" / "asterdock_logo_dark_transparent.png"
OUT_DIR = ROOT / "assets" / "robot_step"
SHELL_RGB_U8 = (199, 204, 214)

FROZEN_SHA256 = "3c3f45e35fd7a9f6df2e1eff069c50641556a2facdd0d19c518eadaf196ebeb7"
EXPECTED_STEP_SHA256 = {
    "step_connector": ("18接头.STEP", "2c1f93fbeed173528b607a72d97ebca023e022ccd808695617e2d5806e15ced7"),
    "step_big": ("27大关节.STEP", "05db12b9c1ac14e495d3b2265cb67858903cda4dbe08445848bae57cfe2031f5"),
    "step_rod": ("36大关节带杆.STEP", "5d18760153b6b1484b186eafdfab26522dc3fae5eb73a94d9ce3c3ef00552dc5"),
    "step_passive": ("4小关节被动.STEP", "e9bb5d64c0fe3d1e646c78b9df63e19060f53aa6b7474d575483f6925fd27381"),
    "step_active": ("5小关节主动.STEP", "0860cd6e180ca0ec0783926e56c8b2ba4122ee4992f77e624679405ec4b0bd75"),
    "step_anchor_base": ("举牌子基座.STEP", "f35dc6075fe88b438e5cb46359fd0dde20e62824d97d3781c3a310d20a8eb991"),
}

SEGMENT_USAGE = {
    "step_connector": [1, 8],
    "step_big": [2, 7],
    "step_rod": [3, 6],
    "step_passive": [4],
    "step_active": [5],
    "step_anchor_base": [],
}

# Exact shaft centers in 18接头.STEP assembly mm (all 3 shafts rotate about +Y in STEP mm):
# Stage 1: 电机齿轮 (Z1=33, m=1.0) -> 二级传动齿 upper (Z2u=33, m=1.0), center distance = 33.00 mm, ratio = -1.0
# Stage 2: 二级传动齿 lower (Z2l=18, m=1.0) -> 旋转筒齿轮卡扣 internal ring (Z3=140, m=1.0), center distance = 61.00 mm, ratio = +9/70
CONNECTOR_SHAFTS_MM = {
    "motor": [-246.31522540867743, 28.558, -133.06155965941892],
    "idler": [-213.34949135780337, 23.858, -131.22035562992096],
    "ring": [-257.94466925898113, 5.0, -89.59981087891974],
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_glb_parts(glb_path: Path):
    """Extract (part_index, part_name, rgb_255, vertices_mm, normals, faces) in STEP assembly mm."""
    raw = glb_path.read_bytes()
    j_len, _ = struct.unpack_from("<2I", raw, 12)
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    bin_buf = raw[20 + j_len + 8 :]

    def read_acc(idx: int) -> np.ndarray:
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        ctype = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        stride = bv.get("byteStride", 0)
        itemsize = np.dtype(ctype).itemsize * ncomp
        if stride and stride != itemsize:
            return np.ndarray(
                (count, ncomp),
                dtype=ctype,
                buffer=bin_buf,
                offset=offset,
                strides=(stride, np.dtype(ctype).itemsize),
            ).copy()
        return np.frombuffer(bin_buf, dtype=ctype, count=count * ncomp, offset=offset).reshape(count, ncomp).copy()

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    materials = gltf.get("materials", [])

    def node_mat(node: dict) -> np.ndarray:
        if "matrix" in node:
            return np.array(node["matrix"], dtype=float).reshape(4, 4).T
        mat = np.eye(4)
        if "scale" in node:
            mat[:3, :3] = np.diag(node["scale"])
        if "rotation" in node:
            mat[:3, :3] = Rotation.from_quat(node["rotation"]).as_matrix() @ mat[:3, :3]
        if "translation" in node:
            mat[:3, 3] = node["translation"]
        return mat

    parts = []

    def walk(n_idx: int, parent_t: np.ndarray) -> None:
        node = nodes[n_idx]
        t_mat = parent_t @ node_mat(node)
        if "mesh" in node:
            mesh_idx = int(node["mesh"])
            mesh = meshes[mesh_idx]
            raw_name = mesh.get("name", f"mesh_{mesh_idx}")
            try:
                name = raw_name.encode("latin1").decode("gbk")
            except Exception:
                name = raw_name
            rot = t_mat[:3, :3]
            rot_norm = np.linalg.inv(rot).T
            for prim in mesh["primitives"]:
                pos = read_acc(prim["attributes"]["POSITION"])
                nrm = read_acc(prim["attributes"]["NORMAL"])
                idx = read_acc(prim["indices"]).reshape(-1, 3)
                pos_mm = (pos @ rot.T + t_mat[:3, 3]) * 1000.0
                nrm_w = nrm @ rot_norm.T
                nrm_w /= np.maximum(np.linalg.norm(nrm_w, axis=1, keepdims=True), 1e-12)
                rgb = None
                if "material" in prim and prim["material"] < len(materials):
                    bcf = materials[prim["material"]].get("pbrMetallicRoughness", {}).get("baseColorFactor")
                    if bcf is not None:
                        rgb = tuple(int(round(x * 255)) for x in bcf[:3])
                parts.append((mesh_idx, name, rgb, pos_mm, nrm_w, idx))
        for ch in node.get("children", []):
            walk(ch, t_mat)

    for root_n in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        walk(root_n, np.eye(4))
    return parts


def strip_hidden_flange_pilots(base_name: str, mesh_idx: int, v: np.ndarray, n: np.ndarray, f: np.ndarray):
    """Cull internal rabbet/pilot bosses of bolted flanges and caps that sit inside thin housing walls."""
    tri_c = v[f].mean(axis=1)
    keep = None
    # Top cover (盖子): housing ends at y = +71.41 mm; keep external cap y >= 71.25 mm
    if (base_name == "step_big" and mesh_idx == 3) or (base_name == "step_rod" and mesh_idx == 2) or (base_name in ("step_passive", "step_active") and mesh_idx == 1):
        keep = tri_c[:, 1] >= 71.25
    # Bottom flange (主动/被动法兰 at y = -68.59..-73.59): housing starts at y = -68.59 mm; keep external ring y <= -68.75 mm
    elif (base_name == "step_big" and mesh_idx == 2) or (base_name == "step_rod" and mesh_idx == 1) or (base_name == "step_passive" and mesh_idx == 3) or (base_name == "step_active" and mesh_idx == 4):
        keep = tri_c[:, 1] <= -68.75
    # Side flange on elbow housing (x = 48.48..53.48): housing ends at x = 48.48 mm; keep external ring x >= 48.65 mm
    elif (base_name == "step_big" and mesh_idx == 1) or (base_name in ("step_passive", "step_active") and mesh_idx == 2):
        keep = tri_c[:, 0] >= 48.65
    # Rod end flange (x = 298.48..303.48): rod ends at x = 298.48 mm; keep external ring x >= 298.65 mm
    elif base_name == "step_rod" and mesh_idx == 5:
        keep = tri_c[:, 0] >= 298.65
    if keep is None or keep.all():
        return v, n, f
    if not keep.any():
        return None
    f_kept = f[keep]
    used = np.unique(f_kept)
    remap = np.zeros(len(v), dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return v[used], n[used], remap[f_kept]


def inset_recessed_flange_rim(base_name: str, mesh_idx: int, v: np.ndarray) -> np.ndarray:
    """Inset the 50.46 mm pilot rim of recessed active flanges/covers by 0.6 mm so coaxial 50.50 mm cups never z-fight."""
    # Recessed active flanges & end-caps sleeve inside 50.50 mm housings/cups around a joint axis:
    # - 27大关节: mesh_idx 2 (主动法兰, y in [-73.6,-68.5]), 3 (盖子, y in [71.4,74.5]), axis parallel to Y at (x=-21.515, z=0)
    # - 36大关节带杆: mesh_idx 1 (主动法兰), 2 (盖子) around Y at (x=-21.515, z=0); mesh_idx 5 (小主动法兰, x in [298.4,303.5]) around X at (y=1.413, z=0)
    # - 4小关节被动: mesh_idx 1 (盖子), 3 (小被动法兰_下, y in [-73.6,-68.5]) around Y at (x=-21.515, z=0)
    # - 5小关节主动: mesh_idx 1 (盖子), 4 (小主动法兰, y in [-73.6,-68.5]) around Y at (x=-21.515, z=0)
    y_axis_parts = {
        "step_big": (2, 3),
        "step_rod": (1, 2),
        "step_passive": (1, 3),
        "step_active": (1, 4),
    }
    out = v.copy()
    if mesh_idx in y_axis_parts.get(base_name, ()):
        cx, cz = -21.51529, 0.0
        dx = out[:, 0] - cx
        dz = out[:, 2] - cz
        r = np.hypot(dx, dz)
        rim = r > 49.2
        if rim.any():
            scale = (r[rim] - 0.65) / r[rim]
            out[rim, 0] = cx + dx[rim] * scale
            out[rim, 2] = cz + dz[rim] * scale
    elif base_name == "step_rod" and mesh_idx == 5:
        cy, cz = 1.41262, 0.0
        dy = out[:, 1] - cy
        dz = out[:, 2] - cz
        r = np.hypot(dy, dz)
        rim = r > 49.2
        if rim.any():
            scale = (r[rim] - 0.65) / r[rim]
            out[rim, 1] = cy + dy[rim] * scale
            out[rim, 2] = cz + dz[rim] * scale
    return out


def filter_enclosed_motor_faces(base_name: str, mesh_idx: int, rgb: tuple[int, int, int] | None, v: np.ndarray, n: np.ndarray, f: np.ndarray):
    """Remove motor stator/rotor triangles completely sealed inside thin-walled arm tubes to prevent through-wall bleed."""
    if rgb == (87, 96, 114) and base_name in ("step_big", "step_rod", "step_active"):
        # Dark frameless motor stators (RI7080_1 at r=40 mm, RI6070 at r=35 mm) are 100% enclosed inside opaque housings/tubes.
        return None
    if rgb == (152, 164, 220) and base_name in ("step_rod", "step_active"):
        # Keep only the protruding joint-neck collar outside the housing (x > 298.0 mm on rod, y < -68.2 mm on active).
        tri_c = v[f].mean(axis=1)
        keep = (tri_c[:, 0] > 298.0) if base_name == "step_rod" else (tri_c[:, 1] < -68.2)
        if not keep.any():
            return None
        f_kept = f[keep]
        used = np.unique(f_kept)
        remap = np.zeros(len(v), dtype=np.int32)
        remap[used] = np.arange(len(used), dtype=np.int32)
        return v[used], n[used], remap[f_kept]
    return v, n, f


def filter_motor_can_interior(v: np.ndarray, n: np.ndarray, f: np.ndarray, cx: float, cz: float):
    """Strip hidden interior stator/coil faces inside the 3505 motor housing to prevent thin-wall z-fighting."""
    tri_v = v[f]
    tri_c = tri_v.mean(axis=1)
    r_c = np.hypot(tri_c[:, 0] - cx, tri_c[:, 2] - cz)
    # Outer motor can is r=22.5 mm, bottom face y=-8.74 mm, top face y=24.06 mm.
    # Keep outer cylindrical wall (r >= 21.8), bottom cap (y <= -8.2), and top mount face (y >= 23.4).
    keep = (r_c >= 21.8) | (tri_c[:, 1] <= -8.2) | (tri_c[:, 1] >= 23.4)
    if keep.all() or not keep.any():
        return v, n, f
    f_kept = f[keep]
    used = np.unique(f_kept)
    remap = np.zeros(len(v), dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return v[used], n[used], remap[f_kept]


def classify_arm_material(base_name: str, mesh_idx: int, part_name: str, rgb: tuple[int, int, int] | None) -> str:
    if base_name == "step_anchor_base":
        return "base"
    if rgb is not None:
        r, g, b = rgb
        if r > 220 and g < 160 and b < 60:
            return "accent"
        if max(r, g, b) < 140:
            return "dark"
        if b > r + 35:
            return "alloy"
    # Separate bolted metallic joint flanges, end-caps, and motor cans into brushed silver-titanium ('alloy')
    # while keeping main tubes and elbow housings in luminous aerospace white ('shell').
    if base_name == "step_connector":
        if mesh_idx in (3, 4, 6):  # 电机安装座, 3505电机, F6704
            return "alloy"
        return "shell"
    if any(k in part_name for k in ("法兰", "盖子", "6070")) or ("·¨" in part_name):
        return "alloy"
    return "shell"


def strip_rod_outer_tube(v: np.ndarray, n: np.ndarray, f: np.ndarray):
    """Remove the coarse outer R=40 mm spanning tube wall on step_rod so step_rod_logo replaces it with zero z-fighting."""
    tri_v = v[f]
    span = tri_v[:, :, 0].max(axis=1) - tri_v[:, :, 0].min(axis=1)
    r_mean = np.hypot(tri_v[:, :, 1] - 1.4126186, tri_v[:, :, 2]).mean(axis=1)
    keep = ~((span > 100.0) & (r_mean > 39.0))
    if keep.all():
        return v, n, f
    if not keep.any():
        return None
    f_kept = f[keep]
    used = np.unique(f_kept)
    remap = np.zeros(len(v), dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return v[used], n[used], remap[f_kept]


def write_mujoco_msh(
    path: Path,
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    uv_chunks: list[np.ndarray] | None = None,
) -> tuple[int, int]:
    verts_list, norms_list, faces_list = [], [], []
    v_offset = 0
    for v, n, f in chunks:
        verts_list.append(np.asarray(v, dtype=np.float32))
        norms_list.append(np.asarray(n, dtype=np.float32))
        faces_list.append(np.asarray(f, dtype=np.int32) + v_offset)
        v_offset += len(v)
    verts = np.vstack(verts_list).astype("<f4", copy=False)
    norms = np.vstack(norms_list).astype("<f4", copy=False)
    faces = np.vstack(faces_list).astype("<i4", copy=False)
    if uv_chunks is not None:
        uvs = np.vstack([np.asarray(u, dtype=np.float32) for u in uv_chunks]).astype("<f4", copy=False)
        header = struct.pack("<4i", len(verts), len(norms), len(uvs), len(faces))
        path.write_bytes(header + verts.tobytes() + norms.tobytes() + uvs.tobytes() + faces.tobytes())
    else:
        header = struct.pack("<4i", len(verts), len(norms), 0, len(faces))
        path.write_bytes(header + verts.tobytes() + norms.tobytes() + faces.tobytes())
    return len(verts), len(faces)


def build_rod_logo_assets(logo_source: Path, out_dir: Path) -> tuple[list[dict], dict]:
    """Composite dark transparent logo onto shell-matched RGB texture and build UV-mapped R=40 mm boom cylinders."""
    src = Image.open(logo_source)
    la = np.asarray(src, dtype=np.float32)
    if la.ndim == 3 and la.shape[2] == 2:
        lum, alpha = la[..., 0] / 255.0, la[..., 1] / 255.0
    elif la.ndim == 3 and la.shape[2] == 4:
        lum = la[..., :3].mean(axis=2) / 255.0
        alpha = la[..., 3] / 255.0
    else:
        raise ValueError(f"需要带透明通道的 PNG 标志文件：{logo_source}")

    ys, xs = np.where(alpha > 0.01)
    pad = 28
    x0, x1 = max(0, int(xs.min()) - pad), min(la.shape[1], int(xs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(la.shape[0], int(ys.max()) + pad + 1)
    lum_c, a_c = lum[y0:y1, x0:x1], alpha[y0:y1, x0:x1]

    bg = np.asarray(SHELL_RGB_U8, dtype=np.float32) / 255.0
    ink = np.array([22.0, 27.0, 34.0], dtype=np.float32) / 255.0
    rgb = (1.0 - a_c[..., None]) * bg + a_c[..., None] * (ink + lum_c[..., None] * 0.08)
    rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    rgb_u8[:3, :] = SHELL_RGB_U8
    rgb_u8[-3:, :] = SHELL_RGB_U8
    rgb_u8[:, :3] = SHELL_RGB_U8
    rgb_u8[:, -3:] = SHELL_RGB_U8

    tex_path = out_dir / "arm_logo_decal.png"
    Image.fromarray(rgb_u8, mode="RGB").save(tex_path, optimize=True)

    # Exact outer cylinder of 36大关节带杆 between the two bolted flanges (x = 52.484715..294.484700 mm, R = 40.000 mm).
    radius_mm = 40.0
    cy, cz = 1.4126186, 0.0
    x_start, x_end = 52.484715, 294.484700
    x_mid = 0.5 * (x_start + x_end)
    w_mm = 168.0
    aspect = rgb_u8.shape[1] / rgb_u8.shape[0]
    dtheta = (w_mm / aspect) / radius_mm
    x_lo, x_hi = x_mid - 0.5 * w_mm, x_mid + 0.5 * w_mm

    vis_entries = []
    # MuJoCo counts a texture point from the top left of the picture. As mapped below, before any turning, the picture's top is towards the segment's +Z
    # and it reads towards -X seen from +Y. Standing on the ground, both booms have their +Z downwards, so each picture is turned half round to read
    # upright; segment 3 has +X from middle->A and segment 6 from middle->B, so their turnings differ.
    for suffix, seg_parts, flip_180 in (("a", [3], True), ("b", [6], False)):
        verts, norms, uvs, faces = [], [], [], []

        def add_patch(xs_sub, ts_sub, u_fn, v_fn):
            base = len(verts)
            nx, nt = len(xs_sub), len(ts_sub)
            for ix, x in enumerate(xs_sub):
                for it, t in enumerate(ts_sub):
                    ny, nz = float(np.cos(t)), float(np.sin(t))
                    verts.append([float(x), cy + radius_mm * ny, cz + radius_mm * nz])
                    norms.append([0.0, ny, nz])
                    verts_u, verts_v = float(u_fn(ix, nx)), float(v_fn(it, nt))
                    if flip_180 and (verts_u > 0.0 or verts_v > 0.0):
                        verts_u, verts_v = 1.0 - verts_u, 1.0 - verts_v
                    uvs.append([verts_u, verts_v])
            for ix in range(nx - 1):
                for it in range(nt - 1):
                    a = base + ix * nt + it
                    b = base + (ix + 1) * nt + it
                    c = base + (ix + 1) * nt + (it + 1)
                    d = base + ix * nt + (it + 1)
                    faces.extend(([a, d, c], [a, c, b]))

        # +Y side (joint cap side): right-handed frame t_u = -X, t_v = +Z, n = +Y
        add_patch(
            [x_lo, x_hi],
            np.linspace(-0.5 * dtheta, 0.5 * dtheta, 29),
            lambda ix, nx: 0.98 - 0.96 * ix / (nx - 1),
            lambda it, nt: 0.98 - 0.96 * it / (nt - 1),
        )
        # -Y side (opposite side): right-handed frame t_u = +X, t_v = +Z, n = -Y
        add_patch(
            [x_lo, x_hi],
            np.linspace(np.pi - 0.5 * dtheta, np.pi + 0.5 * dtheta, 29),
            lambda ix, nx: 0.02 + 0.96 * ix / (nx - 1),
            lambda it, nt: 0.02 + 0.96 * it / (nt - 1),
        )
        # Remaining smooth cylinder surface mapped to pure shell background UV=(0, 0)
        add_patch([x_start, x_lo], np.linspace(-np.pi, np.pi, 73), lambda *_: 0.0, lambda *_: 0.0)
        add_patch([x_hi, x_end], np.linspace(-np.pi, np.pi, 73), lambda *_: 0.0, lambda *_: 0.0)
        add_patch([x_lo, x_hi], np.linspace(0.5 * dtheta, np.pi - 0.5 * dtheta, 25), lambda *_: 0.0, lambda *_: 0.0)
        add_patch([x_lo, x_hi], np.linspace(np.pi + 0.5 * dtheta, 2.0 * np.pi - 0.5 * dtheta, 25), lambda *_: 0.0, lambda *_: 0.0)

        msh_name = f"step_rod_logo_{suffix}"
        msh_path = out_dir / f"{msh_name}.msh"
        n_verts, n_faces = write_mujoco_msh(
            msh_path,
            [(np.asarray(verts, dtype=np.float32), np.asarray(norms, dtype=np.float32), np.asarray(faces, dtype=np.int32))],
            [np.asarray(uvs, dtype=np.float32)],
        )
        vis_entries.append({
            "mesh": msh_name,
            "file": msh_path.name,
            "material": "logo",
            "parts": seg_parts,
            "vertices": n_verts,
            "faces": n_faces,
            "bytes": msh_path.stat().st_size,
            "sha256": sha256_file(msh_path),
        })

    decal_meta = {
        "texture_file": tex_path.name,
        "texture_sha256": sha256_file(tex_path),
        "texture_size_px": [int(rgb_u8.shape[1]), int(rgb_u8.shape[0])],
        "source_logo": logo_source.relative_to(ROOT).as_posix(),
        "source_logo_sha256": sha256_file(logo_source),
    }
    return vis_entries, decal_meta


def resolve_step_file(source_dir: Path, step_filename: str) -> Path | None:
    """Resolve expected STEP filename in ``source_dir`` (accepting .STEP / .step / .stp case-insensitively)."""
    direct = source_dir / step_filename
    if direct.is_file():
        return direct
    stem_lower = Path(step_filename).stem.lower()
    valid_suffixes = {".step", ".stp"}
    if source_dir.is_dir():
        for cand in sorted(source_dir.iterdir()):
            if cand.is_file() and cand.stem.lower() == stem_lower and cand.suffix.lower() in valid_suffixes:
                return cand
    return None


def validate_step_sources(source_dir: Path) -> dict[str, tuple[Path, str]]:
    """Verify source directory and all required STEP files exist, are readable, and match frozen SHA-256."""
    src = Path(source_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"机械臂 STEP 源文件目录不存在：{src}")

    missing_or_unreadable: list[str] = []
    resolved: dict[str, tuple[Path, str]] = {}
    for base_name, (step_filename, expected_sha) in EXPECTED_STEP_SHA256.items():
        step_path = resolve_step_file(src, step_filename)
        if step_path is None or not step_path.is_file() or not os.access(step_path, os.R_OK):
            missing_or_unreadable.append(step_filename)
            continue
        try:
            actual_sha = sha256_file(step_path)
        except OSError:
            missing_or_unreadable.append(step_filename)
            continue
        if actual_sha != expected_sha:
            raise ValueError(f"{step_filename} SHA-256 不匹配：{actual_sha} != {expected_sha}")
        resolved[base_name] = (step_path, actual_sha)

    if missing_or_unreadable:
        raise FileNotFoundError(
            f"源目录 {src} 缺少或无法读取所需 STEP 源文件：{', '.join(missing_or_unreadable)}"
        )
    return resolved


#: Parts whose single convex hull fills a hollow the arm folds into, and into how many slabs along its length each is cut for collision instead.
#: The rod with its joint housing is an L: one hull over it fills the space beside the rod, where the end of the arm lies when it is folded back.
COLLISION_SLABS = {"step_rod": 3}


def read_msh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and faces of a display mesh as this tool writes them."""
    raw = Path(path).read_bytes()
    vertices, normals, texcoords, faces = struct.unpack("<4i", raw[:16])
    v = np.frombuffer(raw, "<f4", vertices * 3, 16).reshape(-1, 3).astype(float)
    f = np.frombuffer(raw, "<i4", faces * 3, 16 + 4 * (vertices * 3 + normals * 3 + texcoords * 2)).reshape(-1, 3)
    return v, f


def collision_pieces(folder: Path, base_name: str, visual_entries: list, count: int) -> list[dict]:
    """Cut a part into slabs along its longest side and write the convex hull of each, from the display meshes in ``folder``.

    Each hull holds the surface that lies in its slab and where the surface crosses the cuts, so the pieces together cover the part.
    """
    import trimesh

    triangles = []
    for entry in visual_entries:
        if "parts" in entry:
            continue  # a decal on the surface, not a solid
        v, f = read_msh(Path(folder) / f"{entry['mesh']}.msh")
        triangles.append(v[f])
    triangles = np.vstack(triangles)
    points = triangles.reshape(-1, 3)
    axis = np.eye(3)[int(np.argmax(points.max(axis=0) - points.min(axis=0)))]
    edges = np.vstack([triangles[:, [i, (i + 1) % 3]] for i in range(3)])
    along, cuts = points @ axis, np.linspace((points @ axis).min(), (points @ axis).max(), count + 1)
    pieces = []
    for index, (low, high) in enumerate(zip(cuts[:-1], cuts[1:])):
        held = [points[(along >= low - 1e-9) & (along <= high + 1e-9)]]
        for plane in (low, high):
            a, b = edges[:, 0], edges[:, 1]
            sa, sb = a @ axis - plane, b @ axis - plane
            crossing = sa * sb < 0
            share = (sa[crossing] / (sa[crossing] - sb[crossing]))[:, None]
            held.append(a[crossing] + share * (b[crossing] - a[crossing]))
        hull = trimesh.PointCloud(np.vstack(held)).convex_hull
        name = f"{base_name}_c{index}"
        path = Path(folder) / f"{name}.stl"
        hull.export(path, file_type="stl")
        pieces.append({"mesh": name, "file": path.name, "faces": int(len(hull.faces)), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return pieces


def refresh_collision_pieces(out_dir: Path) -> dict:
    """Write the collision pieces again from the display meshes already built, and record them in the manifest and in every scale tier.

    For when the frozen STEP sources are not at hand: the display meshes are those sources tessellated, and are all this step reads.
    """
    out_dir = Path(out_dir)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    named = {}
    for entry in manifest["meshes"]:
        entry.pop("collision_pieces", None)
        if entry["name"] in COLLISION_SLABS:
            entry["collision_pieces"] = collision_pieces(out_dir, entry["name"], entry["visual_submeshes"], COLLISION_SLABS[entry["name"]])
            named[entry["name"]] = [piece["mesh"] for piece in entry["collision_pieces"]]
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    record_collision_pieces(named)
    return named


def record_collision_pieces(named: dict) -> None:
    """Write which pieces stand for which part into every robot built from these meshes, the scale tiers and the others alike."""
    for path in sorted((ROOT / "config" / "robots").glob("*.json")):
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if (cfg.get("cad_model") or {}).get("asset_dir") != OUT_DIR.name:
            continue
        cfg["cad_model"]["collision_pieces"] = named
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_assets(source_dir: Path, out_dir: Path) -> dict:
    validated_sources = validate_step_sources(source_dir)

    import cascadio
    import trimesh

    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    manifest_meshes = []
    visual_map = {}
    pieces_map = {}
    lock_gears_spec = {}
    logo_decal_meta = None

    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".robot_step_stage_") as stage_raw:
        stage_dir = Path(stage_raw)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for base_name, (step_filename, _expected_sha) in EXPECTED_STEP_SHA256.items():
                step_path, actual_sha = validated_sources[base_name]

                glb_hull = tmp_path / f"{base_name}_hull.glb"
                glb_vis = tmp_path / f"{base_name}_vis.glb"

                cascadio.step_to_glb(str(step_path), str(glb_hull), tol_linear=0.12, tol_angular=0.20, merge_primitives=True, include_materials=False)
                tol_lin, tol_ang = (0.32, 0.42) if base_name == "step_connector" else (0.14, 0.22)
                cascadio.step_to_glb(str(step_path), str(glb_vis), tol_linear=tol_lin, tol_angular=tol_ang, merge_primitives=True, include_materials=True)

                hull_parts = extract_glb_parts(glb_hull)
                all_pts = np.vstack([p[3] for p in hull_parts])
                hull_mesh = trimesh.PointCloud(all_pts).convex_hull
                stl_path = stage_dir / f"{base_name}.stl"
                hull_mesh.export(stl_path, file_type="stl")

                vis_parts = extract_glb_parts(glb_vis)
                grouped: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
                gear_chunks: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

                for mesh_idx, nf, rgbf, vf, nrmf, idxf in vis_parts:
                    if base_name == "step_connector":
                        # Articulated 3-gear locking mechanism in 18接头.STEP:
                        # mesh_idx 5 = 电机齿轮 (Z1=33), mesh_idx 7 = 二级传动齿 (Z2u=33, Z2l=18),
                        # mesh_idx 1, 2 = 旋转筒 + 旋转筒齿轮卡扣 (Z3=140)
                        if mesh_idx == 5:
                            c = np.asarray(CONNECTOR_SHAFTS_MM["motor"], dtype=float)
                            gear_chunks.setdefault("motor", []).append((vf - c, nrmf, idxf))
                            continue
                        if mesh_idx == 7:
                            c = np.asarray(CONNECTOR_SHAFTS_MM["idler"], dtype=float)
                            gear_chunks.setdefault("idler", []).append((vf - c, nrmf, idxf))
                            continue
                        if mesh_idx in (1, 2):
                            c = np.asarray(CONNECTOR_SHAFTS_MM["ring"], dtype=float)
                            gear_chunks.setdefault("ring", []).append((vf - c, nrmf, idxf))
                            continue
                        if mesh_idx == 4:
                            mc = CONNECTOR_SHAFTS_MM["motor"]
                            vf, nrmf, idxf = filter_motor_can_interior(vf, nrmf, idxf, mc[0], mc[2])
                    else:
                        filtered = filter_enclosed_motor_faces(base_name, mesh_idx, rgbf, vf, nrmf, idxf)
                        if filtered is None:
                            continue
                        vf, nrmf, idxf = filtered
                        pilots_stripped = strip_hidden_flange_pilots(base_name, mesh_idx, vf, nrmf, idxf)
                        if pilots_stripped is None:
                            continue
                        vf, nrmf, idxf = pilots_stripped
                        vf = inset_recessed_flange_rim(base_name, mesh_idx, vf)

                    mat = classify_arm_material(base_name, mesh_idx, nf, rgbf)
                    if base_name == "step_rod" and mat == "shell":
                        stripped_tube = strip_rod_outer_tube(vf, nrmf, idxf)
                        if stripped_tube is None:
                            continue
                        vf, nrmf, idxf = stripped_tube
                    grouped.setdefault(mat, []).append((vf, nrmf, idxf))

                vis_entries = []
                for mat in ("shell", "alloy", "dark", "accent", "base"):
                    if mat not in grouped:
                        continue
                    msh_name = f"{base_name}_{mat}"
                    msh_path = stage_dir / f"{msh_name}.msh"
                    n_verts, n_faces = write_mujoco_msh(msh_path, grouped[mat])
                    vis_entries.append({
                        "mesh": msh_name,
                        "file": msh_path.name,
                        "material": mat,
                        "vertices": n_verts,
                        "faces": n_faces,
                        "bytes": msh_path.stat().st_size,
                        "sha256": sha256_file(msh_path),
                    })
                if base_name == "step_rod" and LOGO_SOURCE.is_file():
                    logo_vis_entries, logo_decal_meta = build_rod_logo_assets(LOGO_SOURCE, stage_dir)
                    vis_entries.extend(logo_vis_entries)

                gear_entries = []
                if gear_chunks:
                    gear_materials = {"motor": "gear", "idler": "gear", "ring": "dark"}
                    for gkey in ("motor", "idler", "ring"):
                        msh_name = f"{base_name}_gear_{gkey}"
                        msh_path = stage_dir / f"{msh_name}.msh"
                        n_verts, n_faces = write_mujoco_msh(msh_path, gear_chunks[gkey])
                        gear_entries.append({
                            "role": gkey,
                            "mesh": msh_name,
                            "file": msh_path.name,
                            "material": gear_materials[gkey],
                            "center_mm": CONNECTOR_SHAFTS_MM[gkey],
                            "axis": [0.0, 1.0, 0.0],
                            "vertices": n_verts,
                            "faces": n_faces,
                            "bytes": msh_path.stat().st_size,
                            "sha256": sha256_file(msh_path),
                        })
                    lock_gears_spec = {
                        "module_mm": 1.0,
                        "teeth": {"motor": 33, "idler_upper": 33, "idler_lower": 18, "ring": 140},
                        "ratios_from_motor": {"motor": 1.0, "idler": -1.0, "ring": -9.0 / 70.0},
                        "bayonet_stroke_deg": 45.0,
                        "motor_stroke_deg": 350.0,
                        "parts": [
                            {
                                "role": e["role"],
                                "mesh": e["mesh"],
                                "material": e["material"],
                                "center_mm": e["center_mm"],
                                "axis": e["axis"],
                            }
                            for e in gear_entries
                        ],
                    }

                visual_map[base_name] = [
                    {"mesh": e["mesh"], "material": e["material"], **({"parts": e["parts"]} if "parts" in e else {})}
                    for e in vis_entries
                ]
                manifest_meshes.append({
                    "name": base_name,
                    "file": stl_path.name,
                    "role": "anchor_base" if base_name == "step_anchor_base" else "arm_segment",
                    "used_by_segments": SEGMENT_USAGE[base_name],
                    "source_step": step_filename,
                    "source_step_sha256": actual_sha,
                    "stl_sha256": sha256_file(stl_path),
                    "collision_faces": int(len(hull_mesh.faces)),
                    "bytes": stl_path.stat().st_size,
                    "units": "mm",
                    "visual_submeshes": vis_entries,
                    **({"articulated_gears": gear_entries} if gear_entries else {}),
                })
                if base_name in COLLISION_SLABS:
                    manifest_meshes[-1]["collision_pieces"] = collision_pieces(stage_dir, base_name, vis_entries, COLLISION_SLABS[base_name])
                    pieces_map[base_name] = [piece["mesh"] for piece in manifest_meshes[-1]["collision_pieces"]]

        manifest = {
            "schema": "wormlab.robot_meshes/3",
            "name": "星坞七自由度尺蠖 2.0 机械臂、三级啮合锁紧机构与配套三爪锚点底座网格",
            "status": "measured",
            "source": "星坞 2.0 冻结机械臂 STEP 实体（6 个冻结 STEP 源文件：凸包碰撞 STL + 精确法线多材质视觉 MSH + 三级联动锁紧齿轮 MSH）",
            "frozen_assembly_sha256": FROZEN_SHA256,
            "anchor_base_alignment": {
                "roll_align_deg": 15.0,
                "docking_plane_native_y_mm": 30.0,
                "mount_face_native_y_mm": -16.5,
                "top_face_native_y_mm": 50.0,
                "note": "18接头凹槽中心在 -75°/+45°/+165°，举牌子基座经 Rx(+90°) 立起后凸爪中心在 -90°/+30°/+150°，绕锚点 +Z 旋转 +15° 后三爪完全居中咬合；以咬合中面 y=30 mm 对应锚点 z=0，上下 40 mm 弧形齿严丝合缝闭合。",
            },
            "lock_gear_train": lock_gears_spec,
            **({"arm_logo_decal": logo_decal_meta} if logo_decal_meta else {}),
            "meshes": manifest_meshes,
        }
        (stage_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        out_dir.mkdir(parents=True, exist_ok=True)
        staged_files = [p for p in sorted(stage_dir.iterdir()) if p.is_file()]
        generated_names = {p.name for p in staged_files}
        for staged_file in staged_files:
            dst_file = out_dir / staged_file.name
            try:
                os.replace(staged_file, dst_file)
            except OSError:
                shutil.copy2(staged_file, dst_file)
        for stale in out_dir.iterdir():
            if stale.is_file() and stale.suffix.lower() in (".msh", ".stl") and stale.name not in generated_names:
                stale.unlink()

    return {"manifest": manifest, "visual_map": visual_map, "lock_gears": lock_gears_spec, "logo_decal": logo_decal_meta, "collision_pieces": pieces_map}


SCALE_TIERS = (
    (
        1.0,
        "worm_2_0.json",
        "星坞七自由度尺蠖 2.0",
        "八段 STEP 冻结装配 1.0× 原尺寸构型（全长 1234 mm，运动学臂展 1175 mm，底座 Ø200 mm），含三级齿轮联动锁紧与三爪锚点底座。",
    ),
    (
        0.77,
        "worm_2_0_077.json",
        "星坞七自由度尺蠖 2.0（0.77 标准适配）",
        "八段 STEP 装配 0.77× 构型（全长 950 mm，运动学臂展 905 mm，底座 Ø154 mm，占地面积减小 41%），无需缩放场景即可运行全部 9 个内置场景（含 04 绕柱避障）。",
    ),
    (
        0.62,
        "worm_2_0_062.json",
        "星坞七自由度尺蠖 2.0（0.62 轻巧适配）",
        "八段 STEP 装配 0.62× 轻巧构型（全长 765 mm，运动学臂展 728 mm，底座 Ø124 mm，占地面积减小 62%），无需缩放场景即可运行 500 mm 标准间距场景（01–03、05–09）与卫星场景。",
    ),
    (
        0.47,
        "worm_2_0_047.json",
        "星坞七自由度尺蠖 2.0（0.47 缩比）",
        "八段 STEP 装配 0.47× 紧凑构型（全长 580 mm，运动学臂展 552 mm，底座 Ø94 mm），适配 300–400 mm 窄距锚点场景（如三锚点面板与 T5 整星包络）。",
    ),
)


#: What was measured on the full-size arm and does not carry over to a scaled tier.
MEASURED_AT_FULL_SIZE = ("link_mass_kg", "gripper_mass_kg", "mass_source", "joint_stiffness_nm_per_rad", "joint_stiffness_source")


def sync_robot_scale_tiers(visual_map: dict, lock_gears: dict, logo_decal: dict | None = None, collision_pieces: dict | None = None) -> None:
    import copy

    robots_dir = ROOT / "config" / "robots"
    base_path = robots_dir / "worm_2_0.json"
    base_raw = json.loads(base_path.read_text(encoding="utf-8"))
    base_pts = np.asarray(base_raw["zero_points_mm"], dtype=float)
    base_tcp = np.asarray(base_raw["base_tcp_offset_m"], dtype=float)
    base_segs = copy.deepcopy(base_raw["cad_model"]["segments"])
    base_bores = copy.deepcopy(base_raw["cad_model"]["connector_bore"])
    base_ab = copy.deepcopy(base_raw["cad_model"]["anchor_base"])

    for s, filename, title, note in SCALE_TIERS:
        cfg = copy.deepcopy(base_raw)
        cfg["name"] = title
        cfg["geometry_source"] = f"卫星机械臂冻结方案 STEP 装配（SHA-256 3c3f45e35fd7a9f6，比例 {s:g}×）"
        cfg["note"] = note
        cfg["geometry_scale"] = s
        cfg["zero_points_mm"] = (base_pts * s).tolist()
        cfg["base_tcp_offset_m"] = (base_tcp * s).tolist()
        cfg["root_position_m"] = [0.0, 0.0, round(0.14 * s, 6)]
        cfg["camera_mount"]["recess_behind_tcp_m"] = round(0.035 * s, 6)
        cfg["space"]["body_m"] = round(0.105 * s, 4)
        # The measured masses and stiffness are those of the full-size arm. A scaled tier keeps what it had: nothing has been weighed at its size.
        tier_path = robots_dir / filename
        if s != 1.0 and tier_path.is_file():
            kept = json.loads(tier_path.read_text(encoding="utf-8"))
            for key in MEASURED_AT_FULL_SIZE:
                cfg.pop(key, None)
                if key in kept:
                    cfg[key] = kept[key]

        cm = cfg["cad_model"]
        cm["mesh_scale"] = round(0.001 * s, 7)
        cm["visual_meshes"] = copy.deepcopy(visual_map)
        cm["collision_pieces"] = copy.deepcopy(collision_pieces or {})
        cm["lock_gears"] = copy.deepcopy(lock_gears)
        if logo_decal:
            cm["arm_logo_texture"] = logo_decal["texture_file"]
        cm["segments"] = copy.deepcopy(base_segs)
        for seg in cm["segments"]:
            seg["pos_m"] = (np.asarray(seg["pos_m"], dtype=float) * s).tolist()
        cm["connector_bore"] = copy.deepcopy(base_bores)
        for bore in cm["connector_bore"].values():
            for k in ("inner_m", "outer_m", "half_m"):
                bore[k] = round(float(bore[k]) * s, 7)
            bore["pos_m"] = (np.asarray(bore["pos_m"], dtype=float) * s).tolist()
        cm["anchor_base"] = copy.deepcopy(base_ab)
        ab = cm["anchor_base"]
        ab["pos_m"] = (np.asarray(ab["pos_m"], dtype=float) * s).tolist()
        ab["docking_plane_mm"] = round(30.0 * s, 4)
        ab["bottom_offset_m"] = round(0.0465 * s, 6)
        ab["support_radius_m"] = round(0.082 * s, 6)
        for k in ("inner_m", "outer_m", "half_m"):
            ab["bore"][k] = round(float(ab["bore"][k]) * s, 7)
        ab["bore"]["pos_m"] = (np.asarray(ab["bore"]["pos_m"], dtype=float) * s).tolist()

        (robots_dir / filename).write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help=tr("冻结机械臂 STEP 源文件目录（未指定时读取环境变量 WORMLAB_ROBOT_STEP_SOURCE）"),
    )
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    raw_source = args.source
    if raw_source is None:
        env_source = os.environ.get(ROBOT_STEP_SOURCE_ENV, "").strip()
        raw_source = Path(env_source) if env_source else None
    if raw_source is None or not Path(raw_source).is_dir():
        msg = (
            f"错误：未指定机械臂 STEP 源文件目录（请传 --source 或设置 {ROBOT_STEP_SOURCE_ENV}）。"
            if raw_source is None
            else f"错误：机械臂 STEP 源文件目录不存在：{raw_source}"
        )
        print(msg, file=sys.stderr)
        raise SystemExit(2)
    try:
        result = build_assets(Path(raw_source), args.out)
    except (FileNotFoundError, PermissionError, ValueError, OSError) as exc:
        print(tr("错误：{exc}", exc=tr(exc)), file=sys.stderr)
        raise SystemExit(2) from None
    sync_robot_scale_tiers(result["visual_map"], result["lock_gears"], result["logo_decal"], result["collision_pieces"])
    record_collision_pieces(result["collision_pieces"])
    total_col = sum(m["collision_faces"] for m in result["manifest"]["meshes"])
    total_vis = sum(
        sum(v["faces"] for v in m["visual_submeshes"]) + sum(g["faces"] for g in m.get("articulated_gears", ()))
        for m in result["manifest"]["meshes"]
    )
    print(f"Built {len(result['manifest']['meshes'])} collision hulls ({total_col} faces), visual+gear submeshes ({total_vis} faces), and {len(SCALE_TIERS)} robot scale tiers.")


if __name__ == "__main__":
    main()
