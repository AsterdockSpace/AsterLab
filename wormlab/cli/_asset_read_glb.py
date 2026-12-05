"""A GLB model read as the importer takes one: every surface a mesh in the place its node puts it, with the colour of its material.

Models published on the web are packed small. What packing these files may use is undone here: Draco
(``KHR_draco_mesh_compression``), Meshopt (``EXT_meshopt_compression``) and positions stored as scaled integers
(``KHR_mesh_quantization``). Only what is drawn as triangles is read, and of it only where the points are and which
make a face: normals are worked out anew by whoever draws. A scene draws a mesh in one colour, so a picture laid on a
surface is not carried over as a picture: each face takes the colour the picture has at its middle, and the faces are
sorted into a few colours, each a surface of its own. A picture that is no picture of colours, a map of surface
normals put where the colour belongs, is told by its even violet and passed over.

A GLB file has +Y up and is in metres; the scene has +Z up. The turn is the caller's to apply (``UPRIGHT``).

Needs the packages of requirements-tools.txt.
"""
from __future__ import annotations

import json
import struct

import numpy as np

#: Turns a model with +Y up to stand with +Z up, keeping it right-handed.
UPRIGHT = np.array([[1., 0., 0., 0.], [0., 0., -1., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]])
DRACO, MESHOPT = "KHR_draco_mesh_compression", "EXT_meshopt_compression"
KNOWN = {DRACO, MESHOPT, "KHR_mesh_quantization", "KHR_materials_emissive_strength", "KHR_texture_transform", "EXT_texture_webp"}
#: Into how many colours at most the faces of a surface with a picture on it are sorted, and how small the picture is made before it is read.
COLOURS, SAMPLED_PX = 8, 512
#: Colours nearer one another than this, of 1 for black to white along one channel, are drawn as one.
ALIKE = .12
#: A map of surface normals is this colour all over, give or take.
NORMAL_MAP = np.array([.5, .5, 1.])
TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
WHITE = (1., 1., 1., 1.)


def _chunks(data):
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError("不是 glTF 2.0 的 GLB 文件")
    at, document, binary = 12, None, b""
    while at < min(length, len(data)):
        size, kind = struct.unpack_from("<I4s", data, at)
        body = data[at + 8:at + 8 + size]
        if kind == b"JSON":
            document = json.loads(body)
        elif kind == b"BIN\x00":
            binary = body
        at += 8 + size + (-size % 4)
    if document is None:
        raise ValueError("GLB 文件里没有 JSON 段")
    return document, binary


class _Views:
    """The buffer views of a file, each unpacked the first time it is asked for."""

    def __init__(self, document, binary):
        self.document, self.binary, self._unpacked = document, binary, {}

    def view(self, index):
        if index in self._unpacked:
            return self._unpacked[index]
        view = self.document["bufferViews"][index]
        packed = (view.get("extensions") or {}).get(MESHOPT)
        if packed is None:
            if view.get("buffer", 0) != 0 or "uri" in self.document["buffers"][0]:
                raise ValueError("只读取数据在文件内部的 GLB")
            raw = self.binary[view.get("byteOffset", 0):view.get("byteOffset", 0) + view["byteLength"]]
        else:
            import meshoptimizer

            source = self.binary[packed.get("byteOffset", 0):packed.get("byteOffset", 0) + packed["byteLength"]]
            count, stride, mode = int(packed["count"]), int(packed["byteStride"]), packed.get("mode", "ATTRIBUTES")
            # The binding writes ``count`` items of ``stride`` bytes into whatever it is handed: it is handed exactly that much, and the bytes are read back as they are.
            whole = lambda decoded: np.ascontiguousarray(decoded).view(np.uint8).ravel()[:count * stride]
            if mode == "ATTRIBUTES":
                decoded = whole(meshoptimizer.decode_vertex_buffer(count, stride, source, dtype=np.dtype((np.void, stride))))
                # Only the filter that packs positions matters here; a view packed for normals or turns is never read as positions.
                if packed.get("filter", "NONE") == "EXPONENTIAL":
                    decoded = whole(meshoptimizer.decode_filter_exp(decoded.view(np.uint32).copy(), count, stride))
            elif mode == "TRIANGLES":
                decoded = whole(meshoptimizer.decode_index_buffer(count, stride, source))
            elif mode == "INDICES":
                decoded = whole(meshoptimizer.decode_index_sequence(count, stride, source))
            else:
                raise ValueError(f"不认识的 Meshopt 压缩方式：{mode}")
            raw = np.ascontiguousarray(decoded).tobytes()
        self._unpacked[index] = (raw, view.get("byteStride"))
        return self._unpacked[index]

    def accessor(self, index):
        """The numbers an accessor names, as floats where they are positions packed as integers."""
        told = self.document["accessors"][index]
        kind, width, count = TYPES[told["componentType"]], WIDTH[told["type"]], int(told["count"])
        raw, stride = self.view(told["bufferView"])
        step, start = np.dtype(kind).itemsize * width, told.get("byteOffset", 0)
        if stride and stride != step:
            rows = np.frombuffer(raw, dtype=np.uint8)[start:start + stride * (count - 1) + step]
            rows = np.lib.stride_tricks.as_strided(rows, shape=(count, step), strides=(stride, 1))
            values = np.ascontiguousarray(rows).view(kind).reshape(count, width)
        else:
            values = np.frombuffer(raw, dtype=kind, count=count * width, offset=start).reshape(count, width)
        if told.get("normalized") and kind is not np.float32:
            limit = float(np.iinfo(kind).max)
            return np.maximum(values.astype(np.float64) / limit, -1.) if np.issubdtype(kind, np.signedinteger) else values.astype(np.float64) / limit
        return values


def _placed(node):
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=float).reshape(4, 4).T
    placed = np.eye(4)
    x, y, z, w = node.get("rotation", (0., 0., 0., 1.))
    placed[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                               [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                               [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) @ np.diag(node.get("scale", (1., 1., 1.)))
    placed[:3, 3] = node.get("translation", (0., 0., 0.))
    return placed


def _picture(document, views, texture):
    """The picture a texture names, as colours 0 to 1; None where it is a map of normals put in the colour's place."""
    import io
    from PIL import Image

    named = document["textures"][texture]
    source = named.get("source", (named.get("extensions") or {}).get("EXT_texture_webp", {}).get("source"))
    raw, _ = views.view(document["images"][source]["bufferView"])
    picture = Image.open(io.BytesIO(bytes(raw))).convert("RGB")
    picture.thumbnail((SAMPLED_PX, SAMPLED_PX))
    colours = np.asarray(picture, dtype=float) / 255.
    flat = colours.reshape(-1, 3)
    if np.abs(flat.mean(axis=0) - NORMAL_MAP).max() < .08 and flat.std(axis=0).max() < .12:
        return None
    return colours


def _sorted_by_colour(picture, where, faces, points):
    """The faces of a surface sorted by the colour its picture has on each: (faces, colour) for each of a few colours.

    A face takes the mean of what the picture shows at its middle and towards each of its corners. The colours kept are those that cover the
    most surface, not those of the most faces: a solar panel is two faces and a bracket two hundred.
    """
    high, wide = picture.shape[:2]
    corners = where[faces]
    middle = corners.mean(axis=1, keepdims=True)
    looked = np.concatenate((middle, .5 * middle + .5 * corners), axis=1) % 1.
    seen = picture[np.minimum((looked[..., 1] * high).astype(int), high - 1), np.minimum((looked[..., 0] * wide).astype(int), wide - 1)].mean(axis=1)
    covers = .5 * np.linalg.norm(np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]), axis=1) + 1e-12
    # Colours near one another are one colour: sorted on a coarse grid, the cells that cover most are kept and the rest go to the nearest kept.
    cells, cell = np.unique(np.round(seen * 5).astype(int), axis=0, return_inverse=True)
    cell = cell.ravel()
    covered = np.bincount(cell, weights=covers, minlength=len(cells))
    means = np.stack([np.bincount(cell, weights=covers * seen[:, channel], minlength=len(cells)) for channel in range(3)], axis=1) / covered[:, None]
    kept = []
    for index in np.argsort(-covered):
        # Two shades a hair apart on the two halves of one panel would show as a seam across it: they are one colour.
        if len(kept) < COLOURS and all(np.linalg.norm(means[index] - means[other]) > ALIKE for other in kept):
            kept.append(int(index))
    kept = np.asarray(kept)
    goes = kept[np.argmin(np.linalg.norm(means[:, None, :] - means[None, kept, :], axis=2), axis=1)]
    sort = goes[cell]
    return [(faces[sort == index], tuple(float(np.average(seen[sort == index][:, channel], weights=covers[sort == index])) for channel in range(3))) for index in kept if (sort == index).any()]


def read(path):
    """The model of a GLB file as a ``trimesh.Scene``, and what was found in it: which packing was undone, how many surfaces had a picture on them, into how many colours those were sorted, how many of the pictures were maps of normals and passed over, and the names of what it is made of."""
    import trimesh

    document, binary = _chunks(open(path, "rb").read())
    needed = set(document.get("extensionsRequired", ()))
    if needed - KNOWN:
        raise ValueError("这个 GLB 用到了读不了的扩展：" + "、".join(sorted(needed - KNOWN)))
    views, materials = _Views(document, binary), document.get("materials", [])
    scene, found = trimesh.Scene(), {"packing": sorted(needed & {DRACO, MESHOPT, "KHR_mesh_quantization"}), "pictured": 0, "painted": 0, "misplaced": 0, "surfaces": 0, "nodes": []}

    def surfaces(mesh):
        for primitive in document["meshes"][mesh]["primitives"]:
            if primitive.get("mode", 4) != 4:
                continue
            packed, where = (primitive.get("extensions") or {}).get(DRACO), None
            if packed is not None:
                import DracoPy

                raw, _ = views.view(packed["bufferView"])
                unpacked = DracoPy.decode(bytes(raw))
                points, faces = np.asarray(unpacked.points, dtype=float).reshape(-1, 3), np.asarray(unpacked.faces, dtype=np.int64).reshape(-1, 3)
                if getattr(unpacked, "tex_coord", None) is not None and len(unpacked.tex_coord):
                    where = np.asarray(unpacked.tex_coord, dtype=float).reshape(-1, 2)
            else:
                points = np.asarray(views.accessor(primitive["attributes"]["POSITION"]), dtype=float)
                faces = (np.arange(len(points)) if "indices" not in primitive else np.asarray(views.accessor(primitive["indices"])).ravel()).astype(np.int64).reshape(-1, 3)
                if "TEXCOORD_0" in primitive["attributes"]:
                    where = np.asarray(views.accessor(primitive["attributes"]["TEXCOORD_0"]), dtype=float)
            material = materials[primitive["material"]] if "material" in primitive else {}
            surface = material.get("pbrMetallicRoughness", {})
            # A material gives its colour as light, linearly; what is drawn elsewhere takes colours as they are shown on a screen.
            light = np.asarray(surface.get("baseColorFactor", WHITE), dtype=float)
            shown = np.where(light[:3] <= .0031308, 12.92 * light[:3], 1.055 * np.maximum(light[:3], 0.) ** (1 / 2.4) - .055)
            rough, metal = float(surface.get("roughnessFactor", 1.)), float(surface.get("metallicFactor", 1.))
            if "baseColorTexture" in surface and where is not None and len(where) == len(points) and len(faces):
                found["pictured"] += 1
                picture = _picture(document, views, surface["baseColorTexture"]["index"])
                if picture is None:
                    found["misplaced"] += 1
                else:
                    # A picture's colours are already as shown; the material's own colour tints them.
                    for some, colour in _sorted_by_colour(picture, where, faces, points):
                        found["painted"] += 1
                        yield points, some, (*(float(value) for value in np.asarray(colour) * shown), float(light[3])), rough, metal, material.get("name")
                    continue
            yield points, faces, (*(float(value) for value in shown), float(light[3])), rough, metal, material.get("name")

    def walk(index, above):
        node = document["nodes"][index]
        placed = above @ _placed(node)
        if "mesh" in node:
            found["nodes"].append(node.get("name") or f"node {index}")
            for points, faces, colour, rough, metal, called in surfaces(node["mesh"]):
                if not len(faces):
                    continue
                mesh = trimesh.Trimesh(points, faces, process=False)
                mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=colour, roughnessFactor=rough, metallicFactor=metal))
                # What the model calls the part and its finish: all a published model says of what a surface is.
                mesh.metadata["label"] = " ".join(filter(None, (node.get("name"), called)))
                scene.add_geometry(mesh, geom_name=f"surface_{found['surfaces']:03d}", node_name=f"surface_{found['surfaces']:03d}", transform=placed)
                found["surfaces"] += 1
        for child in node.get("children", ()):
            walk(child, placed)

    for root in document["scenes"][document.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    if not found["surfaces"]:
        raise ValueError("这个 GLB 里没有可以画出来的三角面")
    return scene, found
