"""The displayed model, and how it moved, written out for a viewer that has no simulation.

A browser can draw the robot and its scene as the window does without working
out where anything is. It is handed the model the window draws
(``wormlab.twin_model/1``): the bodies, the shapes on them, their meshes,
materials and textures. And for a recorded episode it is handed where every
body stood at each sample (``wormlab.twin_motion/1``), as measured and as
commanded. It only has to put each body where a sample says.

Both are read off the model the simulation built, and off the way the window
shows a recording, so a viewer cannot come to draw something else. Nothing here
knows what a robot is: a new model, scene or work part appears in a viewer
without a line changed there.

Poses are a position and a unit quaternion, scalar first, in the world frame, in
metres, +Z up. A shape's pose is in the frame of its body. A texture point
counts from the top left corner of its picture, as a picture file is stored.

What lies round the scene is not a shape on a body: the sky, the ground that
goes on beyond the scene, the light. The model says which place it is in
(``environment``) and what a viewer needs to draw these as the window does.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
import numpy as np

from . import environment
from .config import ROOT

MODEL = "wormlab.twin_model/1"
MOTION = "wormlab.twin_motion/1"
SHAPES = {mujoco.mjtGeom.mjGEOM_SPHERE: "sphere", mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule", mujoco.mjtGeom.mjGEOM_ELLIPSOID: "ellipsoid",
          mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder", mujoco.mjtGeom.mjGEOM_BOX: "box", mujoco.mjtGeom.mjGEOM_MESH: "mesh"}
#: The groups of shapes a view draws. The others are what the robot is checked against, not what it looks like.
DRAWN = (0, 1, 2)
UNSET = np.array([.5, .5, .5, 1.])


def poses(physics):
    """Where every body of the model stands now: one row of position and quaternion for each."""
    return np.c_[physics.data.xpos, physics.data.xquat]


def _mesh(model, index):
    """A mesh as a viewer takes it: one normal and one texture point to each vertex."""
    faces = slice(model.mesh_faceadr[index], model.mesh_faceadr[index] + model.mesh_facenum[index])
    at = lambda start, count: slice(start[index], start[index] + count[index])
    points, normals = model.mesh_vert[at(model.mesh_vertadr, model.mesh_vertnum)], model.mesh_normal[at(model.mesh_normaladr, model.mesh_normalnum)]
    mapped = model.mesh_texcoordadr[index] >= 0 and model.mesh_texcoordnum[index] > 0
    corners = [model.mesh_face[faces].ravel(), model.mesh_facenormal[faces].ravel()] + ([model.mesh_facetexcoord[faces].ravel()] if mapped else [])
    # The model names a point, a normal and a texture point for each corner of a face separately; a vertex is each distinct combination.
    distinct, corner = np.unique(np.stack(corners, axis=1), axis=0, return_inverse=True)
    return {"vertices": points[distinct[:, 0]].astype(np.float32), "normals": normals[distinct[:, 1]].astype(np.float32),
            "uv": model.mesh_texcoord[at(model.mesh_texcoordadr, model.mesh_texcoordnum)][distinct[:, 2]].astype(np.float32) if mapped else None,
            "faces": corner.reshape(-1, 3).astype(np.uint32)}


#: The picture of the ground of the place a model is in, by the name the model has it under.
GROUND = "grid"


def surroundings(physics):
    """What lies round the scene as the model has it now: the place, its sky, its ground and the light. None for a model that is not drawn."""
    from .scene import lights

    if physics.surroundings is None:
        return None
    model, place = physics.model, environment.load(physics.surroundings)
    terrain = model.geom("terrain")
    return {
        "id": place["id"], "name": place["name"], "status": place["status"], "gravity_m_s2": place["gravity_m_s2"], "floating_base": place["floating_base"],
        # A sky is too large a picture to be written beside every model: it is said where in the repository it is.
        "sky": {"file": Path(os.path.relpath(place["files"]["sky"], ROOT)).as_posix(), "face_px": environment.SKY_FACE_PX,
                "faces": [{key: list(face[key]) for key in ("looks", "right", "down")} for face in environment.SKY_FACES]},
        "ground": {"texture": GROUND, "plane": bool(model.geom_rgba[terrain.id, 3] > 0), "height_m": float(model.geom_pos[terrain.id, 2]),
                   "metres_per_picture": 1., "reflectance": float(model.mat_reflectance[model.material("terrain_mat").id]),
                   "haze": [float(value) for value in model.vis.rgba.haze[:3]]},
        "light": lights(physics.scene.lighting, physics.config.cad_model is not None),
    }


def describe(physics, robot=None):
    """The model as it stands: what to write as ``wormlab.twin_model/1``, with its meshes and textures beside it by name. ``robot`` is what the robot model is called, where the caller knows."""
    model, scene = physics.model, physics.scene
    name = lambda kind, index: mujoco.mj_id2name(model, kind, int(index)) or f"{index}"
    moves = []
    for body in range(model.nbody):
        moves.append(bool(body and (model.body_jntnum[body] or model.body_mocapid[body] >= 0 or moves[model.body_parentid[body]])))
    # Work parts are on the model whether fitted or not, and come and go by a switch of their group: a viewer is told which they are.
    optional = {int(g) for _, geoms, *_ in physics._tools.values() for g in geoms} | {int(g) for geoms in physics._stored.values() for g in geoms}
    geoms, meshes, materials, textures = [], {}, {}, {}
    for g in range(model.ngeom):
        shape = SHAPES.get(int(model.geom_type[g]))
        material = int(model.geom_matid[g])
        rgba = model.mat_rgba[material] if material >= 0 and np.allclose(model.geom_rgba[g], UNSET) else model.geom_rgba[g]
        if shape is None or rgba[3] <= 0 or (int(model.geom_group[g]) not in DRAWN and g not in optional):
            continue
        entry = {"name": name(mujoco.mjtObj.mjOBJ_GEOM, g), "body": int(model.geom_bodyid[g]), "type": shape, "size": model.geom_size[g].tolist(),
                 "position": model.geom_pos[g].tolist(), "quaternion": model.geom_quat[g].tolist(), "rgba": np.asarray(rgba, dtype=float).tolist(),
                 "material": None, "mesh": None, "optional": g in optional}
        if shape == "mesh":
            entry["mesh"] = name(mujoco.mjtObj.mjOBJ_MESH, model.geom_dataid[g])
            if entry["mesh"] not in meshes:
                meshes[entry["mesh"]] = _mesh(model, int(model.geom_dataid[g]))
        if material >= 0:
            entry["material"] = name(mujoco.mjtObj.mjOBJ_MATERIAL, material)
            picture = int(model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB])
            flat = picture >= 0 and int(model.tex_type[picture]) == mujoco.mjtTexture.mjTEXTURE_2D
            if flat and name(mujoco.mjtObj.mjOBJ_TEXTURE, picture) not in textures:
                size = (int(model.tex_height[picture]), int(model.tex_width[picture]), int(model.tex_nchannel[picture]))
                start = int(model.tex_adr[picture])
                textures[name(mujoco.mjtObj.mjOBJ_TEXTURE, picture)] = model.tex_data[start:start + int(np.prod(size))].reshape(size).copy()
            materials[entry["material"]] = {"rgba": model.mat_rgba[material].tolist(), "specular": float(model.mat_specular[material]),
                                            "shininess": float(model.mat_shininess[material]), "reflectance": float(model.mat_reflectance[material]),
                                            "emission": float(model.mat_emission[material]), "texture": name(mujoco.mjtObj.mjOBJ_TEXTURE, picture) if flat else None,
                                            "texture_repeat": model.mat_texrepeat[material].tolist(), "texture_uniform": bool(model.mat_texuniform[material])}
        geoms.append(entry)
    around = surroundings(physics)
    if around is not None and GROUND not in textures:
        # The ground beyond the scene is drawn with this picture whether or not a floor of the scene's own is.
        picture = model.texture(GROUND).id
        size, start = (int(model.tex_height[picture]), int(model.tex_width[picture]), int(model.tex_nchannel[picture])), int(model.tex_adr[picture])
        textures[GROUND] = model.tex_data[start:start + int(np.prod(size))].reshape(size).copy()
    return {
        "schema": MODEL, "units": "m", "up": "+z", "quaternion": "wxyz",
        "robot": robot, "robot_config_sha256": physics.config.sha256, "scene_id": scene.id, "environment": around,
        "bodies": [{"name": name(mujoco.mjtObj.mjOBJ_BODY, body), "parent": int(model.body_parentid[body]) if body else None, "moves": moves[body]} for body in range(model.nbody)],
        "geoms": geoms, "materials": materials,
        "meshes": {key: {"vertices": len(mesh["vertices"]), "faces": len(mesh["faces"]), "uv": mesh["uv"] is not None} for key, mesh in meshes.items()},
        "textures": {key: {"file": f"textures/{key}.png", "width": int(picture.shape[1]), "height": int(picture.shape[0])} for key, picture in textures.items()},
        "sites": {name(mujoco.mjtObj.mjOBJ_SITE, site): {"body": int(model.site_bodyid[site]), "position": model.site_pos[site].tolist(), "quaternion": model.site_quat[site].tolist()}
                  for site in range(model.nsite)},
        "anchors": [{"id": anchor.id, "name": anchor.name, "body": int(model.body(f"anchor_slot_{index}").id), "surface": anchor.surface, "surveyed": bool(getattr(anchor, "surveyed", True))}
                    for index, anchor in enumerate(scene.anchors)],
        "pose": poses(physics).round(9).tolist(),
    }, meshes, textures


def write_model(physics, out, robot=None):
    """Write the model into a folder: ``model.json``, its meshes as ``meshes.glb`` with each mesh under its own name, and its textures as PNG files. Returns what was described."""
    import trimesh
    from PIL import Image

    out = Path(out)
    (out / "textures").mkdir(parents=True, exist_ok=True)
    described, meshes, textures = describe(physics, robot)
    library = trimesh.Scene()
    for key, mesh in meshes.items():
        solid = trimesh.Trimesh(mesh["vertices"], mesh["faces"], vertex_normals=mesh["normals"], process=False)
        if mesh["uv"] is not None:
            # trimesh keeps a texture point from the bottom of the picture and turns it over when it writes glTF, which counts from the top as the model does.
            solid.visual = trimesh.visual.TextureVisuals(uv=np.c_[mesh["uv"][:, 0], 1. - mesh["uv"][:, 1]])
        library.add_geometry(solid, node_name=key, geom_name=key)
    (out / "meshes.glb").write_bytes(library.export(file_type="glb", include_normals=True))
    for key, picture in textures.items():
        Image.fromarray(picture.squeeze()).save(out / "textures" / f"{key}.png")
    (out / "model.json").write_text(json.dumps(described, ensure_ascii=False), encoding="utf-8")
    return described


def write_motion(episode, out):
    """Write a recorded episode into a folder for a viewer: the model it was recorded with, and where every body stood at each sample.

    ``motion.json`` says which bodies are given (those that at some sample stand elsewhere than in the model), the time of each sample,
    which of the model's optional shapes are in place at each, and how ``motion.f32`` is laid out: little-endian 32-bit floats, first
    the poses as measured, sample by sample and body by body, seven numbers each, then the same as commanded.
    """
    from .backend import ReplayBackend
    from .controller import Controller

    episode, out = Path(episode), Path(out)
    backend = ReplayBackend.open(episode)
    shown_by = Controller(backend.physics.config, backend.scene, backend=backend)
    physics = shown_by.physics
    told = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
    described = write_model(physics, out, (told.get("demonstration") or {}).get("robot"))
    optional = [index for index, geom in enumerate(described["geoms"]) if geom["optional"]]
    named = [int(physics.model.geom(described["geoms"][index]["name"]).id) for index in optional]
    measured, commanded, shown = [], [], []
    for index, row in enumerate(backend.rows):
        # The window shows a recorded sample this way; so does a viewer.
        shown_by.show_sample(index)
        measured.append(poses(physics))
        shown.append([int(physics.model.geom_group[g] in DRAWN) for g in named])
        support = row["support"]
        physics.place(np.asarray(row["command_q_rad"], dtype=float), support, np.asarray(row[f"tcp_{support}_world"], dtype=float))
        commanded.append(poses(physics))
    measured, commanded = np.asarray(measured, dtype=np.float32), np.asarray(commanded, dtype=np.float32)
    still = np.asarray(described["pose"], dtype=np.float32)
    given = [body for body in range(len(still)) if np.abs(measured[:, body] - still[body]).max() > 1e-6 or np.abs(commanded[:, body] - still[body]).max() > 1e-6]
    (out / "motion.f32").write_bytes(np.concatenate([measured[:, given], commanded[:, given]]).astype("<f4").tobytes())
    motion = {
        "schema": MOTION, "episode": episode.name, "observation_sha256": told.get("observation_sha256"), "outcome": told.get("outcome"),
        "model": {"robot": described["robot"], "robot_config_sha256": described["robot_config_sha256"], "scene_id": described["scene_id"]},
        "samples": len(backend.rows), "time_s": [float(row["sim_time_s"]) for row in backend.rows], "sample_index": [int(row.get("sample_index", index)) for index, row in enumerate(backend.rows)],
        "bodies": given, "optional_geoms": optional, "shown": shown if optional else None,
        "file": "motion.f32", "layout": {"dtype": "<f4", "streams": ["measured", "commanded"], "shape": [len(backend.rows), len(given), 7], "pose": "x y z qw qx qy qz"},
    }
    (out / "motion.json").write_text(json.dumps(motion, ensure_ascii=False), encoding="utf-8")
    return motion
