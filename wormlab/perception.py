"""L4 structured-light 3D point-cloud pose estimation for anchors and sockets.

Given an end camera's RGB frame, camera intrinsics, near-range metric depth map
and the robot's own reckoned camera pose in the scene frame, this module
unprojects the structured-light point cloud (using exact OpenGL pixel centers
``(u + 0.5, v + 0.5)`` and silhouette-jump filtering) around a target's nominal
pose and recovers sub-millimetre thermal / mounting offsets without consulting
hidden simulation truth.
"""
from __future__ import annotations

import numpy as np

from .kinematics import pose_error, transform
from .objects import BORE_RADIUS_M, FUNNEL_M, WALL_M

#: Minimum depth (m) past the recessed lens to clear the robot's own gripper housing.
SELF_HOUSING_CLEAR_M = .038
MAX_SENSE_DEPTH_M = .55


def unproject_point_cloud(rgb, depth_m, intrinsics, camera_scene_pose, *, min_z=SELF_HOUSING_CLEAR_M, max_z=MAX_SENSE_DEPTH_M):
    """Unproject smooth interior depth pixels into 3D points in the reckoned scene frame."""
    depth = np.asarray(depth_m, dtype=np.float64)
    image = np.asarray(rgb, dtype=np.uint8)
    gy, gx = np.gradient(depth)
    smooth = np.hypot(gx, gy) < .0025
    k = np.asarray(intrinsics, dtype=np.float64)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    valid = smooth & np.isfinite(depth) & (depth > min_z) & (depth < max_z)
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)
    zs = depth[ys, xs]
    # OpenGL pixel (x, y) samples at pixel center (x + 0.5, y + 0.5).
    cam_pts = np.column_stack((((xs + .5) - cx) * zs / fx, ((ys + .5) - cy) * zs / fy, zs))
    cam_pose = np.asarray(camera_scene_pose, dtype=np.float64)
    scene_pts = cam_pts @ cam_pose[:3, :3].T + cam_pose[:3, 3]
    return scene_pts, image[ys, xs]


def _fit_ring_center(xy):
    """Fit the 2D center of a circular / symmetric polygonal crest invariant to off-axis viewing density."""
    if len(xy) < 12:
        return .5 * (np.min(xy, axis=0) + np.max(xy, axis=0))
    x, y = xy[:, 0], xy[:, 1]
    design = np.column_stack((2. * x, 2. * y, np.ones_like(x)))
    rhs = x * x + y * y
    sol, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    center = sol[:2].copy()
    # IRLS refinement so minor discretisation / polygonal facet residuals are weighted evenly.
    for _ in range(5):
        radii = np.hypot(x - center[0], y - center[1])
        med_r = float(np.median(radii))
        weights = 1. / np.maximum(np.abs(radii - med_r), 2e-4)
        sol, *_ = np.linalg.lstsq(design * weights[:, None], rhs * weights, rcond=None)
        center = sol[:2].copy()
    bbox_mid = .5 * (np.percentile(xy, 2, axis=0) + np.percentile(xy, 98, axis=0))
    # Guard against degenerate narrow-arc conditioning by sanity-checking against the outer envelope midpoint.
    if np.linalg.norm(center - bbox_mid) > .004:
        return bbox_mid
    return center


def estimate_socket_pose(rgb, depth_m, intrinsics, camera_scene_pose, nominal_pose):
    """Estimate the live 6D pose of a connector socket from its protruding funnel crest in RGB-D."""
    nominal = np.asarray(nominal_pose, dtype=np.float64)
    pts_scene, cols = unproject_point_cloud(rgb, depth_m, intrinsics, camera_scene_pose)
    if len(pts_scene) < 20:
        raise ValueError("结构光有效点云不足，无法解算插座位姿")
    inv_nom = np.linalg.inv(nominal)
    pts_local = pts_scene @ inv_nom[:3, :3].T + inv_nom[:3, 3]
    radial = np.hypot(pts_local[:, 0], pts_local[:, 1])
    outer_r = BORE_RADIUS_M + WALL_M + FUNNEL_M + .008
    lip_band = (radial <= outer_r) & (pts_local[:, 2] >= -FUNNEL_M - .005) & (pts_local[:, 2] <= -.001)
    golden = lip_band & (cols[:, 0].astype(int) > cols[:, 2].astype(int) + 25)
    lip = pts_local[golden] if golden.sum() >= 24 else pts_local[lip_band]
    if len(lip) < 16:
        raise ValueError("未在视野内检测到完整的插座导引漏斗点云")
    # Slice the outermost protruding crest of the 8-sided funnel for a clean constant-radius ring.
    z_min = float(np.percentile(lip[:, 2], 5))
    crest = lip[lip[:, 2] <= z_min + .0025]
    offset_xy = _fit_ring_center((crest if len(crest) >= 16 else lip)[:, :2])
    refined = nominal @ transform(position=[float(offset_xy[0]), float(offset_xy[1]), 0.])
    shift_m, tilt_rad = pose_error(refined, nominal)
    return {
        "pose": refined,
        "offset_xy_m": [float(offset_xy[0]), float(offset_xy[1])],
        "shift_m": float(shift_m),
        "tilt_rad": float(tilt_rad),
        "inliers": int(len(lip)),
    }


def estimate_anchor_pose(rgb, depth_m, intrinsics, camera_scene_pose, nominal_pose, config=None):
    """Estimate the live 6D pose of an annular or 3-claw anchor from its top collar rim in RGB-D."""
    nominal = np.asarray(nominal_pose, dtype=np.float64)
    pts_scene, _ = unproject_point_cloud(rgb, depth_m, intrinsics, camera_scene_pose)
    if len(pts_scene) < 30:
        raise ValueError("结构光有效点云不足，无法解算锚点位姿")
    inv_nom = np.linalg.inv(nominal)
    pts_local = pts_scene @ inv_nom[:3, :3].T + inv_nom[:3, 3]
    cad = None if config is None else config.cad_model
    outer_r = float(cad["anchor_base"]["bore"]["outer_m"]) + .012 if cad and "anchor_base" in cad else .048
    radial = np.hypot(pts_local[:, 0], pts_local[:, 1])
    # Anchor collar stands up to +18 mm above TCP: +18 mm is a one-sided indexing tab, whereas +13 mm / +8 mm are full 360° rings.
    collar = pts_local[(radial <= outer_r) & (radial >= .010) & (pts_local[:, 2] >= -.020) & (pts_local[:, 2] <= .025)]
    if len(collar) < 20:
        raise ValueError("未在视野内检测到完整的锚座环面点云")
    ring = None
    for z_hi in np.linspace(float(collar[:, 2].max()), float(collar[:, 2].min()) + .003, 12):
        band = collar[(collar[:, 2] <= z_hi) & (collar[:, 2] >= z_hi - .0025)]
        if len(band) >= 24:
            quads = (
                (band[:, 0] > 0) & (band[:, 1] > 0),
                (band[:, 0] < 0) & (band[:, 1] > 0),
                (band[:, 0] < 0) & (band[:, 1] < 0),
                (band[:, 0] > 0) & (band[:, 1] < 0),
            )
            if all(int(q.sum()) >= 5 for q in quads):
                ring = band
                break
    offset_xy = _fit_ring_center((ring if ring is not None else collar)[:, :2])
    refined = nominal @ transform(position=[float(offset_xy[0]), float(offset_xy[1]), 0.])
    shift_m, tilt_rad = pose_error(refined, nominal)
    return {
        "pose": refined,
        "offset_xy_m": [float(offset_xy[0]), float(offset_xy[1])],
        "shift_m": float(shift_m),
        "tilt_rad": float(tilt_rad),
        "inliers": int(len(ring if ring is not None else collar)),
    }
