"""What an end's camera reads off the nested tag on an anchor or a socket.

The flight arm has one close-range camera in each end and no depth sensor.
Every anchor and socket carries two square tags of known size, one inside the
other: the outer is read from the mouth of the funnel inward, the inner once
the end is too near for the outer. A detector finds the four corners of the
tag in view and solves for where the tag stands.

This module stands in for that detector in simulation. From where the tag truly
stands it gives what a detector would, with a detector's failings. Corners are
found to a fraction of a pixel, so the offset across is known well and depth
and tilt worse, the more so the smaller the tag is in the picture. A tag too
near, too small, seen too much from the side, cut by the edge of the picture or
lost in the sun's reflection is not read. And readings are lost in bursts.

A reading is eight numbers, ``[x, y, z, rx, ry, rz, visible, confidence]``:
the tag's pose in the end's outward docking frame (m, and a rotation vector in
rad), whether a tag was read, and ``exp(-error_px / 2)`` of how well the solved
pose puts the corners back where they were found. All eight are zero when no
tag is read: a stale or invented pose is never passed on.

A tag's own frame is the docking frame of an end seated on its anchor, so a
reading says where the end has to go. NumPy only: the export and the policy
server read this module in the training environment.
"""
from __future__ import annotations

import numpy as np

from .so3 import rotation, rotvec, skew

#: Side of each tag (m), and the gap between the docking mouth and the tag below which it is no longer read:
#: the outer has left the picture of a close-range lens, the inner lies in the shadow of the centre hole.
TAGS = ((.036, .025), (.010, .008))
#: A tag whose shortest side spans fewer pixels than this cannot be decoded.
MIN_SIDE_PX = 10.
#: A tag seen further from square-on than this is not read.
MOST_TILT_RAD = np.deg2rad(70.)
#: The sun's reflection off a tag blinds the camera when it comes back within this of the line of sight.
GLARE_CONE_RAD = np.deg2rad(15.)
#: Readings are lost for this long at a time, s.
BURST_S = .5
#: Turns an anchor's pose (+Z out of the surface) into its tag's frame (+Z into the anchor), the docking frame of an end seated on it.
FACE = np.diag([1., -1., -1., 1.])

SQUARE = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
EMPTY = np.zeros(8, dtype=np.float32)


def lost(time_s, share, seed=0):
    """Whether the detector has lost the tag at this instant. Losses come in bursts of ``BURST_S``, and ``share`` of the bursts are lost; the same instant always gives the same answer."""
    if share <= 0:
        return False
    return bool(np.random.default_rng([int(seed), int(np.floor(time_s / BURST_S))]).random() < share)


def detect(tag, focal_px, picture, recess_m, *, noise_px=0., rng=None, sun=None):
    """Where a detector puts a tag that stands at ``tag`` in the camera's optical frame (+X right, +Y down, +Z forward).

    ``picture`` is the width and height the detector reads, px, its centre on
    the optical axis; ``recess_m`` how far the lens sits behind the docking
    mouth; ``sun`` the direction towards the sun in the same frame, when there
    is one. Returns the solved pose (4x4) and the confidence, or None when no
    tag is read.
    """
    tag = np.asarray(tag, dtype=np.float64)
    turn, origin = tag[:3, :3], tag[:3, 3]
    distance = float(np.linalg.norm(origin))
    if distance < 1e-9:
        return None
    back, facing = -origin / distance, -turn[:, 2]
    if facing @ back < np.cos(MOST_TILT_RAD):
        return None
    if sun is not None:
        sun = np.asarray(sun, dtype=np.float64) / np.linalg.norm(sun)
        if facing @ sun > 0 and (2. * (facing @ sun) * facing - sun) @ back > np.cos(GLARE_CONE_RAD):
            return None
    half = .5 * np.asarray(picture, dtype=np.float64)
    for side, near in TAGS:
        corners = .5 * side * SQUARE
        seen = corners @ turn.T + origin
        if origin[2] - recess_m < near or (seen[:, 2] <= 1e-6).any():
            continue
        found = focal_px * seen[:, :2] / seen[:, 2:]
        if (np.abs(found) <= half).all() and np.linalg.norm(found - np.roll(found, 1, axis=0), axis=1).min() >= MIN_SIDE_PX:
            break
    else:
        return None
    if noise_px <= 0:
        return tag.copy(), 1.
    slip = (rng or np.random.default_rng()).normal(0., noise_px, 8)
    # How each corner moves in the picture when the tag is nudged, in its own frame, by three small shifts and three small turns.
    moves = np.vstack([
        focal_px / z * np.array([[1., 0., -x / z], [0., 1., -y / z]]) @ turn @ np.c_[np.eye(3), -skew(corner)]
        for corner, (x, y, z) in zip(corners, seen)
    ])
    # A detector solves for the pose that best explains the corners it found. To first order that is the true pose nudged by this much.
    nudge = np.linalg.lstsq(moves, slip, rcond=None)[0]
    left = (slip - moves @ nudge).reshape(4, 2)
    solved = tag.copy()
    solved[:3, :3] = turn @ rotation(nudge[3:])
    solved[:3, 3] = origin + turn @ nudge[:3]
    return solved, float(np.exp(-.5 * np.sqrt(np.mean(np.sum(left * left, axis=1)))))


def reading(found, recess_m):
    """The eight numbers of a reading from what ``detect`` returned, in the docking frame of an end whose lens is taken to sit ``recess_m`` behind its mouth on the docking axis."""
    if found is None:
        return EMPTY.copy()
    pose, confidence = found
    return np.r_[pose[:3, 3] - [0., 0., recess_m], rotvec(pose[:3, :3]), 1., confidence].astype(np.float32)
