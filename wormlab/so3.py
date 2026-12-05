"""Rotations as matrices and as rotation vectors, in NumPy alone.

The export, the tag reading and the policy wire are read in the training
environment, which has no SciPy. What they need of rotations is here, once.
"""
from __future__ import annotations

import numpy as np


def skew(vector):
    """The matrix that crosses a vector into another: ``skew(a) @ b == np.cross(a, b)``."""
    x, y, z = np.asarray(vector, dtype=np.float64)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rotation(vector):
    """The rotation matrix of a rotation vector (rad)."""
    vector = np.asarray(vector, dtype=np.float64)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-9:
        return np.eye(3) + skew(vector)
    k = skew(vector / angle)
    return np.eye(3) + np.sin(angle) * k + (1. - np.cos(angle)) * (k @ k)


def quaternion_rotation(wxyz):
    """The rotation matrix of a unit quaternion given scalar first."""
    w, x, y, z = np.asarray(wxyz, dtype=np.float64) / np.linalg.norm(wxyz)
    return np.array([
        [1. - 2. * (y * y + z * z), 2. * (x * y - w * z), 2. * (x * z + w * y)],
        [2. * (x * y + w * z), 1. - 2. * (x * x + z * z), 2. * (y * z - w * x)],
        [2. * (x * z - w * y), 2. * (y * z + w * x), 1. - 2. * (x * x + y * y)],
    ])


def rotvec(matrix):
    """The rotation vector (rad) of a rotation matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    twice = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]], dtype=np.float64)
    angle = float(np.arccos(np.clip((np.trace(matrix) - 1.) * .5, -1., 1.)))
    if angle < 1e-7:
        return .5 * twice
    if angle > np.pi - 1e-4:
        # Near half a turn the antisymmetric part vanishes: take the axis from the diagonal, its signs from the off-diagonal.
        axis = np.sqrt(np.maximum((np.diag(matrix) + 1.) * .5, 0.))
        if matrix[0, 1] + matrix[1, 0] < 0:
            axis[1] = -axis[1]
        if matrix[0, 2] + matrix[2, 0] < 0:
            axis[2] = -axis[2]
        return axis / max(float(np.linalg.norm(axis)), 1e-12) * angle
    return twice * (angle / (2. * np.sin(angle)))
