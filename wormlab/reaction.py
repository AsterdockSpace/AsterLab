"""How a free-floating host answers the arm.

With nothing acting on the host and the robot from outside, their total
momentum stays what it was: zero, from rest. Whatever the joints do, the host
moves just enough to keep it so. That makes the host's motion a matter of
geometry: it depends on the path the joints take, not on how fast they take it.
"""
from __future__ import annotations

import itertools

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import rotation_vector

# Joint-space step between evaluations when a path is followed.
STEP_RAD = np.deg2rad(4)
# Loops for turning the host back: every pair of joints is tried at the survey
# size, and the most promising pairs at each of the other sizes.
SURVEY_RAD = np.deg2rad(60)
SIZES_RAD = np.deg2rad([20, 45, 90, 135])
REFINED = 6


class Reaction:
    def __init__(self, physics, support, anchor, host_mass_kg, offset=(0, 0, 0)):
        # How far the host already stands turned from its initial attitude, as a rotation vector.
        self.offset = np.asarray(offset, dtype=float).copy()
        self.physics = physics
        self.support = support
        self.anchor = np.asarray(anchor, dtype=float).copy()
        physics.set_host(floating=True, mass_kg=host_mass_kg)
        model = self.model = physics.model
        self.data = mujoco.MjData(model)
        self.end = int(model.eq_obj1id[physics.eq_ids[support]])
        self.host = physics.host_body
        # The joints are given; the robot's base and the host follow from them.
        self.followers = np.r_[0:6, physics.host_vadr:physics.host_vadr + 6]
        self._jacobians = np.zeros((6, 3, model.nv))
        self._cache = {}

    def rates(self, q):
        """Host velocity per unit joint velocity: (linear, angular), each 3×7, in the host's own frame."""
        key = np.asarray(q, dtype=float).tobytes()
        found = self._cache.get(key)
        if found is not None:
            return found
        physics, model, data = self.physics, self.model, self.data
        base = physics.host_pose(data) @ physics.kin.world(q, self.support, self.anchor).a
        data.qpos[:3] = base[:3, 3]
        mujoco.mju_mat2Quat(data.qpos[3:7], base[:3, :3].ravel())
        data.qpos[physics.qadr] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        end_p, end_r, host_p, host_r, centre, angular = self._jacobians
        # The supporting end stays where it is on the host...
        point = data.xpos[self.end]
        mujoco.mj_jac(model, data, end_p, end_r, point, self.end)
        mujoco.mj_jac(model, data, host_p, host_r, point, self.host)
        # ...and the momentum of everything together stays zero.
        mujoco.mj_jacSubtreeCom(model, data, centre, 0)
        mujoco.mj_angmomMat(model, data, angular, 0)
        balance = np.vstack((end_p - host_p, end_r - host_r, centre, angular))
        follow = -np.linalg.solve(balance[:, self.followers], balance[:, physics.vadr])
        rotation = physics.host_pose(data)[:3, :3]
        found = rotation.T @ follow[6:9], follow[9:12]
        if len(self._cache) < 20000:
            self._cache[key] = found
        return found

    def turn(self, a, b):
        """Rotation vector of the host, in its own frame, as the joints go straight from a to b."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        return self.rates((a + b) / 2)[1] @ (b - a)

    def drift(self, points):
        """Host rotation over a joint path through the given points, as a rotation vector in its starting frame."""
        total = Rotation.identity()
        for a, b in zip(points[:-1], points[1:]):
            pieces = max(1, int(np.ceil(np.max(np.abs(b - a)) / STEP_RAD)))
            for i in range(pieces):
                total = total * Rotation.from_rotvec(self.turn(a + (b - a) * i / pieces, a + (b - a) * (i + 1) / pieces))
        return rotation_vector(total.as_matrix())

    def counter(self, q, needed, checker, limits, cancel=None):
        """A closed joint path from q that leaves the host turned towards `needed`.

        Going out along one joint and another and back in the same order
        brings the arm to where it began, yet the host does not come back:
        the arm answered differently on the way out and on the way home. Of
        the loops within the joint limits and clear of the scene, this takes
        the one that removes most of `needed` for the joint travel it costs.
        Returns the corner points and the turn expected, or None.
        """
        q = np.asarray(q, dtype=float)
        needed = np.asarray(needed, dtype=float)
        size = float(np.linalg.norm(needed))
        low, high = limits[:, 0] + np.deg2rad(1), limits[:, 1] - np.deg2rad(1)  # without end for a joint that turns so

        def loop(i, j, a, b):
            first, second = np.zeros(7), np.zeros(7)
            first[i], second[j] = a, b
            corners = np.array([q, q + first, q + first + second, q + second, q])
            return corners if np.all((corners >= low) & (corners <= high)) else None

        def worth(i, j, a, b):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("已取消规划")
            corners = loop(i, j, a, b)
            if corners is None:
                return None
            turn = self.drift(corners)
            return (size - float(np.linalg.norm(needed - turn))) / (2 * (abs(a) + abs(b))), corners, turn

        survey = []
        for i, j in itertools.permutations(range(7), 2):
            for a, b in itertools.product((-SURVEY_RAD, SURVEY_RAD), repeat=2):
                found = worth(i, j, a, b)
                if found is not None:
                    survey.append((float(found[2] @ needed), i, j, np.sign(a), np.sign(b)))
        # Refine a few pairs at a time, best first, until one of their loops is clear.
        survey.sort(reverse=True)
        for start in range(0, len(survey), REFINED):
            loops = []
            for _, i, j, a, b in survey[start:start + REFINED]:
                for first, second in itertools.product(SIZES_RAD, repeat=2):
                    found = worth(i, j, a * first, b * second)
                    if found is not None and found[0] > 0:
                        loops.append(found)
            for _, corners, turn in sorted(loops, key=lambda item: -item[0]):
                if all(checker.edge(a, b) for a, b in zip(corners[:-1], corners[1:])):
                    return corners, turn
        return None
