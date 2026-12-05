"""Choose among the arm's redundant solutions by posture.

Seven joints reach a six-dimensional pose in infinitely many ways. Each start
below is driven onto the target while the spare freedom descends one posture
cost, so the solutions returned are the best of their kind, in order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from .kinematics import IKResult, rotation_vector
from .planning_stats import count

# The two long links roll about their own axes. With both rolls at zero the
# three pitch axes are parallel and the arm arches in one plane.
INNER_ROLLS = (2, 4)
PITCHES = (1, 3, 5)

@dataclass(frozen=True)
class Weights:
    """What each part of the posture cost counts for."""
    twist: float = 4.0    # per rad² of inner roll
    range: float = 1.0    # per rad² away from the middle of a joint's range, growing without bound at its limits
    lift: float = 20.0    # per metre the elbow stands off the anchored surfaces
    travel: float = 1.0   # per rad² each joint turns from where the arm is now
    sweep: float = 1.0    # per m² the arm sweeps through space in doing so
    # Per rad² a free-floating host is left turned from its initial attitude,
    # about each of its own axes: roll about X, pitch about Y, yaw about Z.
    # A degree weighs like a 150° twist.
    disturb: tuple = (1e5, 1e5, 1e5)
    # Per unit of the squared share of its torque limit each joint needs to hold the posture under gravity. Nothing where there is no gravity.
    load: float = 0.0

    def __post_init__(self):
        values = [self.twist, self.range, self.lift, self.travel, self.sweep, self.load, *self.disturb]
        if len(self.disturb) != 3 or not all(np.isfinite(value) and value >= 0 for value in values):
            raise ValueError("姿态权重须为有限的非负数，基座扰动为三个轴各一个")
        object.__setattr__(self, "disturb", tuple(float(value) for value in self.disturb))


# Ways of weighing the cost that are offered by name.
MODES = {
    "少扰动": Weights(),
    "平稳": Weights(disturb=(0, 0, 0)),
    "省力": Weights(disturb=(0, 0, 0), load=60.0),
}


def outward(pose, end):
    """Normal pointing away from the surface an end is mated to."""
    return pose[:3, 2].copy() if end == "A" else -pose[:3, 2]


class Posture:
    def __init__(self, kin, support, anchor, reference, normals, reaction=None, weights=None, gravity=None):
        self.weights = weights or Weights()
        # What each joint has to hold up, where there is gravity and the cost counts it: the masses of the arm, each taken at the middle of its segment, as the simulation has them.
        self.pull = None
        if gravity is not None and self.weights.load > 0 and float(np.linalg.norm(gravity)) > 0:
            config = kin.config
            self.pull = np.outer(np.r_[config.gripper_mass["A"], config.raw["link_mass_kg"], config.gripper_mass["B"]], np.asarray(gravity, dtype=float))
            self.most = float(config["torque_limit_nm"])
        self._held = None
        # How a free-floating host answers the arm; None while the host is held.
        self.reaction = reaction
        self.kin = kin
        self.support = support
        self.anchor = anchor
        self.reference = np.asarray(reference, dtype=float)
        self.normal = np.mean(normals, axis=0)
        margin = np.deg2rad(1)
        self.low = kin.config.limits[:, 0] + margin
        self.high = kin.config.limits[:, 1] - margin
        # How far the moving side of the arm reaches from each joint axis: a
        # joint at the support swings the whole arm, one at the wrist almost nothing.
        lengths = kin.lengths
        reach = [lengths[i + 1:].sum() if support == "A" else lengths[:i].sum() for i in range(7)]
        self.sweep = self.weights.travel + self.weights.sweep * np.array(reach) ** 2
        self.disturb = np.array(self.weights.disturb)
        # A joint that turns without end has no middle to keep to and no limit to keep from.
        self.bounded = ~kin.config.continuous
        ends = np.where(self.bounded[:, None], kin.config.limits, [-1., 1.])
        self.middle = ends.mean(axis=1)
        self.half = np.diff(ends, axis=1).ravel() / 2

    def _chain(self, q):
        """World joint origins, joint axes and the free-end pose from one pass."""
        world = self.kin.world(q, self.support, self.anchor)
        axes = np.asarray(world.frames)[:, :, 2] * self.kin.config.signs[:, None]
        return world.points, axes, (world.b if self.support == "A" else world.a)

    def _moves(self, points, axes, k):
        """How world point k moves per unit of each joint, as rows."""
        moves = np.cross(axes, points[k] - points[:-1])
        if self.support == "A":
            moves[k:] = 0
            return moves
        moves[:k] = 0
        return -moves

    def lift(self, q):
        points = self._chain(q)[0]
        return float(self.normal @ ((points[3] + points[4]) / 2 - (points[0] + points[7]) / 2))

    def holding(self, q):
        """The torque each joint needs to hold the posture under gravity, as a share of its limit."""
        points, axes, _ = self._chain(q)
        at = np.vstack((points[0], (points[:-1] + points[1:]) / 2, points[7]))
        share = np.zeros(7)
        for joint in range(7):
            # Everything beyond the joint from the support hangs on it: for support A the links from this one on and end B, for support B the links before it and end A.
            hung = slice(joint + 1, 9) if self.support == "A" else slice(0, joint + 1)
            share[joint] = axes[joint] @ np.cross(at[hung] - points[joint], self.pull[hung]).sum(axis=0)
        return share / self.most

    def _holding_rates(self, q):
        """How the holding shares change with each joint, by differences; kept for the posture last asked about."""
        if self._held is None or not np.array_equal(self._held[0], q):
            here, step = self.holding(q), 1e-5
            rates = np.column_stack([(self.holding(q + step * np.eye(7)[k]) - here) / step for k in range(7)])
            self._held = (q.copy(), here, rates)
        return self._held[1], self._held[2]

    def _room(self, q):
        """Offset from the middle of each range, and the share of the range still ahead."""
        offset = np.where(self.bounded, q - self.middle, 0.)
        return offset, np.maximum(1 - (offset / self.half) ** 2, 1e-6)

    def cost(self, q):
        twist = float(q[list(INNER_ROLLS)] @ q[list(INNER_ROLLS)])
        offset, room = self._room(q)
        away = q - self.reference
        weights = self.weights
        cost = weights.twist * twist + weights.range * float(np.sum(offset ** 2 / room)) - weights.lift * self.lift(q) + float(self.sweep @ away ** 2)
        if self.reaction is not None:
            # Where the move leaves the host, not how far the move itself turns it:
            # a move that turns it back is worth more than one that leaves it be.
            turn = self.reaction.offset + self.reaction.turn(self.reference, q)
            cost += float(self.disturb @ turn ** 2)
        if self.pull is not None:
            share = self.holding(q)
            cost += self.weights.load * float(share @ share)
        return cost

    def _gradient(self, q, points, axes):
        offset, room = self._room(q)
        gradient = 2 * self.weights.range * offset / room ** 2 + 2 * self.sweep * (q - self.reference)
        gradient[list(INNER_ROLLS)] += 2 * self.weights.twist * q[list(INNER_ROLLS)]
        elbow = (self._moves(points, axes, 3) + self._moves(points, axes, 4)) / 2
        ends = (self._moves(points, axes, 0) + self._moves(points, axes, 7)) / 2
        gradient -= self.weights.lift * ((elbow - ends) @ self.normal)
        if self.reaction is not None:
            # The host's answer taken as fixed over the step: its change with posture is second order.
            answer = self.reaction.rates((self.reference + q) / 2)[1]
            gradient += 2 * answer.T @ (self.disturb * (self.reaction.offset + answer @ (q - self.reference)))
        if self.pull is not None:
            share, rates = self._holding_rates(q)
            gradient += 2 * self.weights.load * rates.T @ share
        return gradient

    def _curvature(self, q):
        offset, room = self._room(q)
        curvature = 2 * self.weights.range * self.bounded * (1 / room ** 2 + 4 * (offset / self.half) ** 2 / room ** 3) + 2 * self.sweep
        curvature[list(INNER_ROLLS)] += 2 * self.weights.twist
        curvature = np.diag(curvature)
        if self.reaction is not None:
            answer = self.reaction.rates((self.reference + q) / 2)[1]
            curvature += 2 * answer.T @ (self.disturb[:, None] * answer)
        if self.pull is not None:
            rates = self._holding_rates(q)[1]
            curvature += 2 * self.weights.load * rates.T @ rates
        return curvature

    def starts(self):
        """One start per kind of solution: as is, untwisted, flipped, and the planar arches."""
        yield self.reference
        planar = self.reference.copy()
        planar[list(INNER_ROLLS)] = 0
        yield planar
        flipped = planar.copy()
        flipped[list(PITCHES)] *= -1
        yield flipped
        for elbow in (1, -1):
            for yaw in range(-180, 180, 90):
                for wrist in (0, 180):
                    yield np.deg2rad([yaw, elbow * 45, 0, elbow * 90, 0, elbow * 45, wrist])

    def _task(self, target, q, orientation):
        """Remaining error to the target and how the joints move the free end."""
        count('residual_evaluations')
        points, axes, pose = self._chain(q)
        sign = 1 if self.support == "A" else -1
        jacobian = sign * np.vstack((np.cross(axes, pose[:3, 3] - points[:-1]).T, axes.T))
        error = target[:3, 3] - pose[:3, 3]
        if not orientation:
            return error, jacobian[:3], points, axes
        return np.r_[error, rotation_vector(target[:3, :3] @ pose[:3, :3].T)], jacobian, points, axes

    def reach(self, target, q, orientation, iterations=80):
        """The solution nearest to q, or None when there is none within the joint limits."""
        q = np.asarray(q, dtype=float).copy()
        began = q.copy()
        for _ in range(iterations):
            error, jacobian, _, _ = self._task(target, q, orientation)
            if float(np.max(np.abs(error))) < 1e-9:
                # Whole turns are the same posture; report the one inside the limits, and for a joint that turns without end the one nearest where it began.
                q = np.where(self.bounded, (q + np.pi) % (2 * np.pi) - np.pi, self.kin.config.nearest(q, began))
                return q if np.all((q >= self.low) & (q <= self.high)) else None
            move = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-8 * np.eye(len(error)), error)
            largest = float(np.max(np.abs(move)))
            if largest > .2:
                move *= .2 / largest
            q += move
        return None

    def _slide(self, target, q, orientation, most):
        """One step along the spare freedom towards a lower cost, no joint turning more than ``most``; None when there is none to take."""
        error, jacobian, points, axes = self._task(target, q, orientation)
        # Newton step on the cost within the directions that leave the end
        # where it is, weighted by the cost's curvature.
        free = np.linalg.svd(jacobian)[2][len(error):].T
        step = -free @ np.linalg.solve(free.T @ self._curvature(q) @ free, free.T @ self._gradient(q, points, axes))
        largest = float(np.max(np.abs(step)))
        if largest < 1e-4:
            return None
        if largest > most:
            step *= most / largest
        return self.reach(target, q + step, orientation, iterations=8)

    def ease(self, target, q, orientation, most=.01):
        """A solution moved one short step along the spare freedom towards a lower cost.

        For a target that is led by hand: the arm keeps a good posture as it
        goes, a little at a time, instead of ending wherever the nearest
        solution to each small move leaves it.
        """
        q = np.asarray(q, dtype=float)
        moved = self._slide(target, q, orientation, most)
        if moved is None:
            return q
        # The same posture, within a whole turn of where each joint is.
        moved = q + (moved - q + np.pi) % (2 * np.pi) - np.pi
        if np.max(np.abs(moved - q)) > .2 or not np.all((moved >= self.low) & (moved <= self.high)) or self.cost(moved) >= self.cost(q) - 1e-9:
            return q
        return moved

    def settle(self, target, q, orientation, cancel=None):
        """Slide a solution along the spare freedom to the nearest cost minimum."""
        cost = self.cost(q)
        for _ in range(200):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("已取消规划")
            moved = self._slide(target, q, orientation, .06)
            if moved is None or np.max(np.abs(moved - q)) > .2:
                break
            lower = self.cost(moved)
            if lower >= cost - 1e-9:
                break
            q, cost = moved, lower
        return q

    def solutions(self, target, orientation=True, cancel=None):
        """Distinct solutions for the target, best posture first."""
        def distinct(q, others):
            return all(np.max(np.abs(q - other)) > np.deg2rad(5) for other in others)
        reached = []
        for start in self.starts():
            count('optimizer_attempts')
            q = self.reach(target, start, orientation)
            # The way round that is shorter from where the arm is.
            q = None if q is None else self.kin.config.nearest(q, self.reference)
            if q is not None and distinct(q, reached):
                reached.append(q)
        settled = []
        for q in reached:
            q = self.settle(target, q, orientation, cancel)
            if distinct(q, settled):
                settled.append(q)
        found = []
        for q in sorted(settled, key=self.cost):
            ik = self.kin.solve(target, q, self.support, self.anchor, orientation=orientation, max_attempts=1, cancel=cancel, local=True)
            if ik.success:
                found.append(IKResult(True, ik.q, ik.position_error_m, ik.orientation_error_rad, 1, ik.elapsed_s, "按姿态代价选出的逆解"))
        return found
