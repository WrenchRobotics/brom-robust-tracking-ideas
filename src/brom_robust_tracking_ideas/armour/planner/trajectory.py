"""
The trajectory family ARMOUR's planner chooses from, and the joint reachable sets over each
interval of time (Section V of arXiv:2301.13308), written from the paper.

Each joint follows a degree-5 Bernstein polynomial over the planning horizon ``[0, t_f]``, where
``t = 0`` is now and ``t_f`` is the end of the plan (1 s in the paper). It starts at the joint's
current position, velocity and acceleration. For each joint j, the plan stops at rest (zero
velocity and acceleration) at ``t_f``, at a position within ``eta_j`` of where that joint is now ::

    q_j(t_f) = q_j(0) + eta_j * k_j,    k_j in [-1, 1]

Each joint gets its own k_j, and that single number is all the planner chooses for it. The robot
follows the plan only for ``t_p`` (the replanning period, shorter than ``t_f``); the next plan
starts from wherever the joint is then. If no new plan arrives, the rest of the current one brakes
the robot to a stop, so every plan ends with a fail-safe.

The six Bernstein coefficients (control points) are not points the plan passes through at given
times: they are weights. Only the first and last lie on the curve, at ``t = 0`` and ``t = t_f``.

The horizon is cut into ``n_intervals`` equal intervals. Over each, the desired position,
velocity and acceleration of every joint, for every k, are polynomial zonotopes in two named
indeterminates: one for time within the interval and one for k_j. Fixing k_j ("slicing") gives
the sets of a single plan, which is how the planner checks its constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

from .polynomial_zonotope import PolyZonotope

DEGREE = 5


@dataclass(frozen=True)
class Indeterminates:
    """
    The ids of the named indeterminates, for a robot with ``n_joints`` joints:
    0 is time within an interval, then one k_j per joint, then one position-error and one
    velocity-error indeterminate per joint (for the tracking-error bound), then three per link
    for the points of the link's box (for link occupancy).
    """

    n_joints: int

    @property
    def time(self) -> int:
        return 0

    def k(self, joint: int) -> int:
        return 1 + joint

    def position_error(self, joint: int) -> int:
        return 1 + self.n_joints + joint

    def velocity_error(self, joint: int) -> int:
        return 1 + 2 * self.n_joints + joint

    def link_box(self, link: int, axis: int) -> int:
        """The indeterminate for where a point sits along one axis of a link's box."""
        return 1 + 3 * self.n_joints + 3 * link + axis

    @property
    def all_k(self) -> List[int]:
        return [self.k(j) for j in range(self.n_joints)]


def bernstein_coefficients(
    q0: float, v0: float, a0: float, q_final: float, t_f: float
) -> np.ndarray:
    """
    The six Bernstein coefficients of the trajectory, in normalized time s = t / t_f, that
    starts at (q0, v0, a0) and stops at rest at q_final. They come from the Bernstein
    polynomial's end derivatives:
    q(0) = b0, q'(0) = 5 (b1 - b0), q''(0) = 20 (b2 - 2 b1 + b0), and the mirror images at
    s = 1; d/ds = t_f d/dt.
    """
    b0 = q0
    b1 = b0 + t_f * v0 / 5.0
    b2 = t_f**2 * a0 / 20.0 + 2.0 * b1 - b0
    return np.array([b0, b1, b2, q_final, q_final, q_final])


def bernstein_to_power(beta: Sequence[float]) -> np.ndarray:
    """
    The power-basis coefficients ``a`` (``q(s) = sum_m a[m] s^m``) of a degree-5 Bernstein
    polynomial with coefficients ``beta``.
    """
    a = np.zeros(DEGREE + 1)
    for l, b in enumerate(beta):
        # C(5, l) s^l (1 - s)^(5 - l) = C(5, l) sum_r C(5 - l, r) (-1)^r s^(l + r)
        for r in range(DEGREE - l + 1):
            a[l + r] += b * comb(DEGREE, l) * comb(DEGREE - l, r) * (-1) ** r
    return a


@dataclass
class JointTrajectoryFamily:
    """
    *Description*

    The trajectories every joint may follow from its current state.

    *Attributes*

    q0, v0, a0: np.ndarray
        Each joint's position (rad), velocity (rad/s) and acceleration (rad/s^2) at the start.
    eta: np.ndarray
        How far each joint may move in the plan (rad): q_j(t_f) = q0_j + eta_j k_j. The paper
        uses pi/48.
    t_f: float
        The planning horizon (s); the paper uses 1 s.
    """

    q0: np.ndarray
    v0: np.ndarray
    a0: np.ndarray
    eta: np.ndarray
    t_f: float = 1.0

    def __post_init__(self):
        self.q0, self.v0, self.a0 = (
            np.atleast_1d(np.asarray(x, dtype=float))
            for x in (self.q0, self.v0, self.a0)
        )
        n = self.q0.shape[0]
        self.eta = np.broadcast_to(np.asarray(self.eta, dtype=float), (n,)).copy()
        if self.v0.shape != (n,) or self.a0.shape != (n,):
            raise ValueError("q0, v0 and a0 need one entry per joint")
        if self.t_f <= 0:
            raise ValueError(f"t_f must be positive, got {self.t_f}")
        self.ids = Indeterminates(n)

    @property
    def n_joints(self) -> int:
        return self.q0.shape[0]

    def _power(self, joint: int, k: float) -> np.ndarray:
        beta = bernstein_coefficients(
            self.q0[joint],
            self.v0[joint],
            self.a0[joint],
            self.q0[joint] + self.eta[joint] * k,
            self.t_f,
        )
        return bernstein_to_power(beta)

    def _power_affine_in_k(self, joint: int):
        """The power coefficients as a + k * d (they are affine in k)."""
        a = self._power(joint, 0.0)
        return a, self._power(joint, 1.0) - a

    def evaluate(self, k: Sequence[float], t: float):
        """Each joint's desired position, velocity and acceleration at time ``t`` for plan ``k``."""
        s = float(t) / self.t_f
        k = np.broadcast_to(np.asarray(k, dtype=float), (self.n_joints,))
        q, v, a = (np.zeros(self.n_joints) for _ in range(3))
        for j in range(self.n_joints):
            p = np.polynomial.Polynomial(self._power(j, k[j]))
            q[j] = p(s)
            v[j] = p.deriv(1)(s) / self.t_f
            a[j] = p.deriv(2)(s) / self.t_f**2
        return q, v, a

    def reachable_sets(
        self, n_intervals: int
    ) -> List[Dict[str, Union[Tuple[float, float], List[PolyZonotope]]]]:
        """
        *Description*

        Over each of ``n_intervals`` equal intervals of ``[0, t_f]``, a polynomial zonotope per
        joint for the desired position, velocity and acceleration, for every time in the
        interval and every k_j in [-1, 1]. Each set depends on the time indeterminate and on
        that joint's k_j. They are exact: the trajectory is a polynomial in time and k.

        *Returns*

        A list (one entry per interval) of dicts with keys "position", "velocity" and
        "acceleration", each a list of one-dimensional sets (one per joint), and "time", the
        interval's (start, end).
        """
        if n_intervals < 1:
            raise ValueError("n_intervals must be at least 1")
        ds = 1.0 / n_intervals
        out = []
        for i in range(n_intervals):
            # s = (i + 1/2) ds + (ds / 2) x_t
            s = PolyZonotope(
                [(i + 0.5) * ds], G=[[0.5 * ds]], E=[[1]], ids=(self.ids.time,)
            )
            entry = {
                "time": (i * ds * self.t_f, (i + 1) * ds * self.t_f),
                "position": [],
                "velocity": [],
                "acceleration": [],
            }
            for j in range(self.n_joints):
                base, slope = self._power_affine_in_k(j)
                k = PolyZonotope([0.0], G=[[1.0]], E=[[1]], ids=(self.ids.k(j),))
                for key, order, scale in (
                    ("position", 0, 1.0),
                    ("velocity", 1, 1.0 / self.t_f),
                    ("acceleration", 2, 1.0 / self.t_f**2),
                ):
                    pb = (
                        np.polynomial.Polynomial(base).deriv(order).coef
                        if order
                        else base
                    )
                    ps = (
                        np.polynomial.Polynomial(slope).deriv(order).coef
                        if order
                        else slope
                    )
                    entry[key].append(_horner(pb, ps, s, k).scale(scale))
            out.append(entry)
        return out

    def batched_reachable_sets(self, n_intervals: int) -> Dict[str, object]:
        """
        *Description*

        The same sets as ``reachable_sets``, with every interval as one batch member (see
        ``PolyZonotope``), so the sets of all intervals are computed and carried through the
        planner at once.

        *Returns*

        A dict with "position", "velocity" and "acceleration", each a list (one per joint) of
        one-dimensional sets with batch shape (n_intervals,), and "times", an array of shape
        (n_intervals, 2) of each interval's start and end.
        """
        if n_intervals < 1:
            raise ValueError("n_intervals must be at least 1")
        ds = 1.0 / n_intervals
        middles = (np.arange(n_intervals) + 0.5) * ds
        s = PolyZonotope(
            middles[:, None],
            G=np.full((n_intervals, 1, 1), 0.5 * ds),
            E=[[1]],
            ids=(self.ids.time,),
        )
        out = {
            "times": np.column_stack([middles - 0.5 * ds, middles + 0.5 * ds])
            * self.t_f,
            "position": [],
            "velocity": [],
            "acceleration": [],
        }
        for j in range(self.n_joints):
            base, slope = self._power_affine_in_k(j)
            k = PolyZonotope([0.0], G=[[1.0]], E=[[1]], ids=(self.ids.k(j),))
            for key, order, scale in (
                ("position", 0, 1.0),
                ("velocity", 1, 1.0 / self.t_f),
                ("acceleration", 2, 1.0 / self.t_f**2),
            ):
                pb = np.polynomial.Polynomial(base).deriv(order).coef if order else base
                ps = (
                    np.polynomial.Polynomial(slope).deriv(order).coef
                    if order
                    else slope
                )
                out[key].append(_horner(pb, ps, s, k).scale(scale))
        return out


def _horner(
    base: np.ndarray, slope: np.ndarray, s: PolyZonotope, k: PolyZonotope
) -> PolyZonotope:
    """sum_m (base[m] + k slope[m]) s^m, for sets s and k (exact)."""
    result = PolyZonotope.point([0.0])
    for m in range(len(base) - 1, -1, -1):
        coefficient = k.scale(slope[m]) + base[m]
        result = result * s + coefficient
    return result


def with_tracking_error(
    desired_position: Sequence[PolyZonotope],
    desired_velocity: Sequence[PolyZonotope],
    position_error: Sequence[float],
    velocity_error: Sequence[float],
    ids: Indeterminates,
):
    """
    *Description*

    The sets the real joints stay in, given the tracking controller's bound on how far they can
    be from the desired trajectory (Section VII's guarantee): q_j = q_d,j + eps_p,j x_ep,j and
    dq_j = dq_d,j + eps_v,j x_ev,j, each error a named indeterminate of its own.
    """
    position, velocity = [], []
    for j, (qd, vd) in enumerate(zip(desired_position, desired_velocity)):
        position.append(
            qd
            + PolyZonotope(
                [0.0], G=[[position_error[j]]], E=[[1]], ids=(ids.position_error(j),)
            )
        )
        velocity.append(
            vd
            + PolyZonotope(
                [0.0], G=[[velocity_error[j]]], E=[[1]], ids=(ids.velocity_error(j),)
            )
        )
    return position, velocity
