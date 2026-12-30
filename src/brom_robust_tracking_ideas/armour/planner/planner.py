"""
ARMOUR's planning step (Section VI of arXiv:2301.13308), written from the paper: choose the
plan parameter k (one number per joint) whose stop is closest to a waypoint, subject to joint
position and velocity limits, torque limits and obstacles, all checked on polynomial-zonotope
sets that hold for every instant of every interval and every tracking error.

    minimize over k in [-1, 1]^n    sum_j (q0_j + eta_j k_j - waypoint_j)^2
    subject to, for every interval and joint (and link and obstacle):
        sup q_j <= upper_j,  inf q_j >= lower_j          (positions, with tracking error)
        |q'_j| <= velocity_limit_j                         (velocities, with tracking error)
        |u_j| <= effort_limit_j                            (nominal torque set +- ||W||)
        separation(link occupancy, obstacle) >= margin     (see obstacle_separation)

Every constraint is a bound of a set sliced at k, so its value and gradient in k come straight
from the set's coefficients (``sliced_bounds``). Ipopt (shipped with Drake) solves the problem.
The answer is then re-checked exactly; if it fails, or the solve fails, ``plan`` returns no plan
and the robot keeps following its previous plan, which ends at rest.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .dynamics import TorqueModel, TorqueSets, reference_sets, torque_sets
from .forward_occupancy import LinkBox, forward_kinematics, link_occupancy
from .polynomial_zonotope import PolyZonotope
from .trajectory import JointTrajectoryFamily

# ---------- bounds of a sliced set, and their gradients ----------


class SlicedForm:
    """
    *Description*

    A set prepared for evaluating its bounds, sliced at the plan parameters, many times: the
    planner builds one per constraint set and evaluates it at every Ipopt iteration. Slicing
    turns each monomial's k-part into a number; monomials whose remaining exponents are then
    equal merge (as in ``PolyZonotope.slice``), so the columns are grouped by those exponents
    once, here.
    """

    def __init__(self, pz: PolyZonotope, k_ids: Sequence[int]):
        self.pz = pz
        h = pz.G.shape[-1]
        rows = [pz.ids.index(i) if i in pz.ids else None for i in k_ids]
        self.k_exponents = np.array(
            [pz.E[r] if r is not None else np.zeros(h, dtype=int) for r in rows]
        ).reshape(len(k_ids), h)
        other = [r for r in range(len(pz.ids)) if r not in rows]
        rest = pz.E[other] if other else np.zeros((0, h), dtype=int)
        self.order = np.lexsort(rest[::-1]) if rest.shape[0] else np.arange(h)
        sorted_rest = rest[:, self.order]
        starts = np.ones(h, dtype=bool)
        if h > 1:
            starts[1:] = np.any(sorted_rest[:, 1:] != sorted_rest[:, :-1], axis=0)
        self.first = np.flatnonzero(starts)
        group_rest = sorted_rest[:, self.first]
        self.constant = np.all(
            group_rest == 0, axis=0
        )  # pure-k monomials join the center
        self.even = np.all(group_rest % 2 == 0, axis=0) & ~self.constant
        self.odd = ~self.constant & ~self.even
        self.G_sorted = pz.G[..., self.order]
        self.rest = np.abs(pz.Grest).sum(axis=-1)

    def bounds(self, k: np.ndarray):
        """Lower and upper bounds at ``k`` (shape (..., n)) and their gradients (..., n, nk)."""
        k = np.asarray(k, dtype=float)
        E = self.k_exponents[:, self.order]
        nk, h = E.shape
        powers = np.power(k[:, None], E) if nk else np.ones((0, h))
        m = np.prod(powers, axis=0) if nk else np.ones(h)
        dm = np.zeros((nk, h))
        for j in range(nk):
            d = E[j] * np.power(k[j], np.maximum(E[j] - 1, 0))
            dm[j] = d * np.prod(np.delete(powers, j, axis=0), axis=0)
        if h == 0:
            shape = self.pz.c.shape
            return (
                self.pz.c - self.rest,
                self.pz.c + self.rest,
                np.zeros(shape + (nk,)),
                np.zeros(shape + (nk,)),
            )
        g = np.add.reduceat(self.G_sorted * m, self.first, axis=-1)  # (..., n, groups)
        dg = np.add.reduceat(
            self.G_sorted[..., None, :] * dm, self.first, axis=-1
        )  # (..., n, nk, groups)
        c, even, odd, const = self.pz.c, self.even, self.odd, self.constant
        high = (
            c
            + (g * const).sum(-1)
            + (np.maximum(g, 0) * even).sum(-1)
            + (np.abs(g) * odd).sum(-1)
            + self.rest
        )
        low = (
            c
            + (g * const).sum(-1)
            + (np.minimum(g, 0) * even).sum(-1)
            - (np.abs(g) * odd).sum(-1)
            - self.rest
        )
        positive = (g > 0)[..., None, :]
        sign = np.sign(g)[..., None, :]
        dhigh = (
            (dg * const).sum(-1)
            + (dg * (positive & even)).sum(-1)
            + (dg * sign * odd).sum(-1)
        )
        dlow = (
            (dg * const).sum(-1)
            + (dg * (~positive & even)).sum(-1)
            - (dg * sign * odd).sum(-1)
        )
        return low, high, dlow, dhigh


def sliced_bounds(pz: PolyZonotope, k_ids: Sequence[int], k: np.ndarray):
    """
    *Description*

    The lower and upper bounds of ``pz`` sliced at ``k`` (one value per id in ``k_ids``), and
    their gradients in k. The bounds equal ``pz.slice_many(...).bounds()``; the gradients are
    exact wherever no generator is zero (where |.| has a corner).

    *Returns*

    low, high: arrays of shape (..., n)
    dlow, dhigh: arrays of shape (..., n, len(k_ids))
    """
    return SlicedForm(pz, k_ids).bounds(k)


# ---------- limits and settings ----------


@dataclass
class JointLimits:
    """Position limits (rad) and speed limits (rad/s) of each joint; infinite means none."""

    position_lower: np.ndarray
    position_upper: np.ndarray
    velocity: np.ndarray

    @classmethod
    def from_plant(cls, joints: Sequence) -> "JointLimits":
        return cls(
            np.array([j.position_lower_limits()[0] for j in joints]),
            np.array([j.position_upper_limits()[0] for j in joints]),
            np.array(
                [
                    min(-j.velocity_lower_limits()[0], j.velocity_upper_limits()[0])
                    for j in joints
                ]
            ),
        )


@dataclass
class PlannerSettings:
    """
    *Attributes*

    t_f: the planning horizon (s); every plan ends at rest by then. The paper uses 1 s.
    n_intervals: how many intervals the horizon is cut into for the checks.
    eta: how far each joint may move per plan (rad), one value or one per joint; the paper
        uses pi / 48.
    max_generators: dependent generators kept per set entry (see PolyZonotope.reduce).
    taylor_order: order of the cos/sin Taylor polynomials.
    collision_margin: the clearance (m) every link must keep from every obstacle.
    max_solve_seconds: Ipopt's time limit (wall clock), or None for none. Without one, a
        nearly infeasible problem can keep Ipopt busy for minutes.
    occupancy_max_generators: the same for the forward kinematics behind the link occupancy
        (the obstacle checks), or None for ``max_generators``
        (0 keeps none, so the occupancy is boxes only). Generators that are not kept
        become a box that choosing a plan cannot narrow, and on a 7-joint arm that box grows
        toward the end of each plan. On CornellTech2's Gen3, keeping 40 instead of 10 makes
        the hand's set about a fifth smaller there (0.73 m to 0.59 m across), for about twice
        the time to build the occupancy.
    """

    t_f: float = 1.0
    n_intervals: int = 50
    eta: object = np.pi / 48
    max_generators: int = 10
    taylor_order: int = 6
    collision_margin: float = 1e-3
    max_solve_seconds: Optional[float] = 10.0
    # Last, so that positional calls written before it keep their meaning
    occupancy_max_generators: Optional[int] = 40

    def __post_init__(self):
        for name in ("max_generators", "occupancy_max_generators"):
            value = getattr(self, name)
            if name == "occupancy_max_generators" and value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 0
            ):
                raise ValueError(
                    f"{name} must be a whole number of 0 or more, not {value!r}"
                )


@dataclass
class PlanSets:
    """Everything the constraints are checked on, for one start state (batched over intervals)."""

    family: JointTrajectoryFamily
    times: np.ndarray
    position: List[PolyZonotope]
    velocity: List[PolyZonotope]
    torques: TorqueSets
    occupancy: List[PolyZonotope] = field(default_factory=list)


@dataclass
class PlanResult:
    """
    The planning step's outcome. ``k`` is None when no plan was found; then the robot should
    keep following its previous plan.
    """

    k: Optional[np.ndarray]
    family: JointTrajectoryFamily
    sets: PlanSets
    constraint_values: Optional[np.ndarray]
    solve_seconds: float
    set_seconds: float
    message: str

    @property
    def succeeded(self) -> bool:
        return self.k is not None


# ---------- the planner ----------

# How far inside every constraint Ipopt is asked to stay (in each constraint's units)
SOLVER_CUSHION = 1e-6


class ArmourPlanner:
    """
    *Description*

    Plans for one arm, given the tracking controller's model (``TorqueModel``), a box around
    each link, joint limits, the tracking-error bounds, and convex obstacles.

    *Parameters*

    torque_model: TorqueModel
        From ``TorqueModel.from_controller``.
    link_boxes: list of LinkBox
        One box per joint's child body, in that body's frame.
    limits: JointLimits
    position_error, velocity_error: float or array
        The tracking controller's guaranteed error bounds (see
        ``RobustTrackingArmController.calc_tracking_error_bounds``).
    obstacles: list of (A, b)
        Convex obstacles {x : A x <= b}, with A's rows unit length (see ``box_halfspaces``).
    settings: PlannerSettings
    """

    def __init__(
        self,
        torque_model: TorqueModel,
        link_boxes: Sequence[LinkBox],
        limits: JointLimits,
        position_error,
        velocity_error,
        obstacles: Sequence[Tuple[np.ndarray, np.ndarray]] = (),
        settings: Optional[PlannerSettings] = None,
    ):
        n = torque_model.chain.n_joints
        self.model = torque_model
        self.chain = replace(torque_model.chain, link_boxes=list(link_boxes))
        self.limits = limits
        self.position_error = np.broadcast_to(
            np.asarray(position_error, dtype=float), (n,)
        ).copy()
        self.velocity_error = np.broadcast_to(
            np.asarray(velocity_error, dtype=float), (n,)
        ).copy()
        self.settings = settings or PlannerSettings()
        self.obstacles = [self._check_obstacle(A, b) for A, b in obstacles]
        #: Compute link occupancy even without obstacles (for drawing it)
        self.compute_occupancy = False

    @property
    def n_joints(self) -> int:
        return self.chain.n_joints

    @staticmethod
    def _check_obstacle(A, b):
        A = np.atleast_2d(np.asarray(A, dtype=float))
        b = np.asarray(b, dtype=float).reshape(-1)
        if A.shape != (b.shape[0], 3):
            raise ValueError(
                f"an obstacle needs A of shape (m, 3) and b of shape (m,), got {A.shape} and {b.shape}"
            )
        if not np.allclose(np.linalg.norm(A, axis=1), 1.0):
            raise ValueError(
                "an obstacle's face normals (rows of A) must be unit vectors"
            )
        return A, b

    def set_obstacles(self, obstacles: Sequence[Tuple[np.ndarray, np.ndarray]]) -> None:
        self.obstacles = [self._check_obstacle(A, b) for A, b in obstacles]

    # ----- sets -----

    def compute_sets(self, q0, v0, a0) -> PlanSets:
        """The constraint sets for plans starting from (q0, v0, a0)."""
        s = self.settings
        family = JointTrajectoryFamily(q0, v0, a0, eta=s.eta, t_f=s.t_f)
        ids, keep = family.ids, family.ids.all_k
        desired = family.batched_reachable_sets(s.n_intervals)
        q, v, v_a, vdot_a = reference_sets(
            desired["position"],
            desired["velocity"],
            desired["acceleration"],
            self.position_error,
            self.velocity_error,
            self.model.K_r,
            ids,
        )
        poses = forward_kinematics(
            self.chain, q, s.taylor_order, s.max_generators, keep
        )
        torques = torque_sets(self.model, poses, v, v_a, vdot_a, s.max_generators, keep)
        occupancy = []
        if self.obstacles or self.compute_occupancy:
            n_kept = (
                s.max_generators
                if s.occupancy_max_generators is None
                else s.occupancy_max_generators
            )
            if n_kept != s.max_generators:
                poses = forward_kinematics(self.chain, q, s.taylor_order, n_kept, keep)
            occupancy = link_occupancy(self.chain, poses, ids, n_kept, keep)
        return PlanSets(family, desired["times"], q, v, torques, occupancy)

    # ----- constraints -----

    def _constraint_terms(self, sets: PlanSets):
        """
        The constraints as (set, side, offset) with value side * bound - offset <= 0, where side
        +1 uses the upper bound and -1 the lower bound; and the obstacle groups.
        """
        L, terms = self.limits, []
        k_ids = sets.family.ids.all_k
        for j in range(self.n_joints):
            position = SlicedForm(sets.position[j], k_ids)
            velocity = SlicedForm(sets.velocity[j], k_ids)
            torque = SlicedForm(sets.torques.nominal[j], k_ids)
            if np.isfinite(L.position_upper[j]):
                terms.append((position, +1, L.position_upper[j]))
            if np.isfinite(L.position_lower[j]):
                terms.append((position, -1, -L.position_lower[j]))
            if np.isfinite(L.velocity[j]):
                terms.append((velocity, +1, L.velocity[j]))
                terms.append((velocity, -1, L.velocity[j]))
            limit = self.model.effort_limits[j]
            if np.isfinite(limit):
                margin = np.asarray(sets.torques.margin)
                terms.append((torque, +1, limit - margin))
                terms.append((torque, -1, limit - margin))
        groups = []
        for fo in sets.occupancy:
            for A, b in self.obstacles:
                groups.append(
                    ([SlicedForm(fo.linear_map(a[None]), k_ids) for a in A], b)
                )
        return terms, groups

    def evaluate_constraints(
        self, sets: PlanSets, k: np.ndarray, terms=None, groups=None
    ):
        """
        All constraint values (<= 0 means satisfied) for plan ``k``, and their gradients in k.
        """
        if terms is None:
            terms, groups = self._constraint_terms(sets)
        values, grads = [], []
        for form, side, offset in terms:
            low, high, dlow, dhigh = form.bounds(k)
            if side > 0:
                values.append(high[..., 0] - offset)
                grads.append(dhigh[..., 0, :])
            else:
                values.append(-low[..., 0] - offset)
                grads.append(-dlow[..., 0, :])
        for faces, b in groups:
            # separation = max over faces of (inf(a_i . FO) - b_i), per interval; need >= margin
            per_face = [form.bounds(k) for form in faces]
            seps = np.stack(
                [low[..., 0] - b[i] for i, (low, _, _, _) in enumerate(per_face)],
                axis=-1,
            )
            best = np.argmax(seps, axis=-1)
            dseps = np.stack([dlow[..., 0, :] for (_, _, dlow, _) in per_face], axis=-2)
            chosen = np.take_along_axis(dseps, best[..., None, None], axis=-2)[
                ..., 0, :
            ]
            values.append(self.settings.collision_margin - np.max(seps, axis=-1))
            grads.append(-chosen)
        if not values:
            return np.zeros(0), np.zeros((0, self.n_joints))
        return np.concatenate([np.ravel(v) for v in values]), np.concatenate(
            [np.reshape(g, (-1, self.n_joints)) for g in grads]
        )

    # ----- the optimization -----

    def plan(self, q0, v0, a0, waypoint) -> PlanResult:
        """
        *Description*

        Chooses k for plans starting from (q0, v0, a0) whose stop is closest to ``waypoint``.
        Returns a result with ``k = None`` when no plan is found or the solution fails the exact
        re-check.
        """
        from pydrake.autodiffutils import (
            ExtractGradient,
            ExtractValue,
            InitializeAutoDiff,
        )
        from pydrake.solvers import IpoptSolver, MathematicalProgram, SolverOptions

        started = time.perf_counter()
        sets = self.compute_sets(q0, v0, a0)
        set_seconds = time.perf_counter() - started
        family, n = sets.family, self.n_joints
        terms, groups = self._constraint_terms(sets)
        eta, q0 = family.eta, family.q0
        target = np.clip((np.asarray(waypoint, dtype=float) - q0) / eta, -1.0, 1.0)

        def constraint(x):
            if x.dtype == object:
                value, jac = self.evaluate_constraints(
                    sets, ExtractValue(x).reshape(-1), terms, groups
                )
                return InitializeAutoDiff(value, jac @ ExtractGradient(x))
            return self.evaluate_constraints(sets, x, terms, groups)[0]

        m = self.evaluate_constraints(sets, np.zeros(n), terms, groups)[0].size
        solve_started = time.perf_counter()
        best, message = None, "no constraint holds for any plan tried"
        for guess in (target, np.zeros(n)):
            prog = MathematicalProgram()
            k = prog.NewContinuousVariables(n, "k")
            prog.AddBoundingBoxConstraint(-np.ones(n), np.ones(n), k)
            # sum_j (q0_j + eta_j k_j - waypoint_j)^2 = sum_j eta_j^2 (k_j - target_j)^2 + const
            prog.AddQuadraticCost(
                2 * np.diag(eta**2),
                -2 * eta**2 * ((np.asarray(waypoint) - q0) / eta),
                k,
            )
            if m:
                # A small cushion, so Ipopt's answer (within its tolerance) passes the exact check
                prog.AddConstraint(
                    constraint, np.full(m, -np.inf), np.full(m, -SOLVER_CUSHION), k
                )
            options = SolverOptions()
            solver = IpoptSolver()
            options.SetOption(solver.solver_id(), "print_level", 0)
            options.SetOption(solver.solver_id(), "tol", 1e-6)
            if self.settings.max_solve_seconds is not None:
                options.SetOption(
                    solver.solver_id(),
                    "max_wall_time",
                    float(self.settings.max_solve_seconds),
                )
            prog.SetInitialGuess(k, guess)
            result = solver.Solve(prog, guess, options)
            candidate = np.clip(result.GetSolution(k), -1.0, 1.0)
            values = self.evaluate_constraints(sets, candidate, terms, groups)[0]
            if values.size == 0 or np.max(values) <= 0.0:
                best, message = candidate, "found a plan"
                break
            message = f"Ipopt's answer fails the exact check by {np.max(values):.3g} ({result.get_solution_result()})"
        solve_seconds = time.perf_counter() - solve_started
        values = (
            None
            if best is None
            else self.evaluate_constraints(sets, best, terms, groups)[0]
        )
        return PlanResult(
            best, family, sets, values, solve_seconds, set_seconds, message
        )
