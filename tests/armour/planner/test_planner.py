"""
The planning step: gradients of the constraint bounds, and plans that move toward the
waypoint while every limit and obstacle check holds, checked by sampling against Drake and
the controller.
"""

import unittest

import numpy as np

from brom_robust_tracking_ideas.armour import RobustTrackingArmController
from brom_robust_tracking_ideas.armour.planner import PolyZonotope
from brom_robust_tracking_ideas.armour.planner.dynamics import TorqueModel
from brom_robust_tracking_ideas.armour.planner.forward_occupancy import (
    LinkBox,
    box_halfspaces,
)
from brom_robust_tracking_ideas.armour.planner.planner import (
    ArmourPlanner,
    JointLimits,
    PlannerSettings,
    sliced_bounds,
)

from . import test_dynamics

RNG = np.random.default_rng(6)
BOXES = [
    LinkBox([0.0, 0.0, 0.12], [0.04, 0.04, 0.14]),
    LinkBox([0.0, 0.0, 0.15], [0.035, 0.035, 0.17]),
    LinkBox([0.05, 0.0, 0.0], [0.08, 0.03, 0.03]),
]


def world_points(plant, joints, q, n=40):
    """Random points of every link box, in the world, for configuration q."""
    context = plant.CreateDefaultContext()
    for joint, angle in zip(joints, q):
        joint.set_angle(context, angle)
    points = []
    for joint, box in zip(joints, BOXES):
        X = plant.EvalBodyPoseInWorld(context, joint.child_body())
        for _ in range(n):
            points.append(
                X.multiply(box.center + box.half_extents * RNG.uniform(-1, 1, 3))
            )
    return np.array(points)


class SlicedBoundsTest(unittest.TestCase):
    def test_matches_slicing_and_finite_differences(self):
        E = RNG.integers(0, 3, size=(4, 10))
        pz = PolyZonotope(
            RNG.normal(size=(5, 2)),
            RNG.normal(size=(5, 2, 10)),
            E,
            (1, 2, 3, 4),
            RNG.normal(size=(5, 2, 2)),
        )
        k_ids, k = (2, 4), np.array([0.3, -0.55])
        low, high, dlow, dhigh = sliced_bounds(pz, k_ids, k)
        ref_low, ref_high = pz.slice(2, 0.3).slice(4, -0.55).bounds()
        np.testing.assert_allclose(low, ref_low, atol=1e-12)
        np.testing.assert_allclose(high, ref_high, atol=1e-12)
        h = 1e-6
        for j in range(2):
            step = np.zeros(2)
            step[j] = h
            lo_p, hi_p, _, _ = sliced_bounds(pz, k_ids, k + step)
            lo_m, hi_m, _, _ = sliced_bounds(pz, k_ids, k - step)
            np.testing.assert_allclose(
                dhigh[..., j], (hi_p - hi_m) / (2 * h), atol=1e-5
            )
            np.testing.assert_allclose(dlow[..., j], (lo_p - lo_m) / (2 * h), atol=1e-5)


class PlannerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant, cls.arm, cls.joints = test_dynamics.make_arm()
        cls.controller = RobustTrackingArmController(
            cls.plant, cls.arm, K_r=5.0, mass_uncertainty=0.03
        )
        cls.model = TorqueModel.from_controller(cls.controller)
        cls.limits = JointLimits(np.full(3, -3.0), np.full(3, 3.0), np.full(3, 2.0))
        cls.eps_p, cls.eps_v = 0.0125, 0.025
        cls.settings = PlannerSettings(n_intervals=30, eta=np.pi / 24)
        cls.q0, cls.v0, cls.a0 = (
            np.array([0.4, -0.8, 1.2]),
            np.array([0.1, -0.1, 0.0]),
            np.zeros(3),
        )

    def planner(self, **kwargs):
        args = dict(
            position_error=self.eps_p, velocity_error=self.eps_v, settings=self.settings
        )
        args.update(kwargs)
        return ArmourPlanner(
            self.model,
            BOXES,
            kwargs.pop("limits", self.limits),
            **{k: v for k, v in args.items() if k != "limits"},
        )

    def check_plan_by_sampling(self, result, obstacle=None):
        """Every sampled moment: within limits; the torques allowed; no link point in the obstacle."""
        family, k = result.family, result.k
        for t in np.linspace(0, family.t_f, 25):
            q_d, v_d, a_d = family.evaluate(k, t)
            for _ in range(3):
                e, e_dot = self.eps_p * RNG.uniform(-1, 1, 3), self.eps_v * RNG.uniform(
                    -1, 1, 3
                )
                q, v = q_d - e, v_d - e_dot
                self.assertTrue(
                    np.all(q <= self.limits.position_upper)
                    and np.all(q >= self.limits.position_lower)
                )
                self.assertTrue(np.all(np.abs(v) <= self.limits.velocity))
                tau, w_M = self.controller.calc_nominal_torque_and_disturbance_bound(
                    q, v, v_d + self.model.K_r * e, a_d + self.model.K_r * e_dot
                )
                self.assertTrue(
                    np.all(
                        np.abs(tau) + np.linalg.norm(w_M) <= self.model.effort_limits
                    )
                )
                if obstacle is not None:
                    A, b = obstacle
                    inside = np.all(
                        world_points(self.plant, self.joints, q) @ A.T <= b, axis=1
                    )
                    self.assertFalse(
                        np.any(inside),
                        f"a link point is inside the obstacle at t = {t:.2f}",
                    )

    def test_moves_to_a_reachable_waypoint(self):
        waypoint = self.q0 + np.array([0.05, -0.03, 0.02])
        result = self.planner().plan(self.q0, self.v0, self.a0, waypoint)
        self.assertTrue(result.succeeded, result.message)
        stop = result.family.evaluate(result.k, result.family.t_f)[0]
        np.testing.assert_allclose(stop, waypoint, atol=1e-3)
        self.assertTrue(np.all(result.constraint_values <= 0))
        self.check_plan_by_sampling(result)

    def test_stops_short_of_a_joint_limit(self):
        limits = JointLimits(
            np.full(3, -3.0), np.array([0.45, 3.0, 3.0]), np.full(3, 2.0)
        )
        result = self.planner(limits=limits).plan(
            self.q0, self.v0, self.a0, self.q0 + np.array([0.3, 0, 0])
        )
        self.assertTrue(result.succeeded, result.message)
        stop = result.family.evaluate(result.k, result.family.t_f)[0]
        self.assertLess(stop[0], 0.45 - self.eps_p + 1e-9)
        self.assertGreater(stop[0], self.q0[0])

    def test_stops_short_of_an_obstacle(self):
        # Where the last link can be over the whole plan, staying put (k = 0) and for the full
        # move toward the waypoint (k_0 = 1); put an obstacle's face between the two
        waypoint = self.q0 + np.array([0.12, 0, 0])
        far = box_halfspaces([9.0, 9.0, 9.0], [0.1, 0.1, 0.1])
        sets = self.planner(obstacles=[far]).compute_sets(self.q0, self.v0, self.a0)
        ids = sets.family.ids

        def tip_region(k):
            low, high = (
                sets.occupancy[2]
                .slice_many({ids.k(j): k[j] for j in range(3)})
                .bounds()
            )
            return low.min(axis=0), high.max(axis=0)

        low_stay, high_stay = tip_region([0.0, 0.0, 0.0])
        _, high_full = tip_region([1.0, 0.0, 0.0])
        self.assertGreater(high_full[0], high_stay[0] + 0.01)
        face = (high_stay[0] + high_full[0]) / 2
        middle = (low_stay + high_stay) / 2
        obstacle = box_halfspaces([face + 0.05, middle[1], middle[2]], [0.05, 0.1, 0.1])

        free = self.planner().plan(self.q0, self.v0, self.a0, waypoint)
        planner = self.planner(obstacles=[obstacle])
        self.assertGreater(
            np.max(
                planner.evaluate_constraints(
                    planner.compute_sets(self.q0, self.v0, self.a0), free.k
                )[0]
            ),
            0,
        )

        result = planner.plan(self.q0, self.v0, self.a0, waypoint)
        self.assertTrue(result.succeeded, result.message)
        self.assertLess(result.k[0], free.k[0])
        self.assertGreater(result.k[0], 0.0)
        self.check_plan_by_sampling(result, obstacle)

    def test_refuses_when_the_arm_starts_inside_an_obstacle(self):
        reach = world_points(self.plant, self.joints, self.q0, 200)
        obstacle = box_halfspaces(reach.mean(axis=0), np.ptp(reach, axis=0))
        result = self.planner(obstacles=[obstacle]).plan(
            self.q0, self.v0, self.a0, self.q0 + 0.05
        )
        self.assertFalse(result.succeeded)

    def test_rejects_obstacles_without_unit_normals(self):
        with self.assertRaises(ValueError):
            self.planner(obstacles=[(np.eye(3) * 2, np.ones(3))])


if __name__ == "__main__":
    unittest.main()
