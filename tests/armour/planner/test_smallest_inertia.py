"""
estimate_smallest_inertia counts the motors' reflected inertia once: Drake's mass matrix
already includes it.
"""

import unittest

import numpy as np

from brom_robust_tracking_ideas.armour.planner.performer import (
    estimate_smallest_inertia,
)

from . import test_dynamics


def reflected_inertia(plant, arm):
    actuators = [
        plant.get_joint_actuator(i) for i in plant.GetJointActuatorIndices(arm)
    ]
    return np.array([a.default_reflected_inertia() for a in actuators])


class SmallestInertiaTest(unittest.TestCase):
    def setUp(self):
        # Gear ratio 100 makes the motors 1.0 kg m^2 per joint, much more than the links
        self.plant, self.arm, self.joints = test_dynamics.make_arm(gear_ratio=100.0)
        self.motors = reflected_inertia(self.plant, self.arm)

    def drake_smallest(self, q):
        context = self.plant.CreateDefaultContext()
        self.plant.SetPositions(context, self.arm, q)
        return float(np.linalg.eigvalsh(self.plant.CalcMassMatrix(context)).min())

    def test_matches_drake_without_uncertainty(self):
        estimate = estimate_smallest_inertia(
            self.plant, self.arm, self.joints, self.motors, 0.0, samples=50
        )
        lower = [j.position_lower_limits()[0] for j in self.joints]
        upper = [j.position_upper_limits()[0] for j in self.joints]
        lower = np.where(np.isfinite(lower), lower, -np.pi)
        upper = np.where(np.isfinite(upper), upper, np.pi)
        rng = np.random.default_rng(0)
        expected = min(
            self.drake_smallest(rng.uniform(lower, upper)) for _ in range(50)
        )
        self.assertAlmostEqual(estimate, expected, places=10)
        # Counted twice, it would be about twice the motors' inertia
        self.assertLess(estimate, 1.5 * self.motors.min())

    def test_uncertainty_scales_only_the_links(self):
        certain = estimate_smallest_inertia(
            self.plant, self.arm, self.joints, self.motors, 0.0, samples=20
        )
        uncertain = estimate_smallest_inertia(
            self.plant, self.arm, self.joints, self.motors, 0.5, samples=20
        )
        self.assertLess(uncertain, certain)
        # The motors are known exactly, so half the mass cannot halve the estimate
        self.assertGreater(uncertain, 0.5 * certain)
        self.assertGreater(uncertain, self.motors.min() * 0.999)


if __name__ == "__main__":
    unittest.main()
