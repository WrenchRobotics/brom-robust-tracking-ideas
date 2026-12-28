"""
The trajectory family and its reachable sets over each interval of time.
"""

import unittest
from math import comb

import numpy as np

from brom_robust_tracking_ideas.armour.planner.trajectory import (
    JointTrajectoryFamily,
    bernstein_coefficients,
    bernstein_to_power,
    with_tracking_error,
)

RNG = np.random.default_rng(1)


def family(t_f=1.0):
    return JointTrajectoryFamily(
        q0=[0.3, -1.1, 2.0],
        v0=[0.2, -0.4, 0.0],
        a0=[0.5, 0.0, -1.0],
        eta=np.pi / 48,
        t_f=t_f,
    )


class BernsteinTest(unittest.TestCase):
    def test_power_basis_matches_bernstein(self):
        beta = RNG.normal(size=6)
        power = np.polynomial.Polynomial(bernstein_to_power(beta))
        for s in np.linspace(0, 1, 7):
            expected = sum(
                b * comb(5, l) * s**l * (1 - s) ** (5 - l) for l, b in enumerate(beta)
            )
            self.assertAlmostEqual(power(s), expected, places=12)

    def test_end_conditions(self):
        for t_f in (0.5, 1.0, 2.0):
            beta = bernstein_coefficients(0.3, 0.7, -1.5, 0.9, t_f)
            p = np.polynomial.Polynomial(bernstein_to_power(beta))
            self.assertAlmostEqual(p(0), 0.3)
            self.assertAlmostEqual(p.deriv()(0) / t_f, 0.7)
            self.assertAlmostEqual(p.deriv(2)(0) / t_f**2, -1.5)
            self.assertAlmostEqual(p(1), 0.9)
            self.assertAlmostEqual(p.deriv()(1), 0.0)
            self.assertAlmostEqual(p.deriv(2)(1), 0.0)


class FamilyTest(unittest.TestCase):
    def test_starts_at_current_state_and_ends_at_rest(self):
        f = family(t_f=1.5)
        k = [0.4, -1.0, 1.0]
        q, v, a = f.evaluate(k, 0.0)
        np.testing.assert_allclose(q, f.q0)
        np.testing.assert_allclose(v, f.v0)
        np.testing.assert_allclose(a, f.a0, atol=1e-12)
        q, v, a = f.evaluate(k, 1.5)
        np.testing.assert_allclose(q, f.q0 + f.eta * np.array(k))
        np.testing.assert_allclose(v, 0.0, atol=1e-12)
        np.testing.assert_allclose(a, 0.0, atol=1e-12)

    def test_needs_one_state_per_joint(self):
        with self.assertRaises(ValueError):
            JointTrajectoryFamily(q0=[0.0, 1.0], v0=[0.0], a0=[0.0, 0.0], eta=0.1)


class ReachableSetTest(unittest.TestCase):
    def test_sets_contain_every_sampled_trajectory(self):
        f = family(t_f=1.0)
        n_intervals = 20
        sets = f.reachable_sets(n_intervals)
        self.assertEqual(len(sets), n_intervals)
        for _ in range(30):
            k = RNG.uniform(-1, 1, size=3)
            for t in RNG.uniform(0, 1, size=30):
                i = min(int(t * n_intervals), n_intervals - 1)
                q, v, a = f.evaluate(k, t)
                for j in range(3):
                    for key, value in (
                        ("position", q[j]),
                        ("velocity", v[j]),
                        ("acceleration", a[j]),
                    ):
                        low, high = sets[i][key][j].slice(f.ids.k(j), k[j]).bounds()
                        self.assertLessEqual(
                            low[0] - 1e-9, value, f"{key} of joint {j} below its set"
                        )
                        self.assertGreaterEqual(
                            high[0] + 1e-9, value, f"{key} of joint {j} above its set"
                        )

    def test_sets_are_exact_at_a_point(self):
        f = family(t_f=2.0)
        sets = f.reachable_sets(4)
        k = [0.1, -0.5, 0.9]
        # The middle of interval 2 (of 4) over [0, 2] is t = 1.25; x_t = 0 there
        q, v, a = f.evaluate(k, 1.25)
        for j in range(3):
            values = {f.ids.time: 0.0, f.ids.k(j): k[j]}
            self.assertAlmostEqual(sets[2]["position"][j].evaluate(values)[0], q[j])
            self.assertAlmostEqual(sets[2]["velocity"][j].evaluate(values)[0], v[j])
            self.assertAlmostEqual(sets[2]["acceleration"][j].evaluate(values)[0], a[j])
        self.assertEqual(sets[2]["time"], (1.0, 1.5))

    def test_each_set_depends_only_on_time_and_its_own_k(self):
        f = family()
        entry = f.reachable_sets(5)[3]
        for j in range(3):
            self.assertTrue(set(entry["position"][j].ids) <= {f.ids.time, f.ids.k(j)})

    def test_finer_intervals_give_tighter_sets(self):
        f = family()
        widths = []
        for n in (5, 50):
            sets = f.reachable_sets(n)
            widths.append(
                max(
                    np.ptp(np.array(s["position"][0].slice(f.ids.k(0), 0.3).bounds()))
                    for s in sets
                )
            )
        self.assertLess(widths[1], widths[0])

    def test_tracking_error_widens_the_sets(self):
        f = family()
        entry = f.reachable_sets(10)[4]
        position, velocity = with_tracking_error(
            entry["position"], entry["velocity"], [0.01] * 3, [0.02] * 3, f.ids
        )
        for j in range(3):
            low_d, high_d = entry["position"][j].bounds()
            low, high = position[j].bounds()
            self.assertAlmostEqual(low[0], low_d[0] - 0.01)
            self.assertAlmostEqual(high[0], high_d[0] + 0.01)
            self.assertIn(f.ids.velocity_error(j), velocity[j].ids)


if __name__ == "__main__":
    unittest.main()
