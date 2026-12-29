"""
Polynomial-zonotope arithmetic: exact operations must agree with evaluating the formulas, and
bounds and overapproximations must contain every sampled point.
"""

import math
import unittest

import numpy as np

from brom_robust_tracking_ideas.armour.planner import PolyZonotope, taylor_cos_sin

RNG = np.random.default_rng(0)


def random_set(n=2, ids=(1, 2), h=4, q=2, max_exponent=3):
    E = RNG.integers(0, max_exponent + 1, size=(len(ids), h))
    E[:, 0] = 0
    E[0, 0] = 1  # at least one monomial that is not constant
    return PolyZonotope(
        RNG.normal(size=n),
        RNG.normal(size=(n, h)),
        E,
        ids,
        RNG.normal(size=(n, q)) * 0.3,
    )


def samples(pz, count=400):
    """Points of the set: random values of every indeterminate and independent factor."""
    points = []
    for _ in range(count):
        values = {i: RNG.uniform(-1, 1) for i in pz.ids}
        rest = RNG.uniform(-1, 1, size=pz.Grest.shape[1])
        points.append(pz.evaluate(values, rest))
    return np.array(points)


class ConstructionTest(unittest.TestCase):
    def test_interval_bounds(self):
        box = PolyZonotope.interval([-1.0, 2.0], [3.0, 2.5])
        low, high = box.bounds()
        np.testing.assert_allclose(low, [-1.0, 2.0])
        np.testing.assert_allclose(high, [3.0, 2.5])

    def test_equal_monomials_merge_and_constants_move_to_center(self):
        pz = PolyZonotope([1.0], G=[[2.0, 3.0, 4.0]], E=[[1, 1, 0]], ids=(7,))
        np.testing.assert_allclose(pz.c, [5.0])
        np.testing.assert_allclose(pz.G, [[5.0]])

    def test_repeated_ids_are_refused(self):
        with self.assertRaises(ValueError):
            PolyZonotope([0.0], G=[[1.0, 1.0]], E=[[1, 0], [0, 1]], ids=(3, 3))


class ExactOperationsTest(unittest.TestCase):
    def test_sum_keeps_shared_indeterminates_dependent(self):
        x = PolyZonotope([0.0], G=[[1.0]], E=[[1]], ids=(1,))
        difference = x - x
        low, high = difference.bounds()
        np.testing.assert_allclose([low[0], high[0]], [0.0, 0.0])

    def test_product_of_dependent_sets_is_exact(self):
        a, b = random_set(q=0), random_set(q=0)
        product = a * b
        for _ in range(50):
            values = {1: RNG.uniform(-1, 1), 2: RNG.uniform(-1, 1)}
            np.testing.assert_allclose(
                product.evaluate(values),
                a.evaluate(values) * b.evaluate(values),
                atol=1e-10,
            )

    def test_square_of_segment_is_nonnegative(self):
        x = PolyZonotope([0.0], G=[[1.0]], E=[[1]], ids=(1,))
        low, high = (x**2).bounds()
        self.assertEqual(low[0], 0.0)
        self.assertEqual(high[0], 1.0)

    def test_slice_matches_evaluation(self):
        pz = random_set(q=0)
        sliced = pz.slice(1, 0.3)
        for _ in range(20):
            y = RNG.uniform(-1, 1)
            np.testing.assert_allclose(
                sliced.evaluate({2: y}), pz.evaluate({1: 0.3, 2: y}), atol=1e-12
            )
        self.assertNotIn(1, sliced.ids)

    def test_slice_outside_unit_interval_is_refused(self):
        with self.assertRaises(ValueError):
            random_set().slice(1, 1.5)

    def test_linear_map(self):
        pz = random_set(q=0)
        M = RNG.normal(size=(3, 2))
        values = {1: 0.2, 2: -0.7}
        np.testing.assert_allclose(
            pz.linear_map(M).evaluate(values), M @ pz.evaluate(values), atol=1e-12
        )

    def test_one_dimensional_set_scales_every_coordinate(self):
        scalar = PolyZonotope([2.0], G=[[1.0]], E=[[1]], ids=(1,))
        vector = PolyZonotope([1.0, -1.0], G=[[1.0], [0.5]], E=[[1]], ids=(2,))
        values = {1: 0.4, 2: -0.6}
        np.testing.assert_allclose(
            (scalar * vector).evaluate(values),
            scalar.evaluate(values)[0] * vector.evaluate(values),
        )


class OverapproximationTest(unittest.TestCase):
    def assert_contains(self, outer, points):
        low, high = outer.bounds()
        self.assertTrue(
            np.all(points >= low[None] - 1e-9), "a sample is below the lower bound"
        )
        self.assertTrue(
            np.all(points <= high[None] + 1e-9), "a sample is above the upper bound"
        )

    def test_bounds_contain_samples(self):
        for _ in range(10):
            pz = random_set()
            self.assert_contains(pz, samples(pz))

    def test_product_with_independent_generators_contains_samples(self):
        for _ in range(10):
            a, b = random_set(), random_set()
            product = a * b
            points = []
            for _ in range(400):
                values = {1: RNG.uniform(-1, 1), 2: RNG.uniform(-1, 1)}
                ra = RNG.uniform(-1, 1, size=a.Grest.shape[1])
                rb = RNG.uniform(-1, 1, size=b.Grest.shape[1])
                points.append(a.evaluate(values, ra) * b.evaluate(values, rb))
            self.assert_contains(product, np.array(points))

    def test_reduce_contains_the_original(self):
        pz = random_set(h=12, q=1)
        reduced = pz.reduce(4, keep_ids=[1])
        self.assertLessEqual(reduced.G.shape[1], 4)
        # Everything in the original set, for a fixed x_1, is in the reduced set for that x_1
        for x1 in (-1.0, -0.2, 0.5, 1.0):
            original = pz.slice(1, x1)
            points = samples(original, 300)
            self.assert_contains(reduced.slice(1, x1), points)

    def test_reduce_boxes_independent_generators(self):
        pz = random_set(n=2, h=12, q=6)
        reduced = pz.reduce(3)
        self.assertLessEqual(reduced.Grest.shape[1], 2)
        self.assert_contains(reduced, samples(pz))

    def test_reduce_keeps_generators_of_kept_ids(self):
        pz = random_set(h=12)
        reduced = pz.reduce(1, keep_ids=[1])
        kept = np.any(pz.E[pz.ids.index(1)] > 0)
        self.assertTrue(kept)
        self.assertIn(1, reduced.ids)


class CosSinTest(unittest.TestCase):
    def test_contains_cos_and_sin(self):
        for center, radius in ((0.0, 0.3), (1.2, 0.05), (-2.5, 0.6)):
            angle = PolyZonotope(
                [center], G=[[radius]], E=[[1]], ids=(1,)
            ) + PolyZonotope([0.0], Grest=[[0.01]])
            cos_set, sin_set = taylor_cos_sin(angle)
            for x in np.linspace(-1, 1, 41):
                for y in (-1.0, 0.0, 1.0):
                    theta = center + radius * x + 0.01 * y
                    for pz, value in (
                        (cos_set, math.cos(theta)),
                        (sin_set, math.sin(theta)),
                    ):
                        low, high = pz.slice(1, x).bounds()
                        self.assertLessEqual(low[0] - 1e-12, value)
                        self.assertGreaterEqual(high[0] + 1e-12, value)

    def test_is_tight_for_small_sets(self):
        angle = PolyZonotope([0.7], G=[[0.01]], E=[[1]], ids=(1,))
        cos_set, _ = taylor_cos_sin(angle)
        low, high = cos_set.slice(1, 0.5).bounds()
        self.assertLess(high[0] - low[0], 1e-10)

    def test_needs_a_one_dimensional_set(self):
        with self.assertRaises(ValueError):
            taylor_cos_sin(PolyZonotope.point([0.0, 1.0]))


if __name__ == "__main__":
    unittest.main()
