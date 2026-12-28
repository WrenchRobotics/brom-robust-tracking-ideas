"""
Cross-checks against zonopy and zonopy-robots (ROAHM Lab, MIT licensed), the ARMOUR authors'
Python implementation, used here only as a test reference. They need PyTorch, so they are not
dependencies of this package: these tests skip unless both are installed (see the "reference"
job in .github/workflows/tests.yml for the pinned versions).

Findings at the pinned commits, which shape what is compared:
- zonopy-robots' BernsteinArmTrajectory only matches the starting velocity and acceleration
  when t_f = 1 s (the paper's value); for other horizons it starts at v0 / t_f and a0 / t_f^2.
  The trajectory is compared at t_f = 1 s.
- zonopy's polyZonotope.slice_dep fails (it passes a PyTorch argument to numpy.any), so points
  are compared with center_slice_all_dep and sets with to_interval.
"""

import unittest

import numpy as np

try:
    import torch
    import zonopy as zp
    from zonopyrobots.trajectory.arm import BernsteinArmTrajectory
except ImportError:  # pragma: no cover - depends on the environment
    zp = None

from brom_robust_tracking_ideas.armour.planner import PolyZonotope, taylor_cos_sin
from brom_robust_tracking_ideas.armour.planner.trajectory import JointTrajectoryFamily

RNG = np.random.default_rng(2)


def random_set(n=1, ids=(1, 2), h=4, q=2):
    E = RNG.integers(0, 4, size=(len(ids), h))
    E[0, 0] = 1
    return PolyZonotope(
        RNG.normal(size=n),
        RNG.normal(size=(n, h)),
        E,
        ids,
        RNG.normal(size=(n, q)) * 0.3,
    )


def to_zonopy(pz: PolyZonotope):
    """zonopy stores generators as rows and the exponent matrix transposed."""
    Z = np.vstack([pz.c[None], pz.G.T, pz.Grest.T])
    return zp.polyZonotope(
        torch.tensor(Z, dtype=torch.float64),
        pz.G.shape[1],
        torch.tensor(pz.E.T, dtype=torch.long),
        np.array(pz.ids, dtype=int),
    )


def zonopy_bounds(zpz):
    interval = zpz.to_interval()
    return interval.inf.numpy(), interval.sup.numpy()


@unittest.skipIf(zp is None, "needs zonopy and zonopy-robots (test reference only)")
class AgainstZonopyTest(unittest.TestCase):
    def test_bounds_match(self):
        for _ in range(20):
            pz = random_set(n=2)
            low, high = pz.bounds()
            ref_low, ref_high = zonopy_bounds(to_zonopy(pz))
            np.testing.assert_allclose(low, ref_low, atol=1e-12)
            np.testing.assert_allclose(high, ref_high, atol=1e-12)

    def test_products_agree_on_points(self):
        for _ in range(20):
            a, b = random_set(q=0), random_set(q=0)
            ours, ref = a * b, to_zonopy(a) * to_zonopy(b)
            for _ in range(10):
                x1, x2 = RNG.uniform(-1, 1, size=2)
                values = torch.tensor(
                    [0.0, x1, x2], dtype=torch.float64
                )  # indexed by id
                np.testing.assert_allclose(
                    ours.evaluate({1: x1, 2: x2}),
                    ref.center_slice_all_dep(values).numpy(),
                    atol=1e-10,
                )

    def test_products_are_no_looser(self):
        """Both libraries bound products with independent generators by intervals; ours must not
        be looser than the reference (soundness is checked by sampling elsewhere)."""
        for _ in range(20):
            a, b = random_set(), random_set()
            low, high = (a * b).bounds()
            ref_low, ref_high = zonopy_bounds(to_zonopy(a) * to_zonopy(b))
            self.assertLessEqual(high[0] - low[0], ref_high[0] - ref_low[0] + 1e-9)

    def test_cos_sin_are_close(self):
        for center, radius in ((0.7, 0.3), (-2.5, 0.6), (0.0, 0.05), (1.9, 0.2)):
            angle = PolyZonotope(
                [center], G=[[radius]], E=[[1]], ids=(1,)
            ) + PolyZonotope([0.0], Grest=[[0.02]])
            ours_cos, ours_sin = taylor_cos_sin(angle)
            ref = to_zonopy(angle)
            for ours, reference in ((ours_cos, zp.cos(ref)), (ours_sin, zp.sin(ref))):
                low, high = ours.bounds()
                ref_low, ref_high = zonopy_bounds(reference)
                self.assertLessEqual(
                    high[0] - low[0], 1.1 * (ref_high[0] - ref_low[0]) + 1e-9
                )

    def test_trajectory_matches_at_one_second(self):
        eta = np.pi / 48
        for _ in range(10):
            q0, v0, a0 = (
                RNG.uniform(-2, 2, 3),
                RNG.uniform(-0.5, 0.5, 3),
                RNG.uniform(-1, 1, 3),
            )
            k = RNG.uniform(-1, 1, 3)
            reference = BernsteinArmTrajectory(
                q0, v0, a0, k, np.array([[-eta] * 3, [eta] * 3]), tbrake=0.5, tfinal=1.0
            )
            ours = JointTrajectoryFamily(q0, v0, a0, eta, t_f=1.0)
            for t in RNG.uniform(0, 1, 5):
                for mine, theirs in zip(
                    ours.evaluate(k, t), reference.getReference(np.array([t]))
                ):
                    np.testing.assert_allclose(mine, np.ravel(theirs), atol=1e-10)


if __name__ == "__main__":
    unittest.main()
