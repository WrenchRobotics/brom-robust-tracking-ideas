"""
Batched sets (every interval at once): they must match the unbatched ones where nothing is
approximated, and stay sound by sampling everywhere else.
"""

import unittest

import numpy as np

from brom_robust_tracking_ideas.armour import RobustTrackingArmController
from brom_robust_tracking_ideas.armour.planner import PolyZonotope, taylor_cos_sin
from brom_robust_tracking_ideas.armour.planner.dynamics import (
    TorqueModel,
    reference_sets,
    torque_sets,
)
from brom_robust_tracking_ideas.armour.planner.forward_occupancy import (
    ArmChain,
    box_halfspaces,
    forward_kinematics,
    link_occupancy,
    obstacle_separation,
)
from brom_robust_tracking_ideas.armour.planner.trajectory import (
    JointTrajectoryFamily,
    with_tracking_error,
)

from . import test_dynamics, test_forward_occupancy

RNG = np.random.default_rng(5)


def family():
    return JointTrajectoryFamily(
        q0=[0.4, -0.8, 1.2], v0=[0.3, -0.2, 0.1], a0=[0.5, 0.2, -0.4], eta=np.pi / 48
    )


class BatchedSetTest(unittest.TestCase):
    def test_batch_members_behave_like_separate_sets(self):
        a = PolyZonotope(
            RNG.normal(size=(4, 2)),
            RNG.normal(size=(4, 2, 3)),
            [[1, 0, 2], [0, 1, 1]],
            (1, 2),
            RNG.normal(size=(4, 2, 1)),
        )
        b = PolyZonotope(
            RNG.normal(size=2), RNG.normal(size=(2, 2)), [[1, 1], [0, 2]], (1, 3)
        )
        for op in (
            lambda x, y: x + y,
            lambda x, y: x * y,
            lambda x, y: x.slice(1, 0.4) * y,
        ):
            batched = op(a, b)
            for i in range(4):
                single = op(a.member(i), b)
                for got, want in zip(batched.member(i).bounds(), single.bounds()):
                    np.testing.assert_allclose(got, want, atol=1e-12)

    def test_reachable_sets_match_unbatched(self):
        f = family()
        single = f.reachable_sets(8)
        batched = f.batched_reachable_sets(8)
        np.testing.assert_allclose(batched["times"][3], single[3]["time"])
        for key in ("position", "velocity", "acceleration"):
            for j in range(3):
                for i in (0, 3, 7):
                    values = {f.ids.time: 0.3, f.ids.k(j): -0.6}
                    np.testing.assert_allclose(
                        batched[key][j].member(i).evaluate(values),
                        single[i][key][j].evaluate(values),
                        atol=1e-12,
                    )

    def test_cos_sin_contain_every_member(self):
        centers = np.array([0.1, 1.4, -2.7])
        angle = PolyZonotope(
            centers[:, None], G=np.full((3, 1, 1), 0.2), E=[[1]], ids=(1,)
        )
        cos_set, sin_set = taylor_cos_sin(angle)
        for i, c in enumerate(centers):
            for x in np.linspace(-1, 1, 21):
                for pz, f in ((cos_set, np.cos), (sin_set, np.sin)):
                    low, high = pz.member(i).slice(1, x).bounds()
                    self.assertLessEqual(low[0] - 1e-12, f(c + 0.2 * x))
                    self.assertGreaterEqual(high[0] + 1e-12, f(c + 0.2 * x))


class BatchedOccupancyTest(unittest.TestCase):
    def test_every_sampled_point_is_in_its_interval_set(self):
        plant, joints = test_forward_occupancy.make_arm()
        chain = ArmChain.from_plant(plant, joints, test_forward_occupancy.BOXES)
        f, n_intervals, eps = family(), 20, 0.0125
        sets = f.batched_reachable_sets(n_intervals)
        angles, _ = with_tracking_error(
            sets["position"], sets["velocity"], [eps] * 3, [0.02] * 3, f.ids
        )
        poses = forward_kinematics(
            chain, angles, max_generators=10, keep_ids=f.ids.all_k
        )
        occupancy = link_occupancy(
            chain, poses, f.ids, max_generators=10, keep_ids=f.ids.all_k
        )
        for _ in range(6):
            k = RNG.uniform(-1, 1, 3)
            sliced = [
                fo.slice_many({f.ids.k(j): k[j] for j in range(3)}) for fo in occupancy
            ]
            lows_highs = [s.bounds() for s in sliced]
            for i in RNG.choice(n_intervals, 5, replace=False):
                t = RNG.uniform(*sets["times"][i])
                q = f.evaluate(k, t)[0] + eps * RNG.uniform(-1, 1, 3)
                for link, X in enumerate(
                    test_forward_occupancy.drake_poses(plant, joints, q)
                ):
                    box = test_forward_occupancy.BOXES[link]
                    point = X.multiply(
                        box.center + box.half_extents * RNG.uniform(-1, 1, 3)
                    )
                    low, high = lows_highs[link]
                    self.assertTrue(
                        np.all(point >= low[i] - 1e-9)
                        and np.all(point <= high[i] + 1e-9)
                    )
        # One separation per interval
        A, b = box_halfspaces([5.0, 0.0, 0.0], [0.1, 0.1, 0.1])
        separation = obstacle_separation(occupancy[2], A, b)
        self.assertEqual(separation.shape, (n_intervals,))
        self.assertTrue(np.all(separation > 0))


class BatchedTorqueTest(unittest.TestCase):
    def test_controller_torques_are_in_their_interval_sets(self):
        plant, arm, _ = test_dynamics.make_arm()
        controller = RobustTrackingArmController(
            plant, arm, K_r=5.0, mass_uncertainty=0.03
        )
        model = TorqueModel.from_controller(controller)
        f, n_intervals, eps_p, eps_v = family(), 20, 0.0125, 0.025
        sets = f.batched_reachable_sets(n_intervals)
        q, v, v_a, vdot_a = reference_sets(
            sets["position"],
            sets["velocity"],
            sets["acceleration"],
            [eps_p] * 3,
            [eps_v] * 3,
            model.K_r,
            f.ids,
        )
        poses = forward_kinematics(
            model.chain, q, max_generators=10, keep_ids=f.ids.all_k
        )
        torques = torque_sets(
            model, poses, v, v_a, vdot_a, max_generators=10, keep_ids=f.ids.all_k
        )
        self.assertEqual(torques.disturbance_bound.shape, (n_intervals, 3))
        self.assertEqual(
            torques.limit_violation(model.effort_limits).shape, (n_intervals, 3)
        )
        for _ in range(6):
            k = RNG.uniform(-1, 1, 3)
            bounds = [
                t.slice_many({f.ids.k(j): k[j] for j in range(3)}).bounds()
                for t in torques.nominal
            ]
            for i in RNG.choice(n_intervals, 5, replace=False):
                t = RNG.uniform(*sets["times"][i])
                q_d, v_d, a_d = f.evaluate(k, t)
                e, e_dot = eps_p * RNG.uniform(-1, 1, 3), eps_v * RNG.uniform(-1, 1, 3)
                tau, w_M = controller.calc_nominal_torque_and_disturbance_bound(
                    q_d - e, v_d - e_dot, v_d + model.K_r * e, a_d + model.K_r * e_dot
                )
                for j in range(3):
                    low, high = bounds[j]
                    self.assertLessEqual(low[i, 0] - 1e-9, tau[j])
                    self.assertGreaterEqual(high[i, 0] + 1e-9, tau[j])
                self.assertTrue(np.all(w_M <= torques.disturbance_bound[i] + 1e-9))


if __name__ == "__main__":
    unittest.main()
