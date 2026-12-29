"""
Forward kinematics on sets and link occupancy, checked against Drake: exact for single
configurations, and by sampling (every sampled point of every link must be in its set).
"""

import unittest

import numpy as np
from pydrake.common.eigen_geometry import AngleAxis
from pydrake.math import RigidTransform, RollPitchYaw, RotationMatrix
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import FixedOffsetFrame, RevoluteJoint, SpatialInertia

from brom_robust_tracking_ideas.armour.planner import PolyZonotope
from brom_robust_tracking_ideas.armour.planner.forward_occupancy import (
    ArmChain,
    LinkBox,
    box_halfspaces,
    forward_kinematics,
    link_occupancy,
    obstacle_separation,
    rotation_from_cos_sin,
)
from brom_robust_tracking_ideas.armour.planner.trajectory import (
    JointTrajectoryFamily,
    with_tracking_error,
)

RNG = np.random.default_rng(3)

# A three-joint arm with tilted joint frames, so every axis and offset matters
JOINTS = [
    ([0.0, 0.0, 1.0], RollPitchYaw(0.0, 0.0, 0.0), [0.0, 0.0, 0.10]),
    ([0.0, 1.0, 0.0], RollPitchYaw(0.3, 0.0, 0.2), [0.02, 0.0, 0.25]),
    ([1.0, 0.0, 0.0], RollPitchYaw(0.0, -0.4, 0.1), [0.0, 0.03, 0.30]),
]
BOXES = [
    LinkBox([0.0, 0.0, 0.12], [0.04, 0.04, 0.12]),
    LinkBox([0.0, 0.0, 0.15], [0.03, 0.03, 0.15]),
    LinkBox([0.05, 0.0, 0.0], [0.05, 0.02, 0.02]),
]


def make_arm():
    plant = MultibodyPlant(0.0)
    inertia = SpatialInertia.SolidBoxWithMass(1.0, 0.1, 0.1, 0.3)
    bodies = [plant.AddRigidBody(f"link{i}", inertia) for i in range(len(JOINTS) + 1)]
    plant.WeldFrames(
        plant.world_frame(),
        bodies[0].body_frame(),
        RigidTransform(RollPitchYaw(0.1, 0.2, 0.3), [0.1, -0.2, 0.05]),
    )
    joints = []
    for i, (axis, rpy, offset) in enumerate(JOINTS):
        frame_on_parent = plant.AddFrame(
            FixedOffsetFrame(
                f"F{i}", bodies[i].body_frame(), RigidTransform(rpy, offset)
            )
        )
        frame_on_child = plant.AddFrame(
            FixedOffsetFrame(
                f"M{i}",
                bodies[i + 1].body_frame(),
                RigidTransform(RollPitchYaw(0.05 * i, 0.0, -0.1), [0.0, 0.01, -0.02]),
            )
        )
        joints.append(
            plant.AddJoint(
                RevoluteJoint(f"joint{i}", frame_on_parent, frame_on_child, axis)
            )
        )
    plant.Finalize()
    return plant, joints


def drake_poses(plant, joints, q):
    context = plant.CreateDefaultContext()
    for joint, angle in zip(joints, q):
        joint.set_angle(context, angle)
    return [plant.EvalBodyPoseInWorld(context, joint.child_body()) for joint in joints]


class RotationTest(unittest.TestCase):
    def test_matches_rodrigues(self):
        axis = np.array([1.0, 2.0, -0.5])
        axis /= np.linalg.norm(axis)
        angle = 0.7
        R = rotation_from_cos_sin(
            axis,
            PolyZonotope.point([np.cos(angle)]),
            PolyZonotope.point([np.sin(angle)]),
        )
        expected = RotationMatrix(AngleAxis(angle, axis)).matrix()
        np.testing.assert_allclose(
            [[R[i][j].c[0] for j in range(3)] for i in range(3)], expected, atol=1e-12
        )

    def test_needs_a_unit_axis(self):
        with self.assertRaises(ValueError):
            rotation_from_cos_sin(
                [0.0, 0.0, 2.0], PolyZonotope.point([1.0]), PolyZonotope.point([0.0])
            )


class ChainTest(unittest.TestCase):
    def setUp(self):
        self.plant, self.joints = make_arm()
        self.chain = ArmChain.from_plant(self.plant, self.joints, BOXES)

    def test_point_angles_match_drake(self):
        for _ in range(5):
            q = RNG.uniform(-np.pi, np.pi, 3)
            poses = forward_kinematics(
                self.chain,
                [PolyZonotope.point([a]) for a in q],
                taylor_order=16,
                max_generators=None,
            )
            for X, R, p in zip(
                drake_poses(self.plant, self.joints, q),
                poses.rotations,
                poses.positions,
            ):
                np.testing.assert_allclose(
                    [[R[i][j].c[0] for j in range(3)] for i in range(3)],
                    X.rotation().matrix(),
                    atol=1e-9,
                )
                np.testing.assert_allclose(
                    [x.c[0] for x in p], X.translation(), atol=1e-9
                )

    def test_joints_must_follow_each_other(self):
        with self.assertRaises(ValueError):
            ArmChain.from_plant(self.plant, [self.joints[0], self.joints[2]])

    def test_needs_one_box_per_joint(self):
        with self.assertRaises(ValueError):
            ArmChain.from_plant(self.plant, self.joints, BOXES[:2])


class OccupancyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant, cls.joints = make_arm()
        cls.chain = ArmChain.from_plant(cls.plant, cls.joints, BOXES)
        cls.family = JointTrajectoryFamily(
            q0=[0.4, -0.8, 1.2],
            v0=[0.3, -0.2, 0.1],
            a0=[0.5, 0.2, -0.4],
            eta=np.pi / 48,
        )
        cls.n_intervals = 10
        cls.error = 0.0125
        sets = cls.family.reachable_sets(cls.n_intervals)
        cls.checked = [0, 4, 9]
        cls.occupancy = {}
        for i in cls.checked:
            angles, _ = with_tracking_error(
                sets[i]["position"],
                sets[i]["velocity"],
                [cls.error] * 3,
                [0.02] * 3,
                cls.family.ids,
            )
            poses = forward_kinematics(cls.chain, angles, keep_ids=cls.family.ids.all_k)
            cls.occupancy[i] = link_occupancy(
                cls.chain, poses, cls.family.ids, keep_ids=cls.family.ids.all_k
            )

    def test_every_sampled_point_is_in_its_link_set(self):
        for _ in range(12):
            k = RNG.uniform(-1, 1, 3)
            sliced = {
                i: [
                    fo.slice_many({self.family.ids.k(j): k[j] for j in range(3)})
                    for fo in self.occupancy[i]
                ]
                for i in self.checked
            }
            for i in self.checked:
                bounds = [s.bounds() for s in sliced[i]]
                for t in RNG.uniform(
                    i / self.n_intervals, (i + 1) / self.n_intervals, 4
                ):
                    q = self.family.evaluate(k, t)[0] + self.error * RNG.uniform(
                        -1, 1, 3
                    )
                    for link, X in enumerate(drake_poses(self.plant, self.joints, q)):
                        box = BOXES[link]
                        for _ in range(4):
                            point = X.multiply(
                                box.center + box.half_extents * RNG.uniform(-1, 1, 3)
                            )
                            low, high = bounds[link]
                            self.assertTrue(
                                np.all(point >= low - 1e-9)
                                and np.all(point <= high + 1e-9),
                                f"link {link}, interval {i}",
                            )

    def test_slicing_only_leaves_sets_that_do_not_depend_on_k(self):
        fo = self.occupancy[4][2]
        sliced = fo.slice_many({self.family.ids.k(j): 0.2 for j in range(3)})
        self.assertFalse(set(sliced.ids) & set(self.family.ids.all_k))

    def test_sets_are_tight_enough_to_plan_with(self):
        # Over one interval of 0.1 s and one plan, the last link's set should be a few cm wide,
        # not the whole workspace
        fo = self.occupancy[4][2].slice_many(
            {self.family.ids.k(j): 0.0 for j in range(3)}
        )
        low, high = fo.bounds()
        self.assertLess(np.max(high - low), 0.4)


class ObstacleTest(unittest.TestCase):
    def setUp(self):
        self.box = PolyZonotope.interval([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])

    def test_far_obstacle_is_clear(self):
        A, b = box_halfspaces([3.0, 0.5, 0.5], [0.5, 0.5, 0.5])
        self.assertAlmostEqual(obstacle_separation(self.box, A, b), 1.5)

    def test_overlapping_obstacle_is_not_clear(self):
        A, b = box_halfspaces([1.2, 0.5, 0.5], [0.5, 0.5, 0.5])
        self.assertLessEqual(obstacle_separation(self.box, A, b), 0.0)

    def test_positive_separation_means_no_sampled_point_is_inside(self):
        rotated = PolyZonotope(
            [0.0, 0.0, 0.0],
            G=[[0.5, 0.1], [0.2, 0.4], [0.0, 0.3]],
            E=[[1, 0], [0, 1]],
            ids=(1, 2),
        )
        for center in ([1.5, 0.0, 0.0], [0.0, 1.2, 0.0], [0.8, 0.8, 0.8]):
            A, b = box_halfspaces(center, [0.2, 0.2, 0.2])
            if obstacle_separation(rotated, A, b) > 0:
                for _ in range(300):
                    x = rotated.evaluate({1: RNG.uniform(-1, 1), 2: RNG.uniform(-1, 1)})
                    self.assertFalse(np.all(A @ x <= b))


if __name__ == "__main__":
    unittest.main()
