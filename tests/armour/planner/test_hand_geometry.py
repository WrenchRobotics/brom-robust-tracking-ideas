"""
The planner's link boxes from a plant with collision geometry, and the occupancy sets' own
generator limit.
"""

import itertools
import unittest

import numpy as np
from pydrake.geometry import SceneGraph

from brom_robust_tracking_ideas.armour.planner.performer import (
    create_performer,
    link_boxes_from_kinematics,
    matching_joints,
)
from brom_robust_tracking_ideas.armour.planner.planner import PlannerSettings

from . import test_dynamics

GEAR_RATIO = 100.0
CORNERS = np.array(list(itertools.product((-1, 1), (-1, 1), (-1, 1))), dtype=float)


class GeometryPlantTest(unittest.TestCase):
    def setUp(self):
        # The planner's plant has no geometry, like a controller's copy
        self.plant, self.arm, self.joints = test_dynamics.make_arm(
            gear_ratio=GEAR_RATIO
        )
        self.scene_graph = SceneGraph()
        self.geometry_plant, _, self.geometry_joints = test_dynamics.make_arm(
            gear_ratio=GEAR_RATIO, scene_graph=self.scene_graph
        )

    def test_joints_are_matched_by_name(self):
        matched = matching_joints(self.geometry_plant, self.joints)
        self.assertEqual(
            [j.index() for j in matched], [j.index() for j in self.geometry_joints]
        )

    def test_hand_box_comes_from_the_gripper_geometry(self):
        system = create_performer(
            self.plant,
            self.arm,
            geometry_plant=self.geometry_plant,
            geometry_scene_graph=self.scene_graph,
        )
        hand = system.planner.chain.link_boxes[-1]
        default = link_boxes_from_kinematics(self.joints)[-1]
        self.assertLess(np.prod(hand.half_extents), np.prod(default.half_extents))
        # The gripper's collision box, in the last link's frame, lies inside the hand's box
        context = self.geometry_plant.CreateDefaultContext()
        last = self.geometry_joints[-1].child_body()
        gripper = self.geometry_plant.GetBodyByName("gripper")
        X = self.geometry_plant.EvalBodyPoseInWorld(context, last).inverse() @ (
            self.geometry_plant.EvalBodyPoseInWorld(context, gripper)
        )
        corners = (
            X.rotation().matrix() @ (CORNERS * [0.025, 0.04, 0.02]).T
        ).T + X.translation()
        self.assertTrue(
            np.all(np.abs(corners - hand.center) <= hand.half_extents + 1e-9)
        )

    def test_needs_the_scene_graph_too(self):
        with self.assertRaises(ValueError):
            create_performer(self.plant, self.arm, geometry_plant=self.geometry_plant)

    def test_a_missing_joint_is_refused(self):
        class Renamed:
            def name(self):
                return "no_such_joint"

        with self.assertRaises(ValueError):
            matching_joints(self.geometry_plant, [Renamed()])


class OccupancyGeneratorsTest(unittest.TestCase):
    def sets(self, occupancy_max_generators):
        plant, arm, joints = test_dynamics.make_arm(gear_ratio=GEAR_RATIO)
        settings = PlannerSettings(
            n_intervals=10,
            max_generators=4,
            occupancy_max_generators=occupancy_max_generators,
        )
        system = create_performer(plant, arm, planner_settings=settings)
        planner = system.planner
        planner.compute_occupancy = True
        q0 = np.array([0.3, -0.4, 0.5])
        return (
            plant,
            joints,
            planner,
            planner.compute_sets(q0, np.zeros(3), np.zeros(3)),
        )

    def test_more_generators_never_loosen_and_stay_sound(self):
        _, _, _, few = self.sets(None)  # max_generators: 4
        plant, joints, planner, many = self.sets(40)
        ids = many.family.ids
        k = np.array([1.0, -0.5, 0.25])
        kk = {ids.k(j): k[j] for j in range(3)}
        widths = []
        for sets in (few, many):
            lo, hi = sets.occupancy[-1].slice_many(kk).bounds()
            widths.append(hi - lo)
        self.assertTrue(np.all(widths[1] <= widths[0] + 1e-9))
        self.assertLess(widths[1].sum(), widths[0].sum())
        # Sampled points of the hand's box, over the last interval, lie in the 40-term set
        lo, hi = many.occupancy[-1].slice_many(kk).bounds()
        box = planner.chain.link_boxes[-1]
        context = plant.CreateDefaultContext()
        times = many.times
        rng = np.random.default_rng(1)
        for _ in range(200):
            t = (
                rng.uniform(times[-1][0], times[-1][1])
                if np.ndim(times) > 1
                else times[-1]
            )
            q = (
                np.asarray(many.family.evaluate(k, t)[0])
                + rng.uniform(-1, 1, 3) * planner.position_error
            )
            for joint, angle in zip(joints, q):
                joint.set_angle(context, angle)
            X = plant.EvalBodyPoseInWorld(context, joints[-1].child_body())
            point = X.multiply(box.center + box.half_extents * rng.uniform(-1, 1, 3))
            self.assertTrue(
                np.all(point >= lo[-1] - 1e-9) and np.all(point <= hi[-1] + 1e-9)
            )


if __name__ == "__main__":
    unittest.main()
