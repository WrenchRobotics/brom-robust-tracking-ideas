"""
The planner's link boxes from a plant with collision geometry, and the occupancy sets' own
generator limit.
"""

import itertools
import unittest
from unittest.mock import patch

import numpy as np
from pydrake.geometry import Box, Ellipsoid, HalfSpace, SceneGraph
from pydrake.math import RigidTransform, RollPitchYaw

from brom_robust_tracking_ideas.armour.planner.performer import (
    create_performer,
    link_boxes_from_kinematics,
    LIMIT_MARGIN_RADIANS,
    _shape_extents,
    link_boxes_from_scene_graph,
    matching_joints,
    sampling_range,
)
from brom_robust_tracking_ideas.armour.planner.planner import PlannerSettings

from . import test_dynamics

GEAR_RATIO = 100.0
SIGNS = np.array(list(itertools.product((-1, 1), (-1, 1), (-1, 1))), dtype=float)


def geometry_arm(**options):
    scene_graph = SceneGraph()
    plant, arm, joints = test_dynamics.make_arm(
        gear_ratio=GEAR_RATIO, scene_graph=scene_graph, **options
    )
    return plant, scene_graph, arm, joints


def inside(points, box, tol=1e-9):
    return np.all(np.abs(np.asarray(points) - box.center) <= box.half_extents + tol)


class GeometryPlantTest(unittest.TestCase):
    def setUp(self):
        # The planner's plant has no geometry, like a controller's copy
        self.plant, self.arm, self.joints = test_dynamics.make_arm(
            gear_ratio=GEAR_RATIO
        )
        self.geometry_plant, self.scene_graph, _, self.geometry_joints = geometry_arm()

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
            X.rotation().matrix() @ (SIGNS * [0.025, 0.04, 0.02]).T
        ).T + X.translation()
        self.assertTrue(inside(corners, hand))

    def test_needs_the_scene_graph_too(self):
        with self.assertRaises(ValueError):
            create_performer(self.plant, self.arm, geometry_plant=self.geometry_plant)

    def test_a_scene_graph_needs_the_geometry_plant(self):
        with self.assertRaisesRegex(ValueError, "need geometry_plant"):
            create_performer(
                self.plant, self.arm, geometry_scene_graph=self.scene_graph
            )
        with self.assertRaisesRegex(ValueError, "need geometry_plant"):
            create_performer(self.plant, self.arm, geometry_arm=self.arm)

    def test_a_missing_joint_is_refused(self):
        class Renamed:
            def name(self):
                return "no_such_joint"

        with self.assertRaises(ValueError):
            matching_joints(self.geometry_plant, [Renamed()])

    def test_existing_positional_arguments_keep_their_meaning(self):
        # obstacles, link_boxes, link_radius, tip_length, as before the geometry arguments
        system = create_performer(self.plant, self.arm, [], None, 0.05, 0.1)
        expected = link_boxes_from_kinematics(self.joints, 0.05, 0.1)
        for box, want in zip(system.planner.chain.link_boxes, expected):
            np.testing.assert_allclose(box.half_extents, want.half_extents)


class ControllerFrameTest(unittest.TestCase):
    def check_covers(self, **controller_options):
        plant, arm, joints = test_dynamics.make_arm(
            gear_ratio=GEAR_RATIO, **controller_options
        )
        geometry_plant, scene_graph, _, geometry_joints = geometry_arm()
        system = create_performer(
            plant, arm, geometry_plant=geometry_plant, geometry_scene_graph=scene_graph
        )
        boxes = system.planner.chain.link_boxes
        inspector = scene_graph.model_inspector()
        context, geometry_context = (
            plant.CreateDefaultContext(),
            geometry_plant.CreateDefaultContext(),
        )
        rng = np.random.default_rng(2)
        for _ in range(20):
            q = rng.uniform(-np.pi, np.pi, 3)
            for joint, geometry_joint, angle in zip(joints, geometry_joints, q):
                joint.set_angle(context, angle)
                geometry_joint.set_angle(geometry_context, angle)
            for i, (joint, box) in enumerate(zip(joints, boxes)):
                X_CW = plant.EvalBodyPoseInWorld(context, joint.child_body()).inverse()
                bodies = [geometry_joints[i].child_body()]
                if i == 2:
                    bodies.append(geometry_plant.GetBodyByName("gripper"))
                for body in bodies:
                    X_WB = geometry_plant.EvalBodyPoseInWorld(geometry_context, body)
                    for gid in geometry_plant.GetCollisionGeometriesForBody(body):
                        shape = inspector.GetShape(gid)
                        half = (
                            np.array([shape.width(), shape.depth(), shape.height()]) / 2
                        )
                        X = X_CW @ X_WB @ inspector.GetPoseInFrame(gid)
                        corners = (
                            X.rotation().matrix() @ (SIGNS * half).T
                        ).T + X.translation()
                        self.assertTrue(
                            inside(corners, box), f"link {i} at {np.round(q, 2)}"
                        )

    def test_boxes_follow_the_controller_body_frames(self):
        # The same arm with other body frames: each joint's child-side frame shifted and
        # rotated within its body
        self.check_covers(
            child_frame_shift=RigidTransform(
                RollPitchYaw(0.4, -0.3, 0.7), [0.05, -0.03, 0.08]
            )
        )

    def test_joint_frames_slid_along_their_axes_move_nothing(self):
        # Both frames of every joint slid 0.2 m along its axis: no body moves
        self.check_covers(joint_frame_slide=0.2)

    def test_a_different_arm_is_refused(self):
        geometry_plant, scene_graph, _, _ = geometry_arm()
        longer = [
            (axis, rpy, np.asarray(offset) * 1.2)
            for axis, rpy, offset in test_dynamics.JOINTS
        ]
        with patch.object(test_dynamics, "JOINTS", longer):
            plant, arm, _ = test_dynamics.make_arm(gear_ratio=GEAR_RATIO)
        with self.assertRaisesRegex(ValueError, "same arm"):
            create_performer(
                plant,
                arm,
                geometry_plant=geometry_plant,
                geometry_scene_graph=scene_graph,
            )

    def test_a_different_mount_is_refused(self):
        geometry_plant, scene_graph, _, _ = geometry_arm(base_offset=[1.0, 0.0, 0.0])
        plant, arm, _ = test_dynamics.make_arm(gear_ratio=GEAR_RATIO)
        with self.assertRaisesRegex(ValueError, "mounted"):
            create_performer(
                plant,
                arm,
                geometry_plant=geometry_plant,
                geometry_scene_graph=scene_graph,
            )

    def test_a_moving_joint_between_arm_joints_is_refused(self):
        geometry_plant, scene_graph, _, _ = geometry_arm(elbow_slider=True)
        plant, arm, _ = test_dynamics.make_arm(gear_ratio=GEAR_RATIO)
        with self.assertRaisesRegex(ValueError, "between 'joint0' and 'joint1'"):
            create_performer(
                plant,
                arm,
                geometry_plant=geometry_plant,
                geometry_scene_graph=scene_graph,
            )

    def test_a_base_on_a_rail_is_refused(self):
        geometry_plant, scene_graph, _, _ = geometry_arm(base_on_rail=True)
        plant, arm, _ = test_dynamics.make_arm(gear_ratio=GEAR_RATIO)
        with self.assertRaisesRegex(ValueError, "welded to the world"):
            create_performer(
                plant,
                arm,
                geometry_plant=geometry_plant,
                geometry_scene_graph=scene_graph,
            )

    def test_a_joint_with_more_positions_is_refused(self):
        geometry_plant, scene_graph, _, _ = geometry_arm(universal_first_joint=True)
        plant, arm, _ = test_dynamics.make_arm(gear_ratio=GEAR_RATIO)
        with self.assertRaisesRegex(ValueError, "universal joint with 2 positions"):
            create_performer(
                plant,
                arm,
                geometry_plant=geometry_plant,
                geometry_scene_graph=scene_graph,
            )

    def test_one_sided_joint_limits_are_sampled_within_them(self):
        limits = (4.0, np.inf)
        plant, arm, joints = test_dynamics.make_arm(
            gear_ratio=GEAR_RATIO, joint_limits=limits
        )
        lower, upper = sampling_range(joints)
        np.testing.assert_allclose(lower, 4.0)
        np.testing.assert_allclose(upper, 4.0 + 2 * np.pi)
        geometry_plant, scene_graph, _, _ = geometry_arm(joint_limits=limits)
        system = create_performer(
            plant,
            arm,
            sigma_m=0.5,
            geometry_plant=geometry_plant,
            geometry_scene_graph=scene_graph,
        )
        self.assertEqual(len(system.planner.chain.link_boxes), 3)
        lower, upper = sampling_range(
            test_dynamics.make_arm(joint_limits=(-np.inf, -1.0))[2]
        )
        np.testing.assert_allclose(lower, -1.0 - 2 * np.pi)
        np.testing.assert_allclose(upper, -1.0)


class ShapeTest(unittest.TestCase):
    def test_an_ellipsoid_is_read(self):
        center, half = _shape_extents(Ellipsoid(0.1, 0.2, 0.3))
        np.testing.assert_allclose(center, 0.0)
        np.testing.assert_allclose(half, [0.1, 0.2, 0.3])
        self.assertIsNone(_shape_extents(HalfSpace()))


class StrictGeometryTest(unittest.TestCase):
    def setUp(self):
        self.plant, self.arm, self.joints = test_dynamics.make_arm(
            gear_ratio=GEAR_RATIO
        )

    def build(self, **options):
        geometry_plant, scene_graph, _, _ = geometry_arm(**options)
        return create_performer(
            self.plant,
            self.arm,
            geometry_plant=geometry_plant,
            geometry_scene_graph=scene_graph,
        )

    def test_a_shape_that_cannot_be_read_is_refused(self):
        with self.assertRaisesRegex(ValueError, "HalfSpace"):
            self.build(gripper_shape=HalfSpace())

    def test_a_joint_without_geometry_is_refused(self):
        with self.assertRaisesRegex(
            ValueError, "no collision geometry|has collision geometry"
        ):
            self.build(link_geometry=False)

    def test_direct_calls_stay_lenient_by_default(self):
        plant, scene_graph, _, joints = geometry_arm(link_geometry=False)
        boxes = link_boxes_from_scene_graph(plant, scene_graph, joints)
        np.testing.assert_allclose(boxes[0].half_extents, 0.025)

    def test_the_arm_is_found_by_its_model_instance(self):
        # The other instance also has a joint named "joint0"
        geometry_plant, scene_graph, arm, joints = geometry_arm(second_arm=True)
        with self.assertRaises(ValueError):
            matching_joints(geometry_plant, self.joints)
        self.assertEqual(
            [j.index() for j in matching_joints(geometry_plant, self.joints, arm)],
            [j.index() for j in joints],
        )
        system = create_performer(
            self.plant,
            self.arm,
            geometry_plant=geometry_plant,
            geometry_scene_graph=scene_graph,
        )
        self.assertEqual(len(system.planner.chain.link_boxes), 3)


class MovingAttachmentTest(unittest.TestCase):
    def test_a_finger_is_bounded_over_all_its_motion(self):
        plant, scene_graph, arm, joints = geometry_arm(finger=True)
        hand = link_boxes_from_scene_graph(plant, scene_graph, joints, strict=True)[-1]
        finger_joint = plant.GetJointByName("finger_joint")
        finger = plant.GetBodyByName("finger")
        last = joints[-1].child_body()
        context = plant.CreateDefaultContext()
        for angle in np.linspace(-np.pi, np.pi, 25):
            finger_joint.set_angle(context, angle)
            X = plant.EvalBodyPoseInWorld(context, last).inverse() @ (
                plant.EvalBodyPoseInWorld(context, finger)
            )
            corners = (
                X.rotation().matrix()
                @ ([0.0, 0.0, 0.04] + SIGNS * [0.005, 0.005, 0.03]).T
            ).T + X.translation()
            pad = (
                X.rotation().matrix() @ ([0.0, 0.0, 0.07] + SIGNS * 0.01).T
            ).T + X.translation()
            self.assertTrue(inside(pad, hand), f"pad at {angle:.2f} rad")
            self.assertTrue(inside(corners, hand), f"finger at {angle:.2f} rad")

    def test_joint_limits_keep_the_bound_small(self):
        free, scene_graph, _, joints = geometry_arm(finger=True)
        loose = link_boxes_from_scene_graph(free, scene_graph, joints, strict=True)[-1]
        limited, scene_graph, _, joints = geometry_arm(
            finger=True, finger_limits=(0.0, 0.5)
        )
        tight = link_boxes_from_scene_graph(limited, scene_graph, joints, strict=True)[
            -1
        ]
        self.assertTrue(np.all(tight.half_extents <= loose.half_extents + 1e-12))
        self.assertLess(np.prod(tight.half_extents), np.prod(loose.half_extents))
        finger_joint = limited.GetJointByName("finger_joint")
        finger = limited.GetBodyByName("finger")
        last = joints[-1].child_body()
        context = limited.CreateDefaultContext()
        for angle in np.linspace(0.0, 0.5, 11):
            finger_joint.set_angle(context, angle)
            X = limited.EvalBodyPoseInWorld(context, last).inverse() @ (
                limited.EvalBodyPoseInWorld(context, finger)
            )
            corners = (
                X.rotation().matrix()
                @ ([0.0, 0.0, 0.04] + SIGNS * [0.005, 0.005, 0.03]).T
            ).T + X.translation()
            pad = (
                X.rotation().matrix() @ ([0.0, 0.0, 0.07] + SIGNS * 0.01).T
            ).T + X.translation()
            self.assertTrue(inside(corners, tight), f"finger at {angle:.2f} rad")
            self.assertTrue(inside(pad, tight), f"pad at {angle:.2f} rad")


def attachment_arm(kind):
    """One revolute arm joint whose link carries a box on a joint of the given kind."""
    from pydrake.multibody.plant import CoulombFriction, MultibodyPlant
    from pydrake.multibody.tree import (
        BallRpyJoint,
        FixedOffsetFrame,
        PrismaticJoint,
        RevoluteJoint,
        SpatialInertia,
        UniversalJoint,
    )

    scene_graph, plant = SceneGraph(), MultibodyPlant(0.0)
    plant.RegisterAsSourceForSceneGraph(scene_graph)
    inertia = SpatialInertia.SolidBoxWithMass(1.0, 0.1, 0.1, 0.1)
    base, link, attachment = (
        plant.AddRigidBody(name, inertia) for name in ("base", "link", "attachment")
    )
    plant.WeldFrames(plant.world_frame(), base.body_frame())
    joint = plant.AddJoint(
        RevoluteJoint("joint0", base.body_frame(), link.body_frame(), [0.0, 0.0, 1.0])
    )
    F = plant.AddFrame(
        FixedOffsetFrame(
            "F",
            link.body_frame(),
            RigidTransform(RollPitchYaw(0.3, -0.2, 0.5), [0.1, 0.05, 0.2]),
        )
    )
    M = plant.AddFrame(
        FixedOffsetFrame(
            "M",
            attachment.body_frame(),
            RigidTransform(RollPitchYaw(-0.4, 0.1, 0.2), [0.02, -0.03, 0.01]),
        )
    )
    axis = np.array([0.3, 0.8, 0.52]) / np.linalg.norm([0.3, 0.8, 0.52])
    make = {
        "revolute": lambda: RevoluteJoint("a", F, M, axis, -0.4, 1.1),
        "prismatic": lambda: PrismaticJoint("a", F, M, [0.6, 0.0, 0.8], -0.05, 0.08),
        "ball_rpy": lambda: BallRpyJoint("a", F, M),
        "universal": lambda: UniversalJoint("a", F, M),
    }
    moving = plant.AddJoint(make[kind]())
    friction = CoulombFriction()
    plant.RegisterCollisionGeometry(
        link, RigidTransform([0.0, 0.0, 0.1]), Box(0.05, 0.05, 0.2), "link", friction
    )
    X_AG = RigidTransform(RollPitchYaw(0.2, 0.3, 0.0), [0.03, 0.0, 0.06])
    plant.RegisterCollisionGeometry(
        attachment, X_AG, Box(0.02, 0.04, 0.1), "box", friction
    )
    plant.Finalize()
    return plant, scene_graph, joint, moving, attachment, X_AG


class AttachmentJointTest(unittest.TestCase):
    def check(self, kind, overshoot=0.0):
        plant, scene_graph, joint, moving, attachment, X_AG = attachment_arm(kind)
        box = link_boxes_from_scene_graph(plant, scene_graph, [joint], strict=True)[0]
        lower = np.where(
            np.isfinite(moving.position_lower_limits()),
            moving.position_lower_limits() - overshoot,
            -np.pi,
        )
        upper = np.where(
            np.isfinite(moving.position_upper_limits()),
            moving.position_upper_limits() + overshoot,
            np.pi,
        )
        context = plant.CreateDefaultContext()
        rng = np.random.default_rng(3)
        corners = SIGNS * [0.01, 0.02, 0.05]
        for sample in range(500):
            q = rng.uniform(lower, upper)
            if sample < 2:
                q = (lower, upper)[sample]  # the padded limits themselves
            plant.SetPositions(
                context, np.concatenate([[rng.uniform(-np.pi, np.pi)], q])
            )
            X = (
                plant.EvalBodyPoseInWorld(context, joint.child_body()).inverse()
                @ plant.EvalBodyPoseInWorld(context, attachment)
                @ X_AG
            )
            points = (X.rotation().matrix() @ corners.T).T + X.translation()
            self.assertTrue(inside(points, box), f"{kind} at {np.round(q, 3)}")

    def test_revolute(self):
        self.check("revolute")

    def test_prismatic(self):
        self.check("prismatic")

    def test_ball(self):
        self.check("ball_rpy")

    def test_universal(self):
        self.check("universal")

    def test_a_little_past_the_limits(self):
        # Drake enforces joint limits softly; the bound allows for a small overshoot
        self.check("revolute", overshoot=0.9 * LIMIT_MARGIN_RADIANS)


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

    def test_zero_means_no_dependent_generators(self):
        _, _, _, sets = self.sets(0)
        self.assertEqual(sets.occupancy[-1].G.shape[-1], 0)

    def test_generator_counts_are_checked(self):
        for name, value in (
            ("max_generators", -1),
            ("occupancy_max_generators", -1),
            ("occupancy_max_generators", 1.5),
            ("max_generators", True),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                PlannerSettings(**{name: value})
        PlannerSettings(occupancy_max_generators=None)
        PlannerSettings(occupancy_max_generators=0)

    def test_reduce_refuses_a_negative_count(self):
        _, _, _, sets = self.sets(None)
        with self.assertRaises(ValueError):
            sets.occupancy[-1].reduce(-1)

    def test_existing_positional_settings_keep_their_meaning(self):
        settings = PlannerSettings(1.0, 50, 0.1, 10, 6, 1e-3, 10.0)
        self.assertEqual(settings.taylor_order, 6)
        self.assertEqual(settings.collision_margin, 1e-3)
        self.assertEqual(settings.max_solve_seconds, 10.0)
        self.assertEqual(settings.occupancy_max_generators, 40)


if __name__ == "__main__":
    unittest.main()
