"""
Torque sets, checked against the tracking controller itself: at sampled times, plans and
tracking errors, the controller's nominal torque must lie in the planner's set, and its
disturbance bound must be below the planner's.
"""

import unittest

import numpy as np
from pydrake.math import RigidTransform, RollPitchYaw
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import (
    FixedOffsetFrame,
    RevoluteJoint,
    RotationalInertia,
    SpatialInertia,
)

from brom_robust_tracking_ideas.armour import RobustTrackingArmController
from brom_robust_tracking_ideas.armour.planner.dynamics import (
    TorqueModel,
    reference_sets,
    torque_sets,
)
from brom_robust_tracking_ideas.armour.planner.forward_occupancy import (
    forward_kinematics,
)
from brom_robust_tracking_ideas.armour.planner.trajectory import JointTrajectoryFamily

RNG = np.random.default_rng(4)

JOINTS = [
    ([0.0, 0.0, 1.0], RollPitchYaw(0.0, 0.0, 0.0), [0.0, 0.0, 0.10]),
    ([0.0, 1.0, 0.0], RollPitchYaw(0.3, 0.0, 0.2), [0.02, 0.0, 0.25]),
    ([1.0, 0.0, 0.0], RollPitchYaw(0.0, -0.4, 0.1), [0.0, 0.03, 0.30]),
]


def make_arm(
    time_step=0.0,
    gear_ratio=None,
    scene_graph=None,
    link_geometry=True,
    gripper_shape=None,
    finger=False,
    second_arm=False,
    finger_limits=None,
    child_frame_shift=None,
    joint_frame_slide=None,
    base_offset=None,
    elbow_slider=False,
    joint_limits=None,
    base_on_rail=False,
    universal_first_joint=False,
):
    """
    The test arm. With ``scene_graph``, registered with it, with collision boxes on its links
    (unless ``link_geometry`` is False) and on the gripper (or ``gripper_shape``); ``finger``
    adds a finger on its own revolute joint; ``second_arm`` adds a model instance with a joint
    named like the arm's first. ``child_frame_shift`` (a RigidTransform) moves each joint's
    child-side frame within its body, giving the same arm with other body frames.
    ``joint_frame_slide`` (m) slides both frames of every joint along its axis, which moves no
    body: the same arm with other joint frames. ``base_offset`` (m) moves where the base is
    welded to the world. ``elbow_slider`` puts a prismatic joint between the first link and the
    second joint. ``joint_limits`` (lower, upper) applies to every arm joint. ``base_on_rail``
    mounts the base on a prismatic joint instead of welding it; ``universal_first_joint`` makes
    the first joint a universal joint (two positions) with the same name.
    """
    plant = MultibodyPlant(time_step)
    if scene_graph is not None:
        plant.RegisterAsSourceForSceneGraph(scene_graph)
    arm = plant.AddModelInstance("arm")
    bodies = [
        plant.AddRigidBody(
            "base", arm, SpatialInertia.SolidBoxWithMass(2.0, 0.1, 0.1, 0.1)
        )
    ]
    for i in range(len(JOINTS)):
        inertia = SpatialInertia.MakeFromCentralInertia(
            1.0 + 0.3 * i,
            [0.01, -0.005, 0.12],
            RotationalInertia(0.010, 0.012, 0.004, 0.0005, -0.0003, 0.0004),
        )
        bodies.append(plant.AddRigidBody(f"link{i}", arm, inertia))
    base_pose = RigidTransform(
        RollPitchYaw(0.1, 0.2, 0.3),
        np.array([0.1, -0.2, 0.05]) + np.asarray(base_offset or [0.0, 0.0, 0.0]),
    )
    if base_on_rail:
        from pydrake.multibody.tree import PrismaticJoint

        rail = plant.AddFrame(FixedOffsetFrame("rail", plant.world_frame(), base_pose))
        plant.AddJoint(
            PrismaticJoint(
                "rail", rail, bodies[0].body_frame(), [1.0, 0.0, 0.0], -0.5, 0.5
            )
        )
    else:
        plant.WeldFrames(plant.world_frame(), bodies[0].body_frame(), base_pose)
    slider = None
    if elbow_slider:
        # A sliding body between link0 and the second joint, which hangs from it instead
        from pydrake.multibody.tree import PrismaticJoint

        slider = plant.AddRigidBody(
            "slider", arm, SpatialInertia.SolidBoxWithMass(0.2, 0.03, 0.03, 0.03)
        )
        plant.AddJoint(
            PrismaticJoint(
                "slide",
                bodies[1].body_frame(),
                slider.body_frame(),
                [0.0, 0.0, 1.0],
                -0.05,
                0.05,
            )
        )
    joints = []
    for i, (axis, rpy, offset) in enumerate(JOINTS):
        # In a body whose frame was shifted, a point fixed in it moves with the shift
        in_body = (
            child_frame_shift if (child_frame_shift and i > 0) else RigidTransform()
        )
        F = plant.AddFrame(
            FixedOffsetFrame(
                f"F{i}",
                (slider if (slider is not None and i == 1) else bodies[i]).body_frame(),
                in_body
                @ RigidTransform(rpy, offset)
                @ RigidTransform(np.asarray(axis) * (joint_frame_slide or 0.0)),
            )
        )
        M = plant.AddFrame(
            FixedOffsetFrame(
                f"M{i}",
                bodies[i + 1].body_frame(),
                (child_frame_shift or RigidTransform())
                @ RigidTransform(RollPitchYaw(0.05 * i, 0.0, -0.1), [0.0, 0.01, -0.02])
                @ RigidTransform(np.asarray(axis) * (joint_frame_slide or 0.0)),
            )
        )
        if universal_first_joint and i == 0:
            from pydrake.multibody.tree import UniversalJoint

            joint = plant.AddJoint(UniversalJoint(f"joint{i}", F, M, 0.1))
        else:
            joint = plant.AddJoint(
                RevoluteJoint(f"joint{i}", F, M, axis, 0.1 * (i + 1))
            )
        if joint_limits is not None:
            joint.set_position_limits([joint_limits[0]], [joint_limits[1]])
        joints.append(joint)
        if joint.num_velocities() != 1:
            continue  # Drake can't actuate it; only a geometry plant uses such a joint
        actuator = plant.AddJointActuator(f"motor{i}", joint, 50.0 - 10 * i)
        actuator.set_default_rotor_inertia(1e-4)
        actuator.set_default_gear_ratio(10.0 + i if gear_ratio is None else gear_ratio)
    # A gripper welded to the last link, so a moving link that is not a joint's child is covered
    gripper = plant.AddRigidBody(
        "gripper", arm, SpatialInertia.SolidBoxWithMass(0.4, 0.05, 0.08, 0.04)
    )
    plant.WeldFrames(
        bodies[-1].body_frame(),
        gripper.body_frame(),
        (child_frame_shift or RigidTransform())
        @ RigidTransform(RollPitchYaw(0.0, 0.2, 0.0), [0.06, 0.0, 0.0]),
    )
    if scene_graph is not None:
        from pydrake.geometry import Box
        from pydrake.multibody.plant import CoulombFriction

        friction = CoulombFriction()
        plant.RegisterCollisionGeometry(
            gripper,
            RigidTransform(),
            gripper_shape or Box(0.05, 0.08, 0.04),
            "gripper",
            friction,
        )
        if link_geometry:
            for i, body in enumerate(bodies[1:]):
                plant.RegisterCollisionGeometry(
                    body,
                    RigidTransform([0.0, 0.0, 0.12]),
                    Box(0.06, 0.06, 0.24),
                    f"link{i}",
                    friction,
                )
        if finger:
            finger_body = plant.AddRigidBody(
                "finger", arm, SpatialInertia.SolidBoxWithMass(0.05, 0.01, 0.01, 0.06)
            )
            plant.AddJoint(
                RevoluteJoint(
                    "finger_joint",
                    plant.AddFrame(
                        FixedOffsetFrame(
                            "finger_mount",
                            gripper.body_frame(),
                            RigidTransform([0.03, 0.0, 0.0]),
                        )
                    ),
                    finger_body.body_frame(),
                    [0.0, 1.0, 0.0],
                    *(finger_limits or (-np.inf, np.inf)),
                )
            )
            plant.RegisterCollisionGeometry(
                finger_body,
                RigidTransform([0.0, 0.0, 0.04]),
                Box(0.01, 0.01, 0.06),
                "finger",
                friction,
            )
            # A pad welded onto the moving finger, as on a Robotiq gripper
            pad = plant.AddRigidBody(
                "pad", arm, SpatialInertia.SolidBoxWithMass(0.01, 0.01, 0.01, 0.01)
            )
            plant.WeldFrames(
                finger_body.body_frame(),
                pad.body_frame(),
                RigidTransform([0.0, 0.0, 0.07]),
            )
            plant.RegisterCollisionGeometry(
                pad, RigidTransform(), Box(0.02, 0.02, 0.02), "pad", friction
            )
        if second_arm:
            other = plant.AddModelInstance("other_arm")
            a = plant.AddRigidBody(
                "other_base", other, SpatialInertia.SolidBoxWithMass(1.0, 0.1, 0.1, 0.1)
            )
            b = plant.AddRigidBody(
                "other_link", other, SpatialInertia.SolidBoxWithMass(1.0, 0.1, 0.1, 0.1)
            )
            plant.WeldFrames(
                plant.world_frame(), a.body_frame(), RigidTransform([1.0, 0.0, 0.0])
            )
            plant.AddJoint(
                RevoluteJoint("joint0", a.body_frame(), b.body_frame(), [0.0, 0.0, 1.0])
            )
    plant.Finalize()
    return plant, arm, joints


class TorqueModelTest(unittest.TestCase):
    def test_reads_the_controller(self):
        plant, arm, joints = make_arm()
        controller = RobustTrackingArmController(plant, arm, mass_uncertainty=0.03)
        model = TorqueModel.from_controller(controller)
        names = [body.name() for body in controller.links]
        self.assertIn("gripper", names)
        self.assertEqual(model.link_parent[names.index("gripper")], 2)
        np.testing.assert_allclose(model.effort_limits, [50.0, 40.0, 30.0])
        self.assertTrue(np.all(model.reflected_inertia > 0))


class TorqueSetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant, cls.arm, cls.joints = make_arm()
        cls.controller = RobustTrackingArmController(
            cls.plant, cls.arm, K_r=5.0, mass_uncertainty=0.03
        )
        cls.model = TorqueModel.from_controller(cls.controller)
        cls.family = JointTrajectoryFamily(
            q0=[0.4, -0.8, 1.2],
            v0=[0.3, -0.2, 0.1],
            a0=[0.5, 0.2, -0.4],
            eta=np.pi / 48,
        )
        cls.n_intervals, cls.eps_p, cls.eps_v = 10, 0.0125, 0.025
        sets = cls.family.reachable_sets(cls.n_intervals)
        ids = cls.family.ids
        cls.checked = [1, 6]
        cls.torques = {}
        for i in cls.checked:
            q, v, v_a, vdot_a = reference_sets(
                sets[i]["position"],
                sets[i]["velocity"],
                sets[i]["acceleration"],
                [cls.eps_p] * 3,
                [cls.eps_v] * 3,
                cls.model.K_r,
                ids,
            )
            poses = forward_kinematics(cls.model.chain, q, keep_ids=ids.all_k)
            cls.torques[i] = torque_sets(
                cls.model, poses, v, v_a, vdot_a, keep_ids=ids.all_k
            )

    def sample(self, i, k):
        """A point of the interval: the controller's torque and disturbance bound there."""
        t = RNG.uniform(i / self.n_intervals, (i + 1) / self.n_intervals)
        q_d, v_d, a_d = self.family.evaluate(k, t)
        e = self.eps_p * RNG.uniform(-1, 1, 3)
        e_dot = self.eps_v * RNG.uniform(-1, 1, 3)
        q, v = q_d - e, v_d - e_dot
        K_r = self.model.K_r
        return self.controller.calc_nominal_torque_and_disturbance_bound(
            q, v, v_d + K_r * e, a_d + K_r * e_dot
        )

    def test_nominal_torque_is_in_its_set(self):
        ids = self.family.ids
        for _ in range(8):
            k = RNG.uniform(-1, 1, 3)
            for i in self.checked:
                sliced = [
                    t.slice_many({ids.k(j): k[j] for j in range(3)})
                    for t in self.torques[i].nominal
                ]
                bounds = [s.bounds() for s in sliced]
                for _ in range(6):
                    tau, _ = self.sample(i, k)
                    for j in range(3):
                        low, high = bounds[j]
                        self.assertLessEqual(
                            low[0] - 1e-9, tau[j], f"joint {j}, interval {i}"
                        )
                        self.assertGreaterEqual(
                            high[0] + 1e-9, tau[j], f"joint {j}, interval {i}"
                        )

    def test_disturbance_bound_covers_the_controllers(self):
        for _ in range(30):
            k = RNG.uniform(-1, 1, 3)
            for i in self.checked:
                _, w_M = self.sample(i, k)
                self.assertTrue(np.all(w_M <= self.torques[i].disturbance_bound + 1e-9))

    def test_sets_are_tight_enough_to_plan_with(self):
        ids = self.family.ids
        sliced = [
            t.slice_many({ids.k(j): 0.0 for j in range(3)})
            for t in self.torques[6].nominal
        ]
        widths = [np.ptp(np.array(s.bounds())) for s in sliced]
        # A few N m at most, against limits of 30 to 50 N m
        self.assertLess(max(widths), 5.0)

    def test_limit_violation(self):
        torques = self.torques[6]
        ok = torques.limit_violation(self.model.effort_limits)
        self.assertTrue(
            np.all(ok < 0), "the plans are gentle, so every limit should hold"
        )
        tight = torques.limit_violation(np.full(3, 1e-3))
        self.assertTrue(np.any(tight > 0))


if __name__ == "__main__":
    unittest.main()
