"""
ARMOUR's planner as a brom_drake performer, end to end: the true arm, ARMOUR's tracker and
planner in one Drake simulation. The arm must reach the goal, stay within the tracking-error
bound the planner assumed the whole time, and never put a point of a link box in the obstacle.
"""

import unittest

import numpy as np
from pydrake.common.value import AbstractValue
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import DiagramBuilder
from pydrake.systems.primitives import ConstantValueSource, Demultiplexer, VectorLogSink

from brom_robust_tracking_ideas.armour.performer import (
    create_performer as create_tracker,
)
from brom_robust_tracking_ideas.armour.planner.forward_occupancy import (
    LinkBox,
    box_halfspaces,
)
from brom_robust_tracking_ideas.armour.planner.performer import (
    ArmourPlannerSystem,
    create_performer,
    link_boxes_from_kinematics,
)
from brom_robust_tracking_ideas.armour.planner.planner import PlannerSettings

from . import test_dynamics

GEAR_RATIO = 100.0  # realistic motor inertia: reflected inertia 1e-4 * 100^2 = 1 kg m^2


def world_points(plant, joints, boxes, q, per_box=30, rng=None):
    rng = rng or np.random.default_rng(0)
    context = plant.CreateDefaultContext()
    for joint, angle in zip(joints, q):
        joint.set_angle(context, angle)
    points = []
    for joint, box in zip(joints, boxes):
        X = plant.EvalBodyPoseInWorld(context, joint.child_body())
        points.extend(
            X.multiply(box.center + box.half_extents * rng.uniform(-1, 1, 3))
            for _ in range(per_box)
        )
    return np.array(points)


class FactoryTest(unittest.TestCase):
    def test_discovered_by_brom_drake(self):
        from brom_drake.all import (
            find_performers,
            kOnlineMotionPlanner,
            load_performer_factory,
        )

        self.assertIn("armour", [p.name for p in find_performers(kOnlineMotionPlanner)])
        self.assertIs(
            load_performer_factory(kOnlineMotionPlanner, "armour"), create_performer
        )

    def test_builds_with_the_role_ports(self):
        from brom_drake.all import kOnlineMotionPlanner

        plant, arm, _ = test_dynamics.make_arm(gear_ratio=GEAR_RATIO)
        system = create_performer(plant, arm)
        self.assertIsInstance(system, ArmourPlannerSystem)
        for assignment in kOnlineMotionPlanner.port_assignments:
            if assignment.is_required:
                name = assignment.performer_port_name
                self.assertTrue(
                    system.HasInputPort(name) or system.HasOutputPort(name), name
                )
        position_error, velocity_error = system.tracking_error_bounds
        self.assertTrue(
            np.all(position_error < 0.05),
            "realistic motor inertia gives a usable bound",
        )

    def test_kinematic_link_boxes_cover_the_segment_to_the_next_joint(self):
        plant, arm, joints = test_dynamics.make_arm()
        boxes = link_boxes_from_kinematics(joints, radius=0.05)
        start = joints[0].frame_on_child().GetFixedPoseInBodyFrame().translation()
        end = joints[1].frame_on_parent().GetFixedPoseInBodyFrame().translation()
        for point in (start, end):
            self.assertTrue(
                np.all(np.abs(point - boxes[0].center) <= boxes[0].half_extents + 1e-12)
            )

    def test_replanning_period_must_fit_the_horizon(self):
        plant, arm, _ = test_dynamics.make_arm(gear_ratio=GEAR_RATIO)
        with self.assertRaises(ValueError):
            create_performer(plant, arm, replanning_period=2.0)


class EndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n = 3
        builder = DiagramBuilder()
        true_plant, true_arm, cls.true_joints = test_dynamics.make_arm(
            time_step=1e-3, gear_ratio=GEAR_RATIO
        )
        builder.AddSystem(true_plant)
        nominal, nominal_arm, cls.joints = test_dynamics.make_arm(gear_ratio=GEAR_RATIO)

        cls.q_start = np.array([0.4, -0.8, 1.2])
        cls.goal = cls.q_start + np.array([0.35, 0.0, 0.0])
        cls.boxes = link_boxes_from_kinematics(cls.joints, radius=0.05, tip_length=0.1)
        # An obstacle beside the arm's path, which it must keep clear of
        mid = world_points(
            nominal, cls.joints, cls.boxes, (cls.q_start + cls.goal) / 2, 100
        )
        cls.obstacle = box_halfspaces(
            mid.max(axis=0) + np.array([0.12, 0.12, 0.0]), [0.05, 0.05, 0.3]
        )

        tracker = builder.AddSystem(
            create_tracker(nominal, nominal_arm, K_r=5.0, mass_uncertainty=0.03)
        )
        cls.planner = builder.AddSystem(
            create_performer(
                nominal,
                nominal_arm,
                obstacles=[cls.obstacle],
                link_boxes=cls.boxes,
                planner_settings=PlannerSettings(n_intervals=20, eta=np.pi / 24),
                K_r=5.0,
                mass_uncertainty=0.03,
            )
        )
        demux = builder.AddSystem(Demultiplexer([n, n]))
        builder.Connect(
            true_plant.get_state_output_port(true_arm), demux.get_input_port()
        )
        for system in (tracker, cls.planner):
            builder.Connect(
                demux.get_output_port(0), system.GetInputPort("arm_joint_position")
            )
            builder.Connect(
                demux.get_output_port(1), system.GetInputPort("arm_joint_velocity")
            )
        for name in (
            "desired_joint_positions",
            "desired_joint_velocities",
            "desired_joint_accelerations",
        ):
            builder.Connect(cls.planner.GetOutputPort(name), tracker.GetInputPort(name))
        builder.Connect(
            tracker.GetOutputPort("applied_arm_torque"),
            true_plant.get_actuation_input_port(true_arm),
        )
        goals = builder.AddSystem(
            ConstantValueSource(AbstractValue.Make(cls.goal[None, :]))
        )
        builder.Connect(
            goals.get_output_port(), cls.planner.GetInputPort("goal_configurations")
        )
        cls.actual = builder.AddSystem(VectorLogSink(n))
        cls.desired = builder.AddSystem(VectorLogSink(n))
        builder.Connect(demux.get_output_port(0), cls.actual.get_input_port())
        builder.Connect(
            cls.planner.GetOutputPort("desired_joint_positions"),
            cls.desired.get_input_port(),
        )
        diagram = builder.Build()

        simulator = Simulator(diagram)
        context = simulator.get_mutable_context()
        true_plant.SetPositions(
            true_plant.GetMyMutableContextFromRoot(context), true_arm, cls.q_start
        )
        simulator.Initialize()
        cls.duration = cls.planner.expected_duration(cls.q_start, cls.goal[None, :])
        simulator.AdvanceTo(cls.duration)
        cls.context = context
        cls.true_plant, cls.true_arm = true_plant, true_arm

    def test_reaches_the_goal(self):
        q_final = self.true_plant.GetPositions(
            self.true_plant.GetMyContextFromRoot(self.context), self.true_arm
        )
        np.testing.assert_allclose(q_final, self.goal, atol=0.02)
        records = self.planner.planning_records
        self.assertGreater(len(records), 2)
        self.assertTrue(records[0].succeeded)

    def test_stays_within_the_tracking_error_bound(self):
        position_error, _ = self.planner.tracking_error_bounds
        actual = self.actual.FindLog(self.context).data()
        desired = self.desired.FindLog(self.context).data()
        self.assertTrue(
            np.all(np.abs(actual - desired) <= position_error[:, None] + 1e-9)
        )

    def test_never_enters_the_obstacle(self):
        A, b = self.obstacle
        rng = np.random.default_rng(1)
        log = self.actual.FindLog(self.context)
        for q in log.data().T[::25]:
            points = world_points(
                self.true_plant, self.true_joints, self.boxes, q, 15, rng
            )
            self.assertFalse(np.any(np.all(points @ A.T <= b, axis=1)))


class OccupancyViewTest(unittest.TestCase):
    def test_draws_hidden_boxes_and_toggles_them(self):
        try:
            from pydrake.geometry import Meshcat

            meshcat = Meshcat()
        except Exception as error:  # pragma: no cover - depends on the machine
            self.skipTest(f"no Meshcat here: {error}")
        plant, arm, _ = test_dynamics.make_arm(gear_ratio=GEAR_RATIO)
        system = create_performer(
            plant,
            arm,
            planner_settings=PlannerSettings(n_intervals=5),
            meshcat=meshcat,
            show_occupancy=True,
        )
        result = system.planner.plan(
            np.array([0.4, -0.8, 1.2]),
            np.zeros(3),
            np.zeros(3),
            np.array([0.45, -0.8, 1.2]),
        )
        self.assertTrue(result.succeeded, result.message)
        system.view.show_plan(result, 0.0)
        self.assertTrue(meshcat.HasPath("/armour/occupancy/interval_000/link_0"))
        self.assertFalse(system.view.visible["/armour/occupancy"])
        system.view.publish(0.3)
        self.assertTrue(meshcat.HasPath("/armour/occupancy_now/link_2"))
        # One click on the button (Drake's Python Meshcat cannot click from a test)
        real_clicks = meshcat.GetButtonClicks
        system.view.meshcat = type("Clicked", (), {})()
        for name in ("SetProperty", "SetObject", "SetTransform", "Delete", "HasPath"):
            setattr(system.view.meshcat, name, getattr(meshcat, name))
        system.view.meshcat.GetButtonClicks = lambda button: real_clicks(button) + (
            button == "Show ARMOUR occupancy"
        )
        system.view.publish(0.35)
        self.assertTrue(system.view.visible["/armour/occupancy"])


if __name__ == "__main__":
    unittest.main()
