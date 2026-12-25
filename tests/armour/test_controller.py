"""
Description:
    This file contains tests for the RobustTrackingArmController class.
"""

import unittest
from importlib import resources as impresources

import numpy as np
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import (
    JointActuatorIndex,
    FixedOffsetFrame,
    MultibodyForces,
    PrismaticJoint,
    RevoluteJoint,
    SpatialInertia,
    UnitInertia,
)
from pydrake.math import RigidTransform, RollPitchYaw
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import Context, DiagramBuilder
from pydrake.systems.primitives import Demultiplexer, TrajectorySource
from pydrake.trajectories import PiecewisePolynomial

from brom_drake import robots
from brom_drake.file_manipulation.urdf import DrakeReadyURDFConverter
from brom_drake.productions.roles.all import kJointTrajectoryTracker
from brom_robust_tracking_ideas.armour import RobustTrackingArmController


def scale_link_inertias(plant, context, links, mass_scales, inertia_scales):
    """Scales the mass and the central inertia of each link, with a fixed center of mass."""
    for body, mass_scale, inertia_scale in zip(links, mass_scales, inertia_scales):
        M_B = plant.get_body(body.index()).default_spatial_inertia()
        mass, com = M_B.get_mass(), M_B.get_com()
        shift = mass * (com @ com * np.eye(3) - np.outer(com, com))
        I_com = M_B.CalcRotationalInertia().CopyToFullMatrix3() - shift
        I_B = (inertia_scale * I_com + mass_scale * shift) / (mass_scale * mass)
        plant.get_body(body.index()).SetSpatialInertiaInBodyFrame(
            context,
            SpatialInertia(
                mass_scale * mass,
                com,
                UnitInertia(
                    I_B[0, 0], I_B[1, 1], I_B[2, 2], I_B[0, 1], I_B[0, 2], I_B[1, 2]
                ),
            ),
        )


def inverse_dynamics(
    plant: MultibodyPlant,
    context: Context,
    q: np.ndarray,
    v: np.ndarray,
    vdot: np.ndarray,
) -> np.ndarray:
    """Compute the generalized forces required for the given state and acceleration."""
    plant.SetPositions(context, q)
    plant.SetVelocities(context, v)
    forces = MultibodyForces(plant)
    plant.CalcForceElementsContribution(context, forces)
    return plant.CalcInverseDynamics(context, vdot, forces)


def create_mixed_arm(reverse_actuators=False, limits=(-np.inf, np.inf), actuate=True):
    """A branching arm with revolute and prismatic joints, and offset joint frames."""
    plant = MultibodyPlant(1e-3)
    arm = plant.AddModelInstance("arm")
    rng = np.random.default_rng(3)
    bodies, joints = [], []
    for i, (parent, joint_type) in enumerate(
        [
            (None, RevoluteJoint),
            (0, PrismaticJoint),
            (1, RevoluteJoint),
            (0, RevoluteJoint),
        ]
    ):
        inertia = SpatialInertia.SolidBoxWithMass(1.0 + i, 0.1, 0.2, 0.3).Shift(
            rng.uniform(-0.2, 0.2, 3)
        )
        bodies.append(plant.AddRigidBody(f"link{i}", arm, inertia))
        axis = rng.normal(size=3)
        joints.append(
            plant.AddJoint(
                joint_type(
                    name=f"joint{i}",
                    frame_on_parent=plant.AddFrame(
                        _fixed_frame(
                            f"P{i}",
                            (
                                plant.world_frame()
                                if parent is None
                                else bodies[parent].body_frame()
                            ),
                            rng.uniform(-0.3, 0.3, 3),
                            arm,
                        )
                    ),
                    frame_on_child=plant.AddFrame(
                        _fixed_frame(
                            f"C{i}",
                            bodies[i].body_frame(),
                            rng.uniform(-0.3, 0.3, 3),
                            arm,
                        )
                    ),
                    axis=axis / np.linalg.norm(axis),
                    pos_lower_limit=limits[0],
                    pos_upper_limit=limits[1],
                )
            )
        )
    if actuate:
        for joint in reversed(joints) if reverse_actuators else joints:
            plant.AddJointActuator(f"{joint.name()}_motor", joint)
    plant.Finalize()
    return plant, arm


def _fixed_frame(name, parent_frame, translation, model_instance):
    return FixedOffsetFrame(
        name,
        parent_frame,
        RigidTransform(RollPitchYaw(*translation), translation),
        model_instance,
    )


class TestRobustTrackingArmController(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        urdf = impresources.files(robots) / "models/kinova/gen3_7dof/gen3_7dof.urdf"
        cls.gen3_urdf = str(DrakeReadyURDFConverter(str(urdf)).convert_urdf())

    def create_gen3(self, rotor_inertia=0.0):
        plant = MultibodyPlant(1e-3)
        arm = Parser(plant).AddModels(self.gen3_urdf)[0]
        # Before Finalize(), some Drake versions (e.g., 1.56) do not list actuators by
        # model instance, so go through all of them.
        for i in range(plant.num_actuators()):
            actuator = plant.get_joint_actuator(JointActuatorIndex(i))
            if actuator.joint().model_instance() == arm:
                actuator.set_default_rotor_inertia(rotor_inertia)
        plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("base_link", arm))
        plant.Finalize()
        return plant, arm

    def test_nominal_dynamics1(self):
        """The nominal input matches Drake's dynamics, and M' - 2C is skew-symmetric."""
        rng = np.random.default_rng(0)
        for plant, arm in [
            self.create_gen3(),
            self.create_gen3(rotor_inertia=0.1),
            create_mixed_arm(),
        ]:
            controller = RobustTrackingArmController(plant, arm)
            context = plant.CreateDefaultContext()
            n = plant.num_velocities()
            for _ in range(20):
                q, v, vdot, r = rng.uniform(-1.5, 1.5, (4, n))

                # With v_a = v, the passivity-based input is the inverse dynamics
                tau, _ = controller.calc_nominal_torque_and_disturbance_bound(
                    q, v, v, vdot
                )
                np.testing.assert_allclose(
                    tau, inverse_dynamics(plant, context, q, v, vdot), atol=1e-9
                )

                # r^T M' r = 2 r^T C r, which is what the stability proof needs
                delta = 1e-6
                plant.SetPositions(context, q + delta * v)
                M_plus = plant.CalcMassMatrix(context)
                plant.SetPositions(context, q - delta * v)
                M_dot = (M_plus - plant.CalcMassMatrix(context)) / (2 * delta)
                C_r = controller._calc_parameter_torques(
                    q, v, r, np.zeros(n), with_gravity=False
                ).sum(axis=(0, 1))
                np.testing.assert_allclose(r @ M_dot @ r, 2 * r @ C_r, atol=1e-6)

    def test_uncertainty_bounds1(self):
        """No model in the uncertainty set violates w_M or the largest Lyapunov value."""
        rng = np.random.default_rng(1)
        plant, arm = self.create_gen3()
        controller = RobustTrackingArmController(
            plant, arm, mass_uncertainty=0.1, inertia_uncertainty=0.2
        )
        n_links = len(controller.links)
        largest_ratio = 0.0
        for _ in range(100):
            q, v, vdot, r = rng.uniform(-1.5, 1.5, (4, 7))
            tau, w_M = controller.calc_nominal_torque_and_disturbance_bound(
                q, v, v, vdot
            )
            context = plant.CreateDefaultContext()
            scale_link_inertias(
                plant,
                context,
                controller.links,
                1 + 0.1 * rng.choice([-1, 1], n_links),
                1 + 0.2 * rng.choice([-1, 1], n_links),
            )
            w = inverse_dynamics(plant, context, q, v, vdot) - tau
            self.assertTrue(np.all(np.abs(w) <= w_M + 1e-9))
            largest_ratio = max(largest_ratio, np.max(np.abs(w) / w_M))

            V = 0.5 * r @ plant.CalcMassMatrix(context) @ r
            self.assertLessEqual(V, controller.calc_largest_lyapunov_value(q, r) + 1e-9)
        # The bound should not be needlessly conservative, either
        self.assertGreater(largest_ratio, 0.9)

    def test_uncertainty_for_each_link1(self):
        """Uncertainty can be limited to some links (e.g., a payload)."""
        plant, arm = self.create_gen3()
        q, v = np.full(7, 0.5), np.zeros(7)
        controller = RobustTrackingArmController(
            plant, arm, mass_uncertainty={"shoulder_link": 0.5}
        )
        _, w_M = controller.calc_nominal_torque_and_disturbance_bound(
            q, v, v, np.ones(7)
        )
        self.assertGreater(w_M[0], 0)
        np.testing.assert_array_equal(w_M[1:], 0)

        with self.assertRaisesRegex(ValueError, "not_a_link"):
            RobustTrackingArmController(
                plant, arm, mass_uncertainty={"not_a_link": 0.5}
            )

    def test_robust_input1(self):
        """The robust input is zero near the trajectory, and opposes large errors."""
        plant, arm = self.create_gen3()
        controller = RobustTrackingArmController(plant, arm)
        q, zero = np.full(7, 0.5), np.zeros(7)

        def robust_input(e):
            K_r = controller.K_r
            tau, w_M = controller.calc_nominal_torque_and_disturbance_bound(
                q, zero, K_r * e, zero
            )
            return controller.calc_joint_torques(q, zero, q + e, zero, zero) - tau, w_M

        np.testing.assert_array_equal(robust_input(zero)[0], 0)
        np.testing.assert_array_equal(robust_input(np.full(7, 1e-5))[0], 0)

        e = np.full(7, 0.2)
        u, w_M = robust_input(e)
        r = controller.K_r * e
        h = controller.V_M - controller.calc_largest_lyapunov_value(q, r)
        self.assertLess(h, 0)
        # The condition that makes V decrease (for any model) is satisfied
        self.assertAlmostEqual(r @ u, r @ w_M - controller.alpha * h)

    def test_continuous_joints1(self):
        """Errors of joints without limits wrap around; errors of other joints do not."""
        v = np.zeros(4)
        q, q_wrapped = np.full(4, 0.1), np.array([0.1 + 2 * np.pi, 0.1, 0.1, 0.1])
        for limits, should_match in [((-np.inf, np.inf), True), ((-9.0, 9.0), False)]:
            plant, arm = create_mixed_arm(limits=limits)
            controller = RobustTrackingArmController(plant, arm)
            u = controller.calc_joint_torques(q, v, q, v, v)
            u_wrapped = controller.calc_joint_torques(q, v, q_wrapped, v, v)
            self.assertEqual(np.allclose(u, u_wrapped), should_match)

    def test_actuator_order1(self):
        """The output follows the order of the actuators, not the order of the joints."""
        plant, arm = create_mixed_arm(reverse_actuators=True)
        controller = RobustTrackingArmController(plant, arm)
        context = controller.CreateDefaultContext()
        q, zero = np.full(4, 0.3), np.zeros(4)
        for name, value in [
            ("arm_joint_position", q),
            ("arm_joint_velocity", zero),
            ("desired_joint_positions", q),
            ("desired_joint_velocities", zero),
            ("desired_joint_accelerations", np.array([1.0, 2.0, 3.0, 4.0])),
        ]:
            controller.GetInputPort(name).FixValue(context, value)
        u = controller.GetOutputPort("applied_arm_torque").Eval(context)
        expected = controller.calc_joint_torques(
            q, zero, q, zero, np.array([1.0, 2.0, 3.0, 4.0])
        )
        np.testing.assert_allclose(plant.MakeActuationMatrix() @ u, expected)

    def test_invalid_arguments1(self):
        plant, arm = self.create_gen3()
        for kwargs in [
            {"K_r": 0.0},
            {"V_M": -1.0},
            {"alpha": 0.0},
            {"mass_uncertainty": -0.1},
            {"inertia_uncertainty": 1.0},
        ]:
            with self.subTest(kwargs), self.assertRaises(ValueError):
                RobustTrackingArmController(plant, arm, **kwargs)

        with self.assertRaisesRegex(ValueError, "actuator"):
            RobustTrackingArmController(*create_mixed_arm(actuate=False))

    def test_tracking_error_bounds1(self):
        """Matches the values reported in the paper for the simulated Kinova Gen3."""
        plant, arm = self.create_gen3()
        controller = RobustTrackingArmController(plant, arm, K_r=5.0, V_M=1e-2)
        position_bounds, velocity_bound = controller.calc_tracking_error_bounds(5.09562)
        np.testing.assert_allclose(position_bounds, np.full(7, 0.01253), atol=1e-5)
        self.assertAlmostEqual(velocity_bound, 2 * 0.062649, places=5)

    def test_tracks_trajectory_with_wrong_model1(self):
        """
        Description:
            Fills the kJointTrajectoryTracker role in a simulation where the arm is
            heavier than the controller's model. The Lyapunov function must stay below V_M,
            which it does not without the robust input.
        """
        # Without rotor inertias, the wrist is so light that a much smaller time step is needed
        rotor_inertia, duration = 0.1, 2.0
        q_start = np.array([0.0, 0.3, 0.0, 1.2, 0.0, 0.8, 0.0])
        q_d = PiecewisePolynomial.CubicWithContinuousSecondDerivatives(
            [0.0, duration],
            np.column_stack([q_start, q_start + 0.3]),
            np.zeros(7),
            np.zeros(7),
        )
        v_d = q_d.MakeDerivative()

        largest_V = {}
        for mass_uncertainty in [0.1, 0.0]:
            builder = DiagramBuilder()

            # Robot
            plant, arm = self.create_gen3(rotor_inertia)
            station_builder = DiagramBuilder()
            station_builder.AddSystem(plant)
            splitter = station_builder.AddSystem(Demultiplexer([7, 7]))
            station_builder.Connect(
                plant.get_state_output_port(arm), splitter.get_input_port()
            )
            station_builder.ExportOutput(
                splitter.get_output_port(0), "measured_arm_position"
            )
            station_builder.ExportOutput(
                splitter.get_output_port(1), "measured_arm_velocity"
            )
            station_builder.ExportInput(
                plant.get_actuation_input_port(arm), "applied_arm_torque"
            )
            builder.AddSystem(station_builder.Build())

            # Trajectory
            for name, trajectory in [
                ("desired_joint_positions", q_d),
                ("desired_joint_velocities", v_d),
                ("desired_joint_accelerations", v_d.MakeDerivative()),
            ]:
                builder.AddNamedSystem(name, TrajectorySource(trajectory))

            # Controller
            controller = RobustTrackingArmController(
                *self.create_gen3(rotor_inertia), mass_uncertainty=mass_uncertainty
            )
            kJointTrajectoryTracker.connect_performer_ports_to(builder, controller)

            simulator = Simulator(builder.Build())
            context = plant.GetMyMutableContextFromRoot(simulator.get_mutable_context())
            n_links = len(controller.links)
            scale_link_inertias(
                plant, context, controller.links, [1.1] * n_links, [1.1] * n_links
            )
            plant.SetPositions(context, arm, q_start)

            V = 0.0
            for t in np.linspace(0, duration, 201):
                simulator.AdvanceTo(t)
                e = q_d.value(t).flatten() - plant.GetPositions(context, arm)
                e_dot = v_d.value(t).flatten() - plant.GetVelocities(context, arm)
                r = e_dot + controller.K_r * e
                V = max(V, 0.5 * r @ plant.CalcMassMatrix(context) @ r)
            largest_V[mass_uncertainty] = V

        self.assertLessEqual(largest_V[0.1], controller.V_M)
        self.assertGreater(largest_V[0.0], controller.V_M)


if __name__ == "__main__":
    unittest.main()
