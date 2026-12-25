"""
Description:
    Tracks a joint trajectory with a Kinova Gen3 whose links are all 3% heavier than
    the controller's model of them, by filling the kJointTrajectoryTracker role with
    the RobustTrackingArmController.
"""

from importlib import resources as impresources

import numpy as np
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import ModelInstanceIndex, SpatialInertia
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import DiagramBuilder
from pydrake.systems.primitives import Demultiplexer, TrajectorySource
from pydrake.trajectories import PiecewisePolynomial

from brom_drake import robots
from brom_drake.all import (
    DrakeReadyURDFConverter,
    kJointTrajectoryTracker,
)
from brom_robust_tracking_ideas.armour import RobustTrackingArmController

TRUE_MASS_SCALE = 1.03

# The Gen3 URDF has no rotor inertias, so its wrist is very light. The controller
# must run quickly to maintain its guarantee (it is lost with a time step of 1e-3).
TIME_STEP = 1e-4


def create_arm_plant(urdf_path: str):
    plant = MultibodyPlant(time_step=TIME_STEP)
    arm = Parser(plant).AddModels(urdf_path)[0]
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("base_link", arm))
    plant.Finalize()
    return plant, arm


def create_arm_station(plant: MultibodyPlant, arm: ModelInstanceIndex):
    """Wraps the plant in a diagram with the port names that the role looks for."""
    builder = DiagramBuilder()
    builder.AddNamedSystem("plant", plant)
    n = plant.num_positions(arm)
    state_splitter = builder.AddSystem(Demultiplexer([n, n]))
    builder.Connect(plant.get_state_output_port(arm), state_splitter.get_input_port())
    builder.ExportOutput(state_splitter.get_output_port(0), "measured_arm_position")
    builder.ExportOutput(state_splitter.get_output_port(1), "measured_arm_velocity")
    builder.ExportInput(plant.get_actuation_input_port(arm), "applied_arm_torque")
    station = builder.Build()
    station.set_name("arm_station")
    return station


def main():
    gen3_urdf = impresources.files(robots) / "models/kinova/gen3_7dof/gen3_7dof.urdf"
    urdf_path = str(DrakeReadyURDFConverter(str(gen3_urdf)).convert_urdf())

    # The robot
    builder = DiagramBuilder()
    true_plant, true_arm = create_arm_plant(urdf_path)
    builder.AddSystem(create_arm_station(true_plant, true_arm))

    # The desired trajectory
    q_start = np.array([0.0, 0.3, 0.0, 1.2, 0.0, 0.8, 0.0])
    q_middle = np.array([0.6, 0.8, -0.4, 1.6, 0.5, 0.3, 0.7])
    q_end = np.array([1.0, 0.2, 0.3, 0.9, -0.4, 1.0, -0.5])
    q_d = PiecewisePolynomial.CubicWithContinuousSecondDerivatives(
        [0.0, 2.0, 4.0],
        np.column_stack([q_start, q_middle, q_end]),
        np.zeros(7),
        np.zeros(7),
    )
    v_d = q_d.MakeDerivative()
    builder.AddNamedSystem("desired_joint_positions", TrajectorySource(q_d))
    builder.AddNamedSystem("desired_joint_velocities", TrajectorySource(v_d))
    builder.AddNamedSystem(
        "desired_joint_accelerations", TrajectorySource(v_d.MakeDerivative())
    )

    # Fill the role. The controller only knows the nominal model.
    nominal_plant, nominal_arm = create_arm_plant(urdf_path)
    controller = RobustTrackingArmController(
        nominal_plant, nominal_arm, mass_uncertainty=0.03
    )
    kJointTrajectoryTracker.connect_performer_ports_to(builder, controller)
    diagram = builder.Build()

    # Make the robot heavier than the controller expects
    simulator = Simulator(diagram)
    plant_context = true_plant.GetMyMutableContextFromRoot(
        simulator.get_mutable_context()
    )
    for body_index in true_plant.GetBodyIndices(true_arm):
        body = true_plant.get_body(body_index)
        M_B = body.default_spatial_inertia()
        body.SetSpatialInertiaInBodyFrame(
            plant_context,
            SpatialInertia(
                TRUE_MASS_SCALE * M_B.get_mass(), M_B.get_com(), M_B.get_unit_inertia()
            ),
        )
    true_plant.SetPositions(plant_context, true_arm, q_start)

    # Simulate
    largest_error, largest_V = np.zeros(7), 0.0
    for t in np.arange(0.0, q_d.end_time() + 1e-9, 0.01):
        simulator.AdvanceTo(t)
        q = true_plant.GetPositions(plant_context, true_arm)
        v = true_plant.GetVelocities(plant_context, true_arm)
        e = q_d.value(t).flatten() - q
        r = v_d.value(t).flatten() - v + controller.K_r * e
        V = 0.5 * r @ true_plant.CalcMassMatrix(plant_context) @ r
        largest_error = np.maximum(largest_error, np.abs(e))
        largest_V = max(largest_V, V)

    print("Largest tracking error of each joint (rad):", largest_error.round(5))
    print(f"Largest Lyapunov value: {largest_V:.5f} (guarantee: <= {controller.V_M})")


if __name__ == "__main__":
    main()
