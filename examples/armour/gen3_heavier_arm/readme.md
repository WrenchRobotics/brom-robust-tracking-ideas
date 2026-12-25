# Robust Tracking with an Uncertain Arm

This example fills the `kJointTrajectoryTracker` role with the `RobustTrackingArmController`, an implementation of the low-level controller from [Can't Touch This: Real-Time, Safe Motion Planning and Control for Manipulators Under Uncertainty](https://arxiv.org/abs/2301.13308) (Section VII).

The simulated Kinova Gen3 is 3% heavier than the controller's model of it. The controller still keeps its Lyapunov function `0.5 r^T M r` below the level `V_M` that you choose.

```shell
python example.py
```

## Using the role with your own robot

`kJointTrajectoryTracker` finds what to connect to by name. Your `DiagramBuilder` must contain:

| Name | Kind |
| --- | --- |
| `measured_arm_position`, `measured_arm_velocity` | Output ports |
| `desired_joint_positions`, `desired_joint_velocities`, `desired_joint_accelerations` | Output ports, or systems with one output port (e.g., a named `TrajectorySource`) |
| `applied_arm_torque` | Input port |

`create_arm_station()` in this example shows how to give a `MultibodyPlant` those port names.

To use your own tracking controller, give your `LeafSystem` the performer ports listed in brom_drake's `brom_drake/productions/roles/tracking/joint_trajectory_tracker.py`.

## Choosing the time step

The guarantee assumes that the controller runs continuously. The Gen3 URDF has no rotor inertias, so its wrist is very light and the guarantee is lost with a time step of 1 ms. This example uses 0.1 ms. Larger uncertainties need smaller time steps; see the notes of `RobustTrackingArmController` and this repo's README for a rule of thumb. If you know your robot's rotor inertias, then adding them to the plant allows larger time steps.
