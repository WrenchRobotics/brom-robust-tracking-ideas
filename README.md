# brom-robust-tracking-ideas

Controllers and planners that fill [brom_drake](https://github.com/kwesiRutledge/brom_drake-py) roles. Each method lives in its own subpackage, so it can be tested and versioned alone.

| Performer | Subpackage | Fills | Reference |
| --- | --- | --- | --- |
| ARMOUR robust passivity-based controller | `brom_robust_tracking_ideas.armour` | `kJointTrajectoryTracker` | Section VII of [Michaux et al., arXiv:2301.13308](https://arxiv.org/abs/2301.13308) |
| ARMOUR reachability-based planner | `brom_robust_tracking_ideas.armour.planner` | `kOnlineMotionPlanner` | Sections V and VI of the same paper |

## Install

```shell
pip install brom-robust-tracking-ideas
```

This needs Python 3.14 and brom_drake 1.3.2 or later, which `pip` installs for you.

## Use

brom_drake can find the controller by role, without importing it first:

```python
from brom_drake.all import kJointTrajectoryTracker, load_performer_factory

factory = load_performer_factory(kJointTrajectoryTracker, "armour")
controller = factory(nominal_plant, arm_model, mass_uncertainty=0.03)
kJointTrajectoryTracker.connect_performer_ports_to(builder, controller)
```

Or import it directly:

```python
from brom_robust_tracking_ideas.armour import RobustTrackingArmController
```

`nominal_plant` should be a plant of its own, holding the controller's model of the arm, not the plant being simulated. [`examples/armour/gen3_heavier_arm`](examples/armour/gen3_heavier_arm) runs a Kinova Gen3 that is 3% heavier than the controller's model.

### ARMOUR's planner

Cast it with ARMOUR's tracker, made with the same `K_r`, `V_M`, `alpha` and uncertainty, so the planner's checks hold for what that tracker does:

```python
from brom_drake.all import kOnlineMotionPlanner, load_performer_factory

planner = load_performer_factory(kOnlineMotionPlanner, "armour")(
    nominal_plant,
    arm_model,
    obstacles=[(center, size)],  # boxes in the world frame (m)
    mass_uncertainty=0.03,
)
```

Every 0.5 s (`replanning_period`), it plans one second ahead (`PlannerSettings.t_f`), choosing one number per joint so that the plan's stop is as close as possible to the next goal, subject to these checks:

- joint position and velocity limits;
- torque limits, including the tracker's robust term;
- clearance from every obstacle.

Every check holds for every instant and every tracking error the tracker allows. If no plan passes, the arm keeps following the previous plan, which ends at rest.

The checks only cover what the link boxes cover. The default boxes come from the joints alone (`link_boxes_from_kinematics`); pass `link_boxes` from `link_boxes_from_scene_graph` for the real geometry. With a `meshcat` and `show_occupancy=True`, each plan's link boxes are drawn in Meshcat. They start hidden: show them from the scene tree or the "Show ARMOUR occupancy" buttons.

In a simulation, the planner runs at fixed simulated times, so its speed only changes how long a run takes. About 5 s per plan for a 7-joint arm is fine in simulation, but too slow for a real robot.

## ARMOUR: what it guarantees, and when

With e = q_d − q and r = ė + K_r e, the controller keeps V = ½ rᵀ M r at or below `V_M`, for every model whose link masses and inertias lie within the uncertainty you give it. That bounds each joint's error by ε / K_r, where ε = √(2 V_M / σ_m) and σ_m is the smallest eigenvalue of the mass matrix.

The guarantee holds only if:

- the arm starts close to the trajectory (½ rᵀ M r ≤ V_M);
- the true masses and inertias are within the uncertainty set, and each link's center of mass is known exactly;
- the torques it asks for are available (it does not enforce torque limits);
- it runs nearly continuously.

**Time step.** The last condition is the one most often broken. The robust gain grows as the arm's lightest links get lighter. The Kinova Gen3 URDF has no rotor inertias, so its wrist is very light. With 3% mass error, the guarantee held at a 0.1 ms time step but failed at 1 ms. With 0.1 kg·m² of rotor inertia per joint, it held at 1 ms. As a rule of thumb (not from the paper), keep the time step below 8 α V_M σ_m / ‖w_M‖². Check each new arm by confirming that ½ rᵀ M r stays below `V_M`.

**Motor inertia, for the planner.** The planner keeps every link the tracking error ε / K_r away from trouble. Without motor (reflected) inertia, σ_m is tiny and that bound is huge: about 2 rad for the Gen3 URDF, so no plan can be proven safe. Give the plant realistic motor inertia (rotor inertia and gear ratio on each actuator), or pass a known `sigma_m`. The paper's Gen3 model has σ_m ≈ 5.1.

## Develop

```shell
pip install -e ".[dev]"
pytest
black --check src tests examples
```

The authors' own implementation ([roahmlab/armour](https://github.com/roahmlab/armour)) is GPL-3. This package was written from the paper's equations; do not copy code from that repository into it.

## License

[MIT](LICENSE)
