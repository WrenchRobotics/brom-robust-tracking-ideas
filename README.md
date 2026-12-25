# brom-robust-tracking-ideas

Tracking controllers that fill [brom_drake](https://github.com/kwesiRutledge/brom_drake-py) roles. Each controller lives in its own subpackage, so it can be tested and versioned alone.

| Controller | Subpackage | Fills | Reference |
| --- | --- | --- | --- |
| ARMOUR robust passivity-based controller | `brom_robust_tracking_ideas.armour` | `kJointTrajectoryTracker` | Section VII of [Michaux et al., arXiv:2301.13308](https://arxiv.org/abs/2301.13308) |

## Install

```shell
pip install brom-robust-tracking-ideas
```

This needs Python 3.14 and brom_drake 1.3.0 or later, which `pip` installs for you.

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

## ARMOUR: what it guarantees, and when

With e = q_d − q and r = ė + K_r e, the controller keeps V = ½ rᵀ M r at or below `V_M`, for every model whose link masses and inertias lie within the uncertainty you give it. That bounds each joint's error by ε / K_r, where ε = √(2 V_M / σ_m) and σ_m is the smallest eigenvalue of the mass matrix.

The guarantee holds only if:

- the arm starts close to the trajectory (½ rᵀ M r ≤ V_M);
- the true masses and inertias are within the uncertainty set, and each link's center of mass is known exactly;
- the torques it asks for are available (it does not enforce torque limits);
- it runs nearly continuously.

**Time step.** The last condition is the one most often broken. The robust gain grows as the arm's lightest links get lighter. The Kinova Gen3 URDF has no rotor inertias, so its wrist is very light. With 3% mass error, the guarantee held at a 0.1 ms time step but failed at 1 ms. With 0.1 kg·m² of rotor inertia per joint, it held at 1 ms. As a rule of thumb (not from the paper), keep the time step below 8 α V_M σ_m / ‖w_M‖². Check each new arm by confirming that ½ rᵀ M r stays below `V_M`.

## Develop

```shell
pip install -e ".[dev]"
pytest
black --check src tests examples
```

The authors' own implementation ([roahmlab/armour](https://github.com/roahmlab/armour)) is GPL-3. This package was written from the paper's equations; do not copy code from that repository into it.

## License

[MIT](LICENSE)
