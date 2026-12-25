"""
The factory that brom_drake finds through this package's entry point, in the group
``brom_drake.performers.JointTrajectoryTracker``.
"""

from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import ModelInstanceIndex

from .controller import RobustTrackingArmController

#: The name of the brom_drake role that this performer fills.
ROLE_NAME = "JointTrajectoryTracker"


def create_performer(
    plant: MultibodyPlant, arm_model: ModelInstanceIndex, **config
) -> RobustTrackingArmController:
    """
    *Description*

    Creates the ARMOUR tracking controller for an arm.

    *Parameters*

    plant: MultibodyPlant
        A finalized plant with the controller's (nominal) model of the arm. Use a plant
        that is not the one being simulated, so that the controller never sees the true model.

    arm_model: ModelInstanceIndex
        The arm in ``plant``.

    **config
        Passed to ``RobustTrackingArmController``: ``K_r``, ``V_M``, ``alpha``,
        ``mass_uncertainty`` and ``inertia_uncertainty``.

    *Returns*

    controller: RobustTrackingArmController
        A performer for brom_drake's ``kJointTrajectoryTracker`` role.
    """
    return RobustTrackingArmController(plant, arm_model, **config)


create_performer.fills_role = ROLE_NAME
