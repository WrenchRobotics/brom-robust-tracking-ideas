"""
Description:
    Checks that brom_drake can find and use this package's ARMOUR performer.
"""

import unittest
from importlib.metadata import entry_points

from brom_drake.productions.roles.all import (
    find_missing_role_ports,
    kJointTrajectoryTracker,
    load_performer_factory,
)
from brom_robust_tracking_ideas.armour import create_performer

GROUP = "brom_drake.performers.JointTrajectoryTracker"


class TestPerformer(unittest.TestCase):
    def test_entry_point1(self):
        """The package declares ARMOUR in the role's entry point group."""
        values = {ep.name: ep.value for ep in entry_points(group=GROUP)}
        self.assertEqual(
            values.get("armour"),
            "brom_robust_tracking_ideas.armour.performer:create_performer",
        )
        self.assertIs(entry_points(group=GROUP)["armour"].load(), create_performer)
        self.assertEqual(create_performer.fills_role, kJointTrajectoryTracker.name)

    def test_found_by_brom_drake1(self):
        """brom_drake's loader finds the performer, and it has every port the role needs."""
        from tests.armour.test_controller import create_mixed_arm

        role = kJointTrajectoryTracker
        factory = load_performer_factory(role, "armour")
        performer = factory(*create_mixed_arm())
        self.assertEqual(find_missing_role_ports(role, performer), [])


if __name__ == "__main__":
    unittest.main()
