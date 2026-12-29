"""
Draws ARMOUR's link occupancy in Meshcat: for the plan being followed, one translucent box per
link per interval of time (the box around that link's set for the plan, which is what the
collision check sees for box obstacles), coloured by how close it comes to an obstacle.

Two views, both hidden at first:

- "/armour/occupancy": the whole plan, redrawn at every new plan.
- "/armour/occupancy_now": only the interval the simulation is in, following time.

Show or hide them from Meshcat's scene tree, or with the "Show ARMOUR occupancy" and
"Show ARMOUR occupancy now" buttons in its controls.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .forward_occupancy import obstacle_separation

WHOLE_PLAN_PATH = "/armour/occupancy"
CURRENT_INTERVAL_PATH = "/armour/occupancy_now"
WHOLE_PLAN_BUTTON = "Show ARMOUR occupancy"
CURRENT_INTERVAL_BUTTON = "Show ARMOUR occupancy now"


def clearance_color(clearance: float, opacity: float = 0.25):
    """Red at or below 2 cm from an obstacle, through orange, to green at 20 cm or more."""
    from pydrake.geometry import Rgba

    x = float(np.clip((clearance - 0.02) / 0.18, 0.0, 1.0))
    return Rgba(0.85 * (1 - x) + 0.15 * x, 0.25 + 0.5 * x, 0.2, opacity)


class OccupancyView:
    """
    *Parameters*

    meshcat: pydrake.geometry.Meshcat
    planner: ArmourPlanner
        Its obstacles colour the boxes.
    publish_period: float
        How often the current-interval view and the buttons are updated (s, simulated time).
    """

    def __init__(self, meshcat, planner, publish_period: float = 0.05):
        self.meshcat, self.planner = meshcat, planner
        self.publish_period = float(publish_period)
        self.visible = {WHOLE_PLAN_PATH: False, CURRENT_INTERVAL_PATH: False}
        self.buttons = {
            WHOLE_PLAN_PATH: WHOLE_PLAN_BUTTON,
            CURRENT_INTERVAL_PATH: CURRENT_INTERVAL_BUTTON,
        }
        self.clicks = {path: 0 for path in self.buttons}
        for path, button in self.buttons.items():
            meshcat.AddButton(button)
            meshcat.SetProperty(path, "visible", False)
        # The last plan's boxes: lows, highs (intervals x links x 3), clearances, start time
        self.lows: Optional[np.ndarray] = None
        self.highs: Optional[np.ndarray] = None
        self.clearances: Optional[np.ndarray] = None
        self.t0, self.interval_length, self.shown_interval = 0.0, 1.0, None

    def _boxes(self, result):
        """Per interval and link: the box around the link's set for the plan, and its clearance."""
        ids = result.family.ids
        k = {ids.k(j): result.k[j] for j in range(len(result.k))}
        lows, highs, clearances = [], [], []
        for fo in result.sets.occupancy:
            sliced = fo.slice_many(k)
            low, high = sliced.bounds()
            lows.append(low)
            highs.append(high)
            if self.planner.obstacles:
                clearances.append(
                    np.min(
                        [
                            obstacle_separation(sliced, A, b)
                            for A, b in self.planner.obstacles
                        ],
                        axis=0,
                    )
                )
            else:
                clearances.append(np.full(low.shape[0], np.inf))
        return (
            np.stack(lows, axis=1),
            np.stack(highs, axis=1),
            np.stack(clearances, axis=1),
        )

    def show_plan(self, result, t0: float) -> None:
        """Redraws the whole-plan view for a new plan that starts at simulated time ``t0``."""
        from pydrake.geometry import Box
        from pydrake.math import RigidTransform

        if not result.sets.occupancy:
            return
        self.lows, self.highs, self.clearances = self._boxes(result)
        self.t0 = float(t0)
        self.interval_length = result.family.t_f / self.lows.shape[0]
        self.shown_interval = None
        self.meshcat.Delete(WHOLE_PLAN_PATH)
        for i in range(self.lows.shape[0]):
            for j in range(self.lows.shape[1]):
                self._draw(
                    f"{WHOLE_PLAN_PATH}/interval_{i:03d}/link_{j}",
                    i,
                    j,
                    Box,
                    RigidTransform,
                )
        self.meshcat.SetProperty(
            WHOLE_PLAN_PATH, "visible", self.visible[WHOLE_PLAN_PATH]
        )

    def _draw(self, path, i, j, Box, RigidTransform, opacity=0.25):
        size = np.maximum(self.highs[i, j] - self.lows[i, j], 1e-4)
        self.meshcat.SetObject(
            path, Box(*size), clearance_color(self.clearances[i, j], opacity)
        )
        self.meshcat.SetTransform(
            path, RigidTransform((self.lows[i, j] + self.highs[i, j]) / 2)
        )

    def publish(self, t: float) -> None:
        """Follows the buttons, and moves the current-interval view to the interval at time ``t``."""
        from pydrake.geometry import Box
        from pydrake.math import RigidTransform

        for path, button in self.buttons.items():
            clicks = self.meshcat.GetButtonClicks(button)
            if clicks != self.clicks[path]:
                self.clicks[path] = clicks
                self.visible[path] = not self.visible[path]
                self.meshcat.SetProperty(path, "visible", self.visible[path])
        if self.lows is None:
            return
        i = int(
            np.clip((t - self.t0) // self.interval_length, 0, self.lows.shape[0] - 1)
        )
        if i != self.shown_interval:
            self.shown_interval = i
            for j in range(self.lows.shape[1]):
                self._draw(
                    f"{CURRENT_INTERVAL_PATH}/link_{j}",
                    i,
                    j,
                    Box,
                    RigidTransform,
                    opacity=0.45,
                )
            self.meshcat.SetProperty(
                CURRENT_INTERVAL_PATH, "visible", self.visible[CURRENT_INTERVAL_PATH]
            )
