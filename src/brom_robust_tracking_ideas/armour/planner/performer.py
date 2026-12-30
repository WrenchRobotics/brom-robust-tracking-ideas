"""
ARMOUR's planner as a performer of brom_drake's ``kOnlineMotionPlanner`` role, and the factory
brom_drake finds through this package's entry point, in the group
``brom_drake.performers.OnlineMotionPlanner``.

Every replanning period (0.5 s by default), the planner plans from where the current plan
will be at that moment (its desired position, velocity and acceleration), toward the next
goal. If it finds a plan, the tracker follows the new one; if not, the tracker keeps following
the current plan, which ends at rest, so the arm stops safely (a fail-safe stop).

In a simulation, the planner runs at fixed simulated times, so how long it takes in wall-clock
time does not change what the robot does; it only makes the run take longer. Each planning
record still notes the replanning period as its deadline, so "Planning: Missed Deadlines"
says whether the planner would have kept up in real time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from pydrake.common.value import AbstractValue
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import ModelInstanceIndex
from pydrake.systems.framework import BasicVector, Context, LeafSystem, State
from pydrake.trajectories import PiecewisePolynomial

from ..controller import RobustTrackingArmController
from .dynamics import TorqueModel
from .forward_occupancy import LinkBox, box_halfspaces
from .occupancy_view import OccupancyView
from .planner import ArmourPlanner, JointLimits, PlannerSettings, PlanResult
from .trajectory import JointTrajectoryFamily

#: The name of the brom_drake role that this performer fills.
ROLE_NAME = "OnlineMotionPlanner"


def estimate_smallest_inertia(
    plant: MultibodyPlant,
    arm: ModelInstanceIndex,
    joints: Sequence,
    reflected_inertia: np.ndarray,
    mass_uncertainty: float,
    samples: int = 200,
    seed: int = 0,
) -> float:
    """
    *Description*

    An estimate of sigma_m, the smallest eigenvalue of the arm's mass matrix over its
    configurations and every model in the uncertainty set: the smallest eigenvalue found at
    ``samples`` random configurations (within the joint limits).

    Drake's mass matrix already includes the motors' reflected inertia, so it is not added
    again. ``reflected_inertia`` (one value per joint) says how much of the diagonal it is:
    that part is known exactly, as in the tracker's Lyapunov function, so only the links'
    part is scaled down by the mass uncertainty.

    This is a sampled estimate, not a guarantee (the paper computes a true bound); pass
    ``sigma_m`` to the planner to use a known value instead.
    """
    context = plant.CreateDefaultContext()
    rng = np.random.default_rng(seed)
    lower = np.array([j.position_lower_limits()[0] for j in joints])
    upper = np.array([j.position_upper_limits()[0] for j in joints])
    lower = np.where(np.isfinite(lower), lower, -np.pi)
    upper = np.where(np.isfinite(upper), upper, np.pi)
    starts = [j.velocity_start() for j in joints]
    motors = np.diag(np.asarray(reflected_inertia, dtype=float))
    smallest = np.inf
    for _ in range(samples):
        plant.SetPositions(context, arm, rng.uniform(lower, upper))
        links = plant.CalcMassMatrix(context)[np.ix_(starts, starts)] - motors
        M = (1.0 - mass_uncertainty) * links + motors
        smallest = min(smallest, float(np.linalg.eigvalsh(M).min()))
    return smallest


@dataclass
class _Plan:
    """The plan being followed: its start state, its k (None: hold still), and its start time."""

    q0: np.ndarray
    v0: np.ndarray
    a0: np.ndarray
    k: Optional[np.ndarray]
    t0: float
    goal_index: int = 0


class ArmourPlannerSystem(LeafSystem):
    """
    *Description*

    The performer: a Drake system with the ports of ``kOnlineMotionPlanner``.

    *Ports*

    - "arm_joint_position", "arm_joint_velocity" (inputs, size n): the measured state; the
      first plan starts from the measured position, at rest.
    - "goal_configurations" (abstract input): the goals, a (number of goals) x n array.
    - "desired_joint_positions", "desired_joint_velocities", "desired_joint_accelerations"
      (outputs, size n): the plan being followed, at the current time.

    *Attributes*

    planning_records: list of brom_drake.metrics.PlanningRecord
        One per planning call, for brom_drake's planning metrics.
    """

    def __init__(
        self,
        planner: ArmourPlanner,
        replanning_period: float = 0.5,
        goal_tolerance: float = 1e-3,
        occupancy_view: Optional[OccupancyView] = None,
    ):
        super().__init__()
        if replanning_period <= 0 or replanning_period > planner.settings.t_f:
            raise ValueError(
                f"the replanning period must be positive and at most the horizon t_f = {planner.settings.t_f} s, "
                f"got {replanning_period}"
            )
        n = planner.n_joints
        self.planner, self.n = planner, n
        self.replanning_period = float(replanning_period)
        self.goal_tolerance = float(goal_tolerance)
        self.view = occupancy_view
        self.planning_records: list = []
        self.last_result: Optional[PlanResult] = None

        self.position_port = self.DeclareVectorInputPort(
            "arm_joint_position", BasicVector(n)
        )
        self.DeclareVectorInputPort("arm_joint_velocity", BasicVector(n))
        self.goal_port = self.DeclareAbstractInputPort(
            "goal_configurations", AbstractValue.Make(np.zeros((1, n)))
        )

        zeros = np.zeros(n)
        self.plan_index = self.DeclareAbstractState(
            AbstractValue.Make(_Plan(zeros, zeros, zeros, None, 0.0))
        )
        self.DeclareInitializationUnrestrictedUpdateEvent(self._first_plan)
        self.DeclarePeriodicUnrestrictedUpdateEvent(
            self.replanning_period, self.replanning_period, self._replan
        )

        depends_on = {self.abstract_state_ticket(self.plan_index), self.time_ticket()}
        for name, order in (
            ("desired_joint_positions", 0),
            ("desired_joint_velocities", 1),
            ("desired_joint_accelerations", 2),
        ):
            self.DeclareVectorOutputPort(
                name,
                BasicVector(n),
                lambda context, output, order=order: output.SetFromVector(
                    self.desired(context)[order]
                ),
                depends_on,
            )
        if self.view is not None:
            self.DeclarePeriodicPublishEvent(
                self.view.publish_period, 0.0, self._publish_view
            )

    # ----- the plan being followed -----

    def _plan_of(self, context: Context) -> _Plan:
        return context.get_abstract_state(self.plan_index).get_value()

    def _evaluate(
        self, plan: _Plan, t: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if plan.k is None:
            return plan.q0.copy(), np.zeros(self.n), np.zeros(self.n)
        family = self._family(plan)
        s = min(max(t - plan.t0, 0.0), family.t_f)
        return family.evaluate(plan.k, s)

    def _family(self, plan: _Plan) -> JointTrajectoryFamily:
        s = self.planner.settings
        return JointTrajectoryFamily(plan.q0, plan.v0, plan.a0, eta=s.eta, t_f=s.t_f)

    def desired(self, context: Context):
        """The desired position, velocity and acceleration at the current time."""
        return self._evaluate(self._plan_of(context), context.get_time())

    # ----- planning -----

    def _goals(self, context: Context) -> np.ndarray:
        goals = np.atleast_2d(np.asarray(self.goal_port.Eval(context), dtype=float))
        if goals.shape[1] != self.n:
            raise ValueError(
                f"goal_configurations must have {self.n} columns, got shape {goals.shape}"
            )
        return goals

    def _first_plan(self, context: Context, state: State):
        q = np.asarray(self.position_port.Eval(context), dtype=float)
        hold = _Plan(q, np.zeros(self.n), np.zeros(self.n), None, context.get_time())
        state.get_mutable_abstract_state(self.plan_index).set_value(
            self._step(context, hold)
        )

    def _replan(self, context: Context, state: State):
        state.get_mutable_abstract_state(self.plan_index).set_value(
            self._step(context, self._plan_of(context))
        )

    def _step(self, context: Context, current: _Plan) -> _Plan:
        t = context.get_time()
        goals = self._goals(context)
        q, v, a = self._evaluate(current, t)
        goal_index = current.goal_index
        # Move on to the next goal once at rest on this one
        while (
            goal_index < len(goals) - 1
            and np.max(np.abs(q - goals[goal_index])) <= self.goal_tolerance
            and np.max(np.abs(v)) <= 1e-9
        ):
            goal_index += 1
        goal = goals[goal_index]
        if (
            np.max(np.abs(q - goal)) <= self.goal_tolerance
            and np.max(np.abs(v)) <= 1e-9
        ):
            return _Plan(
                current.q0, current.v0, current.a0, current.k, current.t0, goal_index
            )

        result = self.planner.plan(q, v, a, goal)
        self.last_result = result
        if result.succeeded:
            new = _Plan(q, v, a, result.k, t, goal_index)
        else:
            new = _Plan(
                current.q0, current.v0, current.a0, current.k, current.t0, goal_index
            )
        self.planning_records.append(self._record(t, result, new))
        if self.view is not None and result.succeeded:
            self.view.show_plan(result, t)
        return new

    def _record(self, t: float, result: PlanResult, plan: _Plan):
        from brom_drake.metrics import PlanningRecord

        trajectory = None
        if result.succeeded:
            times = np.linspace(0.0, self.planner.settings.t_f, 21)
            family = self._family(plan)
            samples = [family.evaluate(plan.k, s) for s in times]
            trajectory = PiecewisePolynomial.CubicHermite(
                times,
                np.column_stack([q for q, _, _ in samples]),
                np.column_stack([v for _, v, _ in samples]),
            )
        return PlanningRecord(
            time=t,
            solve_time=result.set_seconds + result.solve_seconds,
            succeeded=result.succeeded,
            deadline=self.replanning_period,
            fail_safe_stop=not result.succeeded,
            trajectory=trajectory,
        )

    def _publish_view(self, context: Context):
        self.view.publish(context.get_time())

    # ----- for productions -----

    def expected_duration(self, q_start, goals) -> float:
        """
        A generous estimate of how long reaching every goal takes (s): each plan moves each
        joint at most eta, one plan per replanning period, plus one horizon to stop, doubled
        to allow for detours. For productions that must choose how long to simulate.
        """
        eta = np.broadcast_to(
            np.asarray(self.planner.settings.eta, dtype=float), (self.n,)
        )
        points = np.vstack([np.asarray(q_start, dtype=float), np.atleast_2d(goals)])
        steps = np.sum(np.ceil(np.max(np.abs(np.diff(points, axis=0)) / eta, axis=1)))
        return 2.0 * (steps * self.replanning_period + self.planner.settings.t_f)


def create_performer(
    plant: MultibodyPlant,
    arm_model: ModelInstanceIndex,
    obstacles: Sequence = (),
    link_boxes: Optional[Sequence] = None,
    geometry_plant: Optional[MultibodyPlant] = None,
    geometry_scene_graph=None,
    link_radius: float = 0.06,
    tip_length: float = 0.15,
    sigma_m: Optional[float] = None,
    replanning_period: float = 0.5,
    planner_settings: Optional[PlannerSettings] = None,
    meshcat=None,
    show_occupancy: bool = False,
    K_r=5.0,
    V_M: float = 1e-2,
    alpha: float = 1.0,
    mass_uncertainty=0.03,
    inertia_uncertainty=None,
) -> ArmourPlannerSystem:
    """
    *Description*

    Creates ARMOUR's planner for an arm. It uses the same model, uncertainty and gains as the
    ARMOUR tracker made with the same settings, so that the planner's checks hold for what that
    tracker does. Cast it with ARMOUR's tracker (the ``armour`` performer of
    ``JointTrajectoryTracker``), made with the same ``K_r``, ``V_M``, ``alpha`` and
    uncertainty.

    *Parameters*

    plant, arm_model:
        A finalized plant with the (nominal) model of the arm, and the arm in it.
    obstacles:
        Box obstacles as (center, size) pairs in the world frame (m), or convex obstacles as
        (A, b) pairs with A of shape (m, 3) with unit rows.
    link_boxes:
        One ``LinkBox`` (or (center, half_extents)) per joint, around the body the joint moves
        (and anything welded to it), in that body's frame. By default,
        ``link_boxes_from_kinematics(joints, link_radius, tip_length)``, which only knows the
        joints; for the real geometry, pass ``geometry_plant`` and ``geometry_scene_graph``.
        The safety guarantee only covers what the boxes cover.
    geometry_plant, geometry_scene_graph:
        A plant registered with a scene graph that holds the same arm with its collision
        geometry, such as a production's plant (``plant`` is usually a controller's copy, which
        has none). The boxes are then ``link_boxes_from_scene_graph`` of that plant, with its
        joints matched to the arm's by name. On CornellTech2's Gen3, the hand's box shrinks from
        the default 0.30 m cube to 0.15 x 0.08 x 0.21 m. Ignored when ``link_boxes`` is given.
    link_radius, tip_length:
        For the default boxes (m).
    sigma_m:
        The smallest eigenvalue of the mass matrix over the arm's configurations and models,
        which sets the tracking-error bounds. By default, ``estimate_smallest_inertia``.
    replanning_period:
        How often to replan (s); 0.5 s by default, as in the paper.
    planner_settings:
        ``PlannerSettings`` (horizon, intervals, reach per plan, ...).
    meshcat, show_occupancy:
        With a Drake ``Meshcat`` and ``show_occupancy=True``, every new plan's link occupancy is
        drawn under "/armour/occupancy", hidden at first: show it from Meshcat's scene tree or
        its "Show ARMOUR occupancy" button.
    K_r, V_M, alpha, mass_uncertainty, inertia_uncertainty:
        As for ``RobustTrackingArmController``; use the tracker's values.
    """
    controller = RobustTrackingArmController(
        plant,
        arm_model,
        K_r=K_r,
        V_M=V_M,
        alpha=alpha,
        mass_uncertainty=mass_uncertainty,
        inertia_uncertainty=inertia_uncertainty,
    )
    model = TorqueModel.from_controller(controller)
    if sigma_m is None:
        sigma_m = estimate_smallest_inertia(
            plant,
            arm_model,
            controller.joints,
            controller.reflected_inertia,
            float(np.max(controller.relative_uncertainty)),
        )
    position_error, velocity_error = controller.calc_tracking_error_bounds(sigma_m)
    if link_boxes is None and geometry_plant is not None:
        if geometry_scene_graph is None:
            raise ValueError("geometry_plant needs geometry_scene_graph")
        link_boxes = link_boxes_from_scene_graph(
            geometry_plant,
            geometry_scene_graph,
            matching_joints(geometry_plant, controller.joints),
        )
    if link_boxes is None:
        link_boxes = link_boxes_from_kinematics(
            controller.joints, link_radius, tip_length
        )
    boxes = [b if isinstance(b, LinkBox) else LinkBox(*b) for b in link_boxes]
    planner = ArmourPlanner(
        model,
        boxes,
        JointLimits.from_plant(controller.joints),
        position_error,
        velocity_error,
        obstacles=[_as_halfspaces(o) for o in obstacles],
        settings=planner_settings,
    )
    view = None
    if meshcat is not None and show_occupancy:
        planner.compute_occupancy = True
        view = OccupancyView(meshcat, planner)
    system = ArmourPlannerSystem(planner, replanning_period, occupancy_view=view)
    system.set_name("ArmourPlanner")
    system.tracking_error_bounds = (position_error, velocity_error)
    system.sigma_m = sigma_m
    return system


create_performer.fills_role = ROLE_NAME


def _as_halfspaces(obstacle):
    first, second = obstacle
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape == (3,) and second.shape == (3,):
        return box_halfspaces(first, second / 2.0)
    return first, second


def link_boxes_from_kinematics(
    joints: Sequence, radius: float = 0.06, tip_length: float = 0.15
) -> List[LinkBox]:
    """
    *Description*

    One box per joint, in the frame of the body it moves, around the segment from that joint
    to the next one, widened by ``radius`` (m) in every direction. The last link's box is a cube
    of half-width ``tip_length`` around its joint, which should cover a hand or gripper.

    These boxes only know the joints, not the real geometry: make ``radius`` and
    ``tip_length`` large enough for the arm in use, or pass boxes from
    ``link_boxes_from_scene_graph``.
    """
    boxes = []
    for i, joint in enumerate(joints):
        start = joint.frame_on_child().GetFixedPoseInBodyFrame().translation()
        if i + 1 < len(joints):
            end = (
                joints[i + 1].frame_on_parent().GetFixedPoseInBodyFrame().translation()
            )
            low, high = np.minimum(start, end) - radius, np.maximum(start, end) + radius
        else:
            low, high = start - tip_length, start + tip_length
        boxes.append(LinkBox((low + high) / 2, (high - low) / 2))
    return boxes


def matching_joints(plant: MultibodyPlant, joints: Sequence) -> List:
    """
    The joints of ``plant`` with the same names as ``joints``, in the same order.

    :raises ValueError: If a name is missing from ``plant``, or matches more than one joint.
    """
    matched = []
    for joint in joints:
        found = [
            plant.get_joint(index)
            for index in plant.GetJointIndices()
            if plant.get_joint(index).name() == joint.name()
        ]
        if len(found) != 1:
            raise ValueError(
                f"geometry_plant has {len(found)} joints named {joint.name()!r}; it needs exactly one"
            )
        matched.append(found[0])
    return matched


def link_boxes_from_scene_graph(
    plant: MultibodyPlant, scene_graph, joints: Sequence
) -> List[LinkBox]:
    """
    *Description*

    One box per joint, in the frame of the body it moves, around the collision geometry of every
    body that moves with it (that body and anything welded to it, such as a gripper): the box
    around each geometry's own bounding box. Boxes, spheres, cylinders, capsules, meshes and
    convex meshes are read; other shapes are skipped. A joint whose bodies have no collision
    geometry gets a 5 cm cube.

    ``plant`` must be registered with ``scene_graph`` (for example, a production's plant).
    """
    from pydrake.geometry import Box, Capsule, Convex, Cylinder, Mesh, Sphere

    inspector = scene_graph.model_inspector()
    context = plant.CreateDefaultContext()
    moved = [set(plant.GetBodiesKinematicallyAffectedBy([j.index()])) for j in joints]
    boxes = []
    for i, joint in enumerate(joints):
        child = joint.child_body()
        X_WC = plant.EvalBodyPoseInWorld(context, child)
        # Bodies whose last moving joint is this one
        riders = [
            plant.get_body(b)
            for b in moved[i]
            if not any(b in later for later in moved[i + 1 :])
        ]
        corners = []
        for body in riders:
            X_CB = X_WC.inverse() @ plant.EvalBodyPoseInWorld(context, body)
            for gid in plant.GetCollisionGeometriesForBody(body):
                shape = inspector.GetShape(gid)
                X_CG = X_CB @ inspector.GetPoseInFrame(gid)
                center = np.zeros(3)
                if isinstance(shape, Box):
                    half = np.array([shape.width(), shape.depth(), shape.height()]) / 2
                elif isinstance(shape, Sphere):
                    half = np.full(3, shape.radius())
                elif isinstance(shape, (Cylinder, Capsule)):
                    extra = shape.radius() if isinstance(shape, Capsule) else 0.0
                    half = np.array(
                        [shape.radius(), shape.radius(), shape.length() / 2 + extra]
                    )
                elif isinstance(shape, (Mesh, Convex)):
                    hull = shape.GetConvexHull()
                    vertices = np.array(
                        [hull.vertex(k) for k in range(hull.num_vertices())]
                    )
                    low, high = vertices.min(axis=0), vertices.max(axis=0)
                    center, half = (low + high) / 2, (high - low) / 2
                else:
                    continue
                for signs in np.ndindex(2, 2, 2):
                    corners.append(
                        X_CG.multiply(center + half * (2 * np.array(signs) - 1))
                    )
        if corners:
            corners = np.array(corners)
            low, high = corners.min(axis=0), corners.max(axis=0)
            boxes.append(LinkBox((low + high) / 2, (high - low) / 2))
        else:
            boxes.append(LinkBox(np.zeros(3), np.full(3, 0.025)))
    return boxes
