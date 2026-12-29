"""
The torques the tracking controller can ask for over each interval of time, for every plan,
and the planner's torque-limit check (Sections V and VI of arXiv:2301.13308), written from
the paper.

The controller (``RobustTrackingArmController``) applies ::

    u = tau + gamma * r / ||r||

with tau the nominal passivity-based torque, M(q) v_a' + C(q, q') v_a + g(q), and gamma <=
(|r| . w_M - alpha h) / ||r||, where w_M bounds how far tau can be off for any model in the
uncertainty set. While the controller's guarantee holds, h >= 0, so every joint's share of the
second term is at most gamma <= ||w_M|| (Cauchy-Schwarz). So if, over an interval,

    tau_j lies in a set T_j    and    w_M lies below W (elementwise),

then u_j lies in T_j widened by ||W|| on each side. The planner requires that to stay within the
joint's effort limit.

The paper computes tau and w with a polynomial-zonotope version of the recursive Newton-Euler
algorithm. This module evaluates the same quantities in the controller's own form (body
Jacobians in the world frame, one torque per inertial parameter, as in
``RobustTrackingArmController._calc_parameter_torques``), with every quantity a polynomial
zonotope, so planner and controller use exactly the same model, uncertainty and gains.

Over an interval, with e = q_d - q and the tracking-error bounds eps_p and eps_v:

    q     = q_d + eps_p x_ep          v      = q_d' + eps_v x_ev
    v_a   = q_d' + K_r e = q_d' - K_r eps_p x_ep
    v_a'  = q_d'' + K_r e' = q_d'' - K_r eps_v x_ev

which keeps the shared errors x_ep and x_ev dependent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..controller import _INERTIA_BASIS, RobustTrackingArmController
from .forward_occupancy import (
    ArmChain,
    LinkPoses,
    Matrix,
    Vector,
    constant_vector,
    matrix_times_constant,
    matrix_times_constant_vector,
    matrix_vector_product,
    vector_sum,
)
from .polynomial_zonotope import PolyZonotope

# ---------- vectors of sets ----------


def _zero() -> PolyZonotope:
    return PolyZonotope.point([0.0])


def _red(pz: PolyZonotope, n, keep) -> PolyZonotope:
    return pz if n is None else pz.reduce(n, keep)


def cross(a: Vector, b: Vector, n=None, keep=()) -> Vector:
    return [
        _red(a[1] * b[2] - a[2] * b[1], n, keep),
        _red(a[2] * b[0] - a[0] * b[2], n, keep),
        _red(a[0] * b[1] - a[1] * b[0], n, keep),
    ]


def dot(a: Vector, b: Vector, n=None, keep=()) -> PolyZonotope:
    return _red(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], n, keep)


def scale(a: Vector, s, n=None, keep=()) -> Vector:
    """A vector of sets times a number or a one-dimensional set."""
    if isinstance(s, PolyZonotope):
        return [_red(x * s, n, keep) for x in a]
    return [x.scale(float(s)) for x in a]


def add(*vectors: Vector) -> Vector:
    out = vectors[0]
    for v in vectors[1:]:
        out = vector_sum(out, v)
    return out


def sub(a: Vector, b: Vector) -> Vector:
    return [x - y for x, y in zip(a, b)]


def transpose(R: Matrix) -> Matrix:
    return [[R[j][i] for j in range(3)] for i in range(3)]


def zero_vector() -> Vector:
    return [_zero(), _zero(), _zero()]


# ---------- the model ----------


@dataclass
class TorqueModel:
    """
    *Description*

    What the planner needs from the tracking controller to bound its torques: the moving
    links with their inertial parameters and uncertainty, which joints move which link, joint
    damping and reflected inertia, gains, and each joint's effort limit. Build it with
    ``from_controller`` so it always matches the controller in use.
    """

    chain: ArmChain
    # For each moving link: the chain index of the joint whose child it rides on, and its pose in
    # that child's frame
    link_parent: List[int]
    R_CB: List[np.ndarray]
    p_CB: List[np.ndarray]
    link_coms: np.ndarray  # (n_links, 3), in the link's frame
    link_parameters: (
        np.ndarray
    )  # (n_links, 7): mass, then inertia entries about the com
    link_gravity: np.ndarray  # (n_links, 3)
    relative_uncertainty: np.ndarray  # (n_links, 7)
    moves_link: np.ndarray  # (n_links, n_joints)
    moves_joint: np.ndarray  # (n_joints, n_joints)
    damping: np.ndarray
    reflected_inertia: np.ndarray
    K_r: np.ndarray
    effort_limits: np.ndarray

    @classmethod
    def from_controller(
        cls, controller: RobustTrackingArmController, chain: Optional[ArmChain] = None
    ) -> "TorqueModel":
        """
        Reads the model from a controller. ``chain`` defaults to the controller's joints,
        read from its plant.
        """
        plant = controller.plant
        if not np.all(controller.is_revolute):
            raise ValueError("ARMOUR's planner handles revolute joints only")
        if chain is None:
            chain = ArmChain.from_plant(plant, controller.joints)
        if chain.n_joints != len(controller.joints):
            raise ValueError(
                f"the chain has {chain.n_joints} joints but the controller has {len(controller.joints)}"
            )
        context = plant.CreateDefaultContext()
        child_index = [int(j.child_body().index()) for j in controller.joints]
        link_parent, R_CB, p_CB = [], [], []
        for b, body in enumerate(controller.links):
            movers = np.flatnonzero(controller.moves_link[b])
            if movers.size == 0:
                raise ValueError(f"link {body.name()} is not moved by any joint")
            parent = int(movers.max())
            X_WC = plant.EvalBodyPoseInWorld(
                context, plant.get_body(controller.joints[parent].child_body().index())
            )
            X_WB = plant.EvalBodyPoseInWorld(context, body)
            X_CB = X_WC.inverse() @ X_WB
            link_parent.append(parent)
            R_CB.append(X_CB.rotation().matrix())
            p_CB.append(X_CB.translation())
        del child_index
        actuators = [
            plant.get_joint_actuator(i)
            for i in plant.GetJointActuatorIndices(controller.arm)
        ]
        effort = np.full(len(controller.joints), np.inf)
        for actuator, i in zip(actuators, controller.joint_of_actuator):
            effort[i] = actuator.effort_limit()
        return cls(
            chain=chain,
            link_parent=link_parent,
            R_CB=R_CB,
            p_CB=p_CB,
            link_coms=np.asarray(controller.link_coms, dtype=float).reshape(-1, 3),
            link_parameters=controller.link_parameters,
            link_gravity=controller.link_gravity,
            relative_uncertainty=controller.relative_uncertainty,
            moves_link=controller.moves_link,
            moves_joint=controller.moves_joint,
            damping=controller.damping,
            reflected_inertia=controller.reflected_inertia,
            K_r=controller.K_r,
            effort_limits=effort,
        )


@dataclass
class TorqueSets:
    """
    Over one interval: the nominal torque of each joint (sets that can be sliced at k), the
    bound W on w_M (one number per joint, over every plan), and the robust margin ||W||.
    """

    nominal: List[PolyZonotope]
    disturbance_bound: np.ndarray

    @property
    def margin(self):
        """||W||, per batch member for batched sets."""
        m = np.linalg.norm(self.disturbance_bound, axis=-1)
        return float(m) if np.ndim(m) == 0 else m

    def limit_violation(self, effort_limits, k_values=None) -> np.ndarray:
        """
        How far each joint's torque can exceed its limit (positive = may exceed), after slicing
        at ``k_values`` (a mapping from k ids to values) if given: max(sup tau_j + margin - limit,
        -limit - (inf tau_j - margin)). Shape (..., n_joints).
        """
        margin = np.asarray(self.margin)
        out = []
        for j, tau in enumerate(self.nominal):
            t = tau.slice_many(k_values) if k_values else tau
            low, high = t.bounds()
            out.append(
                np.maximum(
                    high[..., 0] + margin - effort_limits[j],
                    -effort_limits[j] - (low[..., 0] - margin),
                )
            )
        return np.stack(out, axis=-1)


def reference_sets(
    position: Sequence[PolyZonotope],
    velocity: Sequence[PolyZonotope],
    acceleration: Sequence[PolyZonotope],
    position_error: Sequence[float],
    velocity_error: Sequence[float],
    K_r: Sequence[float],
    ids,
):
    """
    The sets of q, q', v_a and v_a' over an interval, from the desired position, velocity and
    acceleration sets and the tracking-error bounds (see the module's notes).
    """
    q, v, v_a, vdot_a = [], [], [], []
    for j in range(len(position)):
        x_ep = PolyZonotope([0.0], G=[[1.0]], E=[[1]], ids=(ids.position_error(j),))
        x_ev = PolyZonotope([0.0], G=[[1.0]], E=[[1]], ids=(ids.velocity_error(j),))
        q.append(position[j] + x_ep.scale(position_error[j]))
        v.append(velocity[j] + x_ev.scale(velocity_error[j]))
        v_a.append(velocity[j] + x_ep.scale(-K_r[j] * position_error[j]))
        vdot_a.append(acceleration[j] + x_ev.scale(-K_r[j] * velocity_error[j]))
    return q, v, v_a, vdot_a


def torque_sets(
    model: TorqueModel,
    poses: LinkPoses,
    v: Sequence[PolyZonotope],
    v_a: Sequence[PolyZonotope],
    vdot_a: Sequence[PolyZonotope],
    max_generators: Optional[int] = 40,
    keep_ids: Sequence[int] = (),
) -> TorqueSets:
    """
    *Description*

    The nominal torque sets and the disturbance bound over one interval, given the poses from
    ``forward_kinematics`` (over the same joint-angle sets) and the sets of q', v_a and v_a'.
    """
    n, nl = model.chain.n_joints, len(model.link_parent)
    N, K = max_generators, keep_ids
    if not poses.joint_rotations:
        raise ValueError(
            "poses need the joint frames; use forward_kinematics from this package"
        )
    z = [
        matrix_times_constant_vector(
            poses.joint_rotations[i], model.chain.joints[i].axis
        )
        for i in range(n)
    ]
    p_J = poses.joint_positions

    # Each moving link's orientation and the position of its center of mass
    R_WB, p_WC = [], []
    for b in range(nl):
        parent = model.link_parent[b]
        R_WC, p_WCh = poses.rotations[parent], poses.positions[parent]
        R = matrix_times_constant(R_WC, model.R_CB[b])
        p = vector_sum(p_WCh, matrix_times_constant_vector(R_WC, model.p_CB[b]))
        R_WB.append(R)
        p_WC.append(vector_sum(p, matrix_times_constant_vector(R, model.link_coms[b])))

    def jv(point: Vector, i: int) -> Vector:
        return cross(z[i], sub(point, p_J[i]), N, K)

    # Joint velocities in the world
    w_joint, v_joint = [], []
    for j in range(n):
        w_j, v_j = zero_vector(), zero_vector()
        for i in range(n):
            if model.moves_joint[j, i]:
                w_j = add(w_j, scale(z[i], v[i], N, K))
                v_j = add(v_j, scale(jv(p_J[j], i), v[i], N, K))
        w_joint.append(w_j)
        v_joint.append(v_j)
    zdot = [cross(w_joint[i], z[i], N, K) for i in range(n)]

    params = model.link_parameters
    per_param = np.empty(
        (nl, 7), dtype=object
    )  # each entry: list of n torque sets (or None)
    for b in range(nl):
        movers = [i for i in range(n) if model.moves_link[b, i]]
        Jv = {i: jv(p_WC[b], i) for i in movers}
        w = add(zero_vector(), *[scale(z[i], v[i], N, K) for i in movers])
        v_com = add(zero_vector(), *[scale(Jv[i], v[i], N, K) for i in movers])
        Jv_dot = {
            i: add(
                cross(zdot[i], sub(p_WC[b], p_J[i]), N, K),
                cross(z[i], sub(v_com, v_joint[i]), N, K),
            )
            for i in movers
        }
        w_a = add(zero_vector(), *[scale(z[i], v_a[i], N, K) for i in movers])
        wdot_a = add(
            zero_vector(),
            *[scale(z[i], vdot_a[i], N, K) for i in movers],
            *[scale(zdot[i], v_a[i], N, K) for i in movers],
        )
        a_a = add(
            zero_vector(),
            *[scale(Jv[i], vdot_a[i], N, K) for i in movers],
            *[scale(Jv_dot[i], v_a[i], N, K) for i in movers],
        )
        a_a = sub(a_a, constant_vector(model.link_gravity[b]))

        # Newton: torque per unit of mass
        mass_t = [dot(Jv[i], a_a, N, K) if i in movers else _zero() for i in range(n)]
        per_param[b, 0] = [t.scale(params[b, 0]) for t in mass_t]

        # Euler, in the link's frame: per unit of each inertia entry, E w_a' + w_a x (E w)
        Rt = transpose(R_WB[b])
        w_B = matrix_vector_product(Rt, w, N, K)
        w_a_B = matrix_vector_product(Rt, w_a, N, K)
        wdot_a_B = matrix_vector_product(Rt, sub(wdot_a, cross(w, w_a, N, K)), N, K)
        for k in range(6):
            E = _INERTIA_BASIS[k]
            moment_B = add(
                [
                    sum((wdot_a_B[c].scale(E[r, c]) for c in range(3)), _zero())
                    for r in range(3)
                ],
                cross(
                    w_a_B,
                    [
                        sum((w_B[c].scale(E[r, c]) for c in range(3)), _zero())
                        for r in range(3)
                    ],
                    N,
                    K,
                ),
            )
            moment_W = matrix_vector_product(R_WB[b], moment_B, N, K)
            per_param[b, 1 + k] = [
                (
                    dot(z[i], moment_W, N, K).scale(params[b, 1 + k])
                    if i in movers
                    else _zero()
                )
                for i in range(n)
            ]

    nominal, W = [], []
    for j in range(n):
        total = vdot_a[j].scale(model.reflected_inertia[j]) + v[j].scale(
            model.damping[j]
        )
        w_j = 0.0
        for b in range(nl):
            for k in range(7):
                t = per_param[b, k][j]
                total = total + t
                if model.relative_uncertainty[b, k] > 0:
                    low, high = t.bounds()
                    w_j = w_j + model.relative_uncertainty[b, k] * np.maximum(
                        np.abs(low[..., 0]), np.abs(high[..., 0])
                    )
        nominal.append(_red(total, N, K))
        W.append(np.asarray(w_j, dtype=float))
    W = np.stack(np.broadcast_arrays(*W), axis=-1)
    return TorqueSets(nominal, W)
