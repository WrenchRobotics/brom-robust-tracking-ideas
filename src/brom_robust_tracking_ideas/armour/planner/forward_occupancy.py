"""
Where the arm's links can be over each interval of time, for every plan: forward kinematics
on polynomial zonotopes, and a check that a link stays clear of an obstacle (Section V of
arXiv:2301.13308), written from the paper.

Each joint's angle over an interval is a polynomial zonotope (see ``trajectory``). Its cos and
sin are polynomial zonotopes too (``taylor_cos_sin``), so the joint's rotation matrix is one
as well, and so is every product of them down the chain. A link's occupancy is ::

    FO_j = p_j + R_j L_j

where p_j and R_j are the position and orientation of the link's frame and L_j is a box around
the link in that frame. The box's points are named indeterminates too, so the set stays exact
until it is reduced. Fixing every k_j ("slicing") gives where the links can be for one plan.

Rotations and positions are kept as small lists of one-dimensional sets (3 x 3 and 3), since
every entry is a different polynomial in the same indeterminates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .polynomial_zonotope import PolyZonotope, taylor_cos_sin
from .trajectory import Indeterminates

Matrix = List[List[PolyZonotope]]
Vector = List[PolyZonotope]


# ---------- small linear algebra on lists of sets ----------


def _point(value: float) -> PolyZonotope:
    return PolyZonotope.point([float(value)])


def constant_matrix(M) -> Matrix:
    M = np.asarray(M, dtype=float)
    return [[_point(M[i, j]) for j in range(3)] for i in range(3)]


def constant_vector(v) -> Vector:
    return [_point(x) for x in np.asarray(v, dtype=float)]


def _reduce(pz: PolyZonotope, max_generators: Optional[int], keep_ids) -> PolyZonotope:
    return pz if max_generators is None else pz.reduce(max_generators, keep_ids)


def matrix_times_constant(A: Matrix, M) -> Matrix:
    """``A @ M`` for a constant matrix ``M`` (exact)."""
    M = np.asarray(M, dtype=float)
    return [
        [sum((A[i][l].scale(M[l, j]) for l in range(3)), _point(0.0)) for j in range(3)]
        for i in range(3)
    ]


def matrix_times_constant_vector(A: Matrix, v) -> Vector:
    """``A @ v`` for a constant vector ``v`` (exact)."""
    v = np.asarray(v, dtype=float)
    return [sum((A[i][l].scale(v[l]) for l in range(3)), _point(0.0)) for i in range(3)]


def matrix_product(A: Matrix, B: Matrix, max_generators=None, keep_ids=()) -> Matrix:
    """``A @ B`` for two matrices of sets; each entry reduced if ``max_generators`` is set."""
    return [
        [
            _reduce(
                sum((A[i][l] * B[l][j] for l in range(3)), _point(0.0)),
                max_generators,
                keep_ids,
            )
            for j in range(3)
        ]
        for i in range(3)
    ]


def matrix_vector_product(
    A: Matrix, v: Vector, max_generators=None, keep_ids=()
) -> Vector:
    return [
        _reduce(
            sum((A[i][l] * v[l] for l in range(3)), _point(0.0)),
            max_generators,
            keep_ids,
        )
        for i in range(3)
    ]


def vector_sum(a: Vector, b: Vector) -> Vector:
    return [x + y for x, y in zip(a, b)]


def skew(axis) -> np.ndarray:
    x, y, z = np.asarray(axis, dtype=float)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rotation_from_cos_sin(axis, cos_set: PolyZonotope, sin_set: PolyZonotope) -> Matrix:
    """
    The rotation about a unit ``axis`` by an angle whose cos and sin are the given sets
    (Rodrigues' formula, R = I + sin K + (1 - cos) K^2 with K the axis's cross-product matrix).
    Every entry is affine in cos and sin, so this is exact given the two sets.
    """
    axis = np.asarray(axis, dtype=float)
    if not np.isclose(np.linalg.norm(axis), 1.0):
        raise ValueError(f"the rotation axis must be a unit vector, got {axis}")
    K = skew(axis)
    K2 = K @ K
    return [
        [
            _point(float(i == j) + K2[i, j])
            + sin_set.scale(K[i, j])
            + cos_set.scale(-K2[i, j])
            for j in range(3)
        ]
        for i in range(3)
    ]


# ---------- the arm ----------


@dataclass
class ChainJoint:
    """
    One revolute joint, between the body before it ("parent") and the one after ("child").

    *Attributes*

    R_PF, p_PF:
        The joint's frame F on the parent body, as a rotation and position in the parent's frame.
    axis:
        The unit rotation axis, in F (and in M, the frame on the child that turns with it).
    R_MC, p_MC:
        The child body's frame in M, as a rotation and position.
    """

    R_PF: np.ndarray
    p_PF: np.ndarray
    axis: np.ndarray
    R_MC: np.ndarray
    p_MC: np.ndarray


@dataclass
class LinkBox:
    """A box around one link, in that link's (the joint's child body's) frame."""

    center: np.ndarray
    half_extents: np.ndarray

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=float).reshape(3)
        self.half_extents = np.asarray(self.half_extents, dtype=float).reshape(3)
        if np.any(self.half_extents < 0):
            raise ValueError("half extents must be non-negative")


@dataclass
class ArmChain:
    """
    A serial chain of revolute joints from a base fixed in the world, and a box around the body
    each joint moves.

    *Attributes*

    R_WB, p_WB:
        The base body's frame in the world.
    joints:
        The joints, from the base outward; each one's parent is the previous one's child.
    link_boxes:
        One box per joint, around that joint's child body, in the child's frame.
    """

    R_WB: np.ndarray
    p_WB: np.ndarray
    joints: List[ChainJoint]
    link_boxes: List[LinkBox] = field(default_factory=list)

    def __post_init__(self):
        if self.link_boxes and len(self.link_boxes) != len(self.joints):
            raise ValueError(
                f"need one link box per joint: {len(self.joints)} joints, {len(self.link_boxes)} boxes"
            )

    @property
    def n_joints(self) -> int:
        return len(self.joints)

    @classmethod
    def from_plant(
        cls, plant, joints: Sequence, link_boxes: Sequence[LinkBox] = ()
    ) -> "ArmChain":
        """
        *Description*

        Reads the chain from a finalized Drake ``MultibodyPlant``. ``joints`` are its
        ``RevoluteJoint`` objects from the base outward. The first joint's parent body must not
        move (welded to the world, directly or through other welds), since its pose is read
        once, from a default context.
        """
        if not joints:
            raise ValueError("need at least one joint")
        context = plant.CreateDefaultContext()
        X_WB = plant.EvalBodyPoseInWorld(context, joints[0].parent_body())
        chain = []
        for index, joint in enumerate(joints):
            if not hasattr(joint, "revolute_axis"):
                raise ValueError(
                    f"joint {joint.name()} is not revolute; ARMOUR's planner handles revolute joints"
                )
            if (
                index
                and joint.parent_body().index()
                != joints[index - 1].child_body().index()
            ):
                raise ValueError(
                    f"joint {joint.name()} does not follow {joints[index - 1].name()}: its parent body is "
                    f"{joint.parent_body().name()}, not {joints[index - 1].child_body().name()}"
                )
            X_PF = joint.frame_on_parent().GetFixedPoseInBodyFrame()
            X_MC = joint.frame_on_child().GetFixedPoseInBodyFrame().inverse()
            chain.append(
                ChainJoint(
                    X_PF.rotation().matrix(),
                    X_PF.translation(),
                    np.asarray(joint.revolute_axis(), dtype=float),
                    X_MC.rotation().matrix(),
                    X_MC.translation(),
                )
            )
        return cls(
            X_WB.rotation().matrix(), X_WB.translation(), chain, list(link_boxes)
        )


# ---------- forward kinematics and occupancy on sets ----------


@dataclass
class LinkPoses:
    """
    Each link's (child body's) orientation and position, as sets, and each joint's frame M
    (the frame on the child that turns with the joint), used by the dynamics.
    """

    rotations: List[Matrix]
    positions: List[Vector]
    joint_rotations: List[Matrix] = field(default_factory=list)
    joint_positions: List[Vector] = field(default_factory=list)


def forward_kinematics(
    chain: ArmChain,
    joint_angles: Sequence[PolyZonotope],
    taylor_order: int = 6,
    max_generators: Optional[int] = 40,
    keep_ids: Sequence[int] = (),
) -> LinkPoses:
    """
    *Description*

    The pose of every link over the given sets of joint angles (one-dimensional sets, one per
    joint). Products are reduced to ``max_generators`` dependent generators, keeping those of
    ``keep_ids`` (pass the k ids) first; ``None`` keeps every generator.
    """
    if len(joint_angles) != chain.n_joints:
        raise ValueError(f"need {chain.n_joints} joint angles, got {len(joint_angles)}")
    R = constant_matrix(chain.R_WB)
    p = constant_vector(chain.p_WB)
    rotations, positions, joint_rotations, joint_positions = [], [], [], []
    for joint, angle in zip(chain.joints, joint_angles):
        p = vector_sum(p, matrix_times_constant_vector(R, joint.p_PF))
        R = matrix_times_constant(R, joint.R_PF)
        cos_set, sin_set = taylor_cos_sin(angle, taylor_order, max_generators, keep_ids)
        R = matrix_product(
            R,
            rotation_from_cos_sin(joint.axis, cos_set, sin_set),
            max_generators,
            keep_ids,
        )
        joint_rotations.append(R)
        joint_positions.append(p)
        p = vector_sum(p, matrix_times_constant_vector(R, joint.p_MC))
        R = matrix_times_constant(R, joint.R_MC)
        rotations.append(R)
        positions.append(p)
    return LinkPoses(rotations, positions, joint_rotations, joint_positions)


def link_occupancy(
    chain: ArmChain,
    poses: LinkPoses,
    ids: Indeterminates,
    max_generators: Optional[int] = 40,
    keep_ids: Sequence[int] = (),
) -> List[PolyZonotope]:
    """
    *Description*

    Each link's occupancy, FO_j = p_j + R_j L_j, as a three-dimensional set. A point of the box
    L_j is its center plus its half extents times three named indeterminates (``ids.link_box``).
    """
    if not chain.link_boxes:
        raise ValueError("the chain has no link boxes")
    occupancy = []
    for link, (R, p, box) in enumerate(
        zip(poses.rotations, poses.positions, chain.link_boxes)
    ):
        local = [
            PolyZonotope(
                [box.center[a]],
                G=[[box.half_extents[a]]],
                E=[[1]],
                ids=(ids.link_box(link, a),),
            )
            for a in range(3)
        ]
        world = vector_sum(p, matrix_vector_product(R, local))
        occupancy.append(_reduce(PolyZonotope.stack(world), max_generators, keep_ids))
    return occupancy


# ---------- obstacles ----------


def box_halfspaces(center, half_extents) -> Tuple[np.ndarray, np.ndarray]:
    """An axis-aligned box as {x : A x <= b}."""
    center = np.asarray(center, dtype=float)
    half = np.asarray(half_extents, dtype=float)
    A = np.vstack([np.eye(3), -np.eye(3)])
    b = np.concatenate([center + half, -(center - half)])
    return A, b


def obstacle_separation(occupancy: PolyZonotope, A, b) -> float | np.ndarray:
    """
    *Description*

    How far a link's occupancy is guaranteed to be outside the convex obstacle {x : A x <= b}
    (with A's rows unit length, in metres): the largest over the obstacle's faces of
    inf(a_i . FO) - b_i. A positive value means every point of the set is past that face, so
    the link cannot touch the obstacle. Zero or less means no guarantee (the set may still be
    clear; the check is conservative). The planner's collision constraint is that this is
    positive, for every link, interval and obstacle, after slicing at the plan's k.

    For a batched set, returns one value per batch member.
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    b = np.asarray(b, dtype=float)
    lows = occupancy.linear_map(A).inf()
    separation = np.max(lows - b, axis=-1)
    return float(separation) if np.ndim(separation) == 0 else separation
