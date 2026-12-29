"""
Polynomial zonotopes, the set representation ARMOUR's planner reasons with.

Written from the description in J. Michaux et al., "Can't Touch This: Real-Time, Safe Motion
Planning and Control for Manipulators Under Uncertainty" (ARMOUR), arXiv:2301.13308, which uses
the sparse polynomial zonotopes of N. Kochdumper and M. Althoff, "Sparse Polynomial Zonotopes:
A Novel Set Representation for Reachability Analysis" (IEEE TAC, 2021). No code from either
paper's implementation is used.

A polynomial zonotope in R^n is the set ::

    { c + sum_i G[:, i] * prod_j x_{ids[j]} ** E[j, i] + sum_l Grest[:, l] * y_l
      :  every x and y in [-1, 1] }

The x are named indeterminates that the planner keeps track of (a time within an interval, a
trajectory parameter k_j, a tracking error), so a set can later be evaluated, or "sliced", at a
particular value of one of them. The y are anonymous: they stand for overapproximation error
that no longer depends on anything in particular.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np


def _as_matrix(values, rows: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return np.zeros((rows, 0))
    return array.reshape(rows, -1)


@dataclass
class PolyZonotope:
    """
    *Attributes*

    c: np.ndarray
        The center, shape (n,).
    G: np.ndarray
        The dependent generators, shape (n, h): one column per monomial of the indeterminates.
    E: np.ndarray
        The exponents of each indeterminate in each monomial, shape (p, h), non-negative ints.
    ids: tuple of int
        The indeterminate each row of ``E`` is for, length p, all different.
    Grest: np.ndarray
        The independent generators, shape (n, q).
    """

    c: np.ndarray
    G: np.ndarray = None
    E: np.ndarray = None
    ids: Tuple[int, ...] = ()
    Grest: np.ndarray = None

    def __post_init__(self):
        self.c = np.atleast_1d(np.asarray(self.c, dtype=float)).copy()
        n = self.c.shape[0]
        self.G = np.zeros((n, 0)) if self.G is None else _as_matrix(self.G, n).copy()
        p = len(self.ids)
        if self.E is None:
            self.E = np.zeros((p, self.G.shape[1]), dtype=int)
        self.E = np.asarray(self.E, dtype=int).reshape(p, self.G.shape[1]).copy()
        self.ids = tuple(int(i) for i in self.ids)
        if len(set(self.ids)) != len(self.ids):
            raise ValueError(f"indeterminate ids must be different, got {self.ids}")
        if np.any(self.E < 0):
            raise ValueError("exponents must be non-negative")
        self.Grest = (
            np.zeros((n, 0)) if self.Grest is None else _as_matrix(self.Grest, n).copy()
        )
        self._compact()

    # ---------- construction ----------

    @classmethod
    def point(cls, value) -> "PolyZonotope":
        """A single point."""
        return cls(np.atleast_1d(value))

    @classmethod
    def interval(cls, lower, upper, id: Optional[int] = None) -> "PolyZonotope":
        """
        The box ``[lower, upper]``. With ``id``, every coordinate moves with the one
        indeterminate ``x_id`` (a segment from lower to upper); without it, each coordinate is
        independent.
        """
        lower = np.atleast_1d(np.asarray(lower, dtype=float))
        upper = np.atleast_1d(np.asarray(upper, dtype=float))
        center, radius = (upper + lower) / 2.0, (upper - lower) / 2.0
        if id is None:
            return cls(center, Grest=np.diag(radius))
        return cls(center, G=radius.reshape(-1, 1), E=[[1]], ids=(id,))

    @classmethod
    def stack(cls, parts: Sequence["PolyZonotope"]) -> "PolyZonotope":
        """
        The sets one above the other, as one set whose coordinates are theirs in order. Shared
        indeterminates stay shared, so the coordinates keep moving together (exact).
        """
        ids = tuple(dict.fromkeys(i for part in parts for i in part.ids))
        n = sum(part.dimension for part in parts)
        c, G, E, Grest, row = np.zeros(n), [], [], [], 0
        for part in parts:
            rows = slice(row, row + part.dimension)
            c[rows] = part.c
            block = np.zeros((n, part.G.shape[1]))
            block[rows] = part.G
            G.append(block)
            E.append(part._with_ids(ids))
            rest = np.zeros((n, part.Grest.shape[1]))
            rest[rows] = part.Grest
            Grest.append(rest)
            row += part.dimension
        return cls(c, np.hstack(G), np.hstack(E), ids, np.hstack(Grest))

    def component(self, index: int) -> "PolyZonotope":
        """One coordinate, as a one-dimensional set (exact)."""
        return self.linear_map(np.eye(self.dimension)[[index]])

    @property
    def dimension(self) -> int:
        return self.c.shape[0]

    # ---------- housekeeping ----------

    def _compact(self) -> None:
        """Merge equal monomials, move constant ones into the center, drop zero columns and
        indeterminates that no longer appear."""
        if self.G.shape[1]:
            constant = np.all(self.E == 0, axis=0)
            if np.any(constant):
                self.c = self.c + self.G[:, constant].sum(axis=1)
                self.G, self.E = self.G[:, ~constant], self.E[:, ~constant]
        if self.G.shape[1]:
            unique, inverse = np.unique(self.E, axis=1, return_inverse=True)
            inverse = np.asarray(inverse).reshape(-1)
            merged = np.zeros((self.dimension, unique.shape[1]))
            np.add.at(merged.T, inverse, self.G.T)
            keep = np.any(merged != 0.0, axis=0)
            self.G, self.E = merged[:, keep], unique[:, keep]
        used = (
            np.any(self.E > 0, axis=1)
            if self.E.size
            else np.zeros(len(self.ids), dtype=bool)
        )
        if len(self.ids) and not np.all(used):
            self.E = self.E[used]
            self.ids = tuple(i for i, u in zip(self.ids, used) if u)
        if self.Grest.shape[1]:
            self.Grest = self.Grest[:, np.any(self.Grest != 0.0, axis=0)]

    def _with_ids(self, ids: Sequence[int]) -> np.ndarray:
        """This set's exponent matrix, with one row per id in ``ids`` (a superset of its own)."""
        E = np.zeros((len(ids), self.G.shape[1]), dtype=int)
        for row, i in enumerate(self.ids):
            E[list(ids).index(i)] = self.E[row]
        return E

    @staticmethod
    def _merged_ids(a: "PolyZonotope", b: "PolyZonotope") -> Tuple[int, ...]:
        return tuple(dict.fromkeys(a.ids + b.ids))

    # ---------- arithmetic ----------

    def __add__(self, other) -> "PolyZonotope":
        """Minkowski sum; with a shared indeterminate, the two sets move together (exact)."""
        if not isinstance(other, PolyZonotope):
            return PolyZonotope(
                self.c + np.asarray(other, dtype=float),
                self.G,
                self.E,
                self.ids,
                self.Grest,
            )
        ids = self._merged_ids(self, other)
        return PolyZonotope(
            self.c + other.c,
            np.hstack([self.G, other.G]),
            np.hstack([self._with_ids(ids), other._with_ids(ids)]),
            ids,
            np.hstack([self.Grest, other.Grest]),
        )

    __radd__ = __add__

    def __neg__(self) -> "PolyZonotope":
        return PolyZonotope(-self.c, -self.G, self.E, self.ids, -self.Grest)

    def __sub__(self, other) -> "PolyZonotope":
        return self + (-other)

    def __rsub__(self, other) -> "PolyZonotope":
        return (-self) + other

    def scale(self, factor) -> "PolyZonotope":
        """Multiply by a scalar, or coordinate by coordinate by a vector (exact)."""
        f = (
            np.asarray(factor, dtype=float).reshape(-1, 1)
            if np.ndim(factor)
            else float(factor)
        )
        return PolyZonotope(
            self.c * np.asarray(factor, dtype=float),
            self.G * f,
            self.E,
            self.ids,
            self.Grest * f,
        )

    def linear_map(self, matrix) -> "PolyZonotope":
        """``matrix @ set`` (exact)."""
        M = np.atleast_2d(np.asarray(matrix, dtype=float))
        return PolyZonotope(M @ self.c, M @ self.G, self.E, self.ids, M @ self.Grest)

    def __mul__(self, other) -> "PolyZonotope":
        """
        The coordinate-by-coordinate product with a number, vector or set. Between two sets,
        products of the dependent parts are exact (their exponents add); any product involving
        an independent generator is bounded by an interval, added as independent generators.
        A one-dimensional set multiplies every coordinate of the other.
        """
        if not isinstance(other, PolyZonotope):
            return self.scale(other)
        a, b = self, other
        n = max(a.dimension, b.dimension)
        if a.dimension not in (1, n) or b.dimension not in (1, n):
            raise ValueError(
                f"cannot multiply sets of dimensions {a.dimension} and {b.dimension}"
            )
        ids = self._merged_ids(a, b)
        Ea, Eb = a._with_ids(ids), b._with_ids(ids)
        ga, gb = a.G.shape[1], b.G.shape[1]
        ca, cb = np.broadcast_to(a.c, (n,)), np.broadcast_to(b.c, (n,))
        Ga, Gb = np.broadcast_to(a.G, (n, ga)), np.broadcast_to(b.G, (n, gb))
        columns = [
            ca[:, None] * Gb,
            cb[:, None] * Ga,
            (Ga[:, :, None] * Gb[:, None, :]).reshape(n, ga * gb),
        ]
        exponents = [
            Eb,
            Ea,
            (Ea[:, :, None] + Eb[:, None, :]).reshape(len(ids), ga * gb),
        ]
        # Any product with an independent generator is bounded by a box:
        # |dependent part of a| * rest_b + |dependent part of b| * rest_a + rest_a * rest_b
        rest_a, rest_b = np.abs(a.Grest).sum(axis=1), np.abs(b.Grest).sum(axis=1)
        dep_a = np.max(
            np.abs(np.vstack(PolyZonotope(a.c, a.G, a.E, a.ids).bounds())), axis=0
        )
        dep_b = np.max(
            np.abs(np.vstack(PolyZonotope(b.c, b.G, b.E, b.ids).bounds())), axis=0
        )
        radius = np.broadcast_to(
            dep_a * rest_b + dep_b * rest_a + rest_a * rest_b, (n,)
        )
        return PolyZonotope(
            ca * cb,
            np.hstack(columns),
            np.hstack(exponents),
            ids,
            np.diag(radius) if np.any(radius > 0) else None,
        )

    __rmul__ = __mul__

    def __pow__(self, exponent: int) -> "PolyZonotope":
        if int(exponent) != exponent or exponent < 0:
            raise ValueError("only non-negative integer powers are supported")
        result = PolyZonotope.point(np.ones(self.dimension))
        for _ in range(int(exponent)):
            result = result * self
        return result

    # ---------- queries ----------

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Lower and upper bounds of each coordinate (an interval overapproximation). A monomial
        whose exponents are all even only takes values in [0, 1], so it only widens the bound
        on the side of its sign.
        """
        lower, upper = self.c.copy(), self.c.copy()
        if self.G.shape[1]:
            even = np.all(self.E % 2 == 0, axis=0)
            positive, negative = np.clip(self.G, 0, None), np.clip(self.G, None, 0)
            upper += positive.sum(axis=1) - np.where(even, 0.0, negative).sum(axis=1)
            lower += negative.sum(axis=1) - np.where(even, 0.0, positive).sum(axis=1)
        rest = np.abs(self.Grest).sum(axis=1)
        return lower - rest, upper + rest

    def inf(self) -> np.ndarray:
        return self.bounds()[0]

    def sup(self) -> np.ndarray:
        return self.bounds()[1]

    def slice(self, id: int, value: float) -> "PolyZonotope":
        """The set with ``x_id`` fixed at ``value`` (in [-1, 1]); exact."""
        if not -1.0 - 1e-12 <= value <= 1.0 + 1e-12:
            raise ValueError(f"indeterminates take values in [-1, 1], got {value}")
        if id not in self.ids:
            return PolyZonotope(self.c, self.G, self.E, self.ids, self.Grest)
        row = self.ids.index(id)
        factors = np.power(float(value), self.E[row])
        E = np.delete(self.E, row, axis=0)
        ids = self.ids[:row] + self.ids[row + 1 :]
        return PolyZonotope(self.c, self.G * factors, E, ids, self.Grest)

    def slice_many(self, values: Mapping[int, float]) -> "PolyZonotope":
        result = self
        for i, v in values.items():
            result = result.slice(i, v)
        return result

    def evaluate(
        self, values: Mapping[int, float], rest: Optional[Sequence[float]] = None
    ) -> np.ndarray:
        """
        The point for given values of every indeterminate (and, if given, of the independent
        factors, in order). Indeterminates not given count as 0, as does ``rest``.
        """
        monomials = np.ones(self.G.shape[1])
        for row, i in enumerate(self.ids):
            monomials = monomials * np.power(float(values.get(i, 0.0)), self.E[row])
        point = self.c + self.G @ monomials
        if rest is not None:
            point = point + self.Grest @ np.asarray(rest, dtype=float)
        return point

    def reduce(
        self, max_generators: int, keep_ids: Iterable[int] = ()
    ) -> "PolyZonotope":
        """
        Keep at most ``max_generators`` dependent generators, moving the rest into
        independent generators as a box (always sound; it only loses precision), together with
        the independent generators already there, so at most one per coordinate remains. Generators
        that involve an indeterminate in ``keep_ids`` (such as the trajectory parameters, which
        the planner slices) are kept first, largest first; the others fill any room left.
        """
        keep_rows = [self.ids.index(i) for i in keep_ids if i in self.ids]
        if self.G.shape[1] <= max_generators:
            return PolyZonotope(self.c, self.G, self.E, self.ids, self.Grest)
        protected = (
            np.any(self.E[keep_rows] > 0, axis=0)
            if keep_rows
            else np.zeros(self.G.shape[1], dtype=bool)
        )
        norms = np.linalg.norm(self.G, axis=0)
        # Protected generators rank above every other, then by size
        order = np.lexsort((-norms, ~protected))
        kept = np.zeros(self.G.shape[1], dtype=bool)
        kept[order[:max_generators]] = True
        moved = PolyZonotope(
            np.zeros(self.dimension), self.G[:, ~kept], self.E[:, ~kept], self.ids
        )
        low, high = moved.bounds()
        center, radius = (low + high) / 2.0, (high - low) / 2.0
        # The independent generators are all independent factors, so one box per coordinate
        # contains them all
        radius = radius + np.abs(self.Grest).sum(axis=1)
        return PolyZonotope(
            self.c + center,
            self.G[:, kept],
            self.E[:, kept],
            self.ids,
            np.diag(radius),
        )


def taylor_cos_sin(
    angle: PolyZonotope,
    order: int = 6,
    max_generators: Optional[int] = None,
    keep_ids: Iterable[int] = (),
) -> Tuple[PolyZonotope, PolyZonotope]:
    """
    *Description*

    Polynomial zonotopes containing cos(angle) and sin(angle), for a one-dimensional set of
    angles: a Taylor polynomial about the center, in the set minus its center, plus the
    Lagrange remainder as an independent generator. Every derivative of cos and sin is bounded
    by 1, so the remainder is at most r^(order + 1) / (order + 1)!, with r the largest distance
    from the center. With ``max_generators``, every power is reduced (see ``reduce``) as it is
    built, keeping generators of ``keep_ids`` first.
    """
    if angle.dimension != 1:
        raise ValueError("taylor_cos_sin takes a one-dimensional set")
    center = float(angle.c[0])
    offset = angle - angle.c  # the set minus its center
    low, high = offset.bounds()
    r = float(max(abs(low[0]), abs(high[0])))
    cos_c, sin_c = math.cos(center), math.sin(center)
    # d^m/dx^m cos(x) at c, and sin
    cos_derivatives = [cos_c, -sin_c, -cos_c, sin_c]
    sin_derivatives = [sin_c, cos_c, -sin_c, -cos_c]
    cos_set = PolyZonotope.point([cos_c])
    sin_set = PolyZonotope.point([sin_c])
    power = PolyZonotope.point([1.0])
    for m in range(1, order + 1):
        power = power * offset
        if max_generators is not None:
            power = power.reduce(max_generators, keep_ids)
        cos_set = cos_set + power.scale(cos_derivatives[m % 4] / math.factorial(m))
        sin_set = sin_set + power.scale(sin_derivatives[m % 4] / math.factorial(m))
    if max_generators is not None:
        cos_set = cos_set.reduce(max_generators, keep_ids)
        sin_set = sin_set.reduce(max_generators, keep_ids)
    remainder = r ** (order + 1) / math.factorial(order + 1)
    if remainder > 0:
        cos_set = cos_set + PolyZonotope(np.zeros(1), Grest=[[remainder]])
        sin_set = sin_set + PolyZonotope(np.zeros(1), Grest=[[remainder]])
    return cos_set, sin_set
