"""
ARMOUR's planner (Sections V and VI of arXiv:2301.13308), written from the paper.
"""

from .polynomial_zonotope import PolyZonotope, taylor_cos_sin

__all__ = [
    "PolyZonotope",
    "taylor_cos_sin",
]
