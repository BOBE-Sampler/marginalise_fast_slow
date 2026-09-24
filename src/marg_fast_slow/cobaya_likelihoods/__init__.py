"""Native Cobaya likelihoods backed by fast-parameter marginalisation."""

from .clipy import ClipyPlanckMarginalized
from .spt import CandlSPTMarginalized

__all__ = [
    "CandlSPTMarginalized",
    "ClipyPlanckMarginalized",
]
