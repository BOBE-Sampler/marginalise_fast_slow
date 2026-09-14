"""Native Cobaya likelihoods backed by fast-parameter marginalisation."""

from .clipy import ClipyPlanckMarginalized
from .spt import CandlSPTMarginalized, Muse3GLikelihood

__all__ = [
    "CandlSPTMarginalized",
    "ClipyPlanckMarginalized",
    "Muse3GLikelihood",
]
