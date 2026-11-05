"""Native Cobaya likelihoods backed by fast-parameter marginalisation."""

from .act_planck import ACTPlanckJointMarginalized
from .clipy import ClipyPlanckMarginalized
from .spt import CandlSPTMarginalized

__all__ = [
    "ACTPlanckJointMarginalized",
    "CandlSPTMarginalized",
    "ClipyPlanckMarginalized",
]
