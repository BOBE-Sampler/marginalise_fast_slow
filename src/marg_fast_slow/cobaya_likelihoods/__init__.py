"""Native Cobaya likelihoods backed by fast-parameter marginalisation."""

from .spt import CandlSPTMarginalized, Muse3GLikelihood

__all__ = ["CandlSPTMarginalized", "Muse3GLikelihood"]
