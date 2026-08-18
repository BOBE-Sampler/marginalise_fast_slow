"""Fast-space integrators."""

from .analytic import AnalyticGaussianIntegrator
from .base import FastIntegrator, GaussHermiteIntegrator, GridIntegrator, UniformGridIntegrator
from .laplace import LaplaceISIntegrator, LaplaceIntegrator
from .nested import NautilusIntegrator
from .vegas import VegasIntegrator

__all__ = [
    "AnalyticGaussianIntegrator",
    "FastIntegrator",
    "GaussHermiteIntegrator",
    "GridIntegrator",
    "LaplaceIntegrator",
    "LaplaceISIntegrator",
    "NautilusIntegrator",
    "UniformGridIntegrator",
    "VegasIntegrator",
]
