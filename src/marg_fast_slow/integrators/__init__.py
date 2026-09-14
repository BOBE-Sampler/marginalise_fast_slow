"""Fast-space integrators."""

from .analytic import AnalyticGaussianIntegrator
from .base import (
    FastIntegrator,
    GaussHermiteIntegrator,
    GridIntegrator,
    UniformGridIntegrator,
)
from .factory import build_integrator
from .laplace import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
    LaplaceISIntegrator,
    LaplaceIntegrator,
)
from .nested import NautilusIntegrator
from .vegas import VegasIntegrator
from ..types import IntegrationFailure

__all__ = [
    "AnalyticGaussianIntegrator",
    "BoundedLaplaceISIntegrator",
    "BoundedLaplaceIntegrator",
    "FastIntegrator",
    "GaussHermiteIntegrator",
    "GridIntegrator",
    "IntegrationFailure",
    "LaplaceIntegrator",
    "LaplaceISIntegrator",
    "NautilusIntegrator",
    "UniformGridIntegrator",
    "VegasIntegrator",
    "build_integrator",
]
