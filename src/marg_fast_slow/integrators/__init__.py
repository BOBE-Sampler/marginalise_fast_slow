"""Fast-space integrators."""

from .base import (
    FastIntegrator,
    GaussHermiteIntegrator,
    GridIntegrator,
)
from .factory import build_integrator
from .laplace import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
)
from .nested import NautilusIntegrator, NessaiIntegrator
from .vegas import VegasIntegrator
from ..types import IntegrationFailure

__all__ = [
    "BoundedLaplaceISIntegrator",
    "BoundedLaplaceIntegrator",
    "FastIntegrator",
    "GaussHermiteIntegrator",
    "GridIntegrator",
    "IntegrationFailure",
    "NautilusIntegrator",
    "NessaiIntegrator",
    "VegasIntegrator",
    "build_integrator",
]
