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
)
from .nested import NautilusIntegrator
from .student_is import BoundedStudentISIntegrator
from .vegas import VegasIntegrator
from ..types import IntegrationFailure

__all__ = [
    "AnalyticGaussianIntegrator",
    "BoundedLaplaceISIntegrator",
    "BoundedLaplaceIntegrator",
    "BoundedStudentISIntegrator",
    "FastIntegrator",
    "GaussHermiteIntegrator",
    "GridIntegrator",
    "IntegrationFailure",
    "NautilusIntegrator",
    "UniformGridIntegrator",
    "VegasIntegrator",
    "build_integrator",
]
