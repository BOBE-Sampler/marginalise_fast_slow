"""Fast/slow marginalisation tools.

JAX is a core dependency for this package.  The public API is re-exported here
for convenience; optional BOBE and Cobaya helpers live under
``marg_fast_slow.adapters``.
"""

from jax import config as _jax_config

_jax_config.update("jax_enable_x64", True)

from .api import (  # noqa: E402
    AnalyticGaussianIntegrator,
    FastIntegrator,
    FastProblem,
    FastSlowModel,
    GaussHermiteIntegrator,
    GaussianCovModel,
    GridIntegrator,
    IntegratorState,
    LaplaceIntegrator,
    LaplaceISIntegrator,
    MarginalResult,
    MarginalizedLogLikelihood,
    NautilusIntegrator,
    UniformGridIntegrator,
    VegasIntegrator,
    gaussian_from_samples,
    load_gaussian_from_chain,
)

__all__ = [
    "AnalyticGaussianIntegrator",
    "FastIntegrator",
    "FastProblem",
    "FastSlowModel",
    "GaussHermiteIntegrator",
    "GaussianCovModel",
    "GridIntegrator",
    "IntegratorState",
    "LaplaceIntegrator",
    "LaplaceISIntegrator",
    "MarginalResult",
    "MarginalizedLogLikelihood",
    "NautilusIntegrator",
    "UniformGridIntegrator",
    "VegasIntegrator",
    "gaussian_from_samples",
    "load_gaussian_from_chain",
]
