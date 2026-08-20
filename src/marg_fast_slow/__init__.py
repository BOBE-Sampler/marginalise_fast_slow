"""Fast/slow marginalisation tools.

JAX is a core dependency for this package.  The public API is re-exported here
for convenience; optional BOBE and Cobaya helpers live under
``marg_fast_slow.adapters``.
"""

from jax import config as _jax_config

_jax_config.update("jax_enable_x64", True)

from .integrators.analytic import AnalyticGaussianIntegrator  # noqa: E402
from .integrators.base import (  # noqa: E402
    FastIntegrator,
    GaussHermiteIntegrator,
    GridIntegrator,
    UniformGridIntegrator,
)
from .integrators.laplace import LaplaceIntegrator, LaplaceISIntegrator  # noqa: E402
from .integrators.nested import NautilusIntegrator  # noqa: E402
from .integrators.vegas import VegasIntegrator  # noqa: E402
from .likelihoods.gaussian import (  # noqa: E402
    GaussianCovModel,
    gaussian_from_samples,
    load_gaussian_from_chain,
    load_gaussian_from_covmat,
)
from .likelihoods.marginalized import MarginalizedLogLikelihood  # noqa: E402
from .resampling import (  # noqa: E402
    ResamplingResult,
    resample_joint_posterior,
    systematic_resample,
)
from .types import FastProblem, FastSlowModel, IntegratorState, MarginalResult  # noqa: E402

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
    "ResamplingResult",
    "UniformGridIntegrator",
    "VegasIntegrator",
    "gaussian_from_samples",
    "load_gaussian_from_chain",
    "load_gaussian_from_covmat",
    "resample_joint_posterior",
    "systematic_resample",
]
