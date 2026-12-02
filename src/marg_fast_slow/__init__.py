"""Fast/slow marginalisation tools.

JAX is a core dependency for this package.  The public API is re-exported here
for convenience; optional BOBE and Cobaya helpers live under
``marg_fast_slow.adapters``.
"""

from jax import config as _jax_config

# Configure precision once, before importing modules that create JAX arrays.
_jax_config.update("jax_enable_x64", True)

from .integrators.analytic import AnalyticGaussianIntegrator  # noqa: E402
from .integrators.base import (  # noqa: E402
    FastIntegrator,
    GaussHermiteIntegrator,
    GridIntegrator,
    UniformGridIntegrator,
)
from .integrators.laplace import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
)  # noqa: E402
from .integrators.nested import NautilusIntegrator  # noqa: E402
from .integrators.student_is import BoundedStudentISIntegrator  # noqa: E402
from .integrators.vegas import VegasIntegrator  # noqa: E402
from .integrators.factory import build_integrator  # noqa: E402
from .likelihoods import (  # noqa: E402
    GaussianCovModel,
    IntegratorDiagnosticRecorder,
    MarginalizedLogLikelihood,
    gaussian_from_samples,
    load_gaussian_from_chain,
    load_gaussian_from_covmat,
)
from .resampling import (  # noqa: E402
    ResamplingResult,
    resample_joint_posterior,
    systematic_resample,
)
from .types import (
    FastProblem,
    FastSlowModel,
    IntegrationFailure,
    IntegratorState,
    MarginalResult,
)  # noqa: E402

__all__ = [
    "AnalyticGaussianIntegrator",
    "BoundedLaplaceISIntegrator",
    "BoundedLaplaceIntegrator",
    "BoundedStudentISIntegrator",
    "FastIntegrator",
    "FastProblem",
    "FastSlowModel",
    "GaussHermiteIntegrator",
    "GaussianCovModel",
    "GridIntegrator",
    "IntegrationFailure",
    "IntegratorDiagnosticRecorder",
    "IntegratorState",
    "MarginalResult",
    "MarginalizedLogLikelihood",
    "NautilusIntegrator",
    "ResamplingResult",
    "UniformGridIntegrator",
    "VegasIntegrator",
    "gaussian_from_samples",
    "build_integrator",
    "load_gaussian_from_chain",
    "load_gaussian_from_covmat",
    "resample_joint_posterior",
    "systematic_resample",
]
