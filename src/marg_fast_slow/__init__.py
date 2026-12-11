"""Fast/slow marginalisation tools.

JAX is a core dependency for this package. The public API is re-exported here
for convenience; optional Cobaya likelihoods live under
``marg_fast_slow.cobaya_likelihoods``.
"""

from jax import config as _jax_config

# Configure precision once, before importing modules that create JAX arrays.
_jax_config.update("jax_enable_x64", True)

from .diagnostics import (  # noqa: E402
    IntegratorDiagnosticRecorder,
    build_diagnostic_recorder,
)
from .integrators.analytic import AnalyticGaussianIntegrator  # noqa: E402
from .integrators.base import (  # noqa: E402
    FastIntegrator,
    GaussHermiteIntegrator,
    GridIntegrator,
    UniformGridIntegrator,
)
from .integrators.factory import build_integrator  # noqa: E402
from .integrators.laplace import (  # noqa: E402
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
)
from .integrators.nested import NautilusIntegrator  # noqa: E402
from .integrators.vegas import VegasIntegrator  # noqa: E402
from .likelihoods import (  # noqa: E402
    GaussianCovModel,
    JaxFastConditional,
    JaxFastSlowModel,
    MarginalizedLogLikelihood,
)
from .resampling import (  # noqa: E402
    ResamplingResult,
    resample_joint_posterior,
    systematic_resample,
)
from .types import (  # noqa: E402
    FastProblem,
    FastSlowModel,
    IntegrationFailure,
    IntegratorState,
    MarginalResult,
)

__all__ = [
    "AnalyticGaussianIntegrator",
    "BoundedLaplaceISIntegrator",
    "BoundedLaplaceIntegrator",
    "FastIntegrator",
    "FastProblem",
    "FastSlowModel",
    "GaussHermiteIntegrator",
    "GaussianCovModel",
    "GridIntegrator",
    "IntegrationFailure",
    "IntegratorDiagnosticRecorder",
    "IntegratorState",
    "JaxFastConditional",
    "JaxFastSlowModel",
    "MarginalResult",
    "MarginalizedLogLikelihood",
    "NautilusIntegrator",
    "ResamplingResult",
    "UniformGridIntegrator",
    "VegasIntegrator",
    "build_diagnostic_recorder",
    "build_integrator",
    "resample_joint_posterior",
    "systematic_resample",
]
