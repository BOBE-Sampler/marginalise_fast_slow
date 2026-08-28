"""Configuration for high-l CamSpec TTTEEE + DESI marginalisation."""

from __future__ import annotations

import os

from marg_fast_slow import BoundedLaplaceISIntegrator

from jax_camspec import FAST_NAMES


HERE = os.path.dirname(os.path.abspath(__file__))
YAML = os.path.join(HERE, "Camspec_DESI_fast_slow.yaml")
CAMSPEC_LIKELIHOOD = "planck_NPIPE_highl_CamSpec.TTTEEE"

SLOW = ("omch2", "ombh2", "H0", "logA", "ns", "tau")
FAST = FAST_NAMES
FAST_REFERENCE = (
    1.0,
    17.78787048,
    11.63383768,
    8.542669523,
    1.058733547,
    1.546673841,
    1.729442742,
    1.0,
    1.0,
)

BOX_PROBABILITY_DRAWS = 131_072
INTEGRATOR = BoundedLaplaceISIntegrator(
    n_residual_draws=4096,
    box_probability_draws=BOX_PROBABILITY_DRAWS,
    seed=42,
    use_common_randoms=True,
    maxiter=2000,
    ftol=1e-13,
    gtol=1e-10,
    coordinate_scale=True,
)
FAST_BATCH_SIZE = 256

NAME = f"Camspec_DESI_LCDM_{INTEGRATOR.method}"
RESULTS_DIR = os.path.join(HERE, "results")
MCMC_CHAIN_ROOT = os.path.join(HERE, "chains", "Camspec_DESI_fast_slow")
MCMC_IGNORE_ROWS = 0.3
PRECONDITIONER_CHAIN_ROOT = MCMC_CHAIN_ROOT
PRECONDITIONER_COVMAT = f"{MCMC_CHAIN_ROOT}.covmat"

# Optional post-processing stage that reconstructs weighted slow+fast draws.
RUN_FAST_RESAMPLING = True
RESAMPLING_INTEGRATOR = BoundedLaplaceISIntegrator(
    n_residual_draws=1024,
    box_probability_draws=BOX_PROBABILITY_DRAWS,
    seed=123,
    use_common_randoms=False,
    maxiter=2000,
    ftol=1e-13,
    gtol=1e-10,
    coordinate_scale=True,
)
N_RESAMPLED_SLOW = 256
MIN_CONDITIONAL_ESS = 1.0
WARN_CONDITIONAL_ESS_FRACTION = 0.01
LOW_ESS_ACTION = "warn"
RESAMPLING_SEED = 123
RESAMPLED_CHAIN_ROOT = os.path.join(
    RESULTS_DIR,
    f"{NAME}_joint_resampled_{RESAMPLING_INTEGRATOR.method}",
)
