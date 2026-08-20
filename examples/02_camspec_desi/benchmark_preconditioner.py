"""Compare LCDM-chain and local-Hessian optimizer scaling for CamSpec."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLES))

from optimizer_preconditioning import (  # noqa: E402
    ConditionalGaussian,
    run_benchmark,
    select_slow_points,
)

from marg_fast_slow.adapters.cobaya import CobayaJoint  # noqa: E402

import config as cfg  # noqa: E402
from jax_camspec import JaxCamSpecModel  # noqa: E402


def main(n_points: int, seed: int) -> None:
    from getdist import loadMCSamples

    reference_samples = loadMCSamples(
        cfg.MCMC_CHAIN_ROOT,
        no_cache=True,
        settings={"ignore_rows": cfg.MCMC_IGNORE_ROWS},
    )
    gaussian = ConditionalGaussian.from_getdist(
        reference_samples,
        cfg.SLOW,
        cfg.FAST,
    )
    slow_points = select_slow_points(
        reference_samples,
        cfg.SLOW,
        gaussian,
        n_points=n_points,
        seed=seed,
    )

    joint = CobayaJoint(cfg.YAML, cfg.SLOW, cfg.FAST)
    model = JaxCamSpecModel(
        joint,
        cfg.CAMSPEC_LIKELIHOOD,
        reference=cfg.FAST_REFERENCE,
        batch_size=cfg.FAST_BATCH_SIZE,
    )

    # Compile the shared JAX callbacks before collecting timing measurements.
    warm_problem = model.freeze(slow_points[0])
    warm_problem.value_and_gradient(warm_problem.reference)[1].block_until_ready()
    warm_problem.hessian_at(warm_problem.reference).block_until_ready()

    conditional_covariance = gaussian.conditional(slow_points[0])[1]
    print("CamSpec optimizer preconditioner benchmark")
    print(f"slow points: {len(slow_points)}; fast dimensions: {len(cfg.FAST)}")
    print(
        "LCDM conditional covariance condition number: "
        f"{np.linalg.cond(conditional_covariance):.3e}"
    )
    print(
        "All methods use cold bounded L-BFGS-B solves. The LCDM Gaussian method "
        "uses its conditional mean and marginal fast standard deviations."
    )
    run_benchmark(
        model.freeze,
        slow_points,
        gaussian,
        np.asarray(cfg.FAST_REFERENCE, dtype=float),
        maxiter=cfg.INTEGRATOR.maxiter,
        ftol=cfg.INTEGRATOR.ftol,
        gtol=cfg.INTEGRATOR.gtol,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-points", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    main(arguments.n_points, arguments.seed)
