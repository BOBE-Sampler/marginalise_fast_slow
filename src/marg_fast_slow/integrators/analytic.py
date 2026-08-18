"""Analytic Gaussian fast-space integration."""

from __future__ import annotations

import jax.numpy as jnp
from marg_fast_slow.types import FastProblem, IntegratorState, MarginalResult

from .base import FastIntegrator


class AnalyticGaussianIntegrator(FastIntegrator):
    """Exact integral for problems that expose Gaussian metadata."""

    method = "analytic_gaussian"

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        analytic = problem.metadata.get("analytic_logz")
        if callable(analytic):
            logz = float(analytic())
        elif analytic is not None:
            logz = float(analytic)
        else:
            if "gaussian_log_peak" not in problem.metadata or "gaussian_covariance" not in problem.metadata:
                raise ValueError(
                    "AnalyticGaussianIntegrator requires problem.metadata['analytic_logz'] "
                    "or Gaussian metadata from GaussianCovModel.freeze()."
                )
            cov = jnp.asarray(problem.metadata["gaussian_covariance"], dtype=float)
            sign, logdet = jnp.linalg.slogdet(cov)
            if bool(sign <= 0):
                raise ValueError("Gaussian covariance must be positive definite")
            logz = float(
                problem.metadata["gaussian_log_peak"]
                + 0.5 * problem.dim * jnp.log(2.0 * jnp.pi)
                + 0.5 * logdet
            )
        return MarginalResult(
            logz=logz,
            method=self.method,
            diagnostics={"dim": problem.dim},
            state=state,
            mode=problem.metadata.get("gaussian_mean"),
            covariance=problem.metadata.get("gaussian_covariance"),
        )
