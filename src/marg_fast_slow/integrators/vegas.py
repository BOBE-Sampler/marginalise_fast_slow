"""Adaptive VEGAS integration over finite fast-parameter bounds."""

from __future__ import annotations

import math

import numpy as np

from marg_fast_slow.optimization import fit_laplace
from marg_fast_slow.types import FastProblem, IntegratorState, MarginalResult

from .base import FastIntegrator


class VegasIntegrator(FastIntegrator):
    """Adaptive VEGAS estimate of a bounded fast-space integral.

    The third-party :mod:`vegas` package is intentionally imported only when
    this method is used.  The integrand is shifted by the MAP log density so
    its values remain well scaled while VEGAS adapts its map.
    """

    method = "vegas"

    def __init__(
        self,
        *,
        n_evals: int = 4_000,
        n_iterations: int = 8,
        warmup_iterations: int = 2,
        maxiter: int = 1_000,
    ) -> None:
        self.n_evals = int(n_evals)
        self.n_iterations = int(n_iterations)
        self.warmup_iterations = int(warmup_iterations)
        self.maxiter = int(maxiter)

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        if problem.bounds is None:
            raise ValueError("VegasIntegrator requires finite bounds")
        if problem.dim == 0:
            return MarginalResult(problem.evaluate([]), self.method, state=state)
        try:
            import vegas
        except ImportError as error:
            raise ImportError(
                "VegasIntegrator requires the example-local 'vegas' package. "
                "Install it in the environment used for this example."
            ) from error

        initial = state.mode if state is not None and state.mode is not None else None
        fit = fit_laplace(problem, initial=initial, maxiter=self.maxiter)
        shift = float(fit.logp)
        bounds = np.asarray(problem.bounds, dtype=float)
        integrator = vegas.Integrator(bounds.tolist())

        @vegas.batchintegrand
        def integrand(points):
            values = np.asarray(problem.evaluate_batch(points), dtype=float)
            return np.exp(np.clip(values - shift, -745.0, 700.0))

        if self.warmup_iterations:
            integrator(integrand, neval=self.n_evals, nitn=self.warmup_iterations)
        estimate = integrator(integrand, neval=self.n_evals, nitn=self.n_iterations)
        if estimate.mean <= 0.0 or not np.isfinite(estimate.mean):
            logz, logz_err = float("-inf"), float("inf")
        else:
            logz = float(shift + math.log(estimate.mean))
            logz_err = float(estimate.sdev / estimate.mean)

        next_state = IntegratorState(
            mode=fit.mode,
            covariance=fit.covariance,
            random_key=state.random_key if state is not None else None,
            draws=state.draws if state is not None else None,
            metadata=dict(state.metadata) if state is not None else {},
        )
        diagnostics = fit.diagnostics | {
            "n_evals_per_iteration": self.n_evals,
            "n_iterations": self.n_iterations,
            "warmup_iterations": self.warmup_iterations,
            "n_evals": int(self.n_evals * (self.n_iterations + self.warmup_iterations)),
            "log_density_shift": shift,
            "vegas_chi2_ndf": float(estimate.chi2 / estimate.dof)
            if estimate.dof > 0
            else float("nan"),
            "vegas_q": float(estimate.Q),
        }
        return MarginalResult(
            logz=logz,
            logz_err=logz_err,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            mode=fit.mode,
            covariance=fit.covariance,
        )
