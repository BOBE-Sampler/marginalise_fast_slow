"""Adaptive VEGAS integration over finite fast-parameter bounds."""

from __future__ import annotations

import math

import numpy as np

from marg_fast_slow.optimization import fit_laplace
from marg_fast_slow.types import FastProblem, IntegratorState, MarginalResult
from marg_fast_slow.utils import cholesky_with_jitter

from .base import FastIntegrator


class VegasIntegrator(FastIntegrator):
    """Adaptive VEGAS estimate of a bounded fast-space integral.

    The third-party :mod:`vegas` package is intentionally imported only when
    this method is used. By default the integral is evaluated in full-rank
    Laplace-whitened coordinates, which removes correlations before VEGAS
    adapts its axis-separable map.
    """

    method = "vegas"

    def __init__(
        self,
        *,
        n_evals: int = 4_000,
        n_iterations: int = 8,
        warmup_iterations: int = 2,
        maxiter: int = 1_000,
        whiten: bool = True,
        span: float = 4.0,
        hessian_floor: float = 1e-10,
        ftol: float | None = None,
        gtol: float | None = None,
        coordinate_scale: bool = True,
    ) -> None:
        self.n_evals = int(n_evals)
        self.n_iterations = int(n_iterations)
        self.warmup_iterations = int(warmup_iterations)
        self.maxiter = int(maxiter)
        self.whiten = bool(whiten)
        self.span = float(span)
        self.hessian_floor = float(hessian_floor)
        self.ftol = ftol
        self.gtol = gtol
        self.coordinate_scale = bool(coordinate_scale)
        if self.span <= 0.0:
            raise ValueError("span must be positive")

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
        fit = fit_laplace(
            problem,
            initial=initial,
            maxiter=self.maxiter,
            hessian_floor=self.hessian_floor,
            ftol=self.ftol,
            gtol=self.gtol,
            coordinate_scale=self.coordinate_scale,
        )
        shift = float(fit.logp)
        bounds = np.asarray(problem.bounds, dtype=float)
        if self.whiten:
            transform, transform_jitter = cholesky_with_jitter(fit.covariance)
            vegas_bounds = [[-self.span, self.span]] * problem.dim
            log_jacobian = float(np.sum(np.log(np.abs(np.diag(transform)))))
        else:
            transform = np.eye(problem.dim)
            transform_jitter = 0.0
            vegas_bounds = bounds.tolist()
            log_jacobian = 0.0
        integrator = vegas.Integrator(vegas_bounds)
        n_points = 0
        n_inside = 0

        @vegas.batchintegrand
        def integrand(points):
            nonlocal n_points, n_inside
            points = np.asarray(points, dtype=float)
            physical = fit.mode + points @ transform.T if self.whiten else points
            inside = np.all(
                (physical >= bounds[:, 0]) & (physical <= bounds[:, 1]),
                axis=1,
            )
            values = np.full(len(physical), -np.inf)
            if np.any(inside):
                values[inside] = np.asarray(
                    problem.evaluate_batch(physical[inside]),
                    dtype=float,
                )
            n_points += len(points)
            n_inside += int(np.sum(inside))
            return np.array(
                np.where(inside, np.exp(np.clip(values - shift, -745.0, 700.0)), 0.0),
                copy=True,
            )

        if self.warmup_iterations:
            integrator(integrand, neval=self.n_evals, nitn=self.warmup_iterations)
        estimate = integrator(integrand, neval=self.n_evals, nitn=self.n_iterations)
        if estimate.mean <= 0.0 or not np.isfinite(estimate.mean):
            logz, logz_err = float("-inf"), float("inf")
        else:
            logz = float(shift + log_jacobian + math.log(estimate.mean))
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
            "whitened": self.whiten,
            "whitened_span": self.span if self.whiten else None,
            "transform_log_jacobian": log_jacobian,
            "transform_cholesky_jitter": transform_jitter,
            "in_box_fraction": float(n_inside / n_points) if n_points else float("nan"),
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
