"""Adaptive VEGAS integration over finite fast-parameter bounds."""

from __future__ import annotations

import math

import numpy as np

from marg_fast_slow.optimization import fit_laplace
from marg_fast_slow.types import (
    FastProblem,
    IntegrationFailure,
    IntegratorState,
    MarginalResult,
)
from marg_fast_slow.utils import cholesky_with_jitter

from .base import FastIntegrator


class VegasIntegrator(FastIntegrator):
    """Adaptive VEGAS estimate of a bounded fast-space integral.

    The optional :mod:`vegas` package is imported only when this method is
    used. By default the integral is evaluated in full-rank Laplace-whitened
    coordinates, which removes correlations before VEGAS adapts its
    axis-separable map.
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
        seed: int = 0,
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
        self.seed = int(seed)
        self.hessian_floor = float(hessian_floor)
        self.ftol = ftol
        self.gtol = gtol
        self.coordinate_scale = bool(coordinate_scale)
        if self.n_evals < 1:
            raise ValueError("n_evals must be positive")
        if self.n_iterations < 1:
            raise ValueError("n_iterations must be positive")
        if self.warmup_iterations < 0:
            raise ValueError("warmup_iterations must be non-negative")
        if not math.isfinite(self.span) or self.span <= 0.0:
            raise ValueError("span must be finite and positive")

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        bounds = np.asarray(self._require_finite_bounds(problem), dtype=float)
        try:
            import vegas
        except ImportError as error:
            raise ImportError(
                "VegasIntegrator requires the optional 'vegas' package. "
                "Install it with: pip install 'marg-fast-slow[vegas]'"
            ) from error

        seed, next_key = self._resolve_seed(self.seed, state)
        rng = np.random.default_rng(seed)

        if self.whiten:
            initial = (
                state.mode
                if state is not None and state.mode is not None
                else None
            )
            fit = fit_laplace(
                problem,
                initial=initial,
                maxiter=self.maxiter,
                hessian_floor=self.hessian_floor,
                ftol=self.ftol,
                gtol=self.gtol,
                coordinate_scale=self.coordinate_scale,
            )
            if not math.isfinite(fit.logp):
                raise IntegrationFailure(
                    "VegasIntegrator found a non-finite density at the "
                    "Laplace mode",
                    reason="nonfinite_mode_density",
                )
            shift = float(fit.logp)
            transform, transform_jitter = cholesky_with_jitter(fit.covariance)
            vegas_bounds = [[-self.span, self.span]] * problem.dim
            log_jacobian = float(np.sum(np.log(np.abs(np.diag(transform)))))
            mode = fit.mode
            covariance = fit.covariance
            base_diagnostics = dict(fit.diagnostics)
        else:
            anchor = (
                state.mode
                if state is not None and state.mode is not None
                else problem.reference
            )
            shift = float(problem.evaluate(anchor))
            if math.isnan(shift) or (math.isinf(shift) and shift > 0.0):
                raise IntegrationFailure(
                    "VegasIntegrator encountered a non-finite target density",
                    reason="nonfinite_target_density",
                )
            if not math.isfinite(shift):
                shift = 0.0
            transform = None
            transform_jitter = 0.0
            vegas_bounds = bounds.tolist()
            log_jacobian = 0.0
            mode = state.mode if state is not None else None
            covariance = None
            base_diagnostics = {}

        integrator = vegas.Integrator(
            vegas_bounds,
            ran_array_generator=rng.random,
        )
        n_points = 0
        n_inside = 0

        @vegas.batchintegrand
        def integrand(points):
            nonlocal n_points, n_inside
            points = np.asarray(points, dtype=float)
            physical = (
                mode + points @ transform.T
                if transform is not None
                else points
            )
            inside = np.all(
                (physical >= bounds[:, 0]) & (physical <= bounds[:, 1]),
                axis=1,
            )
            values = np.full(len(physical), -np.inf)
            if np.any(inside):
                evaluated = np.asarray(
                    problem.evaluate_batch(physical[inside]),
                    dtype=float,
                )
                if np.any(np.isnan(evaluated) | np.isposinf(evaluated)):
                    raise IntegrationFailure(
                        "VegasIntegrator encountered a non-finite target "
                        "density",
                        reason="nonfinite_target_density",
                    )
                values[inside] = evaluated
            n_points += len(points)
            n_inside += int(np.sum(inside))
            return np.array(
                np.where(
                    inside,
                    np.exp(np.clip(values - shift, -745.0, 700.0)),
                    0.0,
                ),
                copy=True,
            )

        if self.warmup_iterations:
            integrator(
                integrand,
                neval=self.n_evals,
                nitn=self.warmup_iterations,
            )
        estimate = integrator(
            integrand,
            neval=self.n_evals,
            nitn=self.n_iterations,
        )
        if not np.isfinite(estimate.mean) or estimate.mean <= 0.0:
            raise IntegrationFailure(
                "VegasIntegrator produced a non-positive or non-finite "
                "integral estimate",
                reason="nonpositive_vegas_estimate",
                diagnostics={
                    "vegas_mean": float(estimate.mean),
                    "vegas_sdev": float(estimate.sdev),
                    "in_box_fraction": (
                        float(n_inside / n_points)
                        if n_points
                        else float("nan")
                    ),
                },
            )
        logz = float(shift + log_jacobian + math.log(estimate.mean))
        logz_err = float(estimate.sdev / estimate.mean)

        next_state = IntegratorState(
            mode=mode,
            random_key=next_key,
            metadata=dict(state.metadata) if state is not None else {},
        )
        diagnostics = base_diagnostics | {
            "n_evals_per_iteration": self.n_evals,
            "n_iterations": self.n_iterations,
            "warmup_iterations": self.warmup_iterations,
            "n_evals": int(
                self.n_evals * (self.n_iterations + self.warmup_iterations)
            ),
            "seed": seed,
            "log_density_shift": shift,
            "whitened": self.whiten,
            "whitened_span": self.span if self.whiten else None,
            "transform_log_jacobian": log_jacobian,
            "transform_cholesky_jitter": transform_jitter,
            "in_box_fraction": (
                float(n_inside / n_points) if n_points else float("nan")
            ),
            "vegas_chi2_ndf": (
                float(estimate.chi2 / estimate.dof)
                if estimate.dof > 0
                else float("nan")
            ),
            "vegas_q": float(estimate.Q),
        }
        return MarginalResult(
            logz=logz,
            logz_err=logz_err,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            mode=mode,
            covariance=covariance,
        )
