"""Laplace fast-space integration and its importance-sampling correction."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from marg_fast_slow.optimization import fit_laplace
from marg_fast_slow.types import FastProblem, IntegratorState, MarginalResult
from marg_fast_slow.utils import (
    GaussianProposal,
    cholesky_with_jitter,
    effective_sample_size,
    in_box_fraction,
    in_bounds,
    log_weight_summary,
    slogdet_positive,
)

from .base import FastIntegrator


class LaplaceIntegrator(FastIntegrator):
    """MAP plus Hessian Gaussian approximation."""

    method = "laplace"

    def __init__(
        self,
        *,
        maxiter: int = 1000,
        hessian_floor: float = 1e-10,
        ftol: float | None = None,
        gtol: float | None = None,
        coordinate_scale: bool = True,
        curvature_floor: float = 1e-12,
        warm_restart_pgtol: float = 1.0,
    ) -> None:
        self.maxiter = int(maxiter)
        self.hessian_floor = float(hessian_floor)
        self.ftol = ftol
        self.gtol = gtol
        self.coordinate_scale = bool(coordinate_scale)
        self.curvature_floor = float(curvature_floor)
        self.warm_restart_pgtol = float(warm_restart_pgtol)

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        initial = state.mode if state is not None and state.mode is not None else None
        fit = fit_laplace(
            problem,
            initial=initial,
            maxiter=self.maxiter,
            hessian_floor=self.hessian_floor,
            ftol=self.ftol,
            gtol=self.gtol,
            coordinate_scale=self.coordinate_scale,
            curvature_floor=self.curvature_floor,
            warm_restart_pgtol=self.warm_restart_pgtol,
        )
        logz = float(
            fit.logp
            + 0.5 * problem.dim * math.log(2.0 * math.pi)
            + 0.5 * slogdet_positive(fit.covariance)
        )
        next_state = IntegratorState(
            mode=fit.mode,
            covariance=fit.covariance,
            random_key=state.random_key if state is not None else None,
            draws=state.draws if state is not None else None,
            metadata=dict(state.metadata) if state is not None else {},
        )
        return MarginalResult(
            logz=logz,
            method=self.method,
            diagnostics=fit.diagnostics | {"nfev": fit.nfev},
            state=next_state,
            mode=fit.mode,
            covariance=fit.covariance,
        )


class LaplaceISIntegrator(LaplaceIntegrator):
    """Laplace proposal with an importance-sampling correction."""

    method = "laplace_is"

    def __init__(
        self,
        *,
        n_draws: int = 4096,
        seed: int = 0,
        covariance_scale: float = 1.0,
        use_common_randoms: bool = True,
        maxiter: int = 1000,
        hessian_floor: float = 1e-10,
        ftol: float | None = None,
        gtol: float | None = None,
        coordinate_scale: bool = True,
        curvature_floor: float = 1e-12,
        warm_restart_pgtol: float = 1.0,
    ) -> None:
        super().__init__(
            maxiter=maxiter,
            hessian_floor=hessian_floor,
            ftol=ftol,
            gtol=gtol,
            coordinate_scale=coordinate_scale,
            curvature_floor=curvature_floor,
            warm_restart_pgtol=warm_restart_pgtol,
        )
        self.n_draws = int(n_draws)
        self.seed = int(seed)
        self.covariance_scale = float(covariance_scale)
        self.use_common_randoms = bool(use_common_randoms)

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        laplace_result = super().integrate(problem, state=state)
        mode = jnp.asarray(laplace_result.mode, dtype=float)
        covariance = jnp.asarray(laplace_result.covariance, dtype=float) * self.covariance_scale
        proposal = GaussianProposal(mode, covariance)

        metadata = dict(state.metadata) if state is not None else {}
        key = (
            state.random_key
            if state is not None and state.random_key is not None
            else jax.random.PRNGKey(self.seed)
        )
        standard_normals = metadata.get("standard_normals") if self.use_common_randoms else None
        if standard_normals is None or jnp.shape(standard_normals) != (self.n_draws, problem.dim):
            if self.use_common_randoms:
                draw_key = key
                next_key = key
            else:
                next_key, draw_key = jax.random.split(key)
            samples, standard_normals = proposal.sample(draw_key, self.n_draws)
            if self.use_common_randoms:
                metadata["standard_normals"] = standard_normals
        else:
            samples = proposal.standard_to_physical(standard_normals)
            next_key = key

        inside = (
            in_bounds(samples, problem.bounds)
            if problem.bounds is not None
            else jnp.ones(len(samples), dtype=bool)
        )
        # Evaluate the target only on the in-box draws. An out-of-box draw
        # always gets an importance weight of -inf. The code does not need to
        # evaluate the target for such a draw. When the proposal is wider than
        # the hard bounds, this step removes about 40 to 50 percent of the target
        # evaluations in the batch, and the value of logz does not change.
        inside_np = np.asarray(inside)
        in_index = np.nonzero(inside_np)[0]
        logp = np.full(len(samples), -np.inf, dtype=float)
        if in_index.size:
            logp[in_index] = np.asarray(
                problem.evaluate_batch(samples[in_index]), dtype=float
            )
        logp = jnp.asarray(logp)
        log_weights = jnp.where(inside, logp - proposal.log_prob(samples), -jnp.inf)
        finite = jnp.isfinite(log_weights)
        if not bool(jnp.any(finite)):
            logz, logz_err = float("-inf"), float("inf")
        else:
            max_log_weight = float(jnp.max(log_weights[finite]))
            shifted = jnp.where(finite, jnp.exp(log_weights - max_log_weight), 0.0)
            mean_shifted = float(jnp.mean(shifted))
            logz = float(max_log_weight + jnp.log(mean_shifted))
            se_shifted = (
                float(jnp.std(shifted, ddof=1) / jnp.sqrt(len(shifted)))
                if len(shifted) > 1
                else 0.0
            )
            logz_err = float(se_shifted / mean_shifted) if mean_shifted > 0 else float("inf")

        ess = effective_sample_size(log_weights) if bool(jnp.any(finite)) else 0.0
        _, jitter = cholesky_with_jitter(covariance)
        next_state = IntegratorState(
            mode=mode,
            covariance=covariance,
            random_key=next_key,
            draws=samples,
            metadata=metadata,
        )
        diagnostics = dict(laplace_result.diagnostics)
        diagnostics.update(
            {
                "laplace_logz": float(laplace_result.logz),
                "n_draws": self.n_draws,
                "n_finite_weights": int(jnp.sum(finite)),
                "ess": float(ess),
                "ess_fraction": float(ess / self.n_draws),
                "in_box_fraction": in_box_fraction(samples, problem.bounds)
                if problem.bounds is not None
                else 1.0,
                "proposal_cholesky_jitter": jitter,
                "logsumexp_weights": float(logsumexp(log_weights[finite]))
                if bool(jnp.any(finite))
                else -jnp.inf,
            }
        )
        diagnostics.update(log_weight_summary(log_weights))
        return MarginalResult(
            logz=logz,
            logz_err=logz_err,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            mode=mode,
            covariance=covariance,
            samples=samples,
            log_weights=log_weights,
        )
