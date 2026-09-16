"""Laplace fast-space integration with optional finite-box support."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve

from marg_fast_slow.gaussian_box import (
    GaussianBoxProbability,
    estimate_gaussian_box_probability,
)
from marg_fast_slow.optimization import fit_laplace
from marg_fast_slow.types import (
    FastProblem,
    IntegrationFailure,
    IntegratorState,
    MarginalResult,
)
from marg_fast_slow.utils import (
    GaussianProposal,
    effective_sample_size,
    in_bounds,
    log_weight_summary,
)

from .base import FastIntegrator


def _fixed_standard_normals(
    metadata,
    name: str,
    *,
    draws: int,
    dim: int,
    key,
    enabled: bool,
):
    """Return a shape-checked standard-normal panel for common randoms."""

    if not enabled:
        return None
    shape = (int(draws), int(dim))
    panel = metadata.get(name)
    if panel is not None and tuple(jnp.shape(panel)) == shape:
        return panel
    panel = jax.random.normal(key, shape)
    metadata[name] = panel
    return panel


def _rejection_sample_truncated(
    proposal,
    bounds,
    n_draws: int,
    key,
    *,
    chunk_size: int,
    max_candidate_multiplier: float,
):
    """Draw from a Gaussian conditioned on a finite rectangular domain."""

    max_candidates = int(math.ceil(max_candidate_multiplier * n_draws))
    accepted = []
    n_accepted = 0
    n_candidates = 0
    chunk_index = 0
    while n_accepted < n_draws and n_candidates < max_candidates:
        chunk = min(chunk_size, max_candidates - n_candidates)
        chunk_key = jax.random.fold_in(key, chunk_index)
        candidates, _ = proposal.sample(chunk_key, chunk)
        inside_indices = np.flatnonzero(
            np.asarray(in_bounds(candidates, bounds), dtype=bool)
        )
        if len(inside_indices):
            take = inside_indices[: n_draws - n_accepted]
            accepted.append(candidates[take])
            n_accepted += len(take)
        n_candidates += chunk
        chunk_index += 1
    if n_accepted < n_draws:
        return None, n_candidates
    return jnp.concatenate(accepted, axis=0), n_candidates


@dataclass(slots=True)
class _ImportanceStatistics:
    log_mean: float
    log_mean_error: float
    ess: float
    n_finite: int


def _importance_statistics(log_weights) -> _ImportanceStatistics | None:
    """Summarise importance weights, treating ``-inf`` as zero weight."""

    finite = jnp.isfinite(log_weights)
    n_finite = int(jnp.sum(finite))
    if not n_finite:
        return None
    maximum = jnp.max(jnp.where(finite, log_weights, -jnp.inf))
    shifted = jnp.where(finite, jnp.exp(log_weights - maximum), 0.0)
    mean = jnp.mean(shifted)
    error = (
        jnp.std(shifted, ddof=1) / jnp.sqrt(len(shifted)) / mean
        if len(shifted) > 1
        else 0.0
    )
    return _ImportanceStatistics(
        log_mean=float(maximum + jnp.log(mean)),
        log_mean_error=float(error),
        ess=float(effective_sample_size(log_weights)),
        n_finite=n_finite,
    )


@dataclass(slots=True)
class _RandomStreams:
    probability_key: object
    proposal_probability_key: object
    sampling_key: object
    next_key: object
    metadata: dict


@dataclass(slots=True)
class _QuadraticCore:
    """Local quadratic and its probability on the integration domain."""

    fit: object
    mode: object
    gradient: object
    precision: object
    precision_cholesky: object
    shifted_mean: object
    quadratic_shift: float
    logdet_precision: float
    unrestricted_logz: float
    logz: float
    domain_probability: GaussianBoxProbability
    domain: str
    streams: _RandomStreams
    shifted_outside: bool
    seconds_fit: float
    seconds_probability: float


class _LaplaceBase(FastIntegrator):
    """Shared fitting, random-state, and quadratic-domain machinery."""

    def __init__(
        self,
        *,
        box_probability_draws: int = 131_072,
        box_probability_replicates: int = 1,
        box_batch_size: int = 65_536,
        box_max_draws: int | None = None,
        seed: int = 0,
        use_common_randoms: bool = True,
        maxiter: int = 1000,
        maxcor: int = 10,
        hessian_floor: float = 1e-10,
        hessian_relative_floor: float = 1e-8,
        max_proposal_condition: float = 1e8,
        covariance_diagonal_shrinkage: float = 0.0,
        ftol: float | None = None,
        gtol: float | None = None,
        coordinate_scale: bool = True,
        curvature_floor: float = 1e-12,
        warm_restart_pgtol: float = 1.0,
    ) -> None:
        self.box_probability_draws = int(box_probability_draws)
        if self.box_probability_draws <= 0:
            raise ValueError("box_probability_draws must be positive")
        self.box_probability_replicates = int(box_probability_replicates)
        if self.box_probability_replicates <= 0:
            raise ValueError("box_probability_replicates must be positive")
        self.box_batch_size = int(box_batch_size)
        if self.box_batch_size <= 0:
            raise ValueError("box_batch_size must be positive")
        self.box_max_draws = (
            int(box_max_draws) if box_max_draws is not None else None
        )
        self.seed = int(seed)
        self.use_common_randoms = bool(use_common_randoms)
        self.maxiter = int(maxiter)
        self.maxcor = int(maxcor)
        if self.maxcor < 1:
            raise ValueError("maxcor must be positive")
        self.hessian_floor = float(hessian_floor)
        self.hessian_relative_floor = float(hessian_relative_floor)
        self.max_proposal_condition = float(max_proposal_condition)
        self.covariance_diagonal_shrinkage = float(
            covariance_diagonal_shrinkage
        )
        self.ftol = ftol
        self.gtol = gtol
        self.coordinate_scale = bool(coordinate_scale)
        self.curvature_floor = float(curvature_floor)
        self.warm_restart_pgtol = float(warm_restart_pgtol)

    def _fit_options(self) -> dict:
        return {
            "maxiter": self.maxiter,
            "maxcor": self.maxcor,
            "hessian_floor": self.hessian_floor,
            "hessian_relative_floor": self.hessian_relative_floor,
            "max_proposal_condition": self.max_proposal_condition,
            "covariance_diagonal_shrinkage": (
                self.covariance_diagonal_shrinkage
            ),
            "ftol": self.ftol,
            "gtol": self.gtol,
            "coordinate_scale": self.coordinate_scale,
            "curvature_floor": self.curvature_floor,
            "warm_restart_pgtol": self.warm_restart_pgtol,
        }

    def _fit(self, problem: FastProblem, state: IntegratorState | None):
        initial = (
            state.mode if state is not None and state.mode is not None else None
        )
        return fit_laplace(problem, initial=initial, **self._fit_options())

    def _validate_domain(self, problem: FastProblem) -> None:
        if problem.bounds is not None and not np.all(
            np.isfinite(np.asarray(problem.bounds, dtype=float))
        ):
            raise ValueError(
                "Laplace integrators support bounds=None or a fully finite "
                "box; one-sided and partially infinite bounds are unsupported"
            )

    def _random_streams(
        self,
        state: IntegratorState | None,
        *,
        sampling_seed: int,
    ) -> _RandomStreams:
        root_key = (
            state.random_key
            if state is not None and state.random_key is not None
            else jax.random.PRNGKey(self.seed)
        )
        if self.use_common_randoms:
            call_key = root_key
            next_key = root_key
        else:
            next_key, call_key = jax.random.split(root_key)
        return _RandomStreams(
            probability_key=jax.random.fold_in(call_key, 0),
            proposal_probability_key=jax.random.fold_in(call_key, 1),
            sampling_key=jax.random.fold_in(call_key, sampling_seed + 2),
            next_key=next_key,
            metadata=dict(state.metadata) if state is not None else {},
        )

    def _domain_probability(
        self,
        *,
        problem: FastProblem,
        mean,
        streams: _RandomStreams,
        cache_name: str,
        key,
        covariance=None,
        precision_cholesky=None,
    ) -> GaussianBoxProbability:
        if problem.bounds is None:
            return GaussianBoxProbability(
                log_probability=0.0,
                log_probability_error=0.0,
                probability=1.0,
                n_draws=0,
                n_inside=0,
                diagnostics={"exact_unrestricted_probability": True},
            )
        standard_normals = _fixed_standard_normals(
            streams.metadata,
            cache_name,
            draws=self.box_probability_draws,
            dim=problem.dim,
            key=key,
            enabled=self.use_common_randoms,
        )
        probability = estimate_gaussian_box_probability(
            mean=mean,
            covariance=covariance,
            precision_cholesky=precision_cholesky,
            bounds=problem.bounds,
            key=key,
            n_draws=self.box_probability_draws,
            standard_normals=standard_normals,
            batch_size=self.box_batch_size,
            n_replicates=self.box_probability_replicates,
            max_draws=self.box_max_draws,
        )
        if not probability.success:
            raise IntegrationFailure(
                "Gaussian domain-probability estimation found no mass inside "
                "the finite fast-parameter box",
                reason="zero_box_probability_estimate",
                diagnostics=dict(probability.diagnostics),
            )
        return probability

    def _quadratic_core(
        self,
        problem: FastProblem,
        state: IntegratorState | None,
        *,
        sampling_seed: int = 0,
    ) -> _QuadraticCore:
        self._validate_domain(problem)
        streams = self._random_streams(state, sampling_seed=sampling_seed)

        t0 = time.perf_counter()
        fit = self._fit(problem, state)
        t_fit = time.perf_counter()
        if not np.isfinite(fit.logp):
            raise IntegrationFailure(
                "The fitted Laplace mode has a non-finite target density",
                reason="nonfinite_mode_density",
            )

        mode = jnp.asarray(fit.mode)
        gradient = jnp.asarray(fit.gradient)
        precision = 0.5 * (
            jnp.asarray(fit.precision) + jnp.asarray(fit.precision).T
        )
        try:
            chol_h = jnp.asarray(
                np.linalg.cholesky(np.asarray(precision, dtype=float))
            )
        except np.linalg.LinAlgError as error:
            raise IntegrationFailure(
                "Laplace could not factor the regularized curvature",
                reason="indefinite_proposal_curvature",
                diagnostics={
                    "hessian_raw_min_eigenvalue": fit.diagnostics.get(
                        "hessian_raw_min_eigenvalue"
                    )
                },
            ) from error

        delta = cho_solve((chol_h, True), gradient)
        shifted_mean = mode + delta
        quadratic_shift = float(0.5 * jnp.dot(gradient, delta))
        logdet_h = float(2.0 * jnp.sum(jnp.log(jnp.diag(chol_h))))

        probability = self._domain_probability(
            problem=problem,
            mean=shifted_mean,
            streams=streams,
            cache_name="quadratic_box_standard_normals",
            key=streams.probability_key,
            precision_cholesky=chol_h,
        )
        t_probability = time.perf_counter()

        unrestricted_logz = float(
            fit.logp
            + quadratic_shift
            + 0.5 * problem.dim * math.log(2.0 * math.pi)
            - 0.5 * logdet_h
        )
        logz = unrestricted_logz + probability.log_probability
        shifted_outside = bool(
            problem.bounds is not None
            and not jnp.all(in_bounds(shifted_mean, problem.bounds))
        )
        return _QuadraticCore(
            fit=fit,
            mode=mode,
            gradient=gradient,
            precision=precision,
            precision_cholesky=chol_h,
            shifted_mean=shifted_mean,
            quadratic_shift=quadratic_shift,
            logdet_precision=logdet_h,
            unrestricted_logz=unrestricted_logz,
            logz=logz,
            domain_probability=probability,
            domain="unrestricted" if problem.bounds is None else "finite_box",
            streams=streams,
            shifted_outside=shifted_outside,
            seconds_fit=t_fit - t0,
            seconds_probability=t_probability - t_fit,
        )

    def _core_diagnostics(self, core: _QuadraticCore) -> dict:
        probability = core.domain_probability
        diagnostics = dict(core.fit.diagnostics)
        diagnostics.update(
            {
                "nfev": core.fit.nfev,
                "integration_domain": core.domain,
                "laplace_logz": core.unrestricted_logz,
                "bounded_laplace_logz": core.logz,
                "gradient_quadratic_shift": core.quadratic_shift,
                "log_box_probability": probability.log_probability,
                "box_probability": probability.probability,
                "log_box_probability_error": (
                    probability.log_probability_error
                ),
                "box_probability_draws": probability.n_draws,
                "box_probability_inside": probability.n_inside,
                "box_probability_diagnostics": dict(probability.diagnostics),
                "precision_logdet": core.logdet_precision,
                "shifted_mean_outside_box": core.shifted_outside,
                "optimization_and_derivatives_seconds": core.seconds_fit,
                "box_probability_seconds": core.seconds_probability,
                "covariance_kind": "fitted_curvature",
            }
        )
        return diagnostics

    @staticmethod
    def _state_from_core(core: _QuadraticCore) -> IntegratorState:
        return IntegratorState(
            mode=core.mode,
            random_key=core.streams.next_key,
            metadata=core.streams.metadata,
        )


class BoundedLaplaceIntegrator(_LaplaceBase):
    """Gradient-aware Laplace approximation on all space or a finite box.

    ``FastProblem.bounds=None`` integrates the fitted quadratic over all fast
    parameter space exactly.  Finite bounds use a Monte Carlo estimate of the
    shifted Gaussian's probability inside that box.  Coordinates and target
    normalization are unchanged in either branch.
    """

    method = "bounded_laplace"

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        core = self._quadratic_core(problem, state)
        return MarginalResult(
            logz=core.logz,
            logz_err=core.domain_probability.log_probability_error,
            method=self.method,
            diagnostics=self._core_diagnostics(core),
            state=self._state_from_core(core),
            mode=core.mode,
            covariance=core.fit.covariance,
        )


class BoundedLaplaceISIntegrator(_LaplaceBase):
    """Laplace-guided importance sampling with optional finite-box support.

    The proposal is the shifted fitted Gaussian, optionally with its standard
    deviations multiplied by ``proposal_std_scale``.  With finite bounds it is
    sampled conditional on lying in the box.  In both domains the estimator is

    ``log(P_domain) + logmeanexp(log_target - log_gaussian)``.

    ``MarginalResult.covariance`` is the fitted curvature covariance;
    ``MarginalResult.proposal_covariance`` is the actual scaled covariance.
    Rejection-budget exhaustion is an explicit :class:`IntegrationFailure`.
    """

    method = "bounded_laplace_is"

    def __init__(
        self,
        *,
        n_residual_draws: int = 256,
        residual_seed: int = 0,
        proposal_std_scale: float = 1.0,
        rejection_chunk_size: int = 4096,
        max_candidate_multiplier: float = 200.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.n_residual_draws = int(n_residual_draws)
        if self.n_residual_draws <= 0:
            raise ValueError("n_residual_draws must be positive")
        self.residual_seed = int(residual_seed)
        if not 0 <= self.residual_seed <= (2**32 - 3):
            raise ValueError("residual_seed must be in [0, 2**32 - 3]")
        self.proposal_std_scale = float(proposal_std_scale)
        if (
            not np.isfinite(self.proposal_std_scale)
            or self.proposal_std_scale <= 0.0
        ):
            raise ValueError("proposal_std_scale must be finite and positive")
        self.rejection_chunk_size = int(rejection_chunk_size)
        if self.rejection_chunk_size <= 0:
            raise ValueError("rejection_chunk_size must be positive")
        self.max_candidate_multiplier = float(max_candidate_multiplier)
        if (
            not np.isfinite(self.max_candidate_multiplier)
            or self.max_candidate_multiplier < 1.0
        ):
            raise ValueError("max_candidate_multiplier must be at least one")

    def _proposal_probability(
        self,
        problem: FastProblem,
        core: _QuadraticCore,
        proposal: GaussianProposal,
    ) -> GaussianBoxProbability:
        if self.proposal_std_scale == 1.0:
            return core.domain_probability
        return self._domain_probability(
            problem=problem,
            mean=proposal.mean,
            streams=core.streams,
            cache_name="is_proposal_box_standard_normals",
            key=core.streams.proposal_probability_key,
            precision_cholesky=(
                core.precision_cholesky / self.proposal_std_scale
            ),
        )

    def _sample(
        self,
        problem: FastProblem,
        core: _QuadraticCore,
        proposal: GaussianProposal,
    ):
        if problem.bounds is None:
            standard_normals = _fixed_standard_normals(
                core.streams.metadata,
                "is_standard_normals",
                draws=self.n_residual_draws,
                dim=problem.dim,
                key=core.streams.sampling_key,
                enabled=self.use_common_randoms,
            )
            if standard_normals is None:
                samples, _ = proposal.sample(
                    core.streams.sampling_key, self.n_residual_draws
                )
            else:
                samples = proposal.standard_to_physical(standard_normals)
            return samples, self.n_residual_draws

        samples, n_candidates = _rejection_sample_truncated(
            proposal,
            problem.bounds,
            self.n_residual_draws,
            core.streams.sampling_key,
            chunk_size=self.rejection_chunk_size,
            max_candidate_multiplier=self.max_candidate_multiplier,
        )
        if samples is None:
            raise IntegrationFailure(
                "The truncated Gaussian proposal could not supply the "
                "requested importance samples within its candidate budget",
                reason="truncated_proposal_budget_exhausted",
                diagnostics={
                    "n_residual_draws": self.n_residual_draws,
                    "residual_candidates": n_candidates,
                    "max_candidate_multiplier": self.max_candidate_multiplier,
                },
            )
        return samples, n_candidates

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        core = self._quadratic_core(
            problem, state, sampling_seed=self.residual_seed
        )
        proposal_covariance = (
            jnp.asarray(core.fit.covariance) * self.proposal_std_scale**2
        )
        try:
            proposal = GaussianProposal(
                core.shifted_mean,
                proposal_covariance,
                precision_cholesky=(
                    core.precision_cholesky / self.proposal_std_scale
                ),
            )
        except ValueError as error:
            raise IntegrationFailure(
                f"Could not construct the Gaussian IS proposal: {error}",
                reason="invalid_proposal_covariance",
            ) from error

        t_is0 = time.perf_counter()
        proposal_probability = self._proposal_probability(
            problem, core, proposal
        )
        t_proposal_probability = time.perf_counter()
        samples, n_candidates = self._sample(problem, core, proposal)
        logp = problem.evaluate_batch(samples)
        expected_shape = (self.n_residual_draws,)
        if logp.shape != expected_shape:
            raise IntegrationFailure(
                "Batch target returned an incompatible shape: "
                f"{logp.shape}, expected {expected_shape}",
                reason="invalid_target_shape",
            )
        logq = proposal.log_prob(samples)
        if logq.shape != expected_shape:
            raise IntegrationFailure(
                "Gaussian proposal returned an incompatible density shape: "
                f"{logq.shape}, expected {expected_shape}",
                reason="invalid_proposal_shape",
            )

        bad_target = jnp.isnan(logp) | jnp.isposinf(logp)
        bad_proposal = ~jnp.isfinite(logq)
        if bool(jnp.any(bad_target)) or bool(jnp.any(bad_proposal)):
            diagnostics = {
                "n_bad_target_density": int(jnp.sum(bad_target)),
                "n_bad_proposal_density": int(jnp.sum(bad_proposal)),
            }
            reason = (
                "nonfinite_target_density"
                if bool(jnp.any(bad_target))
                else "nonfinite_proposal_density"
            )
            raise IntegrationFailure(
                "Non-finite target or proposal density in Laplace importance "
                "sampling",
                reason=reason,
                diagnostics=diagnostics,
            )

        log_weights = jnp.where(
            jnp.isneginf(logp),
            -jnp.inf,
            logp - logq,
        )
        statistics = _importance_statistics(log_weights)
        if statistics is None:
            raise IntegrationFailure(
                "Laplace importance sampling produced no finite weights",
                reason="no_finite_importance_weights",
                diagnostics={"n_residual_draws": self.n_residual_draws},
            )

        logz = proposal_probability.log_probability + statistics.log_mean
        logz_err = float(
            math.sqrt(
                statistics.log_mean_error**2
                + proposal_probability.log_probability_error**2
            )
        )
        t_is1 = time.perf_counter()
        diagnostics = self._core_diagnostics(core)
        diagnostics.update(
            {
                "bounded_laplace_is_logz": logz,
                "residual_correction_applied": True,
                "residual_correction_reason": "ok",
                "residual_log_mean": logz - core.logz,
                "is_log_mean_weight": statistics.log_mean,
                "residual_logz_err": statistics.log_mean_error,
                "n_residual_draws": self.n_residual_draws,
                "n_residual_finite_weights": statistics.n_finite,
                "n_finite_weights": statistics.n_finite,
                "residual_candidates": n_candidates,
                "residual_ess": statistics.ess,
                "ess": statistics.ess,
                "ess_fraction": statistics.ess / self.n_residual_draws,
                "n_true_target_evaluations": self.n_residual_draws,
                "proposal_std_scale": self.proposal_std_scale,
                "proposal_covariance_multiplier": (self.proposal_std_scale**2),
                "proposal_log_box_probability": (
                    proposal_probability.log_probability
                ),
                "proposal_box_probability": proposal_probability.probability,
                "proposal_log_box_probability_error": (
                    proposal_probability.log_probability_error
                ),
                "proposal_box_probability_draws": (
                    proposal_probability.n_draws
                ),
                "proposal_box_probability_inside": (
                    proposal_probability.n_inside
                ),
                "proposal_box_probability_diagnostics": dict(
                    proposal_probability.diagnostics
                ),
                "proposal_box_probability_seconds": (
                    t_proposal_probability - t_is0
                ),
                "residual_seconds": t_is1 - t_proposal_probability,
                "combined_logz_error": logz_err,
                "uncertainty_independent_streams": True,
            }
        )
        diagnostics.update(log_weight_summary(log_weights))
        return MarginalResult(
            logz=logz,
            logz_err=logz_err,
            method=self.method,
            diagnostics=diagnostics,
            state=self._state_from_core(core),
            mode=core.mode,
            covariance=core.fit.covariance,
            proposal_covariance=proposal.covariance,
            samples=samples,
            log_weights=log_weights,
        )
