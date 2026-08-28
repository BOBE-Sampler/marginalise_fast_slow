"""Laplace fast-space integration and its importance-sampling correction."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve
from jax.scipy.special import logsumexp

from marg_fast_slow.gaussian_box import estimate_gaussian_box_probability
from marg_fast_slow.optimization import fit_laplace
from marg_fast_slow.types import (
    FastProblem,
    IntegrationFailure,
    IntegratorState,
    MarginalResult,
)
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


@dataclass(slots=True)
class QuadraticProposal:
    """Local quadratic target and its completing-square Gaussian."""

    reference: object
    logp_reference: float
    gradient: object
    precision: object
    covariance: object
    shifted_mean: object
    log_unbounded_normalizer: float

    def log_quadratic(self, points):
        points = jnp.atleast_2d(jnp.asarray(points, dtype=jnp.float64))
        delta = points - jnp.asarray(self.reference, dtype=jnp.float64)
        gradient = jnp.asarray(self.gradient, dtype=jnp.float64)
        precision = jnp.asarray(self.precision, dtype=jnp.float64)
        linear = delta @ gradient
        quadratic = jnp.einsum("ni,ij,nj->n", delta, precision, delta)
        return jnp.float64(self.logp_reference) + linear - 0.5 * quadratic


def _fixed_box_normals(
    metadata, *, draws: int, dim: int, seed: int, enabled: bool
):
    """Return a cached fixed standard-normal panel for common-random reuse.

    Reusing one panel across neighbouring slow points makes the box-probability
    correction deterministic and smoother as a function of the slow parameters.
    The panel is stored in ``metadata`` under ``"box_standard_normals"`` and
    regenerated only when its shape changes.
    """

    if not enabled:
        return None
    shape = (int(draws), int(dim))
    panel = metadata.get("box_standard_normals")
    if panel is not None and tuple(jnp.shape(panel)) == shape:
        return panel
    panel = jax.random.normal(
        jax.random.PRNGKey(seed), shape, dtype=jnp.float64
    )
    metadata["box_standard_normals"] = panel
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
    """Rejection-sample ``n_draws`` points from a box-truncated Gaussian.

    Returns ``(samples, n_candidates)``; ``samples`` is ``None`` when the
    proposal-only candidate budget is exhausted before enough in-box draws are
    accepted.  No true-target evaluations happen here.
    """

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
class BoxProbabilityEstimate:
    """Replicated Monte Carlo estimate of a Gaussian box probability."""

    log_probability: float
    log_probability_err: float
    replicate_log_probabilities: np.ndarray
    n_candidates: int
    n_inside: int


class LaplaceIntegrator(FastIntegrator):
    """MAP plus Hessian Gaussian approximation."""

    method = "laplace"

    def __init__(
        self,
        *,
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

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        self._require_x64()
        fit = self._fit(problem, state)
        return self._result_from_fit(problem, fit, state)

    def _fit(
        self,
        problem: FastProblem,
        state: IntegratorState | None,
    ):
        initial = (
            state.mode if state is not None and state.mode is not None else None
        )
        return fit_laplace(
            problem,
            initial=initial,
            maxiter=self.maxiter,
            maxcor=self.maxcor,
            hessian_floor=self.hessian_floor,
            hessian_relative_floor=self.hessian_relative_floor,
            max_proposal_condition=self.max_proposal_condition,
            covariance_diagonal_shrinkage=self.covariance_diagonal_shrinkage,
            ftol=self.ftol,
            gtol=self.gtol,
            coordinate_scale=self.coordinate_scale,
            curvature_floor=self.curvature_floor,
            warm_restart_pgtol=self.warm_restart_pgtol,
        )

    def _result_from_fit(
        self,
        problem: FastProblem,
        fit,
        state: IntegratorState | None,
    ) -> MarginalResult:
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

    @staticmethod
    def _require_x64() -> None:
        if not bool(jax.config.jax_enable_x64):
            raise IntegrationFailure(
                "Laplace integration requires JAX 64-bit arithmetic, but x64 "
                "was disabled after marg_fast_slow initialized it.",
                reason="jax_x64_disabled",
            )


@dataclass(slots=True)
class _BoundedLaplaceCore:
    """Shared bounded-Laplace quantities reused by the residual-IS variant."""

    fit: object
    mode: object
    gradient: object
    precision: object
    chol_precision: object
    shifted_mean: object
    quadratic_shift: float
    logdet_precision: float
    laplace_logz: float
    logz_bounded: float
    box: object
    box_key: object
    metadata: dict
    symmetry_mismatch: float
    raw_hessian_indefinite: bool
    shifted_outside: bool
    seconds_fit: float
    seconds_box: float

    def log_quadratic(self, points):
        """Local quadratic ``l_Q(f)`` using the same regularised precision."""

        points = jnp.atleast_2d(jnp.asarray(points, dtype=jnp.float64))
        delta = points - jnp.asarray(self.mode, dtype=jnp.float64)
        gradient = jnp.asarray(self.gradient, dtype=jnp.float64)
        precision = jnp.asarray(self.precision, dtype=jnp.float64)
        linear = delta @ gradient
        quadratic = jnp.einsum("ni,ij,nj->n", delta, precision, delta)
        return jnp.float64(self.fit.logp) + linear - 0.5 * quadratic


class BoundedLaplaceIntegrator(LaplaceIntegrator):
    """Gradient-aware bounded Laplace approximation.

    This is the Stage 3 integrator.  It augments ordinary Laplace with both the
    nonzero constrained-gradient shift and the Gaussian prior-box probability,
    evaluated at the *shifted* mean.  For a log target that is quadratic inside
    the box the result is exact.

    Let ``l_star`` be the log density at the constrained mode, ``g`` the physical
    gradient there, and ``H`` a positive-definite local curvature (the
    regularised proposal precision from :func:`fit_laplace`, with
    ``Sigma = H^{-1}``).  Then

        Delta        = H^{-1} g            (solved via a Cholesky factor)
        mu_Q         = mode + Delta
        logz         = l_star
                       + 1/2 g^T H^{-1} g          (gradient quadratic shift)
                       + d/2 log(2 pi)
                       - 1/2 log det H
                       + log Pr_{N(mu_Q, Sigma)}(X in box).

    Equivalently ``logz = laplace_logz + gradient_quadratic_shift + log P_B``,
    where ``P_B`` is centred at the shifted mean rather than the mode.

    Coordinate system: ``mode``, ``gradient``, ``H`` and ``bounds`` are all in
    physical coordinates (``fit_laplace`` returns them so), and the box
    probability is computed in the same coordinates, so no Jacobian is needed.

    The regularised precision is used consistently for the mean shift, the
    determinant, and the box-probability sampling.  When the raw Hessian was
    indefinite this is a local approximation, not the exact integral of the raw
    Taylor expansion; the ``raw_hessian_indefinite`` diagnostic records that.

    ``logz_err`` reports only the Monte Carlo error of the box probability, not
    the approximation error between the true conditional and the local
    quadratic.
    """

    method = "bounded_laplace"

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
        super().__init__(
            maxiter=maxiter,
            maxcor=maxcor,
            hessian_floor=hessian_floor,
            hessian_relative_floor=hessian_relative_floor,
            max_proposal_condition=max_proposal_condition,
            covariance_diagonal_shrinkage=covariance_diagonal_shrinkage,
            ftol=ftol,
            gtol=gtol,
            coordinate_scale=coordinate_scale,
            curvature_floor=curvature_floor,
            warm_restart_pgtol=warm_restart_pgtol,
        )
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

    def _bounded_core(
        self,
        problem: FastProblem,
        state: IntegratorState | None,
    ) -> _BoundedLaplaceCore:
        """Compute the shared bounded-Laplace quantities (Stage 3 core)."""

        t0 = time.perf_counter()
        fit = self._fit(problem, state)
        t_fit = time.perf_counter()

        mode = jnp.asarray(fit.mode, dtype=jnp.float64)
        gradient = jnp.asarray(fit.gradient, dtype=jnp.float64)
        # ``H`` is the regularised, positive-definite proposal precision; its
        # exact inverse is ``fit.covariance``.  Use this single matrix for the
        # mean shift, the determinant, and the box-probability sampling.
        raw_precision = jnp.asarray(fit.precision, dtype=jnp.float64)
        symmetry_mismatch = float(
            jnp.max(jnp.abs(raw_precision - raw_precision.T))
        )
        H = 0.5 * (raw_precision + raw_precision.T)

        chol_h = jnp.linalg.cholesky(H)
        if not bool(jnp.all(jnp.isfinite(chol_h))):
            raise IntegrationFailure(
                "Bounded Laplace could not factor the proposal curvature; the "
                "regularised precision is not positive definite",
                reason="indefinite_proposal_curvature",
                diagnostics={
                    "hessian_raw_min_eigenvalue": fit.diagnostics.get(
                        "hessian_raw_min_eigenvalue"
                    ),
                },
            )

        delta = cho_solve((chol_h, True), gradient)
        shifted_mean = mode + delta
        quadratic_shift = float(0.5 * jnp.dot(gradient, delta))
        logdet_h = float(2.0 * jnp.sum(jnp.log(jnp.diag(chol_h))))

        metadata = dict(state.metadata) if state is not None else {}
        standard_normals = _fixed_box_normals(
            metadata,
            draws=self.box_probability_draws,
            dim=problem.dim,
            seed=self.seed,
            enabled=self.use_common_randoms,
        )
        box_key = (
            state.random_key
            if state is not None and state.random_key is not None
            else jax.random.PRNGKey(self.seed)
        )
        box = estimate_gaussian_box_probability(
            mean=shifted_mean,
            precision_cholesky=chol_h,
            bounds=problem.bounds,
            key=box_key,
            n_draws=self.box_probability_draws,
            standard_normals=standard_normals,
            batch_size=self.box_batch_size,
            n_replicates=self.box_probability_replicates,
            max_draws=self.box_max_draws,
        )
        t_box = time.perf_counter()

        if not box.success:
            raise IntegrationFailure(
                "Gaussian box-probability estimate found no mass inside the "
                "fast prior box after exhausting its proposal budget",
                reason="zero_box_probability_estimate",
                diagnostics=dict(box.diagnostics),
            )

        laplace_logz = float(
            fit.logp
            + 0.5 * problem.dim * math.log(2.0 * math.pi)
            + 0.5 * slogdet_positive(fit.covariance)
        )
        logz_bounded = float(
            fit.logp
            + quadratic_shift
            + 0.5 * problem.dim * math.log(2.0 * math.pi)
            - 0.5 * logdet_h
            + box.log_probability
        )

        raw_min_eig = fit.diagnostics.get("hessian_raw_min_eigenvalue")
        raw_hessian_indefinite = bool(
            raw_min_eig is not None
            and np.isfinite(raw_min_eig)
            and raw_min_eig <= 0.0
        )
        shifted_outside = bool(
            not jnp.all(in_bounds(shifted_mean, problem.bounds))
        )
        return _BoundedLaplaceCore(
            fit=fit,
            mode=mode,
            gradient=gradient,
            precision=H,
            chol_precision=chol_h,
            shifted_mean=shifted_mean,
            quadratic_shift=quadratic_shift,
            logdet_precision=logdet_h,
            laplace_logz=laplace_logz,
            logz_bounded=logz_bounded,
            box=box,
            box_key=box_key,
            metadata=metadata,
            symmetry_mismatch=symmetry_mismatch,
            raw_hessian_indefinite=raw_hessian_indefinite,
            shifted_outside=shifted_outside,
            seconds_fit=t_fit - t0,
            seconds_box=t_box - t_fit,
        )

    def _core_diagnostics(self, core: _BoundedLaplaceCore) -> dict:
        diagnostics = dict(core.fit.diagnostics)
        diagnostics.update(
            {
                "nfev": core.fit.nfev,
                "laplace_logz": core.laplace_logz,
                "bounded_laplace_logz": core.logz_bounded,
                "gradient_quadratic_shift": core.quadratic_shift,
                "log_box_probability": core.box.log_probability,
                "box_probability": core.box.probability,
                "log_box_probability_error": core.box.log_probability_error,
                "box_probability_method": core.box.method,
                "box_probability_draws": core.box.n_draws,
                "box_probability_inside": core.box.n_inside,
                "box_probability_diagnostics": dict(core.box.diagnostics),
                "precision_logdet": core.logdet_precision,
                "precision_symmetry_mismatch": core.symmetry_mismatch,
                "shifted_mean_outside_box": core.shifted_outside,
                "raw_hessian_indefinite": core.raw_hessian_indefinite,
                "fallback_used": False,
                "optimization_and_derivatives_seconds": core.seconds_fit,
                "box_probability_seconds": core.seconds_box,
            }
        )
        return diagnostics

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        self._require_x64()
        if problem.bounds is None:
            raise ValueError("BoundedLaplaceIntegrator requires finite bounds")

        core = self._bounded_core(problem, state)
        next_state = IntegratorState(
            mode=core.mode,
            covariance=jnp.asarray(core.fit.covariance, dtype=jnp.float64),
            random_key=core.box_key,
            draws=None,
            metadata=core.metadata,
        )
        diagnostics = self._core_diagnostics(core)
        diagnostics.update(
            {
                "error_type": "box_probability_monte_carlo_only",
                "approximation_error_estimated": False,
            }
        )
        return MarginalResult(
            logz=core.logz_bounded,
            logz_err=core.box.log_probability_error,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            mode=core.mode,
            covariance=jnp.asarray(core.fit.covariance, dtype=jnp.float64),
        )


class BoundedLaplaceISIntegrator(BoundedLaplaceIntegrator):
    """Bounded Laplace with a small residual importance-sampling correction.

    This is the Stage 5 integrator.  It takes the exact bounded-quadratic
    proposal from :class:`BoundedLaplaceIntegrator` -- the truncated Gaussian
    ``q_B(f) ~ exp(l_Q(f)) 1[f in B]`` whose normalising constant is the
    bounded-Laplace value ``Z_Q`` -- and corrects it with a small number of
    fresh draws:

        Z = Z_Q * E_{q_B}[ exp(l(f) - l_Q(f)) ],
        log Z = log Z_bounded + logmeanexp_i( l(f_i) - l_Q(f_i) ),  f_i ~ q_B.

    Because the proposal already carries the boundary and constrained-gradient
    geometry, the residual weights ``l - l_Q`` are far more stable than the
    unbounded Gaussian weights, so a handful of draws (128-512) suffices.  For a
    Gaussian conditional ``l == l_Q`` and the correction is exactly zero, so this
    reduces to bounded Laplace.

    Unlike the box-only methods this *does* evaluate the true target, but only on
    the ``n_residual_draws`` accepted samples (the rejected proposal draws cost
    no target evaluations).  If the truncated proposal cannot supply enough in-box
    draws, the integrator falls back to the plain bounded-Laplace value and flags
    ``residual_correction_applied=False`` rather than drawing a huge unbounded
    batch.
    """

    method = "bounded_laplace_is"

    def __init__(
        self,
        *,
        n_residual_draws: int = 256,
        residual_seed: int = 0,
        rejection_chunk_size: int = 4096,
        max_candidate_multiplier: float = 200.0,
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
        super().__init__(
            box_probability_draws=box_probability_draws,
            box_probability_replicates=box_probability_replicates,
            box_batch_size=box_batch_size,
            box_max_draws=box_max_draws,
            seed=seed,
            use_common_randoms=use_common_randoms,
            maxiter=maxiter,
            maxcor=maxcor,
            hessian_floor=hessian_floor,
            hessian_relative_floor=hessian_relative_floor,
            max_proposal_condition=max_proposal_condition,
            covariance_diagonal_shrinkage=covariance_diagonal_shrinkage,
            ftol=ftol,
            gtol=gtol,
            coordinate_scale=coordinate_scale,
            curvature_floor=curvature_floor,
            warm_restart_pgtol=warm_restart_pgtol,
        )
        self.n_residual_draws = int(n_residual_draws)
        if self.n_residual_draws <= 0:
            raise ValueError("n_residual_draws must be positive")
        self.residual_seed = int(residual_seed)
        self.rejection_chunk_size = int(rejection_chunk_size)
        if self.rejection_chunk_size <= 0:
            raise ValueError("rejection_chunk_size must be positive")
        self.max_candidate_multiplier = float(max_candidate_multiplier)
        if (
            not np.isfinite(self.max_candidate_multiplier)
            or self.max_candidate_multiplier < 1.0
        ):
            raise ValueError("max_candidate_multiplier must be at least one")

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        self._require_x64()
        if problem.bounds is None:
            raise ValueError(
                "BoundedLaplaceISIntegrator requires finite bounds"
            )

        core = self._bounded_core(problem, state)
        diagnostics = self._core_diagnostics(core)

        residual_key = jax.random.fold_in(core.box_key, self.residual_seed + 1)
        proposal = GaussianProposal(
            core.shifted_mean,
            jnp.asarray(core.fit.covariance, dtype=jnp.float64),
        )
        t_res0 = time.perf_counter()
        samples, n_candidates = _rejection_sample_truncated(
            proposal,
            problem.bounds,
            self.n_residual_draws,
            residual_key,
            chunk_size=self.rejection_chunk_size,
            max_candidate_multiplier=self.max_candidate_multiplier,
        )

        applied = samples is not None
        logz = core.logz_bounded
        logz_err = core.box.log_probability_error
        residual_log_mean = 0.0
        residual_err = 0.0
        n_finite = 0
        ess = float("nan")
        residual_reason = "ok"
        # Per-sample importance log-weights of the truncated-Gaussian draws with
        # respect to the true conditional (logp_true - log_quadratic). These make
        # the integrator usable as a resampling conditional integrator, which
        # needs both samples and their log_weights. None when the truncated
        # proposal could not be filled (samples is None).
        residual_log_weights = None

        if applied:
            logp_true = jnp.asarray(
                problem.evaluate_batch(samples), dtype=jnp.float64
            )
            if logp_true.shape != (self.n_residual_draws,):
                raise IntegrationFailure(
                    "Batch target returned an incompatible shape: "
                    f"{logp_true.shape}, expected {(self.n_residual_draws,)}",
                    reason="invalid_target_shape",
                )
            bad_target = jnp.isnan(logp_true) | jnp.isposinf(logp_true)
            log_quadratic = core.log_quadratic(samples)
            residual_log_weights = jnp.where(
                bad_target | jnp.isneginf(logp_true),
                -jnp.inf,
                logp_true - log_quadratic,
            )
            finite = jnp.isfinite(residual_log_weights)
            n_finite = int(jnp.sum(finite))
            if n_finite == 0:
                applied = False
                residual_reason = "no_finite_residual_weights"
            else:
                max_w = jnp.max(
                    jnp.where(finite, residual_log_weights, -jnp.inf)
                )
                shifted = jnp.where(
                    finite,
                    jnp.exp(residual_log_weights - max_w),
                    0.0,
                )
                mean_shifted = jnp.mean(shifted, dtype=jnp.float64)
                residual_log_mean = float(max_w + jnp.log(mean_shifted))
                residual_err = float(
                    jnp.std(shifted, ddof=1)
                    / jnp.sqrt(jnp.float64(self.n_residual_draws))
                    / mean_shifted
                    if self.n_residual_draws > 1
                    else 0.0
                )
                ess = float(effective_sample_size(residual_log_weights))
                logz = core.logz_bounded + residual_log_mean
                logz_err = float(
                    math.sqrt(
                        residual_err**2 + core.box.log_probability_error**2
                    )
                )
        else:
            residual_reason = "truncated_proposal_budget_exhausted"

        t_res1 = time.perf_counter()

        next_state = IntegratorState(
            mode=core.mode,
            covariance=jnp.asarray(core.fit.covariance, dtype=jnp.float64),
            random_key=core.box_key,
            draws=samples,
            metadata=core.metadata,
        )
        diagnostics.update(
            {
                "bounded_laplace_is_logz": logz,
                "residual_correction_applied": applied,
                "residual_correction_reason": residual_reason,
                "residual_log_mean": residual_log_mean,
                "residual_logz_err": residual_err,
                "n_residual_draws": self.n_residual_draws,
                "n_residual_finite_weights": n_finite,
                "residual_candidates": n_candidates,
                "residual_ess": ess,
                "n_true_target_evaluations": (
                    self.n_residual_draws if applied else 0
                ),
                "residual_seconds": t_res1 - t_res0,
                "error_type": (
                    "box_and_residual_monte_carlo"
                    if applied
                    else "box_probability_monte_carlo_only"
                ),
                # With the residual correction applied, logz_err now includes an
                # estimate of the model-approximation error (via the true-target
                # weights), unlike the box-only methods.
                "approximation_error_estimated": bool(applied),
            }
        )
        return MarginalResult(
            logz=logz,
            logz_err=logz_err,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            mode=core.mode,
            covariance=jnp.asarray(core.fit.covariance, dtype=jnp.float64),
            samples=samples,
            log_weights=residual_log_weights,
        )


class LaplaceISIntegrator(LaplaceIntegrator):
    """Laplace proposal with an importance-sampling correction."""

    method = "laplace_is"

    def __init__(
        self,
        *,
        n_draws: int = 4096,
        seed: int = 0,
        proposal_std_scale: float = 1.0,
        proposal_method: str = "bounded_quadratic",
        use_common_randoms: bool = True,
        box_probability_draws: int = 131_072,
        box_probability_replicates: int = 4,
        rejection_chunk_size: int = 4096,
        max_candidate_multiplier: float = 200.0,
        min_box_probability: float = 1.0e-3,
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
        super().__init__(
            maxiter=maxiter,
            maxcor=maxcor,
            hessian_floor=hessian_floor,
            hessian_relative_floor=hessian_relative_floor,
            max_proposal_condition=max_proposal_condition,
            covariance_diagonal_shrinkage=covariance_diagonal_shrinkage,
            ftol=ftol,
            gtol=gtol,
            coordinate_scale=coordinate_scale,
            curvature_floor=curvature_floor,
            warm_restart_pgtol=warm_restart_pgtol,
        )
        self.n_draws = int(n_draws)
        if self.n_draws <= 0:
            raise ValueError("n_draws must be positive")
        self.seed = int(seed)
        self.proposal_std_scale = float(proposal_std_scale)
        if (
            not np.isfinite(self.proposal_std_scale)
            or self.proposal_std_scale <= 0.0
        ):
            raise ValueError("proposal_std_scale must be finite and positive")
        if proposal_method not in {"unbounded", "bounded_quadratic"}:
            raise ValueError(
                "proposal_method must be 'unbounded' or 'bounded_quadratic'"
            )
        self.proposal_method = proposal_method
        self.use_common_randoms = bool(use_common_randoms)
        self.box_probability_draws = int(box_probability_draws)
        self.box_probability_replicates = int(box_probability_replicates)
        self.rejection_chunk_size = int(rejection_chunk_size)
        self.max_candidate_multiplier = float(max_candidate_multiplier)
        self.min_box_probability = float(min_box_probability)
        if self.box_probability_draws <= 0:
            raise ValueError("box_probability_draws must be positive")
        if self.box_probability_replicates <= 0:
            raise ValueError("box_probability_replicates must be positive")
        if self.box_probability_draws % self.box_probability_replicates:
            raise ValueError(
                "box_probability_draws must be divisible by "
                "box_probability_replicates"
            )
        if self.rejection_chunk_size <= 0:
            raise ValueError("rejection_chunk_size must be positive")
        if (
            not np.isfinite(self.max_candidate_multiplier)
            or self.max_candidate_multiplier < 1.0
        ):
            raise ValueError("max_candidate_multiplier must be at least one")
        if not 0.0 < self.min_box_probability < 1.0:
            raise ValueError("min_box_probability must lie in (0, 1)")

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        if self.proposal_method == "bounded_quadratic":
            return self._integrate_bounded_quadratic(problem, state)
        return self._integrate_unbounded(problem, state)

    def _integrate_unbounded(
        self,
        problem: FastProblem,
        state: IntegratorState | None,
    ) -> MarginalResult:
        laplace_result = super().integrate(problem, state=state)
        mode = jnp.asarray(laplace_result.mode, dtype=jnp.float64)
        covariance = (
            jnp.asarray(laplace_result.covariance, dtype=jnp.float64)
            * self.proposal_std_scale**2
        )
        proposal = GaussianProposal(mode, covariance)

        metadata = dict(state.metadata) if state is not None else {}
        key = (
            state.random_key
            if state is not None and state.random_key is not None
            else jax.random.PRNGKey(self.seed)
        )
        standard_normals = (
            metadata.get("standard_normals")
            if self.use_common_randoms
            else None
        )
        if standard_normals is None or jnp.shape(standard_normals) != (
            self.n_draws,
            problem.dim,
        ):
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
        # Evaluate a padded power-of-two batch of valid samples. The old path
        # sent every distinct in-box count to JAX, causing repeated JIT
        # compilations; this bounds the cache to a small set of stable shapes
        # without paying for every out-of-box proposal in an expensive target.
        inside_indices = np.flatnonzero(np.asarray(inside, dtype=bool))
        n_inside = len(inside_indices)
        target_batch_size = 0
        logp = jnp.full(self.n_draws, -jnp.inf, dtype=jnp.float64)
        if n_inside:
            target_batch_size = 1 << (n_inside - 1).bit_length()
            evaluation_samples = (
                jnp.broadcast_to(
                    mode,
                    (target_batch_size, problem.dim),
                )
                .at[:n_inside]
                .set(samples[inside_indices])
            )
            evaluated_logp = jnp.asarray(
                problem.evaluate_batch(evaluation_samples),
                dtype=jnp.float64,
            )
            if evaluated_logp.shape != (target_batch_size,):
                raise IntegrationFailure(
                    "Batch target returned an incompatible shape: "
                    f"{evaluated_logp.shape}, expected {(target_batch_size,)}",
                    reason="invalid_target_shape",
                )
            logp = logp.at[inside_indices].set(evaluated_logp[:n_inside])
        logq = jnp.asarray(proposal.log_prob(samples), dtype=jnp.float64)
        bad_target = inside & (jnp.isnan(logp) | jnp.isposinf(logp))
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
        finite = jnp.isfinite(log_weights)
        if not bool(jnp.any(finite)):
            raise IntegrationFailure(
                "Laplace importance sampling produced no finite weights",
                reason="no_finite_importance_weights",
                diagnostics={
                    "n_draws": self.n_draws,
                    "in_box_fraction": float(jnp.mean(inside)),
                },
            )
        max_log_weight = jnp.max(jnp.where(finite, log_weights, -jnp.inf))
        shifted = jnp.where(
            finite,
            jnp.exp(log_weights - max_log_weight),
            0.0,
        )
        mean_shifted = jnp.mean(shifted, dtype=jnp.float64)
        logz = float(max_log_weight + jnp.log(mean_shifted))
        se_shifted = (
            jnp.std(shifted, ddof=1) / jnp.sqrt(jnp.float64(len(shifted)))
            if len(shifted) > 1
            else jnp.float64(0.0)
        )
        logz_err = float(se_shifted / mean_shifted)

        ess = effective_sample_size(log_weights)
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
                "in_box_fraction": (
                    in_box_fraction(samples, problem.bounds)
                    if problem.bounds is not None
                    else 1.0
                ),
                "proposal_cholesky_jitter": jitter,
                "proposal_covariance_multiplier": self.proposal_std_scale**2,
                "proposal_std_scale": self.proposal_std_scale,
                "proposal_method": self.proposal_method,
                "target_batch_size": target_batch_size,
                "target_batch_padded": target_batch_size - n_inside,
                "logsumexp_weights": float(logsumexp(log_weights)),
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

    def _quadratic_proposal(self, fit) -> QuadraticProposal:
        covariance = (
            jnp.asarray(fit.covariance, dtype=jnp.float64)
            * self.proposal_std_scale**2
        )
        precision = (
            jnp.asarray(fit.precision, dtype=jnp.float64)
            / self.proposal_std_scale**2
        )
        gradient = jnp.asarray(fit.gradient, dtype=jnp.float64)
        reference = jnp.asarray(fit.mode, dtype=jnp.float64)
        shifted_mean = reference + covariance @ gradient
        gradient_shift = 0.5 * gradient @ covariance @ gradient
        log_unbounded_normalizer = float(
            jnp.float64(fit.logp)
            + gradient_shift
            + 0.5 * len(reference) * jnp.log(2.0 * jnp.pi)
            + 0.5 * slogdet_positive(covariance)
        )
        arrays = (covariance, precision, gradient, reference, shifted_mean)
        if not all(bool(jnp.all(jnp.isfinite(array))) for array in arrays):
            raise IntegrationFailure(
                "Bounded quadratic proposal contains non-finite values",
                reason="invalid_bounded_quadratic_proposal",
            )
        return QuadraticProposal(
            reference=reference,
            logp_reference=float(fit.logp),
            gradient=gradient,
            precision=precision,
            covariance=covariance,
            shifted_mean=shifted_mean,
            log_unbounded_normalizer=log_unbounded_normalizer,
        )

    def _integration_keys(self, state: IntegratorState | None):
        key = (
            state.random_key
            if state is not None and state.random_key is not None
            else jax.random.PRNGKey(self.seed)
        )
        if self.use_common_randoms:
            integration_key = key
            next_key = key
        else:
            next_key, integration_key = jax.random.split(key)
        probability_key, residual_key = jax.random.split(integration_key)
        return probability_key, residual_key, next_key

    def _estimate_box_probability(
        self,
        proposal: GaussianProposal,
        bounds,
        key,
    ) -> BoxProbabilityEstimate:
        per_replicate = (
            self.box_probability_draws // self.box_probability_replicates
        )
        standard_normals = jax.random.normal(
            key,
            (
                self.box_probability_replicates,
                per_replicate,
                len(proposal.mean),
            ),
            dtype=jnp.float64,
        )
        candidates = proposal.standard_to_physical(
            standard_normals.reshape((-1, len(proposal.mean)))
        )
        inside = np.asarray(in_bounds(candidates, bounds), dtype=bool).reshape(
            self.box_probability_replicates,
            per_replicate,
        )
        replicate_probabilities = np.mean(inside, axis=1, dtype=np.float64)
        probability = float(np.mean(replicate_probabilities))
        n_inside = int(np.sum(inside))
        if probability <= 0.0:
            raise IntegrationFailure(
                "Gaussian box-probability panel contained no valid samples",
                reason="zero_box_probability_estimate",
                diagnostics={
                    "box_probability_draws": self.box_probability_draws,
                    "box_probability_replicates": (
                        self.box_probability_replicates
                    ),
                },
            )
        if self.box_probability_replicates > 1:
            probability_error = float(
                np.std(replicate_probabilities, ddof=1)
                / np.sqrt(self.box_probability_replicates)
            )
        else:
            probability_error = float(
                np.sqrt(probability * (1.0 - probability) / per_replicate)
            )
        replicate_logs = np.full(
            self.box_probability_replicates,
            -np.inf,
            dtype=np.float64,
        )
        positive = replicate_probabilities > 0.0
        replicate_logs[positive] = np.log(replicate_probabilities[positive])
        return BoxProbabilityEstimate(
            log_probability=float(np.log(probability)),
            log_probability_err=probability_error / probability,
            replicate_log_probabilities=replicate_logs,
            n_candidates=self.box_probability_draws,
            n_inside=n_inside,
        )

    def _sample_truncated_gaussian(
        self,
        proposal: GaussianProposal,
        bounds,
        key,
    ) -> tuple[jax.Array, int]:
        max_candidates = int(
            math.ceil(self.max_candidate_multiplier * self.n_draws)
        )
        accepted = []
        n_accepted = 0
        n_candidates = 0
        chunk_index = 0
        while n_accepted < self.n_draws and n_candidates < max_candidates:
            chunk_size = min(
                self.rejection_chunk_size,
                max_candidates - n_candidates,
            )
            chunk_key = jax.random.fold_in(key, chunk_index)
            candidates, _ = proposal.sample(chunk_key, chunk_size)
            inside_indices = np.flatnonzero(
                np.asarray(in_bounds(candidates, bounds), dtype=bool)
            )
            remaining = self.n_draws - n_accepted
            if len(inside_indices):
                selected = inside_indices[:remaining]
                accepted.append(candidates[selected])
                n_accepted += len(selected)
            n_candidates += chunk_size
            chunk_index += 1
        if n_accepted < self.n_draws:
            raise IntegrationFailure(
                "Truncated-Gaussian rejection sampler exhausted its candidate "
                "budget",
                reason="truncated_gaussian_rejection_exhausted",
                diagnostics={
                    "n_accepted": n_accepted,
                    "n_candidates": n_candidates,
                    "max_candidate_multiplier": self.max_candidate_multiplier,
                },
            )
        return jnp.concatenate(accepted, axis=0), n_candidates

    def _integrate_bounded_quadratic(
        self,
        problem: FastProblem,
        state: IntegratorState | None,
    ) -> MarginalResult:
        self._require_x64()
        if problem.bounds is None:
            raise ValueError(
                "proposal_method='bounded_quadratic' requires finite bounds"
            )
        fit = self._fit(problem, state)
        quadratic = self._quadratic_proposal(fit)
        proposal = GaussianProposal(
            quadratic.shifted_mean,
            quadratic.covariance,
        )
        probability_key, residual_key, next_key = self._integration_keys(state)
        box = self._estimate_box_probability(
            proposal,
            problem.bounds,
            probability_key,
        )
        box_probability = math.exp(box.log_probability)
        if box_probability < self.min_box_probability:
            raise IntegrationFailure(
                "Bounded quadratic Gaussian has too little mass inside the "
                "box for rejection sampling",
                reason="box_probability_below_rejection_threshold",
                diagnostics={
                    "box_probability": box_probability,
                    "min_box_probability": self.min_box_probability,
                },
            )
        samples, rejection_candidates = self._sample_truncated_gaussian(
            proposal,
            problem.bounds,
            residual_key,
        )
        logp = jnp.asarray(problem.evaluate_batch(samples), dtype=jnp.float64)
        if logp.shape != (self.n_draws,):
            raise IntegrationFailure(
                "Batch target returned an incompatible shape: "
                f"{logp.shape}, expected {(self.n_draws,)}",
                reason="invalid_target_shape",
            )
        bad_target = jnp.isnan(logp) | jnp.isposinf(logp)
        if bool(jnp.any(bad_target)):
            raise IntegrationFailure(
                "Non-finite target density in bounded quadratic importance "
                "sampling",
                reason="nonfinite_target_density",
                diagnostics={
                    "n_bad_target_density": int(jnp.sum(bad_target)),
                },
            )
        log_quadratic = quadratic.log_quadratic(samples)
        if not bool(jnp.all(jnp.isfinite(log_quadratic))):
            raise IntegrationFailure(
                "Non-finite quadratic density in bounded importance sampling",
                reason="nonfinite_quadratic_density",
            )
        residual_log_weights = jnp.where(
            jnp.isneginf(logp),
            -jnp.inf,
            logp - log_quadratic,
        )
        finite = jnp.isfinite(residual_log_weights)
        if not bool(jnp.any(finite)):
            raise IntegrationFailure(
                "Bounded quadratic importance sampling produced no finite "
                "residual weights",
                reason="no_finite_importance_weights",
                diagnostics={"n_draws": self.n_draws},
            )
        max_residual = jnp.max(
            jnp.where(finite, residual_log_weights, -jnp.inf)
        )
        shifted = jnp.where(
            finite,
            jnp.exp(residual_log_weights - max_residual),
            0.0,
        )
        mean_shifted = jnp.mean(shifted, dtype=jnp.float64)
        log_residual_mean = max_residual + jnp.log(mean_shifted)
        residual_logz_err = (
            jnp.std(shifted, ddof=1)
            / jnp.sqrt(jnp.float64(self.n_draws))
            / mean_shifted
            if self.n_draws > 1
            else jnp.float64(0.0)
        )
        logz = float(
            quadratic.log_unbounded_normalizer
            + box.log_probability
            + log_residual_mean
        )
        logz_err = float(
            jnp.sqrt(residual_logz_err**2 + box.log_probability_err**2)
        )
        ess = effective_sample_size(residual_log_weights)
        metadata = dict(state.metadata) if state is not None else {}
        next_state = IntegratorState(
            mode=jnp.asarray(fit.mode, dtype=jnp.float64),
            covariance=jnp.asarray(quadratic.covariance, dtype=jnp.float64),
            random_key=next_key,
            draws=samples,
            metadata=metadata,
        )
        diagnostics = dict(fit.diagnostics)
        diagnostics.update(
            {
                "nfev": fit.nfev,
                "laplace_logz": float(
                    fit.logp
                    + 0.5 * problem.dim * math.log(2.0 * math.pi)
                    + 0.5 * slogdet_positive(fit.covariance)
                ),
                "proposal_method": self.proposal_method,
                "proposal_std_scale": self.proposal_std_scale,
                "proposal_covariance_multiplier": self.proposal_std_scale**2,
                "quadratic_unbounded_logz": (
                    quadratic.log_unbounded_normalizer
                ),
                "box_log_probability": box.log_probability,
                "box_log_probability_err": box.log_probability_err,
                "box_probability": box_probability,
                "box_probability_draws": box.n_candidates,
                "box_probability_inside": box.n_inside,
                "box_probability_replicate_log_probabilities": (
                    box.replicate_log_probabilities.tolist()
                ),
                "n_draws": self.n_draws,
                "n_finite_weights": int(jnp.sum(finite)),
                "ess": float(ess),
                "ess_fraction": float(ess / self.n_draws),
                "in_box_fraction": 1.0,
                "rejection_candidates": rejection_candidates,
                "rejection_acceptance": self.n_draws / rejection_candidates,
                "target_batch_size": self.n_draws,
                "target_batch_padded": 0,
                "residual_log_mean": float(log_residual_mean),
                "residual_logz_err": float(residual_logz_err),
                "gradient_shift_log_normalizer": float(
                    0.5
                    * jnp.asarray(fit.gradient, dtype=jnp.float64)
                    @ jnp.asarray(quadratic.covariance, dtype=jnp.float64)
                    @ jnp.asarray(fit.gradient, dtype=jnp.float64)
                ),
                "shifted_mean_outside_box": bool(
                    not jnp.all(
                        in_bounds(quadratic.shifted_mean, problem.bounds)
                    )
                ),
            }
        )
        diagnostics.update(log_weight_summary(residual_log_weights))
        return MarginalResult(
            logz=logz,
            logz_err=logz_err,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            mode=jnp.asarray(fit.mode, dtype=jnp.float64),
            covariance=jnp.asarray(quadratic.covariance, dtype=jnp.float64),
            samples=samples,
            log_weights=residual_log_weights,
        )
