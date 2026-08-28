"""Laplace fast-space integration and its importance-sampling correction."""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve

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
    in_bounds,
    log_weight_summary,
    slogdet_positive,
)

from .base import FastIntegrator


def _warn_if_bounded(problem: FastProblem, integrator: str) -> None:
    if problem.bounds is not None:
        warnings.warn(
            f"{integrator} uses problem.bounds for optimization but does not "
            "apply bounded-Laplace corrections; use its bounded counterpart "
            "for a boundary-aware approximation",
            RuntimeWarning,
            stacklevel=3,
        )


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
    panel = jax.random.normal(jax.random.PRNGKey(seed), shape)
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
class _ImportanceStatistics:
    log_mean: float
    log_mean_error: float
    ess: float
    n_finite: int


def _importance_statistics(log_weights) -> _ImportanceStatistics | None:
    """Summarise importance weights, treating non-finite values as zero."""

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


class LaplaceIntegrator(FastIntegrator):
    """Unbounded MAP plus Hessian Gaussian approximation.

    Supplied bounds constrain optimization but trigger a warning because this
    integrator does not apply bounded-Laplace corrections.
    """

    method = "laplace"

    def __init__(
        self,
        *,
        maxiter: int = 1000,
        hessian_floor: float = 1e-10,
        hessian_relative_floor: float = 1e-8,
        max_proposal_condition: float = 1e8,
        covariance_diagonal_shrinkage: float = 0.0,
        gtol: float | None = None,
        coordinate_scale: bool = True,
        curvature_floor: float = 1e-12,
        warm_restart_pgtol: float = 1.0,
    ) -> None:
        self.maxiter = int(maxiter)
        self.hessian_floor = float(hessian_floor)
        self.hessian_relative_floor = float(hessian_relative_floor)
        self.max_proposal_condition = float(max_proposal_condition)
        self.covariance_diagonal_shrinkage = float(
            covariance_diagonal_shrinkage
        )
        self.gtol = gtol
        self.coordinate_scale = bool(coordinate_scale)
        self.curvature_floor = float(curvature_floor)
        self.warm_restart_pgtol = float(warm_restart_pgtol)

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        _warn_if_bounded(problem, type(self).__name__)
        fit = self._fit(problem, state)
        return self._result_from_fit(problem, fit, state)

    def _fit_options(self) -> dict:
        return {
            "maxiter": self.maxiter,
            "hessian_floor": self.hessian_floor,
            "hessian_relative_floor": self.hessian_relative_floor,
            "max_proposal_condition": self.max_proposal_condition,
            "covariance_diagonal_shrinkage": (
                self.covariance_diagonal_shrinkage
            ),
            "gtol": self.gtol,
            "coordinate_scale": self.coordinate_scale,
            "curvature_floor": self.curvature_floor,
            "warm_restart_pgtol": self.warm_restart_pgtol,
        }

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
            **self._fit_options(),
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
            random_key=state.random_key if state is not None else None,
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


@dataclass(slots=True)
class _BoundedLaplaceCore:
    """Shared bounded-Laplace quantities reused by the residual-IS variant."""

    fit: object
    mode: object
    gradient: object
    precision: object
    shifted_mean: object
    quadratic_shift: float
    logdet_precision: float
    laplace_logz: float
    logz_bounded: float
    box: object
    box_key: object
    metadata: dict
    shifted_outside: bool
    seconds_fit: float
    seconds_box: float

    def log_quadratic(self, points):
        """Local quadratic ``l_Q(f)`` using the same regularised precision."""

        points = jnp.atleast_2d(points)
        delta = points - self.mode
        linear = delta @ self.gradient
        quadratic = jnp.einsum("ni,ij,nj->n", delta, self.precision, delta)
        return self.fit.logp + linear - 0.5 * quadratic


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
    determinant, and the box-probability sampling.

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
            hessian_floor=hessian_floor,
            hessian_relative_floor=hessian_relative_floor,
            max_proposal_condition=max_proposal_condition,
            covariance_diagonal_shrinkage=covariance_diagonal_shrinkage,
            gtol=gtol,
            coordinate_scale=coordinate_scale,
            curvature_floor=curvature_floor,
            warm_restart_pgtol=warm_restart_pgtol,
        )
        self.maxcor = int(maxcor)
        if self.maxcor < 1:
            raise ValueError("maxcor must be positive")
        self.ftol = ftol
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

    def _fit_options(self) -> dict:
        return super()._fit_options() | {
            "maxcor": self.maxcor,
            "ftol": self.ftol,
        }

    def _bounded_core(
        self,
        problem: FastProblem,
        state: IntegratorState | None,
    ) -> _BoundedLaplaceCore:
        """Compute the shared bounded-Laplace quantities (Stage 3 core)."""

        t0 = time.perf_counter()
        fit = self._fit(problem, state)
        t_fit = time.perf_counter()

        mode = jnp.asarray(fit.mode)
        gradient = jnp.asarray(fit.gradient)
        # ``H`` is the regularised, positive-definite proposal precision; its
        # exact inverse is ``fit.covariance``.  Use this single matrix for the
        # mean shift, the determinant, and the box-probability sampling.
        raw_precision = jnp.asarray(fit.precision)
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

        shifted_outside = bool(
            not jnp.all(in_bounds(shifted_mean, problem.bounds))
        )
        return _BoundedLaplaceCore(
            fit=fit,
            mode=mode,
            gradient=gradient,
            precision=H,
            shifted_mean=shifted_mean,
            quadratic_shift=quadratic_shift,
            logdet_precision=logdet_h,
            laplace_logz=laplace_logz,
            logz_bounded=logz_bounded,
            box=box,
            box_key=box_key,
            metadata=metadata,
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
                "box_probability_draws": core.box.n_draws,
                "box_probability_inside": core.box.n_inside,
                "box_probability_diagnostics": dict(core.box.diagnostics),
                "precision_logdet": core.logdet_precision,
                "shifted_mean_outside_box": core.shifted_outside,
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
        if problem.bounds is None:
            raise ValueError("BoundedLaplaceIntegrator requires finite bounds")

        core = self._bounded_core(problem, state)
        next_state = IntegratorState(
            mode=core.mode,
            random_key=core.box_key,
            metadata=core.metadata,
        )
        diagnostics = self._core_diagnostics(core)
        return MarginalResult(
            logz=core.logz_bounded,
            logz_err=core.box.log_probability_error,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            mode=core.mode,
            covariance=core.fit.covariance,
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
        if problem.bounds is None:
            raise ValueError(
                "BoundedLaplaceISIntegrator requires finite bounds"
            )

        core = self._bounded_core(problem, state)
        diagnostics = self._core_diagnostics(core)

        residual_key = jax.random.fold_in(core.box_key, self.residual_seed + 1)
        proposal = GaussianProposal(
            core.shifted_mean,
            core.fit.covariance,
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
            logp_true = problem.evaluate_batch(samples)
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
            statistics = _importance_statistics(residual_log_weights)
            if statistics is None:
                applied = False
                residual_reason = "no_finite_residual_weights"
            else:
                residual_log_mean = statistics.log_mean
                residual_err = statistics.log_mean_error
                n_finite = statistics.n_finite
                ess = statistics.ess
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
            random_key=core.box_key,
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
            }
        )
        return MarginalResult(
            logz=logz,
            logz_err=logz_err,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            mode=core.mode,
            covariance=core.fit.covariance,
            samples=samples,
            log_weights=residual_log_weights,
        )


class LaplaceISIntegrator(LaplaceIntegrator):
    """Unbounded Laplace proposal with an importance-sampling correction.

    Supplied bounds constrain optimization but trigger a warning because this
    integrator does not apply bounded-Laplace corrections.
    """

    method = "laplace_is"

    def __init__(
        self,
        *,
        n_draws: int = 4096,
        seed: int = 0,
        proposal_std_scale: float = 1.0,
        use_common_randoms: bool = True,
        maxiter: int = 1000,
        hessian_floor: float = 1e-10,
        hessian_relative_floor: float = 1e-8,
        max_proposal_condition: float = 1e8,
        covariance_diagonal_shrinkage: float = 0.0,
        gtol: float | None = None,
        coordinate_scale: bool = True,
        curvature_floor: float = 1e-12,
        warm_restart_pgtol: float = 1.0,
    ) -> None:
        super().__init__(
            maxiter=maxiter,
            hessian_floor=hessian_floor,
            hessian_relative_floor=hessian_relative_floor,
            max_proposal_condition=max_proposal_condition,
            covariance_diagonal_shrinkage=covariance_diagonal_shrinkage,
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
        self.use_common_randoms = bool(use_common_randoms)

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        _warn_if_bounded(problem, type(self).__name__)
        laplace_result = self._result_from_fit(
            problem,
            self._fit(problem, state),
            state,
        )
        mode = jnp.asarray(laplace_result.mode)
        covariance = (
            jnp.asarray(laplace_result.covariance)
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

        logp = problem.evaluate_batch(samples)
        if logp.shape != (self.n_draws,):
            raise IntegrationFailure(
                "Batch target returned an incompatible shape: "
                f"{logp.shape}, expected {(self.n_draws,)}",
                reason="invalid_target_shape",
            )
        logq = proposal.log_prob(samples)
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
                diagnostics={"n_draws": self.n_draws},
            )

        _, jitter = cholesky_with_jitter(covariance)
        next_state = IntegratorState(
            mode=mode,
            random_key=next_key,
            metadata=metadata,
        )
        diagnostics = dict(laplace_result.diagnostics)
        diagnostics.update(
            {
                "laplace_logz": float(laplace_result.logz),
                "n_draws": self.n_draws,
                "n_finite_weights": statistics.n_finite,
                "ess": statistics.ess,
                "ess_fraction": statistics.ess / self.n_draws,
                "proposal_cholesky_jitter": jitter,
                "proposal_covariance_multiplier": self.proposal_std_scale**2,
                "proposal_std_scale": self.proposal_std_scale,
            }
        )
        diagnostics.update(log_weight_summary(log_weights))
        return MarginalResult(
            logz=statistics.log_mean,
            logz_err=statistics.log_mean_error,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            mode=mode,
            covariance=covariance,
            samples=samples,
            log_weights=log_weights,
        )
