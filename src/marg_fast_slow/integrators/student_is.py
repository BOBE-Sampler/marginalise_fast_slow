"""Bounded importance sampling with a Hessian-matched product Student-t proposal.

The proposal follows the Student-t extension of Automatic Laplace Collapsed
Sampling (arXiv:2603.26644, Sec. 3.4 and App. D): in Laplace-whitened
coordinates ``x = mode + L w`` (``L L^T`` the Laplace covariance) every
whitened direction ``w_j`` has an independent one-dimensional Student-t with
its own degrees of freedom ``nu_j``, scaled so that its curvature at the mode
matches the Laplace Gaussian. The paper estimates ``nu_j`` from the fourth
derivative along each direction; here the derivatives come from a five-point
finite-difference stencil on the batched target.

Finite bounds are handled exactly with the GHK construction instead of
rejection: because ``L`` is lower triangular, the bounds on ``x_j`` given
``w_1 .. w_{j-1}`` are an interval for ``w_j``, which is sampled from the
truncated one-dimensional Student-t by inverse CDF. Every draw lies inside
the bounds and carries the interval masses in its weight, so no separate
box-probability estimate is needed. The estimator is unbiased for any
``nu_j``; the degrees of freedom only change its variance.
"""

from __future__ import annotations

import math
import time

import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, ndtr, ndtri, stdtr, stdtrit
from scipy.stats import qmc

from marg_fast_slow.optimization import fit_laplace
from marg_fast_slow.types import (
    FastProblem,
    IntegrationFailure,
    IntegratorState,
    MarginalResult,
)
from marg_fast_slow.utils import cholesky_with_jitter, log_weight_summary

from .base import FastIntegrator
from .laplace import _importance_statistics

_SAMPLERS = ("random", "sobol")
_DOF_DERIVATIVES = ("auto", "autodiff", "finite_difference")


def _t_cdf(nu: float, x):
    return ndtr(x) if math.isinf(nu) else stdtr(nu, x)


def _t_ppf(nu: float, p):
    return ndtri(p) if math.isinf(nu) else stdtrit(nu, p)


def _t_logpdf(nu: float, x):
    """Log density of a unit-scale Student-t; ``nu = inf`` is the normal."""

    if math.isinf(nu):
        return -0.5 * x * x - 0.5 * math.log(2.0 * math.pi)
    return (
        gammaln(0.5 * (nu + 1.0))
        - gammaln(0.5 * nu)
        - 0.5 * math.log(nu * math.pi)
        - 0.5 * (nu + 1.0) * np.log1p(x * x / nu)
    )


def _truncated_t(u, lower, upper, nu: float):
    """Map ``u`` in ``[0, 1]`` to a unit Student-t truncated to ``[lower, upper]``.

    Returns the draw and ``log(F(upper) - F(lower))``. Intervals wholly above
    zero are reflected so both CDF values are taken in the accurate lower
    tail; ``u`` is reflected too, keeping the map continuous in ``u``.
    """

    flip = lower > 0.0
    lo = np.where(flip, -upper, lower)
    hi = np.where(flip, -lower, upper)
    uu = np.where(flip, 1.0 - u, u)
    p_lo = _t_cdf(nu, lo)
    mass = _t_cdf(nu, hi) - p_lo
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.clip(_t_ppf(nu, p_lo + uu * mass), lo, hi)
        log_mass = np.log(mass)
    x = np.where(np.isfinite(x), x, lo)
    return np.where(flip, -x, x), log_mass


def _hessian_matched_scale(nu: float) -> float:
    """Scale giving a unit-scale Student-t unit curvature at its mode."""

    return 1.0 if math.isinf(nu) else math.sqrt((nu + 1.0) / nu)


class BoundedStudentISIntegrator(FastIntegrator):
    """Importance sampling with a truncated, Hessian-matched product-t proposal.

    Parameters
    ----------
    n_draws:
        Target evaluations used by the importance-sampling estimate.
    dof:
        ``"auto"`` estimates one ``nu_j`` per whitened direction from the
        second and fourth derivatives at the mode. A number uses that value
        for every direction. ``None`` gives the truncated Gaussian
        (``nu = inf``) proposal.
    dof_derivatives:
        How ``dof="auto"`` gets the derivatives. ``"autodiff"`` uses JAX
        (``problem.directional_derivatives`` when supplied, otherwise traced
        for each problem). ``"finite_difference"`` uses a five-point stencil
        on the batched target. ``"auto"`` uses autodiff when the problem
        supplies ``directional_derivatives`` and the stencil otherwise.
    dof_min, dof_max:
        Estimated ``nu_j`` are clipped below at ``dof_min``. Estimates above
        ``dof_max`` (or directions that look lighter-tailed than Gaussian)
        use the Gaussian.
    dof_step:
        Finite-difference step in whitened units (stencil only). The stencil reaches
        ``2 * dof_step``; it is shortened to stay inside the bounds, and a
        direction that cannot fit a step of ``dof_step / 4`` uses the
        Gaussian.
    sampler:
        ``"random"`` (pseudo-random) or ``"sobol"`` (scrambled Sobol points).
    seed, use_common_randoms:
        With common randoms every call uses the same unit-cube points, which
        keeps the estimate smooth across slow points.
    """

    method = "bounded_student_is"

    def __init__(
        self,
        *,
        n_draws: int = 2_048,
        dof: float | str | None = "auto",
        dof_min: float = 3.0,
        dof_max: float = 100.0,
        dof_step: float = 0.25,
        dof_derivatives: str = "auto",
        sampler: str = "random",
        seed: int = 0,
        use_common_randoms: bool = True,
        maxiter: int = 1000,
        maxcor: int = 10,
        hessian_floor: float = 1e-10,
        hessian_relative_floor: float = 1e-8,
        max_proposal_condition: float = 1e8,
        ftol: float | None = None,
        gtol: float | None = None,
        coordinate_scale: bool = True,
        curvature_floor: float = 1e-12,
        warm_restart_pgtol: float = 1.0,
    ) -> None:
        self.n_draws = int(n_draws)
        if self.n_draws < 2:
            raise ValueError("n_draws must be at least 2")
        if isinstance(dof, str):
            if dof.strip().lower() != "auto":
                raise ValueError("dof must be 'auto', a positive number, or None")
            self.dof: float | str | None = "auto"
        elif dof is None:
            self.dof = None
        else:
            self.dof = float(dof)
            if self.dof <= 0.0:
                raise ValueError("dof must be positive")
        self.dof_min = float(dof_min)
        self.dof_max = float(dof_max)
        if not 0.0 < self.dof_min <= self.dof_max:
            raise ValueError("require 0 < dof_min <= dof_max")
        self.dof_step = float(dof_step)
        if self.dof_step <= 0.0:
            raise ValueError("dof_step must be positive")
        self.dof_derivatives = str(dof_derivatives).strip().lower()
        if self.dof_derivatives not in _DOF_DERIVATIVES:
            raise ValueError(f"dof_derivatives must be one of {_DOF_DERIVATIVES}")
        self.sampler = str(sampler).strip().lower()
        if self.sampler not in _SAMPLERS:
            raise ValueError(f"sampler must be one of {_SAMPLERS}")
        self.seed = int(seed)
        self.use_common_randoms = bool(use_common_randoms)
        self._generator = np.random.default_rng(self.seed)
        self.maxiter = int(maxiter)
        self.maxcor = int(maxcor)
        self.hessian_floor = float(hessian_floor)
        self.hessian_relative_floor = float(hessian_relative_floor)
        self.max_proposal_condition = float(max_proposal_condition)
        self.ftol = ftol
        self.gtol = gtol
        self.coordinate_scale = bool(coordinate_scale)
        self.curvature_floor = float(curvature_floor)
        self.warm_restart_pgtol = float(warm_restart_pgtol)

    # ------------------------------------------------------------------ helpers
    def _unit_points(self, dim: int) -> np.ndarray:
        generator = (
            np.random.default_rng(self.seed)
            if self.use_common_randoms
            else self._generator
        )
        if self.sampler == "random":
            return generator.random((self.n_draws, dim))
        sobol = qmc.Sobol(dim, scramble=True, seed=generator)
        exponent = int(math.log2(self.n_draws))
        if 2**exponent == self.n_draws:
            return sobol.random_base2(exponent)
        return sobol.random(self.n_draws)

    def _estimate_dof(self, problem, mode, transform, bounds, order):
        """Per-direction ``nu_j`` from a five-point stencil along columns of ``L``.

        ``mode``, ``transform`` and ``bounds`` are in the GHK ordering; ``order``
        maps that ordering back to the problem's parameter order.
        """

        dim = len(mode)
        steps = np.full(dim, self.dof_step)
        usable = np.ones(dim, dtype=bool)
        for j in range(dim):
            column = transform[:, j]
            moving = np.abs(column) > 0.0
            with np.errstate(divide="ignore"):
                room = np.minimum(
                    (bounds[moving, 1] - mode[moving]) / np.abs(column[moving]),
                    (mode[moving] - bounds[moving, 0]) / np.abs(column[moving]),
                )
            limit = 0.5 * float(np.min(room)) if room.size else np.inf
            steps[j] = min(self.dof_step, limit)
            usable[j] = steps[j] >= 0.25 * self.dof_step
        steps = np.where(usable, steps, self.dof_step)
        # The centre value is evaluated in the same batch as the other stencil
        # points: single and batched evaluations can differ by a small
        # constant, which a fourth difference amplifies by 6 / h^4.
        offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        points = (
            mode[None, None, :]
            + offsets[None, :, None] * steps[:, None, None] * transform.T[:, None, :]
        )
        flat = points.reshape(-1, dim)
        inside = np.all((flat >= bounds[:, 0]) & (flat <= bounds[:, 1]), axis=1)
        values = np.full(len(flat), np.nan)
        if np.any(inside):
            physical = np.empty_like(flat[inside])
            physical[:, order] = flat[inside]
            values[inside] = np.asarray(
                problem.evaluate_batch(physical), dtype=float
            )
        fm2, fm1, f0, fp1, fp2 = values.reshape(dim, 5).T
        second = (-fp2 + 16.0 * fp1 - 30.0 * f0 + 16.0 * fm1 - fm2) / (
            12.0 * steps**2
        )
        fourth = (fp2 - 4.0 * fp1 + 6.0 * f0 - 4.0 * fm1 + fm2) / steps**4
        nu, details = self._nu_from_derivatives(second, fourth, usable)
        details.update(
            {
                "dof_derivative_source": "finite_difference",
                "dof_step_used": steps.tolist(),
                "dof_direction_usable": usable.tolist(),
                "n_dof_stencil_evals": int(np.sum(inside)),
            }
        )
        return nu, details

    def _estimate_dof_autodiff(self, problem, mode, transform, order):
        """Per-direction ``nu_j`` from exact JAX directional derivatives."""

        directions = np.empty_like(transform.T)
        directions[:, order] = transform.T
        second, fourth = problem.directional_derivatives_at(mode, directions)
        second = np.asarray(second, dtype=float)
        fourth = np.asarray(fourth, dtype=float)
        nu, details = self._nu_from_derivatives(
            second, fourth, np.ones(len(second), dtype=bool)
        )
        details.update(
            {
                "dof_derivative_source": "autodiff",
                "n_dof_stencil_evals": 0,
            }
        )
        return nu, details

    def _nu_from_derivatives(self, second, fourth, usable):
        """Match each direction to a Hessian-matched Student-t.

        For ``log q(w) = -(nu + 1)/2 log(1 + c w^2 / (nu + 1))`` the
        derivatives at the mode satisfy ``q'''' / (q'')^2 = 6 / (nu + 1)``.
        Directions lighter-tailed than Gaussian (``f'''' <= 0``) use the
        Gaussian.
        """

        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = fourth / second**2
            raw = 6.0 / ratio - 1.0
        heavy = usable & np.isfinite(raw) & (second < 0.0) & (ratio > 0.0)
        nu = np.where(heavy, np.maximum(raw, self.dof_min), np.inf)
        nu = np.where(nu > self.dof_max, np.inf, nu)
        details = {
            "dof_second_derivative": second.tolist(),
            "dof_fourth_derivative": fourth.tolist(),
            "dof_raw_estimate": np.where(np.isfinite(raw), raw, np.nan).tolist(),
        }
        return nu, details

    # -------------------------------------------------------------- integrate
    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        if problem.bounds is None:
            raise ValueError("BoundedStudentISIntegrator requires finite bounds")
        if problem.dim == 0:
            return MarginalResult(problem.evaluate([]), self.method, state=state)

        start = time.perf_counter()
        initial = state.mode if state is not None and state.mode is not None else None
        fit = fit_laplace(
            problem,
            initial=initial,
            maxiter=self.maxiter,
            maxcor=self.maxcor,
            hessian_floor=self.hessian_floor,
            hessian_relative_floor=self.hessian_relative_floor,
            max_proposal_condition=self.max_proposal_condition,
            ftol=self.ftol,
            gtol=self.gtol,
            coordinate_scale=self.coordinate_scale,
            curvature_floor=self.curvature_floor,
            warm_restart_pgtol=self.warm_restart_pgtol,
        )
        fitted = time.perf_counter()
        dim = problem.dim
        bounds = np.asarray(problem.bounds, dtype=float)
        mode = np.asarray(fit.mode, dtype=float)

        # GHK ordering: tightest marginal truncation first.
        sigma = np.sqrt(np.diag(fit.covariance))
        marginal_mass = ndtr((bounds[:, 1] - mode) / sigma) - ndtr(
            (bounds[:, 0] - mode) / sigma
        )
        order = np.argsort(marginal_mass, kind="stable")
        covariance = np.asarray(fit.covariance)[np.ix_(order, order)]
        transform, transform_jitter = cholesky_with_jitter(covariance)
        transform = np.asarray(transform, dtype=float)
        diagonal = np.diag(transform)
        mode_o = mode[order]
        bounds_o = bounds[order]

        dof_details: dict = {}
        if self.dof == "auto":
            use_autodiff = self.dof_derivatives == "autodiff" or (
                self.dof_derivatives == "auto"
                and problem.directional_derivatives is not None
            )
            if use_autodiff:
                nu, dof_details = self._estimate_dof_autodiff(
                    problem, mode, transform, order
                )
            else:
                nu, dof_details = self._estimate_dof(
                    problem, mode_o, transform, bounds_o, order
                )
        elif self.dof is None:
            nu = np.full(dim, np.inf)
        else:
            nu = np.full(dim, float(self.dof))
        scales = np.array([_hessian_matched_scale(float(v)) for v in nu])
        estimated = time.perf_counter()

        units = self._unit_points(dim)
        w = np.empty_like(units)
        log_mass = np.zeros(self.n_draws)
        log_density = np.zeros(self.n_draws)
        for i in range(dim):
            centre = mode_o[i] + w[:, :i] @ transform[i, :i]
            width = diagonal[i] * scales[i]
            t, log_mass_i = _truncated_t(
                units[:, i],
                (bounds_o[i, 0] - centre) / width,
                (bounds_o[i, 1] - centre) / width,
                float(nu[i]),
            )
            w[:, i] = scales[i] * t
            log_mass += log_mass_i
            log_density += _t_logpdf(float(nu[i]), t) - math.log(scales[i])
        physical_o = mode_o + w @ transform.T
        samples = np.empty_like(physical_o)
        samples[:, order] = physical_o
        log_proposal = log_density - float(np.sum(np.log(np.abs(diagonal))))

        logp = np.asarray(problem.evaluate_batch(samples), dtype=float)
        if np.any(np.isnan(logp) | np.isposinf(logp)):
            raise IntegrationFailure(
                "Non-finite target density in Student-t importance sampling",
                reason="nonfinite_target_density",
                diagnostics={"n_bad_target_density": int(np.sum(~np.isfinite(logp)))},
            )
        valid = np.isfinite(log_mass) & np.isfinite(logp)
        log_weights = np.where(valid, logp - log_proposal + log_mass, -np.inf)
        statistics = _importance_statistics(jnp.asarray(log_weights))
        if statistics is None:
            raise IntegrationFailure(
                "Student-t importance sampling produced no finite weights",
                reason="no_finite_importance_weights",
                diagnostics={"n_draws": self.n_draws},
            )
        finished = time.perf_counter()

        nu_original = np.empty(dim)
        nu_original[order] = nu
        diagnostics = fit.diagnostics | dof_details | {
            "n_draws": self.n_draws,
            "n_true_target_evaluations": self.n_draws
            + int(dof_details.get("n_dof_stencil_evals", 0)),
            "ess": statistics.ess,
            "ess_fraction": statistics.ess / self.n_draws,
            "n_finite_weights": statistics.n_finite,
            "dof_mode": "auto" if self.dof == "auto" else self.dof,
            "dof_whitened": [None if math.isinf(v) else float(v) for v in nu],
            "dof_min_used": float(np.min(nu)),
            "n_student_directions": int(np.sum(np.isfinite(nu))),
            "dof_by_parameter_axis": [
                None if math.isinf(v) else float(v) for v in nu_original
            ],
            "ghk_order": [problem.names[i] for i in order],
            "transform_cholesky_jitter": transform_jitter,
            "log_box_mass_mean": float(np.mean(log_mass[np.isfinite(log_mass)]))
            if np.any(np.isfinite(log_mass))
            else float("-inf"),
            "sampler": self.sampler,
            "fit_seconds": fitted - start,
            "dof_seconds": estimated - fitted,
            "sampling_seconds": finished - estimated,
        }
        diagnostics.update(log_weight_summary(jnp.asarray(log_weights)))
        next_state = IntegratorState(
            mode=fit.mode,
            random_key=state.random_key if state is not None else None,
            metadata=dict(state.metadata) if state is not None else {},
        )
        return MarginalResult(
            logz=statistics.log_mean,
            logz_err=statistics.log_mean_error,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            mode=fit.mode,
            covariance=fit.covariance,
            samples=jnp.asarray(samples),
            log_weights=jnp.asarray(log_weights),
        )
