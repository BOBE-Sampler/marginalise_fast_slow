"""Adaptive VEGAS integration over finite fast-parameter bounds."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaincinv, gammaln, ndtr, ndtri

from marg_fast_slow.optimization import fit_laplace
from marg_fast_slow.types import FastProblem, IntegratorState, MarginalResult
from marg_fast_slow.utils import cholesky_with_jitter

from .base import FastIntegrator

_TRANSFORMS = ("box", "truncated_gaussian")


def _truncated_standard_normal(u, lower, upper):
    """Map ``u`` in ``(0, 1)`` to a standard normal truncated to ``[lower, upper]``.

    Returns the truncated draw and ``log(Phi(upper) - Phi(lower))``. Intervals
    lying wholly above zero are reflected so both CDF values are taken in the
    accurate lower tail; ``u`` is reflected with them so the map stays
    continuous in ``u`` when an interval crosses zero.
    """

    flip = lower > 0.0
    lo = np.where(flip, -upper, lower)
    hi = np.where(flip, -lower, upper)
    uu = np.where(flip, 1.0 - u, u)
    p_lo = ndtr(lo)
    mass = ndtr(hi) - p_lo
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.clip(ndtri(p_lo + uu * mass), lo, hi)
        log_mass = np.log(mass)
    z = np.where(np.isfinite(z), z, lo)
    return np.where(flip, -z, z), log_mass


class VegasIntegrator(FastIntegrator):
    """Adaptive VEGAS estimate of a bounded fast-space integral.

    The third-party :mod:`vegas` package is intentionally imported only when
    this method is used. The integral is evaluated in full-rank
    Laplace-whitened coordinates ``x = mode + L z`` with ``L L^T`` the
    Laplace covariance. Two maps from the VEGAS unit cube to ``z`` exist:

    ``transform="box"``
        ``z`` is uniform on ``[-span, span]^d``. Points outside the physical
        bounds are wasted, and a nearly flat fast direction (Laplace width
        much larger than its prior range) makes the physical box a thin slab
        of the whitened cube.

    ``transform="truncated_gaussian"``
        Each axis is mapped through the standard-normal CDF restricted to the
        interval allowed by the physical bounds given the preceding axes (the
        GHK construction). Every point lies inside the bounds, and the VEGAS
        integrand is the ratio of the target to the truncated Laplace
        Gaussian, so it is close to constant for a near-Gaussian conditional
        and VEGAS only adapts to the residual. ``span`` is not used.

        With ``student_dof`` set, the proposal is instead a multivariate
        Student-t with that many degrees of freedom and the Laplace
        covariance as its scale matrix, truncated to the bounds in the same
        way. One extra VEGAS axis draws the Gaussian scale mixing variable.
        Heavier tails bound the importance ratio where the conditional has
        tails wider than its Laplace Gaussian.

    Set ``seed`` to use the same random stream for every call, giving common
    random numbers across slow points.
    """

    method = "vegas"

    def __init__(
        self,
        *,
        n_evals: int = 4_000,
        n_iterations: int = 8,
        warmup_iterations: int = 2,
        maxiter: int = 1_000,
        maxcor: int = 10,
        whiten: bool = True,
        transform: str = "box",
        span: float = 4.0,
        hessian_floor: float = 1e-10,
        hessian_relative_floor: float = 1e-8,
        max_proposal_condition: float = 1e8,
        ftol: float | None = None,
        gtol: float | None = None,
        coordinate_scale: bool = True,
        warm_restart_pgtol: float = 1.0,
        adapt: bool = True,
        alpha: float = 0.5,
        beta: float = 0.75,
        seed: int | None = None,
        student_dof: float | None = None,
    ) -> None:
        self.n_evals = int(n_evals)
        self.n_iterations = int(n_iterations)
        self.warmup_iterations = int(warmup_iterations)
        self.maxiter = int(maxiter)
        self.maxcor = int(maxcor)
        self.whiten = bool(whiten)
        self.transform = str(transform).strip().lower()
        self.span = float(span)
        self.hessian_floor = float(hessian_floor)
        self.hessian_relative_floor = float(hessian_relative_floor)
        self.max_proposal_condition = float(max_proposal_condition)
        self.ftol = ftol
        self.gtol = gtol
        self.coordinate_scale = bool(coordinate_scale)
        self.warm_restart_pgtol = float(warm_restart_pgtol)
        self.adapt = bool(adapt)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.seed = None if seed is None else int(seed)
        self.student_dof = None if student_dof is None else float(student_dof)
        if self.student_dof is not None and self.student_dof <= 0.0:
            raise ValueError("student_dof must be positive")
        if self.span <= 0.0:
            raise ValueError("span must be positive")
        if self.transform not in _TRANSFORMS:
            raise ValueError(
                f"transform must be one of {_TRANSFORMS}, got {transform!r}"
            )
        if self.n_iterations < 1:
            raise ValueError("n_iterations must be at least 1")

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
            maxcor=self.maxcor,
            hessian_floor=self.hessian_floor,
            hessian_relative_floor=self.hessian_relative_floor,
            max_proposal_condition=self.max_proposal_condition,
            ftol=self.ftol,
            gtol=self.gtol,
            coordinate_scale=self.coordinate_scale,
            warm_restart_pgtol=self.warm_restart_pgtol,
        )
        shift = float(fit.logp)
        bounds = np.asarray(problem.bounds, dtype=float)
        mode = np.asarray(fit.mode, dtype=float)
        dim = problem.dim
        counts = {"points": 0, "inside": 0}
        transform_name = self.transform if self.whiten else "physical"
        extra_diagnostics: dict = {}

        def finish(physical, inside, log_extra):
            """Evaluate the target at in-box points and form the integrand."""

            values = np.full(len(physical), -np.inf)
            if np.any(inside):
                values[inside] = np.asarray(
                    problem.evaluate_batch(physical[inside]), dtype=float
                )
            counts["points"] += len(physical)
            counts["inside"] += int(np.sum(inside))
            exponent = np.where(
                inside & np.isfinite(values), values - shift + log_extra, -np.inf
            )
            return np.exp(np.clip(exponent, -745.0, 700.0))

        if self.whiten and self.transform == "truncated_gaussian":
            # GHK ordering: tightest marginal truncation first, so the axes
            # whose interval depends on the most preceding axes are the
            # least constrained.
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
            lower_o = bounds[order, 0]
            upper_o = bounds[order, 1]
            dof = self.student_dof
            log_det = float(np.sum(np.log(np.abs(diagonal))))
            if dof is None:
                vegas_bounds = [[0.0, 1.0]] * dim
                log_jacobian = log_det + 0.5 * dim * math.log(2.0 * math.pi)
            else:
                # Axis 0 draws the mixing scale s = sqrt(dof / W), W ~ chi2(dof);
                # the remaining axes draw x | s ~ N(mode, s^2 Sigma) truncated.
                vegas_bounds = [[0.0, 1.0]] * (dim + 1)
                log_jacobian = (
                    log_det
                    + 0.5 * dim * math.log(dof * math.pi)
                    + float(gammaln(0.5 * dof) - gammaln(0.5 * (dof + dim)))
                )
            extra_diagnostics = {
                "ghk_order": [problem.names[i] for i in order],
                "marginal_box_mass_min": float(np.min(marginal_mass)),
                "student_dof": dof,
            }

            def to_physical(units):
                if dof is None:
                    scale = np.ones(len(units))
                else:
                    chi2 = 2.0 * gammaincinv(0.5 * dof, units[:, 0])
                    scale = np.sqrt(dof / np.maximum(chi2, 1e-300))
                    units = units[:, 1:]
                z = np.empty_like(units)
                log_mass = np.zeros(len(units))
                for i in range(dim):
                    centre = mode_o[i] + scale * (z[:, :i] @ transform[i, :i])
                    width = scale * diagonal[i]
                    z[:, i], log_mass_i = _truncated_standard_normal(
                        units[:, i],
                        (lower_o[i] - centre) / width,
                        (upper_o[i] - centre) / width,
                    )
                    log_mass += log_mass_i
                physical = np.empty_like(units)
                physical[:, order] = mode_o + scale[:, None] * (z @ transform.T)
                radius2 = np.sum(z * z, axis=1)
                if dof is None:
                    # 1 / N(z): exp(|z|^2 / 2); constants are in log_jacobian.
                    return physical, log_mass + 0.5 * radius2
                # 1 / t(x) with Mahalanobis distance s^2 |z|^2.
                return physical, log_mass + 0.5 * (dof + dim) * np.log1p(
                    scale * scale * radius2 / dof
                )

            @vegas.batchintegrand
            def integrand(units):
                units = np.asarray(units, dtype=float)
                physical, log_extra = to_physical(units)
                inside = np.isfinite(log_extra)
                return np.array(finish(physical, inside, log_extra), copy=True)

        else:
            if self.whiten:
                transform, transform_jitter = cholesky_with_jitter(fit.covariance)
                transform = np.asarray(transform, dtype=float)
                vegas_bounds = [[-self.span, self.span]] * dim
                log_jacobian = float(np.sum(np.log(np.abs(np.diag(transform)))))
            else:
                transform = np.eye(dim)
                transform_jitter = 0.0
                vegas_bounds = bounds.tolist()
                log_jacobian = 0.0

            @vegas.batchintegrand
            def integrand(points):
                points = np.asarray(points, dtype=float)
                physical = mode + points @ transform.T if self.whiten else points
                inside = np.all(
                    (physical >= bounds[:, 0]) & (physical <= bounds[:, 1]),
                    axis=1,
                )
                return np.array(finish(physical, inside, 0.0), copy=True)

        settings = {"adapt": self.adapt, "alpha": self.alpha, "beta": self.beta}
        if self.seed is not None:
            generator = np.random.default_rng(self.seed)
            settings["ran_array_generator"] = generator.random
        integrator = vegas.Integrator(vegas_bounds, **settings)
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
            random_key=state.random_key if state is not None else None,
            metadata=dict(state.metadata) if state is not None else {},
        )
        diagnostics = fit.diagnostics | extra_diagnostics | {
            "n_evals_per_iteration": self.n_evals,
            "n_iterations": self.n_iterations,
            "warmup_iterations": self.warmup_iterations,
            "n_evals": int(self.n_evals * (self.n_iterations + self.warmup_iterations)),
            "n_integrand_points": int(counts["points"]),
            "n_likelihood_evals": int(counts["inside"]),
            "log_density_shift": shift,
            "whitened": self.whiten,
            "transform": transform_name,
            "whitened_span": (
                self.span if self.whiten and self.transform == "box" else None
            ),
            "transform_log_jacobian": log_jacobian,
            "transform_cholesky_jitter": transform_jitter,
            "in_box_fraction": (
                float(counts["inside"] / counts["points"])
                if counts["points"]
                else float("nan")
            ),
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
