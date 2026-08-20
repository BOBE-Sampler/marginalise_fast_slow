"""MAP and Laplace-fit utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from .types import FastProblem
from .utils import covariance_diagnostics, covariance_from_hessian, symmetrise


@dataclass(slots=True)
class MapFit:
    mode: np.ndarray
    logp: float
    hessian: np.ndarray
    covariance: np.ndarray
    success: bool
    message: str
    nfev: int | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def finite_difference_gradient(logp, x, step: float = 1e-5) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(len(x)):
        dx = np.zeros_like(x)
        dx[i] = step
        grad[i] = (logp(x + dx) - logp(x - dx)) / (2.0 * step)
    return grad


def finite_difference_hessian(logp, x, step: float = 1e-4) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    ndim = len(x)
    hess = np.zeros((ndim, ndim), dtype=float)
    f0 = logp(x)
    for i in range(ndim):
        ei = np.zeros(ndim)
        ei[i] = step
        hess[i, i] = (logp(x + ei) - 2.0 * f0 + logp(x - ei)) / (step * step)
        for j in range(i + 1, ndim):
            ej = np.zeros(ndim)
            ej[j] = step
            hess[i, j] = hess[j, i] = (
                logp(x + ei + ej)
                - logp(x + ei - ej)
                - logp(x - ei + ej)
                + logp(x - ei - ej)
            ) / (4.0 * step * step)
    return symmetrise(hess)


def _scipy_bounds(problem: FastProblem, center: np.ndarray, scale: np.ndarray):
    if problem.bounds is None:
        return None
    bounds = np.asarray(problem.bounds, dtype=float)
    scaled = (bounds - center[:, None]) / scale[:, None]
    return [tuple(row) for row in scaled]


def _coordinate_scale(
    problem: FastProblem,
    center: np.ndarray,
    *,
    enabled: bool,
    curvature_floor: float,
) -> np.ndarray:
    if not enabled:
        return np.ones(problem.dim)
    if problem.coordinate_scale is not None:
        scale = np.asarray(problem.coordinate_scale, dtype=float)
        if problem.bounds is not None:
            bounds = np.asarray(problem.bounds, dtype=float)
            scale = np.minimum(scale, bounds[:, 1] - bounds[:, 0])
        return scale
    try:
        hessian = -np.asarray(problem.hessian_at(center), dtype=float)
        diagonal = np.abs(np.diag(hessian))
        scale = 1.0 / np.sqrt(np.maximum(diagonal, curvature_floor))
    except Exception:
        scale = np.ones(problem.dim)
    if problem.bounds is not None:
        bounds = np.asarray(problem.bounds, dtype=float)
        scale = np.minimum(scale, bounds[:, 1] - bounds[:, 0])
    return np.where(np.isfinite(scale) & (scale > 0.0), scale, 1.0)


def find_map(
    problem: FastProblem,
    initial=None,
    *,
    use_grad: bool = True,
    maxiter: int = 1000,
    ftol: float | None = None,
    gtol: float | None = None,
    coordinate_scale: bool = True,
    curvature_floor: float = 1e-12,
) -> tuple[np.ndarray, float, Any]:
    """Find the fast-space MAP for one fixed slow point."""

    center = np.asarray(problem.reference if initial is None else initial, dtype=float)
    scale = _coordinate_scale(
        problem,
        center,
        enabled=coordinate_scale,
        curvature_floor=curvature_floor,
    )

    def to_physical(u):
        return center + scale * np.asarray(u, dtype=float)

    def objective(u):
        x = to_physical(u)
        value = problem.evaluate(x)
        if not np.isfinite(value):
            return 1e100
        return -value

    if problem.value_and_gradient is not None:
        fused = problem.value_and_gradient
    elif problem.gradient is not None:
        fused = lambda x: (problem.log_density(x), problem.gradient(x))
    else:
        fused = jax.value_and_grad(problem.log_density)

    def objective_and_gradient(u):
        x = jnp.asarray(to_physical(u), dtype=float)
        value, gradient = fused(x)
        value = float(value)
        # A non-finite value or gradient can occur along the path. For example,
        # the SPT beam-determinant term can become non-finite. Keep the gradient
        # optimizer in this condition. For a non-finite value, return a large
        # penalty and a zero gradient, so L-BFGS-B rejects the step in its line
        # search. For a non-finite gradient, return the value and a zero
        # gradient. If this function raises instead, the caller changes to a
        # gradient-free solve. That solve estimates each gradient by finite
        # differences and is much slower for each slow point.
        if not np.isfinite(value):
            return 1e30, np.zeros(problem.dim)
        grad_scaled = scale * np.asarray(gradient, dtype=float)
        if not np.all(np.isfinite(grad_scaled)):
            return -value, np.zeros(problem.dim)
        return -value, -grad_scaled

    method = "L-BFGS-B" if problem.bounds is not None else "BFGS"
    options: dict[str, float | int] = {"maxiter": maxiter}
    if ftol is not None and method == "L-BFGS-B":
        options["ftol"] = ftol
    if gtol is not None:
        options["gtol"] = gtol
    bounds = _scipy_bounds(problem, center, scale)
    try:
        result = minimize(
            objective_and_gradient if use_grad else objective,
            np.zeros(problem.dim),
            method=method,
            jac=True if use_grad else None,
            bounds=bounds,
            options=options,
        )
        gradient_used = bool(use_grad)
    except Exception:
        result = minimize(
            objective,
            np.zeros(problem.dim),
            method=method,
            jac=None,
            bounds=bounds,
            options=options,
        )
        gradient_used = False
    mode = to_physical(result.x)
    result.coordinate_scale = scale
    result.gradient_used = gradient_used
    return mode, float(problem.evaluate(mode)), result


def scaled_projected_gradient_norm(problem: FastProblem, mode, scale) -> float:
    """Return the inf-norm of the coordinate-scaled gradient at ``mode``.

    The function projects out the gradient components that push against an
    active bound. This gives the optimality metric that L-BFGS-B uses. At a true
    MAP the norm is near zero. A warm start can leave the optimizer at a point
    that is not a mode. This occurs when the penalty barrier blocks the first
    step: L-BFGS-B then exits after about one iteration by the relative-reduction
    test, but still reports success. At such a point the norm is large. The
    function returns ``inf`` when the gradient is not available or not finite.
    """

    mode = np.asarray(mode, dtype=float)
    scale = np.asarray(scale, dtype=float)
    try:
        grad = np.asarray(problem.gradient_at(mode), dtype=float)
    except Exception:
        return float("inf")
    if not np.all(np.isfinite(grad)):
        return float("inf")
    objective_grad = -scale * grad  # gradient of the minimized objective (-logp)
    if problem.bounds is not None:
        bounds = np.asarray(problem.bounds, dtype=float)
        tolerance = 1e-8 * (bounds[:, 1] - bounds[:, 0])
        blocked_low = (mode - bounds[:, 0] <= tolerance) & (objective_grad > 0.0)
        blocked_high = (bounds[:, 1] - mode <= tolerance) & (objective_grad < 0.0)
        objective_grad = np.where(blocked_low | blocked_high, 0.0, objective_grad)
    return float(np.max(np.abs(objective_grad))) if objective_grad.size else 0.0


def fit_laplace(
    problem: FastProblem,
    initial=None,
    *,
    use_grad: bool = True,
    maxiter: int = 1000,
    hessian_floor: float = 1e-10,
    ftol: float | None = None,
    gtol: float | None = None,
    coordinate_scale: bool = True,
    curvature_floor: float = 1e-12,
    warm_restart_pgtol: float = 1.0,
) -> MapFit:
    """Fit a local Gaussian approximation to the fast conditional.

    ``initial`` gives a warm start, which is the mode from the previous slow
    point. From a warm start, the optimizer can stop at a point that is not the
    MAP. This occurs when the penalty barrier blocks the first step. L-BFGS-B
    then exits after about one iteration and reports success, but the point is
    not a mode. The function finds this condition from the scaled projected
    gradient and the ``warm_restart_pgtol`` threshold. When the condition is
    present, the function computes the MAP again from ``problem.reference`` with
    a cold start, and keeps the fit with the higher ``logp``. A false trigger
    costs only time, not accuracy. Set ``warm_restart_pgtol`` to ``inf`` to turn
    off this check.
    """

    mode, logp, opt = find_map(
        problem,
        initial=initial,
        use_grad=use_grad,
        maxiter=maxiter,
        ftol=ftol,
        gtol=gtol,
        coordinate_scale=coordinate_scale,
        curvature_floor=curvature_floor,
    )
    warm_restarted = False
    if initial is not None and np.isfinite(warm_restart_pgtol):
        scale_used = np.asarray(getattr(opt, "coordinate_scale", np.ones(problem.dim)))
        if scaled_projected_gradient_norm(problem, mode, scale_used) > warm_restart_pgtol:
            cold_mode, cold_logp, cold_opt = find_map(
                problem,
                initial=None,
                use_grad=use_grad,
                maxiter=maxiter,
                ftol=ftol,
                gtol=gtol,
                coordinate_scale=coordinate_scale,
                curvature_floor=curvature_floor,
            )
            warm_restarted = True
            if cold_logp > logp:
                mode, logp, opt = cold_mode, cold_logp, cold_opt
    try:
        logp_hessian = problem.hessian_at(mode)
    except Exception:
        logp_hessian = finite_difference_hessian(problem.evaluate, mode)
    neg_hessian = symmetrise(-logp_hessian)
    scale = np.asarray(getattr(opt, "coordinate_scale", np.ones(problem.dim)))
    scaled_hessian = symmetrise(neg_hessian * np.outer(scale, scale))
    scaled_covariance = covariance_from_hessian(scaled_hessian, floor=hessian_floor)
    covariance = scaled_covariance * np.outer(scale, scale)
    try:
        gradient_norm = float(np.linalg.norm(problem.gradient_at(mode)))
    except Exception:
        gradient_norm = float("nan")
    if problem.bounds is None:
        n_at_bound = 0
    else:
        bounds = np.asarray(problem.bounds, dtype=float)
        tolerance = 1e-6 * (bounds[:, 1] - bounds[:, 0])
        n_at_bound = int(
            np.sum((mode - bounds[:, 0] <= tolerance) | (bounds[:, 1] - mode <= tolerance))
        )
    diagnostics = {
        "optimizer_success": bool(getattr(opt, "success", False)),
        "optimizer_message": str(getattr(opt, "message", "")),
        "optimizer_iterations": int(getattr(opt, "nit", 0)),
        "optimizer_used_gradient": bool(getattr(opt, "gradient_used", False)),
        "logp_at_mode": float(logp),
        "gradient_norm": gradient_norm,
        "warm_restarted": warm_restarted,
        "n_at_bound": n_at_bound,
        "coordinate_scale_min": float(np.min(scale)),
        "coordinate_scale_max": float(np.max(scale)),
        "scaled_hessian_min_eigenvalue": float(np.min(np.linalg.eigvalsh(scaled_hessian))),
    }
    diagnostics.update(covariance_diagnostics(covariance))
    return MapFit(
        mode=mode,
        logp=logp,
        hessian=neg_hessian,
        covariance=covariance,
        success=bool(getattr(opt, "success", False)),
        message=str(getattr(opt, "message", "")),
        nfev=getattr(opt, "nfev", None),
        diagnostics=diagnostics,
    )
