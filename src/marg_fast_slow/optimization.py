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
        gradient = np.asarray(gradient, dtype=float)
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("non-finite value or gradient")
        return -value, -(scale * gradient)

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
) -> MapFit:
    """Fit a local Gaussian approximation to the fast conditional."""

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
