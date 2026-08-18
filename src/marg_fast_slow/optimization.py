"""MAP and Laplace-fit utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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


def _scipy_bounds(problem: FastProblem):
    if problem.bounds is None:
        return None
    return [(float(lo), float(hi)) for lo, hi in problem.bounds]


def find_map(
    problem: FastProblem,
    initial=None,
    *,
    use_grad: bool = True,
    maxiter: int = 1000,
) -> tuple[np.ndarray, float, Any]:
    """Find the fast-space MAP for one fixed slow point."""

    x0 = np.asarray(problem.reference if initial is None else initial, dtype=float)

    def objective(x):
        value = problem.evaluate(x)
        if not np.isfinite(value):
            return 1e100
        return -value

    def jacobian(x):
        grad = problem.gradient_at(x)
        if not np.all(np.isfinite(grad)):
            raise FloatingPointError("non-finite gradient")
        return -grad

    method = "L-BFGS-B" if problem.bounds is not None else "BFGS"
    try:
        result = minimize(
            objective,
            x0,
            method=method,
            jac=jacobian if use_grad else None,
            bounds=_scipy_bounds(problem),
            options={"maxiter": maxiter},
        )
    except Exception:
        result = minimize(
            objective,
            x0,
            method=method,
            jac=None,
            bounds=_scipy_bounds(problem),
            options={"maxiter": maxiter},
        )
    mode = np.asarray(result.x, dtype=float)
    return mode, float(problem.evaluate(mode)), result


def fit_laplace(
    problem: FastProblem,
    initial=None,
    *,
    use_grad: bool = True,
    maxiter: int = 1000,
    hessian_floor: float = 1e-10,
) -> MapFit:
    """Fit a local Gaussian approximation to the fast conditional."""

    mode, logp, opt = find_map(problem, initial=initial, use_grad=use_grad, maxiter=maxiter)
    try:
        logp_hessian = problem.hessian_at(mode)
    except Exception:
        logp_hessian = finite_difference_hessian(problem.evaluate, mode)
    neg_hessian = symmetrise(-logp_hessian)
    covariance = covariance_from_hessian(neg_hessian, floor=hessian_floor)
    diagnostics = {
        "optimizer_success": bool(getattr(opt, "success", False)),
        "optimizer_message": str(getattr(opt, "message", "")),
        "logp_at_mode": float(logp),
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
