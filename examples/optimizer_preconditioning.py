"""Shared diagnostics for comparing fast-space optimizer preconditioners."""

from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Callable, Sequence

import numpy as np

from marg_fast_slow.optimization import find_map
from marg_fast_slow.types import FastProblem


@dataclass(slots=True)
class ConditionalGaussian:
    """Gaussian approximation to a reference chain in stable scaled coordinates."""

    slow_names: tuple[str, ...]
    fast_names: tuple[str, ...]
    slow_mean: np.ndarray
    fast_mean: np.ndarray
    slow_scale: np.ndarray
    fast_scale: np.ndarray
    slow_correlation: np.ndarray
    fast_slow_correlation: np.ndarray
    fast_correlation: np.ndarray

    @classmethod
    def from_getdist(
        cls,
        samples,
        slow_names: Sequence[str],
        fast_names: Sequence[str],
    ) -> "ConditionalGaussian":
        slow_names = tuple(slow_names)
        fast_names = tuple(fast_names)
        names = slow_names + fast_names
        available = samples.getParamNames().list()
        missing = set(names) - set(available)
        if missing:
            raise KeyError(f"reference chain is missing parameters: {sorted(missing)}")

        columns = [available.index(name) for name in names]
        values = np.asarray(samples.samples[:, columns], dtype=float)
        weights = np.asarray(samples.weights, dtype=float)
        weights /= np.sum(weights)
        mean = weights @ values
        centered = values - mean
        covariance = (centered * weights[:, None]).T @ centered
        covariance /= 1.0 - np.sum(weights**2)

        scale = np.sqrt(np.clip(np.diag(covariance), 1.0e-300, None))
        correlation = covariance / np.outer(scale, scale)
        correlation = _regularise_correlation(correlation)
        n_slow = len(slow_names)
        return cls(
            slow_names=slow_names,
            fast_names=fast_names,
            slow_mean=mean[:n_slow],
            fast_mean=mean[n_slow:],
            slow_scale=scale[:n_slow],
            fast_scale=scale[n_slow:],
            slow_correlation=correlation[:n_slow, :n_slow],
            fast_slow_correlation=correlation[n_slow:, :n_slow],
            fast_correlation=correlation[n_slow:, n_slow:],
        )

    def conditional(self, slow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the reference Gaussian's fast mean and covariance at ``slow``."""

        slow = np.asarray(slow, dtype=float)
        standard_slow = (slow - self.slow_mean) / self.slow_scale
        solved_location = np.linalg.solve(self.slow_correlation, standard_slow)
        solved_cross = np.linalg.solve(
            self.slow_correlation,
            self.fast_slow_correlation.T,
        )
        standard_mean = self.fast_slow_correlation @ solved_location
        standard_covariance = (
            self.fast_correlation
            - self.fast_slow_correlation @ solved_cross
        )
        standard_covariance = _regularise_covariance(standard_covariance)
        mean = self.fast_mean + self.fast_scale * standard_mean
        covariance = standard_covariance * np.outer(self.fast_scale, self.fast_scale)
        return mean, covariance


@dataclass(slots=True)
class BenchmarkResult:
    point: int
    method: str
    iterations: int
    evaluations: int
    gradient_evaluations: int
    success: bool
    gradient_used: bool
    preparation_seconds: float
    optimization_seconds: float
    logp: float
    scaled_gradient_norm: float
    message: str


def _regularise_correlation(correlation: np.ndarray) -> np.ndarray:
    correlation = 0.5 * (correlation + correlation.T)
    values, vectors = np.linalg.eigh(correlation)
    floor = max(float(np.max(values)) * 1.0e-10, 1.0e-12)
    return (vectors * np.maximum(values, floor)) @ vectors.T


def _regularise_covariance(covariance: np.ndarray) -> np.ndarray:
    covariance = 0.5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(covariance)
    floor = max(float(np.max(values)) * 1.0e-10, 1.0e-12)
    return (vectors * np.maximum(values, floor)) @ vectors.T


def select_slow_points(
    samples,
    slow_names: Sequence[str],
    gaussian: ConditionalGaussian,
    *,
    n_points: int,
    seed: int,
) -> np.ndarray:
    """Select the chain mean and reproducible posterior draws."""

    if n_points < 1:
        raise ValueError("n_points must be positive")
    available = samples.getParamNames().list()
    columns = [available.index(name) for name in slow_names]
    slow_samples = np.asarray(samples.samples[:, columns], dtype=float)
    weights = np.asarray(samples.weights, dtype=float)
    weights /= np.sum(weights)
    if n_points == 1:
        return gaussian.slow_mean[None, :]
    rng = np.random.default_rng(seed)
    indices = rng.choice(
        len(slow_samples),
        size=n_points - 1,
        replace=n_points - 1 > len(slow_samples),
        p=weights,
    )
    return np.vstack((gaussian.slow_mean, slow_samples[indices]))


def local_hessian_scale(problem: FastProblem, center: np.ndarray) -> np.ndarray:
    """Diagonal optimizer units from local fast-space curvature."""

    hessian = -np.asarray(problem.hessian_at(center), dtype=float)
    if not np.all(np.isfinite(hessian)):
        bad = np.flatnonzero(~np.all(np.isfinite(hessian), axis=1))
        names = [problem.names[index] for index in bad]
        raise FloatingPointError(f"non-finite Hessian rows: {names}")
    diagonal = np.abs(np.diag(hessian))
    scale = 1.0 / np.sqrt(np.maximum(diagonal, 1.0e-12))
    if problem.bounds is not None:
        bounds = np.asarray(problem.bounds, dtype=float)
        scale = np.minimum(scale, bounds[:, 1] - bounds[:, 0])
    if not np.all(np.isfinite(scale) & (scale > 0.0)):
        raise FloatingPointError("local Hessian produced invalid coordinate scales")
    return scale


def _clip_center(problem: FastProblem, center: np.ndarray) -> np.ndarray:
    center = np.asarray(center, dtype=float)
    if problem.bounds is None:
        return center
    bounds = np.asarray(problem.bounds, dtype=float)
    margin = 1.0e-8 * (bounds[:, 1] - bounds[:, 0])
    return np.clip(center, bounds[:, 0] + margin, bounds[:, 1] - margin)


def _run_one(
    point: int,
    method: str,
    problem: FastProblem,
    center: np.ndarray,
    scale: np.ndarray,
    preparation_seconds: float,
    *,
    maxiter: int,
    ftol: float | None,
    gtol: float | None,
) -> BenchmarkResult:
    benchmark_problem = replace(
        problem,
        reference=np.asarray(center, dtype=float),
        coordinate_scale=np.asarray(scale, dtype=float),
    )
    start = time.perf_counter()
    _, logp, result = find_map(
        benchmark_problem,
        maxiter=maxiter,
        ftol=ftol,
        gtol=gtol,
        coordinate_scale=True,
    )
    optimization_seconds = time.perf_counter() - start
    jacobian = np.asarray(getattr(result, "jac", np.full(problem.dim, np.nan)))
    return BenchmarkResult(
        point=point,
        method=method,
        iterations=int(getattr(result, "nit", -1)),
        evaluations=int(getattr(result, "nfev", -1)),
        gradient_evaluations=int(getattr(result, "njev", -1)),
        success=bool(getattr(result, "success", False)),
        gradient_used=bool(getattr(result, "gradient_used", False)),
        preparation_seconds=preparation_seconds,
        optimization_seconds=optimization_seconds,
        logp=float(logp),
        scaled_gradient_norm=float(np.linalg.norm(jacobian)),
        message=str(getattr(result, "message", "")),
    )


def run_benchmark(
    problem_factory: Callable[[np.ndarray], FastProblem],
    slow_points: np.ndarray,
    gaussian: ConditionalGaussian,
    physical_reference: np.ndarray,
    *,
    maxiter: int,
    ftol: float | None,
    gtol: float | None,
) -> list[BenchmarkResult]:
    """Run cold, like-for-like L-BFGS-B comparisons at each slow point."""

    results: list[BenchmarkResult] = []
    for point_index, slow in enumerate(np.asarray(slow_points, dtype=float)):
        print("\n" + "=" * 96)
        print(
            f"slow point {point_index}: "
            + ", ".join(
                f"{name}={value:.8g}"
                for name, value in zip(gaussian.slow_names, slow, strict=True)
            )
        )
        problem = problem_factory(slow)
        reference = _clip_center(problem, physical_reference)
        conditional_mean, conditional_covariance = gaussian.conditional(slow)
        conditional_mean = _clip_center(problem, conditional_mean)
        conditional_scale = np.sqrt(np.clip(np.diag(conditional_covariance), 1.0e-300, None))
        if problem.bounds is not None:
            bounds = np.asarray(problem.bounds, dtype=float)
            conditional_scale = np.minimum(
                conditional_scale,
                bounds[:, 1] - bounds[:, 0],
            )

        strategies: list[
            tuple[str, np.ndarray, np.ndarray | None, float, str | None]
        ] = []
        if problem.coordinate_scale is not None:
            strategies.append(
                (
                    "configured_scale",
                    reference,
                    np.asarray(problem.coordinate_scale, dtype=float),
                    0.0,
                    None,
                )
            )

        start = time.perf_counter()
        try:
            reference_local_scale = local_hessian_scale(problem, reference)
            reference_local_error = None
        except Exception as error:
            reference_local_scale = None
            reference_local_error = f"{type(error).__name__}: {error}"
        strategies.append(
            (
                "local_hessian",
                reference,
                reference_local_scale,
                time.perf_counter() - start,
                reference_local_error,
            )
        )
        strategies.append(
            ("lcdm_gaussian", conditional_mean, conditional_scale, 0.0, None)
        )
        start = time.perf_counter()
        try:
            conditional_local_scale = local_hessian_scale(problem, conditional_mean)
            conditional_local_error = None
        except Exception as error:
            conditional_local_scale = None
            conditional_local_error = f"{type(error).__name__}: {error}"
        strategies.append(
            (
                "lcdm_mean_local_hessian",
                conditional_mean,
                conditional_local_scale,
                time.perf_counter() - start,
                conditional_local_error,
            )
        )

        point_results = []
        for method, center, scale, prep_seconds, preparation_error in strategies:
            try:
                if preparation_error is not None or scale is None:
                    raise FloatingPointError(preparation_error or "invalid coordinate scale")
                result = _run_one(
                    point_index,
                    method,
                    problem,
                    center,
                    scale,
                    prep_seconds,
                    maxiter=maxiter,
                    ftol=ftol,
                    gtol=gtol,
                )
            except Exception as error:
                result = BenchmarkResult(
                    point=point_index,
                    method=method,
                    iterations=-1,
                    evaluations=-1,
                    gradient_evaluations=-1,
                    success=False,
                    gradient_used=False,
                    preparation_seconds=prep_seconds,
                    optimization_seconds=float("nan"),
                    logp=float("nan"),
                    scaled_gradient_norm=float("nan"),
                    message=f"{type(error).__name__}: {error}",
                )
            point_results.append(result)
            results.append(result)

        finite_logp = [result.logp for result in point_results if np.isfinite(result.logp)]
        best_logp = max(finite_logp, default=float("nan"))
        print(
            f"{'method':>26} {'nit':>5} {'nfev':>6} {'njev':>6} {'grad':>5} "
            f"{'ok':>4} {'prep/s':>9} {'opt/s':>9} {'delta logp':>12} {'|grad_u|':>11}"
        )
        for result in point_results:
            delta = result.logp - best_logp
            print(
                f"{result.method:>26} {result.iterations:5d} {result.evaluations:6d} "
                f"{result.gradient_evaluations:6d} {str(result.gradient_used):>5} "
                f"{str(result.success):>4} {result.preparation_seconds:9.3f} "
                f"{result.optimization_seconds:9.3f} {delta:12.4g} "
                f"{result.scaled_gradient_norm:11.3e}"
            )
            if not result.success:
                print(f"  {result.method}: {result.message}")
    print_summary(results)
    return results


def print_summary(results: Sequence[BenchmarkResult]) -> None:
    print("\n" + "=" * 96)
    print("summary over slow points")
    methods = list(dict.fromkeys(result.method for result in results))
    print(
        f"{'method':>26} {'success':>9} {'median nit':>12} {'max nit':>8} "
        f"{'median prep/s':>15} {'median opt/s':>14}"
    )
    for method in methods:
        selected = [result for result in results if result.method == method]
        successful = [result for result in selected if result.success]
        iterations = [result.iterations for result in successful]
        prep = [result.preparation_seconds for result in successful]
        opt = [result.optimization_seconds for result in successful]
        print(
            f"{method:>26} {len(successful):4d}/{len(selected):<4d} "
            f"{np.median(iterations) if iterations else np.nan:12.1f} "
            f"{max(iterations) if iterations else -1:8d} "
            f"{np.median(prep) if prep else np.nan:15.3f} "
            f"{np.median(opt) if opt else np.nan:14.3f}"
        )
