"""Shared numerical, proposal, transform, and diagnostic helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp


def ensure_bounds(bounds, ndim: int | None = None):
    """Return bounds as an ``(n_dim, 2)`` JAX array."""

    array = jnp.asarray(bounds, dtype=float)
    if array.ndim != 2:
        raise ValueError("bounds must be a 2D array")
    if ndim is not None:
        if array.shape == (ndim, 2):
            result = array
        elif array.shape == (2, ndim):
            result = array.T
        else:
            raise ValueError(
                f"bounds shape {array.shape} is incompatible with ndim={ndim}"
            )
    elif array.shape[1] == 2:
        result = array
    elif array.shape[0] == 2:
        result = array.T
    else:
        raise ValueError("bounds must have shape (n_dim, 2) or (2, n_dim)")
    if bool(jnp.any(result[:, 0] >= result[:, 1])):
        raise ValueError(
            "each lower bound must be strictly smaller than its upper bound"
        )
    return result


def bounds_midpoint(bounds):
    bounds = ensure_bounds(bounds)
    return 0.5 * (bounds[:, 0] + bounds[:, 1])


def in_bounds(points, bounds):
    points = jnp.asarray(points, dtype=float)
    bounds = ensure_bounds(bounds, ndim=points.shape[-1])
    return jnp.all((points >= bounds[:, 0]) & (points <= bounds[:, 1]), axis=-1)


def bounds_from_mapping(
    names: Sequence[str], bounds: Mapping[str, tuple[float, float]]
):
    return ensure_bounds([bounds[name] for name in names], ndim=len(names))


def symmetrise(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    return 0.5 * (matrix + matrix.T)


def cholesky_with_jitter(
    matrix,
    jitter: float = 1e-10,
    max_tries: int = 8,
) -> tuple[np.ndarray, float]:
    """Cholesky factor a symmetric matrix, adding jitter only if required."""

    matrix = symmetrise(matrix)
    eye = np.eye(matrix.shape[0], dtype=np.float64)
    try:
        return np.linalg.cholesky(matrix), 0.0
    except np.linalg.LinAlgError:
        pass
    current = float(jitter)
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(matrix + current * eye), current
        except np.linalg.LinAlgError:
            current *= 10.0
    return np.linalg.cholesky(matrix + current * eye), current


def regularise_hessian_precision(
    hessian,
    *,
    absolute_floor: float = 1e-10,
    relative_floor: float = 1e-8,
    max_condition: float = 1e8,
    diagonal_shrinkage: float = 0.0,
    min_scale: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | bool | str]]:
    """Return a scale-aware positive precision and its covariance.

    ``hessian`` is the negative log-density Hessian in scaled coordinates.
    Eigenvalue flooring and the condition cap construct a numerically safe
    proposal; they do not alter the target used by importance sampling.
    """

    if absolute_floor <= 0.0:
        raise ValueError("absolute_floor must be positive")
    if relative_floor < 0.0:
        raise ValueError("relative_floor must be non-negative")
    if not np.isfinite(max_condition) or max_condition < 1.0:
        raise ValueError("max_condition must be finite and at least one")
    if not 0.0 <= diagonal_shrinkage <= 1.0:
        raise ValueError("diagonal_shrinkage must lie in [0, 1]")

    matrix = symmetrise(hessian)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Hessian contains non-finite entries")
    try:
        raw_eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Hessian eigendecomposition failed") from exc

    raw_min = float(np.min(raw_eigenvalues))
    raw_max = float(np.max(raw_eigenvalues))
    spectral_scale = max(
        float(np.max(np.abs(raw_eigenvalues))),
        float(min_scale),
    )
    relative_value = float(relative_floor) * spectral_scale
    fallback = raw_max <= 0.0

    if fallback:
        # In scaled coordinates, a positive diagonal based on the observed
        # curvature is a conservative prior-scale proposal fallback. If the
        # diagonal is also uninformative, this reduces to an isotropic matrix.
        condition_floor = spectral_scale / float(max_condition)
        floor = max(float(absolute_floor), relative_value, condition_floor)
        diagonal = np.maximum(np.abs(np.diag(matrix)), floor)
        if not np.any(diagonal > floor):
            diagonal = np.full(
                matrix.shape[0], spectral_scale, dtype=np.float64
            )
            diagonal = np.maximum(diagonal, floor)
        regularised_precision = np.diag(diagonal)
        n_floored = matrix.shape[0]
        fallback_kind = "scaled_diagonal"
    else:
        condition_floor = raw_max / float(max_condition)
        floor = max(float(absolute_floor), relative_value, condition_floor)
        regularised_eigenvalues = np.maximum(raw_eigenvalues, floor)
        n_floored = int(np.sum(raw_eigenvalues < floor))
        regularised_precision = symmetrise(
            (eigenvectors * regularised_eigenvalues) @ eigenvectors.T
        )
        fallback_kind = "none"

    covariance = np.linalg.inv(regularised_precision)
    covariance = symmetrise(covariance)
    if diagonal_shrinkage:
        diagonal_covariance = np.diag(np.diag(covariance))
        covariance = symmetrise(
            (1.0 - diagonal_shrinkage) * covariance
            + diagonal_shrinkage * diagonal_covariance
        )
        regularised_precision = symmetrise(np.linalg.inv(covariance))

    regularised_eigenvalues = np.linalg.eigvalsh(regularised_precision)
    regularised_min = float(np.min(regularised_eigenvalues))
    regularised_max = float(np.max(regularised_eigenvalues))
    raw_condition = raw_max / raw_min if raw_min > 0.0 else float("inf")
    diagnostics: dict[str, float | int | bool | str] = {
        "hessian_raw_min_eigenvalue": raw_min,
        "hessian_raw_max_eigenvalue": raw_max,
        "hessian_regularized_min_eigenvalue": regularised_min,
        "hessian_regularized_max_eigenvalue": regularised_max,
        "hessian_n_floored_eigenvalues": n_floored,
        "hessian_raw_condition": float(raw_condition),
        "hessian_regularized_condition": float(
            regularised_max / regularised_min
        ),
        "hessian_absolute_floor": float(absolute_floor),
        "hessian_relative_floor": float(relative_floor),
        "hessian_applied_floor": float(floor),
        "max_proposal_condition": float(max_condition),
        "covariance_diagonal_shrinkage": float(diagonal_shrinkage),
        "hessian_fallback_used": bool(fallback),
        "hessian_fallback": fallback_kind,
    }
    return regularised_precision, covariance, diagnostics


def slogdet_positive(matrix) -> float:
    sign, logdet = np.linalg.slogdet(symmetrise(matrix))
    if sign <= 0:
        raise np.linalg.LinAlgError("matrix is not positive definite")
    return float(logdet)


def covariance_diagnostics(covariance) -> dict[str, float]:
    covariance = symmetrise(covariance)
    eig = np.linalg.eigvalsh(covariance)
    return {
        "cov_min_eig": float(np.min(eig)),
        "cov_max_eig": float(np.max(eig)),
        "cov_condition": (
            float(np.max(eig) / np.min(eig))
            if np.min(eig) > 0
            else float("inf")
        ),
    }


def gaussian_logpdf(points, mean, covariance):
    points = jnp.atleast_2d(jnp.asarray(points, dtype=jnp.float64))
    mean = jnp.asarray(mean, dtype=jnp.float64)
    covariance = jnp.asarray(covariance, dtype=jnp.float64)
    diff = points - mean
    precision = jnp.linalg.inv(covariance)
    quad = jnp.einsum("ni,ij,nj->n", diff, precision, diff)
    sign, logdet = jnp.linalg.slogdet(covariance)
    if bool(sign <= 0):
        raise ValueError("covariance must be positive definite")
    return -0.5 * (len(mean) * jnp.log(2.0 * jnp.pi) + logdet + quad)


@dataclass(slots=True)
class GaussianProposal:
    mean: object
    covariance: object
    precision_cholesky: object | None = None
    _cholesky: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.mean = jnp.asarray(self.mean, dtype=jnp.float64)
        self.covariance = jnp.asarray(self.covariance, dtype=jnp.float64)
        if self.mean.ndim != 1:
            raise ValueError("proposal mean must be one-dimensional")
        if self.covariance.shape != (len(self.mean), len(self.mean)):
            raise ValueError("proposal covariance has an incompatible shape")
        covariance = symmetrise(np.asarray(self.covariance, dtype=float))
        if not np.all(np.isfinite(covariance)):
            raise ValueError("proposal covariance contains non-finite values")
        if self.precision_cholesky is not None:
            precision_cholesky = np.asarray(
                self.precision_cholesky, dtype=float
            )
            if precision_cholesky.shape != covariance.shape:
                raise ValueError(
                    "proposal precision Cholesky has an incompatible shape"
                )
            if not np.all(np.isfinite(precision_cholesky)) or np.any(
                np.diag(precision_cholesky) <= 0.0
            ):
                raise ValueError(
                    "proposal precision Cholesky must be finite with a "
                    "positive diagonal"
                )
            precision = precision_cholesky @ precision_cholesky.T
            covariance = symmetrise(np.linalg.inv(precision))
            self.covariance = jnp.asarray(covariance, dtype=jnp.float64)
            self.precision_cholesky = jnp.asarray(
                precision_cholesky, dtype=jnp.float64
            )
            self._cholesky = jnp.empty((0, 0), dtype=jnp.float64)
            return
        try:
            cholesky = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                "proposal covariance must be positive definite"
            ) from error
        self.covariance = jnp.asarray(covariance, dtype=jnp.float64)
        self._cholesky = jnp.asarray(cholesky, dtype=jnp.float64)

    def standard_to_physical(self, standard_normals):
        standard_normals = jnp.asarray(standard_normals, dtype=jnp.float64)
        if self.precision_cholesky is not None:
            solved = jax.scipy.linalg.solve_triangular(
                self.precision_cholesky,
                standard_normals.T,
                lower=True,
                trans=1,
            )
            return self.mean + solved.T
        return self.mean + standard_normals @ self._cholesky.T

    def sample(self, key, n_draws: int):
        standard_normals = jax.random.normal(
            key,
            (n_draws, len(self.mean)),
        )
        return self.standard_to_physical(standard_normals), standard_normals

    def log_prob(self, points):
        points = jnp.atleast_2d(jnp.asarray(points, dtype=jnp.float64))
        difference = points - self.mean
        if self.precision_cholesky is not None:
            whitened = difference @ self.precision_cholesky
            quadratic = jnp.sum(whitened**2, axis=1)
            logdet_precision_half = jnp.sum(
                jnp.log(jnp.diag(self.precision_cholesky))
            )
            return (
                -0.5 * len(self.mean) * jnp.log(2.0 * jnp.pi)
                + logdet_precision_half
                - 0.5 * quadratic
            )
        whitened = jax.scipy.linalg.solve_triangular(
            self._cholesky,
            difference.T,
            lower=True,
        ).T
        quadratic = jnp.sum(whitened**2, axis=1)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(self._cholesky)))
        return -0.5 * (
            len(self.mean) * jnp.log(2.0 * jnp.pi) + logdet + quadratic
        )


def normalised_log_weights(log_weights):
    log_weights = jnp.asarray(log_weights, dtype=float)
    return log_weights - logsumexp(log_weights)


def effective_sample_size(log_weights) -> float:
    normalised = normalised_log_weights(log_weights)
    return float(jnp.exp(-logsumexp(2.0 * normalised)))


def log_weight_summary(log_weights) -> dict[str, float]:
    log_weights = jnp.asarray(log_weights, dtype=float)
    finite = log_weights[jnp.isfinite(log_weights)]
    if len(finite) == 0:
        return {
            "log_weight_min": float("-inf"),
            "log_weight_max": float("-inf"),
            "log_weight_std": float("inf"),
        }
    return {
        "log_weight_min": float(jnp.min(finite)),
        "log_weight_max": float(jnp.max(finite)),
        "log_weight_std": float(jnp.std(finite)),
    }


def in_box_fraction(samples, bounds) -> float:
    return float(jnp.mean(in_bounds(samples, bounds)))


def _line_derivatives_jet(log_density, x, direction):
    """Second and fourth derivative of ``log_density(x + t v)`` at ``t = 0``.

    Uses Taylor-mode autodiff. ``jet`` series terms are derivatives, so the
    output terms are ``g'(0), g''(0), g'''(0), g''''(0)``.
    """

    from jax.experimental import jet

    zero = jnp.zeros_like(direction)
    _, series = jet.jet(log_density, (x,), ((direction, zero, zero, zero),))
    return series[1], series[3]


def _line_derivatives_jvp(log_density, x, direction):
    """Same as :func:`_line_derivatives_jet` with nested forward-mode JVPs."""

    def along(t):
        return log_density(x + t * direction)

    def derivative(function):
        return lambda t: jax.jvp(function, (t,), (jnp.ones_like(t),))[1]

    second = derivative(derivative(along))
    fourth = derivative(derivative(second))
    origin = jnp.zeros((), dtype=x.dtype)
    return second(origin), fourth(origin)


_LINE_DERIVATIVES = {"jet": _line_derivatives_jet, "jvp": _line_derivatives_jvp}


def directional_derivatives(log_density, x, directions, *, mode: str = "jet"):
    """Second and fourth directional derivatives at ``x`` along each row of
    ``directions``, returned as two arrays of shape ``(n_directions,)``."""

    line = _LINE_DERIVATIVES[mode]
    x = jnp.asarray(x, dtype=jnp.float64)
    directions = jnp.asarray(directions, dtype=jnp.float64)
    return jax.vmap(lambda direction: line(log_density, x, direction))(directions)


class JaxDirectionalDerivatives:
    """Compiled second and fourth directional derivatives of a JAX log density.

    ``log_density(*args, x)`` may take leading arguments, such as a theory
    vector, so one compiled function serves every slow point. Taylor mode
    (``jax.experimental.jet``) is tried first; if the density uses a
    primitive without a jet rule, nested JVPs are used instead.
    """

    def __init__(self, log_density) -> None:
        self._log_density = log_density
        self._compiled: dict[str, object] = {}
        self.mode: str | None = None

    def _build(self, mode: str):
        log_density = self._log_density

        def evaluate(args, x, directions):
            return directional_derivatives(
                lambda y: log_density(*args, y), x, directions, mode=mode
            )

        return jax.jit(evaluate)

    def __call__(self, args, x, directions):
        modes = [self.mode] if self.mode is not None else ["jet", "jvp"]
        error: Exception | None = None
        for mode in modes:
            if mode not in self._compiled:
                self._compiled[mode] = self._build(mode)
            try:
                second, fourth = self._compiled[mode](tuple(args), x, directions)
            except Exception as exc:  # noqa: BLE001
                # jet lacks rules for some primitives (e.g. scatter) and
                # reports this as NotImplementedError or KeyError at trace
                # time. Only the jet attempt falls back; JVP errors propagate.
                if mode != "jet" or self.mode is not None:
                    raise
                error = exc
                continue
            self.mode = mode
            return second, fourth
        raise error  # type: ignore[misc]
