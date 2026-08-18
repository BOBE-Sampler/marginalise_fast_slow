"""Shared numerical, proposal, transform, and diagnostic helpers."""

from __future__ import annotations

from dataclasses import dataclass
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
            raise ValueError(f"bounds shape {array.shape} is incompatible with ndim={ndim}")
    elif array.shape[1] == 2:
        result = array
    elif array.shape[0] == 2:
        result = array.T
    else:
        raise ValueError("bounds must have shape (n_dim, 2) or (2, n_dim)")
    if bool(jnp.any(result[:, 0] >= result[:, 1])):
        raise ValueError("each lower bound must be strictly smaller than its upper bound")
    return jnp.asarray(result, dtype=float)


def bounds_midpoint(bounds):
    bounds = ensure_bounds(bounds)
    return 0.5 * (bounds[:, 0] + bounds[:, 1])


def bounds_scale(bounds):
    bounds = ensure_bounds(bounds)
    return 0.5 * (bounds[:, 1] - bounds[:, 0])


def bounds_log_volume(bounds) -> float:
    bounds = ensure_bounds(bounds)
    return float(jnp.sum(jnp.log(bounds[:, 1] - bounds[:, 0])))


def in_bounds(points, bounds):
    points = jnp.asarray(points, dtype=float)
    bounds = ensure_bounds(bounds, ndim=points.shape[-1])
    return jnp.all((points >= bounds[:, 0]) & (points <= bounds[:, 1]), axis=-1)


def bounds_from_mapping(names: Sequence[str], bounds: Mapping[str, tuple[float, float]]):
    return ensure_bounds([bounds[name] for name in names], ndim=len(names))


@dataclass(frozen=True, slots=True)
class ParameterBlock:
    names: tuple[str, ...]
    bounds: object | None = None
    labels: tuple[str, ...] | None = None

    def __init__(
        self,
        names: Sequence[str],
        bounds=None,
        labels: Sequence[str] | None = None,
    ) -> None:
        object.__setattr__(self, "names", tuple(names))
        object.__setattr__(
            self,
            "bounds",
            ensure_bounds(bounds, ndim=len(names)) if bounds is not None else None,
        )
        object.__setattr__(self, "labels", tuple(labels) if labels is not None else tuple(names))


@dataclass(frozen=True, slots=True)
class AffineTransform:
    """Affine map between physical coordinates and scaled coordinates."""

    center: object
    scale: object

    def to_scaled(self, x):
        return (jnp.asarray(x, dtype=float) - self.center) / self.scale

    def from_scaled(self, u):
        return self.center + self.scale * jnp.asarray(u, dtype=float)

    @property
    def log_abs_det(self) -> float:
        return float(jnp.sum(jnp.log(jnp.abs(self.scale))))


def transform_from_bounds(bounds) -> AffineTransform:
    bounds = ensure_bounds(bounds)
    return AffineTransform(center=bounds_midpoint(bounds), scale=bounds_scale(bounds))


def symmetrise(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    return 0.5 * (matrix + matrix.T)


def cholesky_with_jitter(matrix, jitter: float = 1e-10, max_tries: int = 8) -> tuple[np.ndarray, float]:
    matrix = symmetrise(matrix)
    eye = np.eye(matrix.shape[0])
    current = float(jitter)
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(matrix + current * eye), current
        except np.linalg.LinAlgError:
            current *= 10.0
    return np.linalg.cholesky(matrix + current * eye), current


def regularise_positive_definite(matrix, floor: float = 1e-10) -> np.ndarray:
    matrix = symmetrise(matrix)
    values, vectors = np.linalg.eigh(matrix)
    values = np.clip(values, floor, None)
    return symmetrise((vectors * values) @ vectors.T)


def covariance_from_hessian(hessian, floor: float = 1e-10) -> np.ndarray:
    hessian = regularise_positive_definite(hessian, floor=floor)
    values, vectors = np.linalg.eigh(hessian)
    return symmetrise((vectors * (1.0 / values)) @ vectors.T)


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
        "cov_condition": float(np.max(eig) / np.min(eig)) if np.min(eig) > 0 else float("inf"),
    }


def gaussian_logpdf(points, mean, covariance):
    points = jnp.atleast_2d(jnp.asarray(points, dtype=float))
    mean = jnp.asarray(mean, dtype=float)
    covariance = jnp.asarray(covariance, dtype=float)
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

    def __post_init__(self) -> None:
        self.mean = jnp.asarray(self.mean, dtype=float)
        self.covariance = jnp.asarray(self.covariance, dtype=float)

    def standard_to_physical(self, standard_normals):
        chol, _ = cholesky_with_jitter(self.covariance)
        return self.mean + jnp.asarray(standard_normals, dtype=float) @ jnp.asarray(chol).T

    def sample(self, key, n_draws: int):
        standard_normals = jax.random.normal(key, (n_draws, len(self.mean)))
        return self.standard_to_physical(standard_normals), standard_normals

    def log_prob(self, points):
        return gaussian_logpdf(points, self.mean, self.covariance)


@dataclass(slots=True)
class StudentTProposal:
    mean: object
    covariance: object
    df: float = 5.0

    def __post_init__(self) -> None:
        self.mean = jnp.asarray(self.mean, dtype=float)
        self.covariance = jnp.asarray(self.covariance, dtype=float)

    def sample(self, key, n_draws: int):
        key_normals, key_gamma = jax.random.split(key)
        dim = len(self.mean)
        normals = jax.random.normal(key_normals, (n_draws, dim))
        chi_square = jax.random.gamma(key_gamma, self.df / 2.0, (n_draws,)) * 2.0
        scaled = normals / jnp.sqrt(chi_square[:, None] / self.df)
        chol, _ = cholesky_with_jitter(self.covariance)
        return self.mean + scaled @ jnp.asarray(chol).T, scaled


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
