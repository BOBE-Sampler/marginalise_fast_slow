"""Monte Carlo estimation of a Gaussian's probability mass inside a box.

This utility answers a single question: given a multivariate Gaussian
``N(mean, covariance)`` and an axis-aligned box ``bounds``, what fraction of
its mass lies inside the box?  It performs **no** true-target evaluations, so
it is cheap enough to use hundreds of thousands of draws per call.

The Gaussian may be specified either by its ``covariance`` or by the Cholesky
factor of its ``precision`` (``precision_cholesky``).  The precision form is
preferred by the bounded-Laplace integrators, which already hold a Cholesky of
the local curvature ``H = L L^T`` and want to avoid forming ``H^{-1}``.

Sampling conventions (row-vector samples, ``z ~ N(0, I)``):

*   covariance ``C = M M^T`` (``M`` lower):  ``X = mean + z @ M^T``;
*   precision  ``H = L L^T`` (``L`` lower):  ``X = mean + (L^{-T} z^T)^T``,
    which has covariance ``(L L^T)^{-1} = H^{-1}`` as required.

Determinism: pass ``standard_normals`` (a fixed ``(n_draws, dim)`` panel of
standard normals) to make the estimate a deterministic function of the inputs.
Reusing the same panel across neighbouring slow points also improves the
smoothness of the correction as a function of the slow parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from .utils import ensure_bounds, in_bounds


@dataclass(slots=True)
class GaussianBoxProbability:
    """Monte Carlo estimate of a Gaussian box probability."""

    log_probability: float
    log_probability_error: float
    probability: float
    n_draws: int
    n_inside: int
    method: str
    success: bool = True
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _validate_finite(name: str, array: np.ndarray) -> None:
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")


def _make_transform(
    mean: jnp.ndarray,
    covariance: jnp.ndarray | None,
    precision_cholesky: jnp.ndarray | None,
):
    """Return ``(transform, kind)`` mapping standard normals to samples."""

    if (covariance is None) == (precision_cholesky is None):
        raise ValueError(
            "exactly one of covariance or precision_cholesky must be given"
        )

    if covariance is not None:
        chol = jnp.linalg.cholesky(covariance)
        if not bool(jnp.all(jnp.isfinite(chol))):
            raise ValueError(
                "covariance is not positive definite (Cholesky failed)"
            )

        def transform(standard: jnp.ndarray) -> jnp.ndarray:
            return mean + standard @ chol.T

        return transform, "covariance"

    chol = jnp.asarray(precision_cholesky, dtype=jnp.float64)
    if not bool(jnp.all(jnp.isfinite(chol))):
        raise ValueError("precision_cholesky contains non-finite values")
    if bool(jnp.any(jnp.diag(chol) <= 0.0)):
        raise ValueError(
            "precision_cholesky must have a positive diagonal (lower factor)"
        )

    def transform(standard: jnp.ndarray) -> jnp.ndarray:
        # Solve L^T W = z^T so that W = L^{-T} z^T has covariance H^{-1}.
        solved = solve_triangular(chol, standard.T, lower=True, trans=1)
        return mean + solved.T

    return transform, "precision_cholesky"


def _log_probability_error(probability: float, n_draws: int) -> float:
    """Delta-method standard error of ``log(P_B)`` for a binomial estimate."""

    if probability <= 0.0 or n_draws <= 0:
        return float("inf")
    return math.sqrt((1.0 - probability) / (n_draws * probability))


def estimate_gaussian_box_probability(
    *,
    mean: jax.Array,
    covariance: jax.Array | None = None,
    precision_cholesky: jax.Array | None = None,
    bounds: jax.Array,
    key: jax.Array | None = None,
    n_draws: int,
    standard_normals: jax.Array | None = None,
    batch_size: int = 65_536,
    n_replicates: int = 1,
    max_draws: int | None = None,
) -> GaussianBoxProbability:
    """Estimate ``Pr_{X ~ N(mean, .)}(X in box)`` by chunked Monte Carlo.

    Parameters
    ----------
    mean:
        Gaussian mean, shape ``(dim,)``.
    covariance, precision_cholesky:
        Exactly one must be supplied.  ``precision_cholesky`` is the lower
        Cholesky factor ``L`` of the precision ``H = L L^T``.
    bounds:
        Box bounds accepted by :func:`marg_fast_slow.utils.ensure_bounds`.
    key:
        PRNG key used when ``standard_normals`` is not supplied, or when the
        zero-count guard must draw extra samples.
    n_draws:
        Number of Monte Carlo draws in the primary panel.
    standard_normals:
        Optional fixed ``(n_draws, dim)`` panel of standard normals for a
        deterministic estimate.
    batch_size:
        Chunk size so that large ``n_draws`` do not allocate huge arrays.
    n_replicates:
        If ``> 1``, the primary panel is split into this many equal panels and
        a replicate-based error is also reported in ``diagnostics``.
    max_draws:
        Upper bound on the total proposal-only draws used by the zero-count
        guard.  Defaults to ``max(8 * n_draws, 2**20)``.

    Returns
    -------
    GaussianBoxProbability
        ``success`` is ``False`` (and ``log_probability`` is ``-inf``) when no
        draw landed inside the box even after the zero-count guard exhausted
        ``max_draws``.  A caller must treat that as a failed estimate, not as a
        physically zero probability.
    """

    if n_draws <= 0:
        raise ValueError("n_draws must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if n_replicates <= 0:
        raise ValueError("n_replicates must be positive")

    mean = jnp.asarray(mean, dtype=jnp.float64)
    if mean.ndim != 1:
        raise ValueError("mean must be one-dimensional")
    dim = int(mean.shape[0])
    _validate_finite("mean", np.asarray(mean))

    bounds = ensure_bounds(bounds, ndim=dim)
    _validate_finite("bounds", np.asarray(bounds))

    if covariance is not None:
        covariance = jnp.asarray(covariance, dtype=jnp.float64)
        _validate_finite("covariance", np.asarray(covariance))
    transform, kind = _make_transform(mean, covariance, precision_cholesky)

    if max_draws is None:
        max_draws = max(8 * n_draws, 1 << 20)
    max_draws = max(int(max_draws), int(n_draws))

    fixed_panel = standard_normals is not None
    if fixed_panel:
        standard_normals = jnp.asarray(standard_normals, dtype=jnp.float64)
        if standard_normals.shape != (n_draws, dim):
            raise ValueError(
                "standard_normals must have shape (n_draws, dim); got "
                f"{tuple(standard_normals.shape)}, expected {(n_draws, dim)}"
            )
    elif key is None:
        raise ValueError("key is required when standard_normals is not given")

    panel_key = key
    panel_id = 0

    def _count_inside(standard: jnp.ndarray) -> int:
        n_inside = 0
        total = standard.shape[0]
        for start in range(0, total, batch_size):
            chunk = standard[start : start + batch_size]
            samples = transform(chunk)
            inside = np.asarray(in_bounds(samples, bounds), dtype=bool)
            n_inside += int(np.sum(inside))
        return n_inside

    # Primary panel: fixed normals or a fresh draw from ``key``.
    replicate_probabilities: list[float] = []
    if fixed_panel:
        primary = standard_normals
    else:
        panel_key, draw_key = jax.random.split(panel_key)
        primary = jax.random.normal(
            draw_key, (n_draws, dim), dtype=jnp.float64
        )

    if n_replicates > 1 and n_draws % n_replicates == 0:
        per = n_draws // n_replicates
        replicate_counts = [
            _count_inside(primary[r * per : (r + 1) * per])
            for r in range(n_replicates)
        ]
        replicate_probabilities = [count / per for count in replicate_counts]
        n_inside = int(sum(replicate_counts))
    else:
        n_inside = _count_inside(primary)

    total_draws = n_draws

    # Zero-count guard: double the proposal-only budget until a draw lands
    # inside the box or ``max_draws`` is exhausted.  This never touches the
    # true target, so extra draws are cheap.
    doublings = 0
    extra_draws = n_draws
    while n_inside == 0 and total_draws < max_draws:
        if key is None:
            # No key to draw more; cannot extend a fixed panel deterministically.
            break
        extra_draws = min(extra_draws * 2, max_draws - total_draws)
        if extra_draws <= 0:
            break
        panel_key, draw_key = jax.random.split(panel_key)
        extra = jax.random.normal(
            draw_key, (extra_draws, dim), dtype=jnp.float64
        )
        n_inside += _count_inside(extra)
        total_draws += extra_draws
        doublings += 1

    probability = n_inside / total_draws
    diagnostics: dict[str, Any] = {
        "proposal_kind": kind,
        "dim": dim,
        "batch_size": int(batch_size),
        "zero_count_doublings": doublings,
        "fixed_panel": fixed_panel,
        "n_replicates": int(n_replicates),
    }
    if replicate_probabilities:
        arr = np.asarray(replicate_probabilities, dtype=np.float64)
        diagnostics["replicate_probabilities"] = arr.tolist()
        if arr.size > 1 and np.mean(arr) > 0.0:
            diagnostics["replicate_log_probability_error"] = float(
                np.std(arr, ddof=1) / np.sqrt(arr.size) / np.mean(arr)
            )

    if n_inside == 0:
        diagnostics["reason"] = "zero_box_probability_after_max_draws"
        return GaussianBoxProbability(
            log_probability=float("-inf"),
            log_probability_error=float("inf"),
            probability=0.0,
            n_draws=int(total_draws),
            n_inside=0,
            method="monte_carlo",
            success=False,
            diagnostics=diagnostics,
        )

    return GaussianBoxProbability(
        log_probability=float(math.log(probability)),
        log_probability_error=_log_probability_error(probability, total_draws),
        probability=float(probability),
        n_draws=int(total_draws),
        n_inside=int(n_inside),
        method="monte_carlo",
        success=True,
        diagnostics=diagnostics,
    )
