"""Reconstruct joint slow/fast posterior samples after marginalisation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from tqdm.auto import tqdm

from marg_fast_slow.integrators.base import FastIntegrator
from marg_fast_slow.types import FastSlowModel, IntegratorState
from marg_fast_slow.utils import effective_sample_size, normalised_log_weights


@dataclass(slots=True)
class ResamplingResult:
    """Weighted joint posterior draws and conditional diagnostics."""

    slow_samples: Any
    fast_samples: Any
    weights: Any
    source_indices: Any
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def joint_samples(self):
        return jnp.concatenate((self.slow_samples, self.fast_samples), axis=1)


def systematic_resample(log_weights, n_samples: int, key):
    """Return systematic-resampling indices for unnormalised log weights."""

    log_weights = jnp.ravel(jnp.asarray(log_weights, dtype=float))
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if len(log_weights) == 0 or not bool(jnp.any(jnp.isfinite(log_weights))):
        raise ValueError("log_weights must contain at least one finite value")

    probabilities = jnp.exp(normalised_log_weights(log_weights))
    cumulative = jnp.cumsum(probabilities).at[-1].set(1.0)
    offset = jax.random.uniform(key)
    positions = (offset + jnp.arange(n_samples, dtype=float)) / n_samples
    indices = jnp.searchsorted(cumulative, positions, side="right")
    return jnp.clip(indices, 0, len(log_weights) - 1)


def resample_joint_posterior(
    model: FastSlowModel,
    slow_samples,
    slow_weights,
    conditional_integrator: FastIntegrator,
    *,
    n_slow: int,
    seed: int = 0,
    min_ess: float = 20.0,
    warn_ess_fraction: float = 0.05,
    low_ess_action: str = "warn",
    show_progress: bool = True,
) -> ResamplingResult:
    """Build weighted draws from ``p(s, f) = p(s) p(f | s)``.

    The conditional integrator must return ``samples`` and corresponding
    ``log_weights`` in its :class:`~marg_fast_slow.types.MarginalResult`.
    Every conditional proposal is retained with its normalized importance
    weight. Repeated slow source rows are grouped and receive their combined
    slow-mixture weight, so their conditional is evaluated only once.
    """

    slow_samples = jnp.asarray(slow_samples, dtype=float)
    slow_weights = jnp.ravel(jnp.asarray(slow_weights, dtype=float))
    if slow_samples.ndim != 2 or slow_samples.shape[1] != len(model.slow_names):
        raise ValueError("slow_samples must have shape (n_samples, n_slow)")
    if slow_weights.shape != (len(slow_samples),):
        raise ValueError("slow_weights must have one entry per slow sample")
    if not bool(jnp.all(jnp.isfinite(slow_weights))) or bool(jnp.any(slow_weights < 0.0)):
        raise ValueError("slow_weights must be finite and non-negative")
    if not bool(jnp.sum(slow_weights) > 0.0):
        raise ValueError("at least one slow weight must be positive")
    if n_slow < 1:
        raise ValueError("n_slow must be positive")
    if min_ess < 0.0:
        raise ValueError("min_ess must be non-negative")
    if not 0.0 <= warn_ess_fraction <= 1.0:
        raise ValueError("warn_ess_fraction must lie between zero and one")
    if low_ess_action not in {"warn", "raise", "ignore"}:
        raise ValueError("low_ess_action must be 'warn', 'raise', or 'ignore'")

    key = jax.random.PRNGKey(seed)
    key, slow_key = jax.random.split(key)
    slow_log_weights = jnp.where(slow_weights > 0.0, jnp.log(slow_weights), -jnp.inf)
    selected = systematic_resample(slow_log_weights, n_slow, slow_key)
    source_rows, source_counts = np.unique(np.asarray(selected), return_counts=True)

    recovered_slow = []
    recovered_fast = []
    recovered_weights = []
    recovered_sources = []
    conditional_ess = []
    conditional_ess_fraction = []
    max_normalized_weight = []
    low_ess = []
    in_box_fraction = []
    n_conditional_candidates = []

    source_groups = zip(source_rows, source_counts, strict=True)
    for source_row, count in tqdm(
        source_groups,
        total=len(source_rows),
        desc="Resampling fast parameters",
        unit="slow point",
        disable=not show_progress,
    ):
        key, integrator_key = jax.random.split(key)
        slow = slow_samples[source_row]
        problem = model.freeze(slow)
        result = conditional_integrator.integrate(
            problem,
            state=IntegratorState(random_key=integrator_key),
        )
        if result.samples is None or result.log_weights is None:
            raise TypeError(
                f"{conditional_integrator.method} does not return conditional samples and weights"
            )

        candidates = jnp.asarray(result.samples, dtype=float)
        log_weights = jnp.ravel(jnp.asarray(result.log_weights, dtype=float))
        if candidates.ndim != 2 or candidates.shape != (len(log_weights), problem.dim):
            raise ValueError(
                f"invalid conditional sample shapes at slow source index {source_row}"
            )
        finite = jnp.isfinite(log_weights)
        if not bool(jnp.any(finite)):
            raise RuntimeError(
                f"no finite conditional weights at slow source index {source_row}"
            )
        all_log_weights = jnp.where(finite, log_weights, -jnp.inf)
        ess = effective_sample_size(all_log_weights)
        ess_fraction = ess / len(all_log_weights)
        candidates = candidates[finite]
        log_weights = log_weights[finite]
        conditional_weights = jnp.exp(normalised_log_weights(log_weights))
        max_weight = float(jnp.max(conditional_weights))
        if ess < min_ess:
            raise RuntimeError(
                f"conditional ESS {ess:.1f} is below the hard minimum {min_ess:.1f} "
                f"at slow source index {source_row}; ESS/N={ess_fraction:.4f}, "
                f"max normalized weight={max_weight:.4f}"
            )
        is_low_ess = ess_fraction < warn_ess_fraction
        if is_low_ess and low_ess_action != "ignore":
            message = (
                f"conditional ESS/N {ess_fraction:.4f} is below the warning threshold "
                f"{warn_ess_fraction:.4f} at slow source index {source_row}; "
                f"ESS={ess:.1f}, max normalized weight={max_weight:.4f}"
            )
            if low_ess_action == "raise":
                raise RuntimeError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)

        mixture_weight = float(count) / n_slow
        recovered_slow.append(
            jnp.broadcast_to(slow, (len(candidates), len(model.slow_names)))
        )
        recovered_fast.append(candidates)
        recovered_weights.append(mixture_weight * conditional_weights)
        recovered_sources.append(jnp.full(len(candidates), source_row, dtype=int))
        conditional_ess.append(ess)
        conditional_ess_fraction.append(ess_fraction)
        max_normalized_weight.append(max_weight)
        low_ess.append(is_low_ess)
        in_box_fraction.append(result.diagnostics.get("in_box_fraction", jnp.nan))
        n_conditional_candidates.append(len(candidates))

    weights = jnp.concatenate(recovered_weights)
    diagnostics = {
        "method": conditional_integrator.method,
        "n_slow_draws": int(n_slow),
        "n_unique_slow": int(len(source_rows)),
        "n_joint_draws": int(len(weights)),
        "min_ess": float(min_ess),
        "warn_ess_fraction": float(warn_ess_fraction),
        "low_ess_action": low_ess_action,
        "source_indices": jnp.asarray(source_rows, dtype=int),
        "source_counts": jnp.asarray(source_counts, dtype=int),
        "n_conditional_candidates": jnp.asarray(n_conditional_candidates, dtype=int),
        "conditional_ess": jnp.asarray(conditional_ess, dtype=float),
        "conditional_ess_fraction": jnp.asarray(conditional_ess_fraction, dtype=float),
        "max_normalized_weight": jnp.asarray(max_normalized_weight, dtype=float),
        "low_ess": jnp.asarray(low_ess, dtype=bool),
        "low_ess_source_indices": jnp.asarray(source_rows[low_ess], dtype=int),
        "n_low_ess": int(np.sum(low_ess)),
        "in_box_fraction": jnp.asarray(in_box_fraction, dtype=float),
    }
    return ResamplingResult(
        slow_samples=jnp.concatenate(recovered_slow),
        fast_samples=jnp.concatenate(recovered_fast),
        weights=weights / jnp.sum(weights),
        source_indices=jnp.concatenate(recovered_sources),
        diagnostics=diagnostics,
    )
