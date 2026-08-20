"""Nautilus nested sampling over finite fast-parameter bounds."""

from __future__ import annotations

import math

import jax
import numpy as np

from marg_fast_slow.types import FastProblem, IntegratorState, MarginalResult

from .base import FastIntegrator


class NautilusIntegrator(FastIntegrator):
    """Nautilus estimate of a bounded fast-space integral.

    Nautilus reports the evidence under a normalized uniform box prior.  This
    class adds the log box volume so that the result is the unnormalised
    integral returned by every other :class:`FastIntegrator`.
    """

    method = "nautilus"

    def __init__(
        self,
        *,
        n_live: int = 1_000,
        n_eff: int = 10_000,
        n_batch: int | None = None,
        seed: int = 0,
        discard_exploration: bool = True,
        verbose: bool = False,
    ) -> None:
        self.n_live = int(n_live)
        self.n_eff = int(n_eff)
        self.n_batch = None if n_batch is None else int(n_batch)
        self.seed = int(seed)
        self.discard_exploration = bool(discard_exploration)
        self.verbose = bool(verbose)

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        if problem.bounds is None:
            raise ValueError("NautilusIntegrator requires finite bounds")
        if problem.dim == 0:
            return MarginalResult(problem.evaluate([]), self.method, state=state)
        try:
            from nautilus import Sampler
        except ImportError as error:
            raise ImportError(
                "NautilusIntegrator requires the example-local 'nautilus' package. "
                "Install it in the environment used for this example."
            ) from error

        bounds = np.asarray(problem.bounds, dtype=float)
        lower, width = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
        log_volume = float(np.sum(np.log(width)))
        # Nautilus requires at least two dimensions.  An independent unit-width
        # auxiliary parameter preserves the one-dimensional evidence exactly.
        use_auxiliary_dimension = problem.dim == 1
        if use_auxiliary_dimension:
            lower = np.concatenate((lower, [0.0]))
            width = np.concatenate((width, [1.0]))

        def prior_transform(unit_points):
            return lower + np.asarray(unit_points, dtype=float) * width

        def log_likelihood(points):
            points = np.atleast_2d(points)
            return np.asarray(problem.evaluate_batch(points[:, : problem.dim]), dtype=float)

        seed = self.seed
        next_key = state.random_key if state is not None else None
        if next_key is not None:
            next_key, seed_key = jax.random.split(next_key)
            seed = int(
                jax.random.randint(
                    seed_key,
                    (),
                    minval=0,
                    maxval=np.iinfo(np.int32).max,
                )
            )

        sampler = Sampler(
            prior_transform,
            log_likelihood,
            n_dim=len(lower),
            n_live=self.n_live,
            n_batch=self.n_batch,
            vectorized=True,
            seed=seed,
        )
        sampler.run(
            n_eff=self.n_eff,
            discard_exploration=self.discard_exploration,
            verbose=self.verbose,
        )
        samples, log_weights, _ = sampler.posterior()
        samples = np.asarray(samples)[:, : problem.dim]
        logz_err = float(getattr(sampler, "log_z_err", float("nan")))
        next_state = IntegratorState(
            random_key=next_key,
            metadata=dict(state.metadata) if state is not None else {},
        )
        diagnostics = {
            "n_like": int(sampler.n_like),
            "n_live": self.n_live,
            "n_eff_target": self.n_eff,
            "seed": seed,
            "n_posterior_samples": int(len(samples)),
            "log_box_volume": log_volume,
            "nautilus_logz": float(sampler.log_z),
            "auxiliary_dimension": use_auxiliary_dimension,
        }
        return MarginalResult(
            logz=float(sampler.log_z + log_volume),
            logz_err=logz_err if math.isfinite(logz_err) else None,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            samples=samples,
            log_weights=log_weights,
        )
