"""Nested-sampling integrators over finite fast-parameter bounds."""

from __future__ import annotations

import logging
import math
import tempfile

import numpy as np

from marg_fast_slow.types import (
    FastProblem,
    IntegrationFailure,
    IntegratorState,
    MarginalResult,
)

from .base import FastIntegrator


def _box_geometry(bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(lower, width, log_volume)`` for a finite ``(dim, 2)`` box."""

    lower = bounds[:, 0]
    width = bounds[:, 1] - lower
    log_volume = float(np.sum(np.log(width)))
    return lower, width, log_volume


class NautilusIntegrator(FastIntegrator):
    """Nautilus estimate of a bounded fast-space integral.

    Nautilus reports the evidence under a normalized uniform box prior. This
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
        if self.n_live < 1:
            raise ValueError("n_live must be positive")
        if self.n_eff < 1:
            raise ValueError("n_eff must be positive")
        if self.n_batch is not None and self.n_batch < 1:
            raise ValueError("n_batch must be positive")

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        bounds = np.asarray(self._require_finite_bounds(problem), dtype=float)
        try:
            from nautilus import Sampler
        except ImportError as error:
            raise ImportError(
                "NautilusIntegrator requires the optional 'nautilus-sampler' "
                "package. Install it with: "
                "pip install 'marg-fast-slow[nautilus]'"
            ) from error

        lower, width, log_volume = _box_geometry(bounds)
        # Nautilus requires at least two dimensions. An independent unit-width
        # auxiliary parameter preserves the one-dimensional evidence exactly.
        use_auxiliary_dimension = problem.dim == 1
        if use_auxiliary_dimension:
            lower = np.concatenate((lower, [0.0]))
            width = np.concatenate((width, [1.0]))

        def prior_transform(unit_points):
            return lower + np.asarray(unit_points, dtype=float) * width

        def log_likelihood(points):
            points = np.atleast_2d(points)
            values = np.asarray(
                problem.evaluate_batch(points[:, : problem.dim]),
                dtype=float,
            )
            if np.any(np.isnan(values) | np.isposinf(values)):
                raise IntegrationFailure(
                    "NautilusIntegrator encountered a non-finite target "
                    "density",
                    reason="nonfinite_target_density",
                )
            return values

        seed, next_key = self._resolve_seed(self.seed, state)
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
        nautilus_logz = float(sampler.log_z)
        if not math.isfinite(nautilus_logz):
            raise IntegrationFailure(
                "NautilusIntegrator produced a non-finite evidence",
                reason="nonfinite_nautilus_logz",
                diagnostics={"n_like": int(sampler.n_like), "seed": seed},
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
            "nautilus_logz": nautilus_logz,
            "auxiliary_dimension": use_auxiliary_dimension,
        }
        return MarginalResult(
            logz=float(nautilus_logz + log_volume),
            logz_err=logz_err if math.isfinite(logz_err) else None,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            samples=samples,
            log_weights=log_weights,
        )


class NessaiIntegrator(FastIntegrator):
    """Nessai nested-sampling estimate of a bounded fast-space integral.

    Nessai reports the evidence under a normalized uniform box prior. This
    class adds the log box volume so that the result is the unnormalised
    integral returned by every other :class:`FastIntegrator`.
    """

    method = "nessai"

    def __init__(
        self,
        *,
        n_live: int = 1_000,
        importance_nested_sampler: bool = True,
        stopping: float | None = None,
        seed: int = 0,
        verbose: bool = False,
        **sampler_kwargs,
    ) -> None:
        self.n_live = int(n_live)
        self.importance_nested_sampler = bool(importance_nested_sampler)
        self.stopping = None if stopping is None else float(stopping)
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.sampler_kwargs = dict(sampler_kwargs)
        if self.n_live < 1:
            raise ValueError("n_live must be positive")
        if self.stopping is not None and (
            not math.isfinite(self.stopping) or self.stopping < 0.0
        ):
            raise ValueError("stopping must be finite and non-negative")

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        bounds = np.asarray(self._require_finite_bounds(problem), dtype=float)
        try:
            from nessai.flowsampler import FlowSampler
            from nessai.model import Model
        except ImportError as error:
            raise ImportError(
                "NessaiIntegrator requires the optional 'nessai' package. "
                "Install it with: pip install 'marg-fast-slow[nessai]'"
            ) from error

        lower, width, log_volume = _box_geometry(bounds)
        # Nessai requires at least two dimensions. An independent unit-width
        # auxiliary parameter preserves the one-dimensional evidence exactly.
        use_auxiliary_dimension = problem.dim == 1
        param_names = [f"p{i}" for i in range(problem.dim)]
        model_names = (
            [*param_names, "_aux"]
            if use_auxiliary_dimension
            else list(param_names)
        )
        model_bounds = {
            name: [float(lower[i]), float(lower[i] + width[i])]
            for i, name in enumerate(param_names)
        }
        if use_auxiliary_dimension:
            model_bounds["_aux"] = [0.0, 1.0]

        class _FastBoxModel(Model):
            allow_vectorised = True

            def __init__(self) -> None:
                self.names = model_names
                self.bounds = model_bounds

            def from_unit_hypercube(self, x):
                out = x.copy()
                for name in self.names:
                    lo, hi = self.bounds[name]
                    out[name] = lo + (hi - lo) * x[name]
                return out

            def to_unit_hypercube(self, x):
                out = x.copy()
                for name in self.names:
                    lo, hi = self.bounds[name]
                    out[name] = (x[name] - lo) / (hi - lo)
                return out

            def log_prior(self, x):
                with np.errstate(divide="ignore"):
                    log_p = np.log(self.in_bounds(x), dtype=float)
                return log_p - log_volume

            def log_likelihood(self, x):
                raw = self.unstructured_view(x)
                points = np.atleast_2d(raw)[:, : problem.dim]
                values = np.asarray(problem.evaluate_batch(points), dtype=float)
                if np.any(np.isnan(values) | np.isposinf(values)):
                    raise IntegrationFailure(
                        "NessaiIntegrator encountered a non-finite target "
                        "density",
                        reason="nonfinite_target_density",
                    )
                return values[0] if raw.ndim == 1 else values

        seed, next_key = self._resolve_seed(self.seed, state)
        kwargs = dict(self.sampler_kwargs)
        kwargs.setdefault("checkpointing", False)
        kwargs.setdefault("plot", False)
        if self.stopping is not None:
            if self.importance_nested_sampler:
                kwargs.setdefault("tolerance", self.stopping)
            else:
                kwargs.setdefault("stopping", self.stopping)
        if self.importance_nested_sampler and self.n_live <= 500:
            kwargs.setdefault("min_samples", max(1, self.n_live // 2))
        resume = kwargs.pop("resume", False)
        signal_handling = kwargs.pop("signal_handling", False)

        logger = logging.getLogger("nessai")
        previous_level = logger.level
        if not self.verbose:
            logger.setLevel(logging.ERROR)
        try:
            with tempfile.TemporaryDirectory(prefix="nessai_") as output_dir:
                model = _FastBoxModel()
                sampler = FlowSampler(
                    model,
                    output=output_dir,
                    importance_nested_sampler=self.importance_nested_sampler,
                    resume=resume,
                    signal_handling=signal_handling,
                    nlive=self.n_live,
                    seed=seed,
                    **kwargs,
                )
                sampler.run(plot=False, save=False)
        finally:
            if not self.verbose:
                logger.setLevel(previous_level)

        nessai_logz = float(sampler.log_evidence)
        if not math.isfinite(nessai_logz):
            raise IntegrationFailure(
                "NessaiIntegrator produced a non-finite evidence",
                reason="nonfinite_nessai_logz",
                diagnostics={
                    "n_like": int(model.likelihood_evaluations),
                    "seed": seed,
                },
            )
        posterior = sampler.posterior_samples
        if posterior is not None and len(posterior) > 0:
            samples = np.column_stack(
                [
                    np.asarray(posterior[name], dtype=float)
                    for name in param_names
                ]
            )
            log_weights = np.full(
                len(samples),
                -math.log(len(samples)),
                dtype=float,
            )
        else:
            samples = None
            log_weights = None
        logz_err = float(getattr(sampler, "log_evidence_error", float("nan")))
        next_state = IntegratorState(
            random_key=next_key,
            metadata=dict(state.metadata) if state is not None else {},
        )
        diagnostics = {
            "n_like": int(model.likelihood_evaluations),
            "n_live": self.n_live,
            "importance_nested_sampler": self.importance_nested_sampler,
            "seed": seed,
            "n_posterior_samples": (
                int(len(samples)) if samples is not None else 0
            ),
            "log_box_volume": log_volume,
            "nessai_logz": nessai_logz,
            "auxiliary_dimension": use_auxiliary_dimension,
        }
        return MarginalResult(
            logz=float(nessai_logz + log_volume),
            logz_err=logz_err if math.isfinite(logz_err) else None,
            method=self.method,
            diagnostics=diagnostics,
            state=next_state,
            samples=samples,
            log_weights=log_weights,
        )
