"""Likelihood and model helpers."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from marg_fast_slow.integrators.base import FastIntegrator
from marg_fast_slow.integrators.factory import build_integrator
from marg_fast_slow.types import (
    FastProblem,
    FastSlowModel,
    IntegrationFailure,
    IntegratorState,
    MarginalResult,
)
from marg_fast_slow.utils import (
    bounds_from_mapping,
    bounds_midpoint,
    ensure_bounds,
    persistent_jit as _persistent_jit,
)


def _json_compatible(value: Any) -> Any:
    """Convert NumPy/JAX values to objects accepted by ``json.dumps``."""

    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]

    array = np.asarray(value)
    if array.ndim == 0:
        return _json_compatible(array.item())
    return array.tolist()


@dataclass
class IntegratorDiagnosticRecorder:
    """Append one JSON record for each marginal-likelihood evaluation.

    The file is opened only while writing a completed record, so every line is
    flushed to disk immediately. Raw importance samples and weights are not
    recorded; their scalar summaries already live in ``result.diagnostics``.
    """

    path: str | Path
    overwrite: bool = True

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.overwrite:
            self.path.write_text("", encoding="utf-8")
        self._lock = threading.Lock()
        self._n_records = 0

    @property
    def n_records(self) -> int:
        return self._n_records

    def record(
        self,
        *,
        slow_names: Sequence[str],
        slow_params,
        problem: FastProblem | None,
        result: MarginalResult | None,
        elapsed_seconds: float,
        error: BaseException | None = None,
        evaluation_diagnostics: Mapping[str, Any] | None = None,
    ) -> None:
        """Write a successful result or a failed evaluation to the JSONL file."""

        slow = np.asarray(slow_params, dtype=float)
        if slow.shape != (len(slow_names),):
            raise ValueError("slow_params shape must match slow_names")

        record: dict[str, Any] = {
            "status": "error" if error is not None else "success",
            "elapsed_seconds": float(elapsed_seconds),
        }
        record.update(
            {str(name): float(value) for name, value in zip(slow_names, slow)}
        )
        for key, value in (evaluation_diagnostics or {}).items():
            output_key = key if key not in record else f"diagnostic_{key}"
            record[output_key] = _json_compatible(value)

        if result is not None:
            record.update(
                {
                    "method": result.method,
                    "logz": float(result.logz),
                    "logz_err": (
                        None
                        if result.logz_err is None
                        else float(result.logz_err)
                    ),
                }
            )
            reserved = set(record)
            for key, value in result.diagnostics.items():
                output_key = key if key not in reserved else f"diagnostic_{key}"
                record[output_key] = _json_compatible(value)

            if problem is not None and result.mode is not None:
                mode = np.asarray(result.mode, dtype=float)
                if mode.shape == (len(problem.names),):
                    record.update(
                        {
                            f"fast_mode_{name}": float(value)
                            for name, value in zip(problem.names, mode)
                        }
                    )

        if error is not None:
            record.update(
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                }
            )
            if isinstance(error, IntegrationFailure):
                record["integration_failure_reason"] = error.reason
                for key, value in error.diagnostics.items():
                    output_key = key if key not in record else f"failure_{key}"
                    record[output_key] = _json_compatible(value)

        with self._lock:
            record = {"evaluation": self._n_records, **record}
            line = json.dumps(_json_compatible(record))
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            self._n_records += 1


def build_diagnostic_recorder(
    settings: Any,
) -> IntegratorDiagnosticRecorder | None:
    """Build an optional JSONL recorder from a path, mapping, or instance."""

    if settings is None or settings is False:
        return None
    if isinstance(settings, IntegratorDiagnosticRecorder):
        return settings
    if isinstance(settings, (str, Path)):
        options: dict[str, Any] = {"path": settings}
    elif isinstance(settings, Mapping):
        options = dict(settings)
    else:
        raise TypeError(
            "diagnostics must be false, a path, a mapping with a path, or an "
            "IntegratorDiagnosticRecorder"
        )

    enabled = options.pop("enabled", True)
    if not isinstance(enabled, bool):
        raise TypeError("diagnostics.enabled must be a boolean")
    if not enabled:
        return None

    path = options.pop("path", None)
    overwrite = options.pop("overwrite", True)
    if options:
        raise ValueError(
            "unknown diagnostics options: " + ", ".join(sorted(options))
        )
    if path is None or not str(path).strip():
        raise ValueError(
            "diagnostics.path is required when diagnostics are enabled"
        )
    if not isinstance(overwrite, bool):
        raise TypeError("diagnostics.overwrite must be a boolean")
    return IntegratorDiagnosticRecorder(path=path, overwrite=overwrite)


def evaluate_marginal(
    make_problem: Callable[[], FastProblem],
    integrator: FastIntegrator,
    *,
    state: IntegratorState | None = None,
    logz_offset: float = 0.0,
    recorder: IntegratorDiagnosticRecorder | None = None,
    slow_point: Callable[[], tuple[Sequence[str], Any]] | None = None,
    setup_time_key: str = "fast_problem_setup_seconds",
    error_prefix: str = "Fast-parameter marginalisation",
) -> MarginalResult:
    """Run one timed, validated marginal-likelihood evaluation.

    Shared by :class:`MarginalizedLogLikelihood` and
    :class:`~marg_fast_slow.cobaya_likelihoods.MarginalizedCobayaLikelihood`.
    """

    start = time.perf_counter()
    problem: FastProblem | None = None
    integration_start: float | None = None
    try:
        problem = make_problem()
        integration_start = time.perf_counter()
        result = integrator.integrate(problem, state=state)
        finished = time.perf_counter()
        diagnostics = dict(result.diagnostics)
        diagnostics.update(
            {
                setup_time_key: integration_start - start,
                "fast_integration_seconds": finished - integration_start,
                "slow_point_evaluation_seconds": finished - start,
            }
        )
        logz = float(result.logz + logz_offset)
        # The offset leaves conditional samples and weights unchanged.
        result = replace(result, logz=logz, diagnostics=diagnostics)
        if math.isnan(logz) or logz == math.inf:
            raise IntegrationFailure(
                f"{error_prefix} returned an invalid log value",
                reason="invalid_marginal_loglike",
                diagnostics=dict(result.diagnostics),
            )
    except Exception as error:
        if recorder is not None and slow_point is not None:
            failed = time.perf_counter()
            slow_names, slow_params = slow_point()
            recorder.record(
                slow_names=slow_names,
                slow_params=slow_params,
                problem=problem,
                result=None,
                elapsed_seconds=failed - start,
                error=error,
                evaluation_diagnostics={
                    setup_time_key: (integration_start or failed) - start,
                    "fast_integration_seconds": (
                        failed - integration_start
                        if integration_start is not None
                        else 0.0
                    ),
                    "slow_point_evaluation_seconds": failed - start,
                },
            )
        raise
    if recorder is not None and slow_point is not None:
        slow_names, slow_params = slow_point()
        recorder.record(
            slow_names=slow_names,
            slow_params=slow_params,
            problem=problem,
            result=result,
            elapsed_seconds=finished - start,
        )
    return result


@dataclass
class GaussianCovModel:
    """Joint Gaussian model with a slow/fast parameter split.

    The joint density is evaluated in the named parameter ordering supplied by
    ``param_names``.  By default it is unnormalised, matching the legacy example
    scripts.  Set ``normalised=True`` if the full Gaussian normalisation should
    be included in the joint log-density.
    """

    mean: object
    covariance: object
    param_names: Sequence[str]
    slow_names: Sequence[str]
    fast_names: Sequence[str]
    bounds: Mapping[str, tuple[float, float]] | object | None = None
    labels: Mapping[str, str] | None = None
    n_sigma_bounds: float = 6.0
    normalised: bool = False

    def __post_init__(self) -> None:
        self.mean = jnp.asarray(self.mean, dtype=float)
        self.covariance = jnp.asarray(self.covariance, dtype=float)
        self.param_names = tuple(self.param_names)
        self.slow_names = tuple(self.slow_names)
        self.fast_names = tuple(self.fast_names)
        if self.mean.shape != (len(self.param_names),):
            raise ValueError("mean shape must match param_names")
        if self.covariance.shape != (
            len(self.param_names),
            len(self.param_names),
        ):
            raise ValueError("covariance shape must match param_names")

        self.slow_idx = tuple(
            self.param_names.index(p) for p in self.slow_names
        )
        self.fast_idx = tuple(
            self.param_names.index(p) for p in self.fast_names
        )
        slow_idx = jnp.array(self.slow_idx)
        fast_idx = jnp.array(self.fast_idx)
        self.precision = jnp.linalg.inv(self.covariance)
        self.P_ss = self.precision[jnp.ix_(slow_idx, slow_idx)]
        self.P_sf = self.precision[jnp.ix_(slow_idx, fast_idx)]
        self.P_fs = self.precision[jnp.ix_(fast_idx, slow_idx)]
        self.P_ff = self.precision[jnp.ix_(fast_idx, fast_idx)]
        self.P_ff_inv = jnp.linalg.inv(self.P_ff)
        self.mu_s = self.mean[slow_idx]
        self.mu_f = self.mean[fast_idx]
        sign, logdet_cov = jnp.linalg.slogdet(self.covariance)
        if bool(sign <= 0):
            raise ValueError("covariance must be positive definite")
        self.joint_lognorm = (
            -0.5 * (len(self.param_names) * jnp.log(2.0 * jnp.pi) + logdet_cov)
            if self.normalised
            else 0.0
        )
        self.labels = dict(
            self.labels or {name: name for name in self.param_names}
        )

        if self.bounds is None:
            sigma = jnp.sqrt(jnp.diag(self.covariance))
            bounds_map = {
                name: (
                    float(self.mean[i] - self.n_sigma_bounds * sigma[i]),
                    float(self.mean[i] + self.n_sigma_bounds * sigma[i]),
                )
                for i, name in enumerate(self.param_names)
            }
        elif isinstance(self.bounds, Mapping):
            bounds_map = dict(self.bounds)
        else:
            arr = ensure_bounds(self.bounds, ndim=len(self.param_names))
            bounds_map = {
                name: (float(arr[i, 0]), float(arr[i, 1]))
                for i, name in enumerate(self.param_names)
            }
        self.bounds_map = bounds_map
        self.slow_bounds = bounds_from_mapping(self.slow_names, self.bounds_map)
        self.fast_bounds = bounds_from_mapping(self.fast_names, self.bounds_map)
        self.slow_labels = tuple(self.labels.get(p, p) for p in self.slow_names)
        self.fast_labels = tuple(self.labels.get(p, p) for p in self.fast_names)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self.slow_names + self.fast_names

    @property
    def joint_bounds(self):
        return jnp.vstack([self.slow_bounds, self.fast_bounds])

    @property
    def joint_labels(self) -> tuple[str, ...]:
        return self.slow_labels + self.fast_labels

    def assemble(self, slow_params, fast_params):
        theta = jnp.empty(len(self.param_names), dtype=float)
        theta = theta.at[jnp.array(self.slow_idx)].set(
            jnp.asarray(slow_params, dtype=float)
        )
        theta = theta.at[jnp.array(self.fast_idx)].set(
            jnp.asarray(fast_params, dtype=float)
        )
        return theta

    def logpost_full(self, theta) -> float:
        delta = jnp.asarray(theta, dtype=float) - self.mean
        return float(self.joint_lognorm - 0.5 * delta @ self.precision @ delta)

    def logpost_slow_fast(self, slow_params, fast_params) -> float:
        return self.logpost_full(self.assemble(slow_params, fast_params))

    def conditional_fast(self, slow_params):
        ds = jnp.asarray(slow_params, dtype=float) - self.mu_s
        mean = self.mu_f - self.P_ff_inv @ self.P_fs @ ds
        log_peak = self.logpost_slow_fast(slow_params, mean)
        return mean, self.P_ff_inv, float(log_peak)

    def optimizer_coordinates(self, slow_params, slow_names, fast_bounds=None):
        """Return conditional mean and marginal scales for a bounded optimizer.

        ``slow_names`` may contain parameters absent from the reference Gaussian.
        This lets an LCDM preconditioner be reused by cosmological extensions as
        long as all of its original slow parameters are still present.
        """

        slow_names = tuple(slow_names)
        missing = set(self.slow_names) - set(slow_names)
        if missing:
            raise ValueError(
                "model is missing preconditioner slow parameters: "
                f"{sorted(missing)}"
            )
        slow_params = jnp.asarray(slow_params, dtype=float)
        if slow_params.shape != (len(slow_names),):
            raise ValueError("slow_params shape must match slow_names")
        shared_slow = slow_params[
            jnp.asarray([slow_names.index(name) for name in self.slow_names])
        ]
        mean, covariance, _ = self.conditional_fast(shared_slow)
        scale = jnp.sqrt(jnp.clip(jnp.diag(covariance), 1.0e-300))
        if fast_bounds is not None:
            bounds = ensure_bounds(fast_bounds, ndim=len(self.fast_names))
            width = bounds[:, 1] - bounds[:, 0]
            margin = 1.0e-8 * width
            mean = jnp.clip(mean, bounds[:, 0] + margin, bounds[:, 1] - margin)
            scale = jnp.minimum(scale, width)
        return mean, scale

    def analytic_marginal_logl(self, slow_params) -> float:
        _, cov, log_peak = self.conditional_fast(slow_params)
        logdet = jnp.linalg.slogdet(cov)[1]
        return float(
            log_peak
            + 0.5 * len(self.fast_names) * jnp.log(2.0 * jnp.pi)
            + 0.5 * logdet
        )

    def logpost_joint_ordered(self, theta) -> float:
        theta = jnp.asarray(theta, dtype=float)
        ns = len(self.slow_names)
        return self.logpost_slow_fast(theta[:ns], theta[ns:])

    def freeze(self, slow_params) -> FastProblem:
        slow_params = jnp.asarray(slow_params, dtype=float)
        ds = slow_params - self.mu_s
        gaussian_mean, gaussian_cov, gaussian_log_peak = self.conditional_fast(
            slow_params
        )
        joint_lognorm = float(self.joint_lognorm)

        def log_density(fast_params):
            df = jnp.asarray(fast_params) - self.mu_f
            quad = (
                ds @ self.P_ss @ ds
                + 2.0 * ds @ self.P_sf @ df
                + df @ self.P_ff @ df
            )
            return joint_lognorm - 0.5 * quad

        return FastProblem(
            names=self.fast_names,
            log_density=log_density,
            bounds=self.fast_bounds,
            reference=gaussian_mean,
            metadata={
                "slow_params": slow_params,
                "gaussian_mean": gaussian_mean,
                "gaussian_covariance": gaussian_cov,
                "gaussian_log_peak": gaussian_log_peak,
                "analytic_logz": lambda: self.analytic_marginal_logl(
                    slow_params
                ),
            },
        )


def _resolve_bounds(names: Sequence[str], bounds: Any):
    if bounds is None:
        return None
    if isinstance(bounds, Mapping):
        return bounds_from_mapping(names, bounds)
    return ensure_bounds(bounds, ndim=len(names))


def _resolve_labels(
    names: Sequence[str],
    labels: Sequence[str] | Mapping[str, str] | None,
) -> tuple[str, ...]:
    if labels is None:
        return tuple(names)
    if isinstance(labels, Mapping):
        return tuple(str(labels.get(name, name)) for name in names)
    resolved = tuple(map(str, labels))
    if len(resolved) != len(names):
        raise ValueError("labels length must match parameter names")
    return resolved


class JaxFastConditional:
    """Compiled JAX conditional with padded fixed-size batching.

    Compiles ``log_density(context, fast)`` once along with its fast-space
    value-and-gradient, gradient, Hessian, and batched ``vmap`` evaluator.
    When ``persistent_jit=True`` (default), compiled executables survive
    ``jax.clear_caches()``.
    """

    def __init__(
        self,
        log_density: Callable[[Any, Any], Any],
        *,
        fast_reference: Any,
        batch_size: int = 256,
        persistent_jit: bool = True,
    ) -> None:
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.fast_reference = jnp.asarray(fast_reference, dtype=float)
        if self.fast_reference.ndim != 1:
            raise ValueError("fast_reference must be one-dimensional")
        self.persistent_jit = bool(persistent_jit)

        jit_fn = _persistent_jit if self.persistent_jit else jax.jit
        self.log_density = jit_fn(log_density)
        self.value_and_gradient = jit_fn(
            jax.value_and_grad(log_density, argnums=1)
        )
        self.gradient = jit_fn(jax.grad(log_density, argnums=1))
        self.hessian = jit_fn(jax.hessian(log_density, argnums=1))
        self.batch_log_density = jit_fn(
            jax.vmap(log_density, in_axes=(None, 0))
        )

    def evaluate_batch(self, context: Any, points: Any):
        points = jnp.asarray(points, dtype=float)
        dim = int(self.fast_reference.shape[0])
        values = []
        for start in range(0, len(points), self.batch_size):
            chunk = points[start : start + self.batch_size]  # noqa: E203
            n_chunk = len(chunk)
            if n_chunk < self.batch_size:
                padding = jnp.broadcast_to(
                    self.fast_reference,
                    (self.batch_size - n_chunk, dim),
                )
                chunk = jnp.concatenate((chunk, padding))
            values.append(self.batch_log_density(context, chunk)[:n_chunk])
        return (
            jnp.concatenate(values) if values else jnp.empty((0,), dtype=float)
        )

    def bind(
        self,
        context: Any,
        *,
        names: Sequence[str],
        bounds: Any | None = None,
        reference: Any | None = None,
        coordinate_scale: Any | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> FastProblem:
        """Freeze ``context`` into a :class:`FastProblem` with JAX grad/hess."""

        return FastProblem(
            names=names,
            log_density=lambda fast: self.log_density(context, fast),
            bounds=bounds,
            reference=(
                self.fast_reference if reference is None else reference
            ),
            coordinate_scale=coordinate_scale,
            batch_log_density=lambda points: self.evaluate_batch(
                context, points
            ),
            value_and_gradient=lambda fast: self.value_and_gradient(
                context, fast
            ),
            gradient=lambda fast: self.gradient(context, fast),
            hessian=lambda fast: self.hessian(context, fast),
            metadata=dict(metadata or {}),
        )


class JaxFastSlowModel:
    """Generic JAX fast/slow model implementing :class:`FastSlowModel`.

    Can be instantiated directly with ``log_density`` (and optional
    ``theory``), or subclassed by overriding :meth:`compute_theory` and/or
    :meth:`fast_log_density`.

    - Direct form: ``log_density(slow_params, fast_params) -> scalar``.
    - Two-stage form: ``theory(slow_params) -> context`` runs once per
      :meth:`freeze`, then ``log_density(context, fast_params) -> scalar`` is
      differentiated and batched over ``fast_params`` via
      :class:`JaxFastConditional`.
    """

    def __init__(
        self,
        log_density: Callable[[Any, Any], Any] | None = None,
        *,
        slow_names: Sequence[str],
        fast_names: Sequence[str],
        fast_bounds: Mapping[str, tuple[float, float]] | Any | None = None,
        fast_reference: Any | None = None,
        theory: Callable[[Any], Any] | None = None,
        slow_bounds: Mapping[str, tuple[float, float]] | Any | None = None,
        slow_labels: Sequence[str] | Mapping[str, str] | None = None,
        fast_labels: Sequence[str] | Mapping[str, str] | None = None,
        coordinate_scale: Any | None = None,
        batch_size: int = 256,
        persistent_jit: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.slow_names = tuple(map(str, slow_names))
        self.fast_names = tuple(map(str, fast_names))
        self.slow_labels = _resolve_labels(self.slow_names, slow_labels)
        self.fast_labels = _resolve_labels(self.fast_names, fast_labels)
        self.slow_bounds = _resolve_bounds(self.slow_names, slow_bounds)
        self.fast_bounds = _resolve_bounds(self.fast_names, fast_bounds)

        if fast_reference is None:
            reference = (
                bounds_midpoint(self.fast_bounds)
                if self.fast_bounds is not None
                else jnp.zeros(len(self.fast_names), dtype=float)
            )
        else:
            reference = jnp.asarray(fast_reference, dtype=float)
        if reference.shape != (len(self.fast_names),):
            raise ValueError("fast_reference must have shape (n_fast,)")
        self.fast_reference = reference

        self.coordinate_scale = (
            None
            if coordinate_scale is None
            else jnp.asarray(coordinate_scale, dtype=float)
        )
        self._theory = theory
        self._log_density_fn = log_density
        self._metadata = dict(metadata or {})

        if (
            log_density is None
            and type(self).fast_log_density is JaxFastSlowModel.fast_log_density
        ):
            raise TypeError(
                "provide log_density=... or override fast_log_density()"
            )
        compiled_target = (
            log_density if log_density is not None else self.fast_log_density
        )
        self._conditional = JaxFastConditional(
            compiled_target,
            fast_reference=self.fast_reference,
            batch_size=batch_size,
            persistent_jit=persistent_jit,
        )

    def compute_theory(self, slow_params: Any) -> Any:
        """Map ``slow_params`` to the context passed to ``fast_log_density``."""

        if self._theory is not None:
            return self._theory(slow_params)
        return jnp.asarray(slow_params, dtype=float)

    def fast_log_density(self, context: Any, fast_params: Any) -> Any:
        """Evaluate the unnormalised fast log-density for frozen ``context``."""

        if self._log_density_fn is None:
            raise NotImplementedError(
                "provide log_density=... or override fast_log_density()"
            )
        return self._log_density_fn(context, fast_params)

    def freeze(self, slow_params: Any) -> FastProblem:
        """Freeze ``slow_params`` into a :class:`FastProblem`."""

        slow = jnp.asarray(slow_params, dtype=float)
        if slow.shape != (len(self.slow_names),):
            raise ValueError("slow_params shape must match slow_names")
        context = self.compute_theory(slow)
        problem_metadata = dict(self._metadata)
        problem_metadata["slow_params"] = slow
        return self._conditional.bind(
            context,
            names=self.fast_names,
            bounds=self.fast_bounds,
            reference=self.fast_reference,
            coordinate_scale=self.coordinate_scale,
            metadata=problem_metadata,
        )


@dataclass
class MarginalizedLogLikelihood:
    """Callable slow-only likelihood from a fast/slow model and integrator."""

    model: FastSlowModel
    integrator: FastIntegrator | str | Mapping[str, Any] = "bounded_laplace_is"
    keep_state: bool = True
    diagnostic_recorder: (
        IntegratorDiagnosticRecorder
        | str
        | Path
        | Mapping[str, Any]
        | bool
        | None
    ) = None
    # Constant added to every returned log marginal likelihood. The integrators
    # compute the *unnormalised* fast integral int_B exp(l_s(f)) df, i.e. the
    # marginal without the flat fast-prior normalisation 1/V_fast. Set
    # logz_offset = -log V_fast to turn logz into the proper prior-normalised
    # marginal likelihood, so BOBE's evidence matches a Cobaya/PolyChord run
    # over the full slow+fast space (which normalises every prior). Default 0.0
    # keeps the legacy unnormalised convention.
    logz_offset: float = 0.0

    def __post_init__(self) -> None:
        self.integrator = build_integrator(self.integrator)
        self.diagnostic_recorder = build_diagnostic_recorder(
            self.diagnostic_recorder
        )
        self.state: IntegratorState | None = None
        self.last_result: MarginalResult | None = None

    def evaluate(self, slow_params) -> MarginalResult:
        slow = jnp.asarray(slow_params, dtype=float)
        state = self.state if self.keep_state else None
        result = evaluate_marginal(
            lambda: self.model.freeze(slow),
            self.integrator,
            state=state,
            logz_offset=self.logz_offset,
            recorder=self.diagnostic_recorder,
            slow_point=lambda: (self.model.slow_names, slow),
            setup_time_key="model_freeze_seconds",
        )
        if self.keep_state:
            self.state = result.state
        self.last_result = result
        return result

    def __call__(self, slow_params) -> float:
        return float(self.evaluate(slow_params).logz)


def gaussian_from_samples(
    samples,
    weights,
    param_names: Sequence[str],
    slow_names: Sequence[str],
    fast_names: Sequence[str],
    *,
    mean=None,
    labels: Mapping[str, str] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    normalised: bool = False,
    **kwargs,
) -> GaussianCovModel:
    samples = jnp.asarray(samples, dtype=float)
    weights = jnp.asarray(weights, dtype=float)
    weights = weights / jnp.sum(weights)
    weighted_mean = weights @ samples
    delta = samples - weighted_mean
    denom = 1.0 - jnp.sum(weights**2)
    covariance = (delta * weights[:, None]).T @ delta / denom
    return GaussianCovModel(
        mean=weighted_mean if mean is None else jnp.asarray(mean, dtype=float),
        covariance=covariance,
        param_names=param_names,
        slow_names=slow_names,
        fast_names=fast_names,
        labels=labels,
        bounds=bounds,
        normalised=normalised,
        **kwargs,
    )


def load_gaussian_from_chain(
    chain_root: str,
    slow_names: Sequence[str],
    fast_names: Sequence[str],
    *,
    ignore_rows: float = 0.3,
    **kwargs,
) -> GaussianCovModel:
    """Build a Gaussian model from a GetDist chain root."""

    from getdist import loadMCSamples

    names = list(slow_names) + list(fast_names)
    samples = loadMCSamples(chain_root, settings={"ignore_rows": ignore_rows})
    mean = jnp.array([samples.mean(name) for name in names], dtype=float)
    covariance = samples.cov(names)
    labels = {
        name: samples.getParamNames().parWithName(name).label for name in names
    }
    return GaussianCovModel(
        mean=mean,
        covariance=covariance,
        param_names=names,
        slow_names=slow_names,
        fast_names=fast_names,
        labels=labels,
        **kwargs,
    )


def load_gaussian_from_covmat(
    covmat_file: str,
    chain_root: str,
    slow_names: Sequence[str],
    fast_names: Sequence[str],
    *,
    rename: Mapping[str, str] | None = None,
    ignore_rows: float = 0.3,
    **kwargs,
) -> GaussianCovModel:
    """Build a named Gaussian from a CosmoMC/Cobaya covariance and chain mean."""

    from getdist import loadMCSamples

    with open(covmat_file, encoding="utf-8") as handle:
        header = handle.readline().strip()
    if not header.startswith("#"):
        raise ValueError(
            f"covariance file has no parameter header: {covmat_file}"
        )

    source_names = header[1:].split()
    covariance = np.atleast_2d(np.loadtxt(covmat_file))
    if covariance.shape != (len(source_names), len(source_names)):
        raise ValueError("covariance shape does not match its parameter header")

    rename = dict(rename or {})
    target_names = [rename.get(name, name) for name in source_names]
    if len(set(target_names)) != len(target_names):
        raise ValueError(
            "renaming produces duplicate covariance parameter names"
        )

    names = list(slow_names) + list(fast_names)
    missing = set(names) - set(target_names)
    if missing:
        raise KeyError(f"parameters missing from covariance: {sorted(missing)}")
    indices = [target_names.index(name) for name in names]
    covariance = covariance[np.ix_(indices, indices)]

    samples = loadMCSamples(
        chain_root,
        no_cache=True,
        settings={"ignore_rows": ignore_rows},
    )
    chain_names = samples.getParamNames().list()
    source_for_target = {
        target_names[index]: source_names[index]
        for index in range(len(source_names))
    }
    missing = {
        source_for_target[name]
        for name in names
        if source_for_target[name] not in chain_names
    }
    if missing:
        raise KeyError(
            f"parameters missing from reference chain: {sorted(missing)}"
        )
    mean = np.asarray(
        [samples.mean(source_for_target[name]) for name in names],
        dtype=float,
    )
    labels = {
        name: samples.getParamNames().parWithName(source_for_target[name]).label
        for name in names
    }
    return GaussianCovModel(
        mean=mean,
        covariance=covariance,
        param_names=names,
        slow_names=slow_names,
        fast_names=fast_names,
        labels=labels,
        **kwargs,
    )
