"""Likelihood and model helpers."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from marg_fast_slow.integrators.base import FastIntegrator
from marg_fast_slow.types import (
    FastProblem,
    FastSlowModel,
    IntegrationFailure,
    IntegratorState,
    MarginalResult,
)
from marg_fast_slow.utils import bounds_from_mapping, ensure_bounds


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
            line = json.dumps(_json_compatible(record), allow_nan=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
                stream.flush()
            self._n_records += 1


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
        return tuple(self.slow_names) + tuple(self.fast_names)

    @property
    def joint_bounds(self):
        return jnp.vstack([self.slow_bounds, self.fast_bounds])

    @property
    def joint_labels(self) -> tuple[str, ...]:
        return tuple(self.slow_labels) + tuple(self.fast_labels)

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
        mean, cov, log_peak = self.conditional_fast(slow_params)
        _ = mean
        sign, logdet = jnp.linalg.slogdet(cov)
        if bool(sign <= 0):
            raise ValueError("conditional covariance must be positive definite")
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


@dataclass
class MarginalizedLogLikelihood:
    """Callable slow-only likelihood from a fast/slow model and integrator."""

    model: FastSlowModel
    integrator: FastIntegrator
    keep_state: bool = True
    diagnostic_recorder: IntegratorDiagnosticRecorder | None = None
    # Constant added to every returned log marginal likelihood. The integrators
    # compute the *unnormalised* fast integral int_B exp(l_s(f)) df, i.e. the
    # marginal without the flat fast-prior normalisation 1/V_fast. Set
    # logz_offset = -log V_fast to turn logz into the proper prior-normalised
    # marginal likelihood, so BOBE's evidence matches a Cobaya/PolyChord run over
    # the full slow+fast space (which normalises every prior). Default 0.0 keeps
    # the legacy unnormalised convention.
    logz_offset: float = 0.0

    def __post_init__(self) -> None:
        self.state: IntegratorState | None = None
        self.last_result: MarginalResult | None = None

    def evaluate(self, slow_params) -> MarginalResult:
        slow_params = jnp.asarray(slow_params, dtype=float)
        problem: FastProblem | None = None
        start = time.perf_counter()
        try:
            problem = self.model.freeze(slow_params)
            freeze_finished = time.perf_counter()
            state = self.state if self.keep_state else None
            result = self.integrator.integrate(problem, state=state)
            integration_finished = time.perf_counter()
            diagnostics = dict(result.diagnostics)
            diagnostics.update(
                {
                    "model_freeze_seconds": freeze_finished - start,
                    "fast_integration_seconds": (
                        integration_finished - freeze_finished
                    ),
                }
            )
            result = replace(result, diagnostics=diagnostics)
            if self.logz_offset:
                # Prior-normalise the marginal likelihood. Only logz is shifted;
                # the fast-conditional samples/weights used by resampling are
                # left untouched (a constant shift cancels in their normalised
                # importance weights).
                result = replace(result, logz=result.logz + self.logz_offset)
        except Exception as error:
            if self.diagnostic_recorder is not None:
                self.diagnostic_recorder.record(
                    slow_names=self.model.slow_names,
                    slow_params=slow_params,
                    problem=problem,
                    result=None,
                    elapsed_seconds=time.perf_counter() - start,
                    error=error,
                )
            raise
        if self.keep_state:
            self.state = result.state
        self.last_result = result
        if self.diagnostic_recorder is not None:
            self.diagnostic_recorder.record(
                slow_names=self.model.slow_names,
                slow_params=slow_params,
                problem=problem,
                result=result,
                elapsed_seconds=time.perf_counter() - start,
            )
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
