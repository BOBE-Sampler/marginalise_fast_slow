"""Shared base class, parameter helpers, and FastSlowModel bridge for Cobaya."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
import math
from typing import Any

import jax
import numpy as np
from scipy.stats import norm

try:
    from cobaya.likelihood import Likelihood
except ImportError as error:  # pragma: no cover - optional dependency guard
    raise ImportError(
        "MarginalizedCobayaLikelihood requires Cobaya. Install this package "
        "with `pip install .[cobaya]`."
    ) from error

from marg_fast_slow.integrators.base import FastIntegrator
from marg_fast_slow.integrators.factory import build_integrator
from marg_fast_slow.likelihoods import (
    JaxFastConditional,
    build_diagnostic_recorder,
    evaluate_marginal,
)
from marg_fast_slow.types import (
    FastProblem,
    IntegrationFailure,
    MarginalResult,
)
from marg_fast_slow.utils import (
    bounds_from_mapping,
    ensure_bounds,
    persistent_jit as _persistent_jit,
)

# Cobaya's default finite box confidence for unbounded Gaussian priors.
_NORMAL_BOUND_CONFIDENCE = 0.9999995


def normal_confidence_bounds(
    loc: float,
    scale: float,
    *,
    confidence: float = _NORMAL_BOUND_CONFIDENCE,
) -> tuple[float, float]:
    """Return Cobaya's finite confidence-interval box for a normal prior."""

    lo, hi = norm.interval(confidence, loc=loc, scale=scale)
    return (float(lo), float(hi))


def merge_nested_mapping(
    base: Mapping[str, Any],
    overrides: Mapping[str, Any] | None,
    name: str,
) -> dict[str, Any]:
    """Recursively merge ``overrides`` onto a deep copy of ``base``."""

    result = deepcopy(dict(base))
    if overrides is None:
        return result
    if not isinstance(overrides, Mapping):
        raise TypeError(f"{name} must be a mapping")

    def update(current, override):
        if isinstance(current, Mapping) and isinstance(override, Mapping):
            merged = deepcopy(dict(current))
            for nested_key, nested_value in override.items():
                merged[nested_key] = update(
                    merged.get(nested_key), nested_value
                )
            return merged
        return deepcopy(override)

    for key, value in overrides.items():
        result[str(key)] = update(result.get(key), value)
    return result


def resolve_normalization_mode(mode: str) -> str:
    """Validate and normalise the ``normalization`` option string."""

    resolved = str(mode).strip().lower()
    if resolved not in {"normalized", "raw"}:
        raise ValueError("normalization must be 'normalized' or 'raw'")
    return resolved


def parse_fast_parameters(
    settings: Mapping[str, Any],
    *,
    expected_names: Sequence[str] | None = None,
    require_prior: bool = False,
    source_label: str = "fast_parameters",
) -> dict[str, Any]:
    """Validate and unpack a fast-parameter configuration mapping.

    Accepts ``reference``/``ref`` and bounds specified via ``bounds: [lo, hi]``,
    top-level ``min``/``max``, ``prior: {min, max}``, or (for ``dist: norm``)
    Cobaya's default ``0.9999995`` confidence box.
    """

    if expected_names is not None:
        names = tuple(map(str, expected_names))
        mismatch = set(settings) ^ set(names)
        if mismatch:
            missing = sorted(set(names) - set(settings))
            extra = sorted(set(settings) - set(names))
            raise ValueError(
                f"fast parameter configuration does not match {source_label}; "
                f"missing={missing}, extra={extra}"
            )
    else:
        names = tuple(map(str, settings))

    references: list[float] = []
    bounds: list[tuple[float, float]] = []
    normal_indices: list[int] = []
    normal_names: list[str] = []
    normal_locs: list[float] = []
    normal_scales: list[float] = []
    uniform_names: list[str] = []
    uniform_log_volume = 0.0

    for index, name in enumerate(names):
        setting = settings[name]
        if not isinstance(setting, Mapping):
            raise TypeError(f"fast parameter {name!r} must be a mapping")
        raw_reference = setting.get("reference", setting.get("ref"))
        if raw_reference is None:
            raise ValueError(
                f"fast parameter {name!r} requires a reference/ref value"
            )

        prior = setting.get("prior")
        if require_prior and not isinstance(prior, Mapping):
            raise ValueError(f"fast parameter {name!r} needs a prior mapping")
        distribution = (
            str(prior.get("dist", "uniform")).strip().lower()
            if isinstance(prior, Mapping)
            else None
        )

        if "bounds" in setting and setting["bounds"] is not None:
            parameter_bounds = setting["bounds"]
            if (
                not isinstance(parameter_bounds, Sequence)
                or len(parameter_bounds) != 2
            ):
                raise ValueError(
                    f"fast parameter {name!r} needs two finite bounds"
                )
            lower, upper = parameter_bounds
        elif isinstance(prior, Mapping):
            lower = prior.get("min", setting.get("min"))
            upper = prior.get("max", setting.get("max"))
            if (
                (lower is None or upper is None)
                and distribution == "norm"
                and "loc" in prior
                and "scale" in prior
            ):
                lower, upper = normal_confidence_bounds(
                    float(prior["loc"]), float(prior["scale"])
                )
        else:
            lower, upper = setting.get("min"), setting.get("max")

        if lower is None or upper is None:
            raise ValueError(
                f"fast parameter {name!r} requires finite min/max bounds"
            )

        reference, lower, upper = map(float, (raw_reference, lower, upper))
        if not np.all(np.isfinite([reference, lower, upper])) or lower >= upper:
            raise ValueError(f"fast parameter {name!r} has invalid values")
        if not lower <= reference <= upper:
            raise ValueError(
                f"fast parameter {name!r} reference is outside its bounds"
            )

        if require_prior:
            assert isinstance(prior, Mapping)
            if distribution == "uniform":
                prior_lower = float(prior.get("min", lower))
                prior_upper = float(prior.get("max", upper))
                if not np.allclose(
                    [prior_lower, prior_upper],
                    [lower, upper],
                    rtol=0.0,
                    atol=0.0,
                ):
                    raise ValueError(
                        "uniform prior and integration bounds differ for "
                        f"{name!r}"
                    )
                uniform_log_volume += math.log(upper - lower)
                uniform_names.append(name)
            elif distribution == "norm":
                loc = float(prior["loc"])
                scale = float(prior["scale"])
                if (
                    not np.isfinite(loc)
                    or not np.isfinite(scale)
                    or scale <= 0.0
                ):
                    raise ValueError(
                        f"fast parameter {name!r} has invalid normal prior"
                    )
                normal_indices.append(index)
                normal_names.append(name)
                normal_locs.append(loc)
                normal_scales.append(scale)
            else:
                raise ValueError(
                    f"unsupported prior distribution {distribution!r} for "
                    f"{name!r}"
                )

        references.append(reference)
        bounds.append((lower, upper))

    return {
        "names": names,
        "reference": np.asarray(references, dtype=float),
        "bounds": np.asarray(bounds, dtype=float),
        "normal_indices": np.asarray(normal_indices, dtype=int),
        "normal_names": tuple(normal_names),
        "normal_locs": np.asarray(normal_locs, dtype=float),
        "normal_scales": np.asarray(normal_scales, dtype=float),
        "uniform_log_volume": float(uniform_log_volume),
        "uniform_names": tuple(uniform_names),
    }


def _current_slow_point(provider) -> tuple[tuple[str, ...], np.ndarray]:
    """Read the current sampled point from a Cobaya provider."""

    values = None
    parameterization = getattr(
        getattr(provider, "model", None), "parameterization", None
    )
    if parameterization is not None:
        sampled_params = getattr(parameterization, "sampled_params", None)
        if callable(sampled_params):
            values = sampled_params()
    if not isinstance(values, Mapping):
        values = getattr(provider, "params", {})
    if not isinstance(values, Mapping):
        values = {}

    scalar_values = []
    for name, value in values.items():
        array = np.asarray(value)
        if array.ndim == 0:
            scalar_values.append((str(name), float(array)))
    return (
        tuple(name for name, _ in scalar_values),
        np.asarray([value for _, value in scalar_values], dtype=float),
    )


def resolve_integrator(
    configured: Any,
    *,
    default: Any = None,
) -> FastIntegrator:
    """Resolve an integrator, merging options for the default method.

    When ``configured`` is a mapping whose ``method`` matches ``default`` (or
    omits ``method``), its ``options`` are merged onto ``default['options']``
    so callers can tweak individual settings without re-specifying tuned class
    defaults. Selecting a different method uses ``configured`` as given.
    """

    if configured is None:
        if default is None:
            raise ValueError("an integrator configuration is required")
        return (
            default
            if isinstance(default, FastIntegrator)
            else build_integrator(default)
        )
    if isinstance(configured, FastIntegrator):
        return configured

    default_is_mapping = isinstance(default, Mapping) and "method" in default
    default_method = (
        str(default["method"]).strip().lower() if default_is_mapping else None
    )

    if isinstance(configured, str):
        if (
            default_is_mapping
            and configured.strip().lower() == default_method
        ):
            return build_integrator(default)
        return build_integrator(configured)

    if isinstance(configured, Mapping):
        unexpected = set(configured) - {"method", "options"}
        if unexpected:
            raise ValueError(
                "integrator configuration has unsupported keys: "
                f"{sorted(unexpected)}"
            )
        raw_options = configured.get("options", {})
        if raw_options is not None and not isinstance(raw_options, Mapping):
            raise TypeError("integrator 'options' must be a mapping")
        options = deepcopy(dict(raw_options or {}))

        raw_method = configured.get("method")
        if raw_method is None:
            if not default_is_mapping:
                raise ValueError("integrator configuration requires 'method'")
            method = default_method
        else:
            method = str(raw_method).strip()

        if default_is_mapping and method.lower() == default_method:
            merged_options = deepcopy(dict(default.get("options") or {}))
            merged_options.update(options)
            return build_integrator(
                {"method": default_method, "options": merged_options}
            )
        return build_integrator({"method": method, "options": options})

    return build_integrator(configured)


class MarginalizedCobayaLikelihood(Likelihood):
    """Base Cobaya likelihood that marginalises private fast parameters.

    Subclasses implement :meth:`initialize`, :meth:`get_requirements`, and
    :meth:`make_fast_problem`, and call :meth:`_initialize_marginalization`
    once their fast-parameter metadata and normalisation offset are ready.
    """

    diagnostics: Any = None
    integrator: Any = None
    logz_offset: float = 0.0
    persistent_jit: bool = True

    fast_names: tuple[str, ...]
    _fast_labels: tuple[str, ...] | None = None

    def _jit(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Compile ``fn`` with persistent or standard JAX JIT."""

        return _persistent_jit(fn) if bool(self.persistent_jit) else jax.jit(fn)

    def _default_integrator_spec(self) -> Any:
        """Return the class-level default integrator specification."""

        return deepcopy(type(self).integrator)

    def _initialize_marginalization(
        self,
        *,
        normalization_offset: float | None = None,
        description: str | None = None,
    ) -> None:
        """Configure the integrator, diagnostics recorder, and runtime state."""

        self.normalization_offset = (
            float(self.logz_offset)
            if normalization_offset is None
            else float(normalization_offset)
        )
        self._integrator = resolve_integrator(
            self.integrator,
            default=self._default_integrator_spec(),
        )
        self._diagnostic_recorder = build_diagnostic_recorder(self.diagnostics)
        self._last_result: MarginalResult | None = None
        self._capture_sink: list[FastProblem] | None = None

        label = description or type(self).__name__
        self.log.info(
            "Marginalising %d %s nuisance parameters with %s; "
            "normalization offset %.8g",
            len(getattr(self, "fast_names", ())),
            label,
            self._integrator.method,
            self.normalization_offset,
        )
        if self._diagnostic_recorder is not None:
            self.log.info(
                "Recording integrator diagnostics in %s",
                self._diagnostic_recorder.path,
            )

    @property
    def fast_labels(self) -> tuple[str, ...]:
        """LaTeX or display labels for the private fast parameters."""

        if self._fast_labels is not None:
            return self._fast_labels
        return getattr(self, "fast_names", ())

    @fast_labels.setter
    def fast_labels(self, labels: Sequence[str] | None) -> None:
        self._fast_labels = None if labels is None else tuple(map(str, labels))

    @property
    def last_result(self) -> MarginalResult | None:
        """The latest integration result, including diagnostics and samples."""

        return self._last_result

    @contextmanager
    def _capture_fast_problem(self):
        """Capture the frozen ``FastProblem`` without integrating."""

        sink: list[FastProblem] = []
        previous = getattr(self, "_capture_sink", None)
        self._capture_sink = sink
        try:
            yield sink
        finally:
            self._capture_sink = previous

    def make_fast_problem(self) -> FastProblem:
        """Freeze the current theory spectra into a fast integration problem."""

        raise NotImplementedError

    def logp(self, _derived=None, **params_values) -> float:
        """Return the deterministic slow-only marginal log likelihood."""

        del _derived, params_values
        sink = getattr(self, "_capture_sink", None)
        if sink is not None:
            sink.append(self.make_fast_problem())
            return 0.0

        result = evaluate_marginal(
            self.make_fast_problem,
            self._integrator,
            logz_offset=self.normalization_offset,
            recorder=self._diagnostic_recorder,
            slow_point=lambda: _current_slow_point(self.provider),
            setup_time_key="fast_problem_setup_seconds",
            error_prefix=f"{type(self).__name__} nuisance marginalisation",
        )
        self._last_result = result
        return float(result.logz)


class CobayaMarginalizedModel:
    """Expose any Cobaya model + :class:`MarginalizedCobayaLikelihood` as a
    :class:`~marg_fast_slow.types.FastSlowModel`.

    This lets framework-agnostic utilities such as
    :func:`~marg_fast_slow.resampling.resample_joint_posterior` work directly
    with any marginalised Cobaya likelihood without re-running its internal
    integrator during theory evaluation.
    """

    def __init__(
        self,
        model: Any,
        likelihood: str | MarginalizedCobayaLikelihood | None = None,
    ) -> None:
        self.model = model
        self.likelihood = self._resolve_likelihood(model, likelihood)
        self.slow_names = tuple(model.parameterization.sampled_params())
        labels = model.parameterization.labels()
        self.slow_labels = tuple(
            labels.get(name, name) for name in self.slow_names
        )
        self.slow_bounds = np.asarray(model.prior.bounds(), dtype=float)
        self.fast_names = tuple(self.likelihood.fast_names)
        self.fast_labels = tuple(self.likelihood.fast_labels)
        raw_fast_bounds = getattr(self.likelihood, "fast_bounds", None)
        if raw_fast_bounds is None:
            self.fast_bounds: np.ndarray | None = None
        elif isinstance(raw_fast_bounds, Mapping):
            self.fast_bounds = np.asarray(
                bounds_from_mapping(self.fast_names, raw_fast_bounds),
                dtype=float,
            )
        else:
            self.fast_bounds = np.asarray(
                ensure_bounds(raw_fast_bounds, ndim=len(self.fast_names)),
                dtype=float,
            )
        self.integrator = self.likelihood._integrator

    @staticmethod
    def _resolve_likelihood(
        model: Any,
        likelihood: str | MarginalizedCobayaLikelihood | None,
    ) -> MarginalizedCobayaLikelihood:
        likelihoods = getattr(model, "likelihood", {})
        if likelihood is None:
            matches = [
                (name, comp)
                for name, comp in likelihoods.items()
                if isinstance(comp, MarginalizedCobayaLikelihood)
            ]
            if not matches:
                raise ValueError(
                    "Cobaya model contains no MarginalizedCobayaLikelihood"
                )
            if len(matches) > 1:
                names = [name for name, _ in matches]
                raise ValueError(
                    "Cobaya model contains multiple "
                    f"MarginalizedCobayaLikelihood entries {names}; pass "
                    "likelihood=<name> explicitly"
                )
            return matches[0][1]
        if isinstance(likelihood, str):
            try:
                resolved = likelihoods[likelihood]
            except KeyError as error:
                raise KeyError(
                    f"likelihood {likelihood!r} not found in Cobaya model; "
                    f"available={list(likelihoods)}"
                ) from error
        else:
            resolved = likelihood
        if not isinstance(resolved, MarginalizedCobayaLikelihood):
            raise TypeError(
                "likelihood must be a MarginalizedCobayaLikelihood instance"
            )
        return resolved

    def freeze(self, slow_params: Any) -> FastProblem:
        """Run Cobaya's theory pipeline at ``slow_params`` and return the
        frozen fast problem without running the likelihood's own integrator.
        """

        slow = np.asarray(slow_params, dtype=float)
        if slow.shape != (len(self.slow_names),):
            raise ValueError("slow_params shape must match slow_names")
        with self.likelihood._capture_fast_problem() as captured:
            try:
                self.model.loglikes(
                    slow,
                    return_derived=False,
                    make_finite=False,
                    cached=False,
                )
            except Exception as error:
                raise IntegrationFailure(
                    f"Cobaya theory evaluation failed: {error}",
                    reason="theory_evaluation_failed",
                ) from error
        if not captured:
            raise IntegrationFailure(
                "Cobaya theory evaluation failed before constructing the "
                "fast problem",
                reason="theory_evaluation_failed",
            )
        return captured[0]


__all__ = [
    "CobayaMarginalizedModel",
    "JaxFastConditional",
    "MarginalizedCobayaLikelihood",
    "merge_nested_mapping",
    "normal_confidence_bounds",
    "parse_fast_parameters",
    "resolve_integrator",
    "resolve_normalization_mode",
]
