"""Shared diagnostic recording for native Cobaya likelihoods."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from marg_fast_slow.likelihoods import IntegratorDiagnosticRecorder
from marg_fast_slow.types import FastProblem, MarginalResult


def build_diagnostic_recorder(
    settings: Any,
) -> IntegratorDiagnosticRecorder | None:
    """Build the optional JSONL recorder configured in a likelihood block."""

    if settings is None or settings is False:
        return None
    if isinstance(settings, (str, Path)):
        options = {"path": settings}
    elif isinstance(settings, Mapping):
        options = dict(settings)
    else:
        raise TypeError(
            "diagnostics must be false, a path, or a mapping with a path"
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


def record_diagnostic(
    recorder: IntegratorDiagnosticRecorder | None,
    *,
    provider,
    problem: FastProblem | None,
    result: MarginalResult | None,
    elapsed_seconds: float,
    error: BaseException | None = None,
    evaluation_diagnostics: Mapping[str, Any] | None = None,
) -> None:
    """Record one native-Cobaya marginal-likelihood evaluation."""

    if recorder is None:
        return
    slow_names, slow_params = _current_slow_point(provider)
    recorder.record(
        slow_names=slow_names,
        slow_params=slow_params,
        problem=problem,
        result=result,
        elapsed_seconds=elapsed_seconds,
        error=error,
        evaluation_diagnostics=evaluation_diagnostics,
    )
