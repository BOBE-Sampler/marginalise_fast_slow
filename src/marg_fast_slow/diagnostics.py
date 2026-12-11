"""JSONL diagnostic recording for marginal-likelihood evaluations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import threading
from typing import Any

import numpy as np

from marg_fast_slow.types import (
    FastProblem,
    IntegrationFailure,
    MarginalResult,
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
        """Write a successful result or a failed evaluation to JSONL."""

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


__all__ = [
    "IntegratorDiagnosticRecorder",
    "build_diagnostic_recorder",
]
