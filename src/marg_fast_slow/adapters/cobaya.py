"""Optional Cobaya helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy

import numpy as np

from marg_fast_slow.utils import ensure_bounds
from marg_fast_slow.types import FastProblem


def load_cobaya_info(
    input_file_or_dict,
    *,
    drop_params: Sequence[str] = (),
    extra_params: Mapping | None = None,
) -> dict:
    """Load a Cobaya YAML/dict and remove sampler/output keys."""

    if isinstance(input_file_or_dict, str):
        try:
            from cobaya.yaml import yaml_load
        except ImportError as exc:
            raise ImportError(
                "Install the optional Cobaya integration with `pip install .[cobaya]`."
            ) from exc
        with open(input_file_or_dict, encoding="utf-8") as handle:
            info = yaml_load(handle.read())
    else:
        info = deepcopy(input_file_or_dict)
    info.pop("sampler", None)
    info.pop("output", None)
    info.setdefault("params", {})
    for param in drop_params:
        info["params"].pop(param, None)
    if extra_params:
        info["params"].update(extra_params)
    return info


class CobayaJoint:
    """Cobaya model wrapper with a slow/fast split."""

    def __init__(
        self,
        input_file_or_dict,
        slow_names: Sequence[str],
        fast_names: Sequence[str],
        *,
        confidence_for_unbounded: float = 0.9999995,
        drop_params: Sequence[str] = (),
        extra_params: Mapping | None = None,
    ) -> None:
        try:
            from cobaya.model import get_model
        except ImportError as exc:
            raise ImportError(
                "Install the optional Cobaya integration with `pip install .[cobaya]`."
            ) from exc
        info = load_cobaya_info(
            input_file_or_dict,
            drop_params=drop_params,
            extra_params=extra_params,
        )
        self.model = get_model(info)
        self.slow_names = tuple(slow_names)
        self.fast_names = tuple(fast_names)
        self.all_names = tuple(self.model.parameterization.sampled_params())
        missing = set(self.slow_names + self.fast_names) ^ set(self.all_names)
        if missing:
            raise ValueError(
                "slow+fast names must match Cobaya sampled parameters exactly; "
                f"mismatch={sorted(missing)}"
            )
        self.slow_idx = np.array([self.all_names.index(p) for p in self.slow_names], dtype=int)
        self.fast_idx = np.array([self.all_names.index(p) for p in self.fast_names], dtype=int)
        bounds = ensure_bounds(
            self.model.prior.bounds(confidence_for_unbounded=confidence_for_unbounded),
            ndim=len(self.all_names),
        )
        self.slow_bounds = bounds[self.slow_idx]
        self.fast_bounds = bounds[self.fast_idx]
        labels = self.model.parameterization.labels()
        self.slow_labels = tuple(labels.get(p, p) for p in self.slow_names)
        self.fast_labels = tuple(labels.get(p, p) for p in self.fast_names)

    def assemble(self, slow_params, fast_params) -> np.ndarray:
        theta = np.empty(len(self.all_names), dtype=float)
        theta[self.slow_idx] = np.asarray(slow_params, dtype=float)
        theta[self.fast_idx] = np.asarray(fast_params, dtype=float)
        return theta

    def logpost_full(self, theta) -> float:
        return float(self.model.logpost(theta, make_finite=False))

    def logpost_slow_fast(self, slow_params, fast_params) -> float:
        return self.logpost_full(self.assemble(slow_params, fast_params))

    def freeze(self, slow_params) -> FastProblem:
        slow_params = np.asarray(slow_params, dtype=float)

        def log_density(fast_params):
            return self.logpost_slow_fast(slow_params, np.asarray(fast_params, dtype=float))

        return FastProblem(
            names=self.fast_names,
            log_density=log_density,
            bounds=self.fast_bounds,
            metadata={"slow_params": slow_params},
        )
