"""Optional Cobaya helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy

import jax.numpy as jnp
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
        slow_names: Sequence[str] | None,
        fast_names: Sequence[str] | None,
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
        self.all_names = tuple(self.model.parameterization.sampled_params())
        # You can set either block to None. The code then infers it as the
        # sampled parameters that are not in the other block, so the YAML alone
        # defines the split.
        if slow_names is None and fast_names is None:
            raise ValueError("provide at least one of slow_names or fast_names")
        if fast_names is None:
            self.slow_names = tuple(slow_names)
            slow_set = set(self.slow_names)
            self.fast_names = tuple(n for n in self.all_names if n not in slow_set)
        elif slow_names is None:
            self.fast_names = tuple(fast_names)
            fast_set = set(self.fast_names)
            self.slow_names = tuple(n for n in self.all_names if n not in fast_set)
        else:
            self.slow_names = tuple(slow_names)
            self.fast_names = tuple(fast_names)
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

    def evaluate(self, slow_params, fast_params) -> float:
        """Run the full Cobaya pipeline at one point and fill the provider.

        Return the finite log-posterior, or ``-inf`` if the theory failed at this
        point. After a finite return, :attr:`provider` holds the spectra for
        ``slow_params``. Cobaya caches the theory. Thus repeated calls at a fixed
        slow point with different fast parameters do not run the theory again.
        """
        theta = self.assemble(slow_params, fast_params)
        return float(self.model.logposterior(theta, make_finite=False).logpost)

    @property
    def provider(self):
        """The Cobaya provider that holds the theory state from the last ``evaluate``."""
        return self.model.provider

    def resolve_reference(self, slow_params, *, preconditioner=None, default_reference=None):
        """Give the fast-space optimizer start and the coordinate scales at a slow point.

        If you give a ``preconditioner`` (a :class:`GaussianCovModel`), this
        returns its conditional mean and marginal scales. ``optimizer_coordinates``
        ignores the extra slow parameters that the preconditioner does not have.
        If you give no preconditioner, this returns ``default_reference`` and
        ``None`` (the code scales by the local Hessian downstream).
        """
        if preconditioner is None:
            if default_reference is None:
                raise ValueError("provide a preconditioner or a default_reference")
            return jnp.asarray(default_reference, dtype=float), None
        return preconditioner.optimizer_coordinates(
            slow_params, self.slow_names, self.fast_bounds
        )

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
