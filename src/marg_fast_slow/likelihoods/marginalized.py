"""Generic slow-only marginalised likelihood wrapper."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from marg_fast_slow.integrators.base import FastIntegrator
from marg_fast_slow.types import FastSlowModel, IntegratorState, MarginalResult


@dataclass
class MarginalizedLogLikelihood:
    """Callable slow-only likelihood from a fast/slow model and integrator."""

    model: FastSlowModel
    integrator: FastIntegrator
    keep_state: bool = True

    def __post_init__(self) -> None:
        self.state: IntegratorState | None = None
        self.last_result: MarginalResult | None = None

    def evaluate(self, slow_params) -> MarginalResult:
        problem = self.model.freeze(jnp.asarray(slow_params, dtype=float))
        result = self.integrator.integrate(problem, state=self.state if self.keep_state else None)
        if self.keep_state:
            self.state = result.state
        self.last_result = result
        return result

    def __call__(self, slow_params) -> float:
        return float(self.evaluate(slow_params).logz)
