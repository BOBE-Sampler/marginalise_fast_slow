"""Shared types used by models, integrators, and adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

import jax
import jax.numpy as jnp

from .utils import bounds_midpoint, ensure_bounds

Array = Any
LogDensity = Callable[[Array], Array]
BatchLogDensity = Callable[[Array], Array]
ValueAndGradient = Callable[[Array], tuple[Array, Array]]


class IntegrationFailure(RuntimeError):
    """Typed failure raised when an integral cannot be estimated safely."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = str(reason)
        self.diagnostics = dict(diagnostics or {})


@dataclass(slots=True)
class FastProblem:
    """Fast-parameter integration problem at one fixed slow point.

    Bounds are stored internally as ``(n_fast, 2)`` with columns ``lo, hi``.
    ``log_density`` should return the log of the unnormalised fast density.
    """

    names: Sequence[str]
    log_density: LogDensity
    bounds: Array | None = None
    reference: Array | None = None
    coordinate_scale: Array | None = None
    batch_log_density: BatchLogDensity | None = None
    value_and_gradient: ValueAndGradient | None = None
    gradient: Callable[[Array], Array] | None = None
    hessian: Callable[[Array], Array] | None = None
    # ``directional_derivatives(x, directions)`` returns the second and fourth
    # derivatives of ``log_density`` along each row of ``directions`` at ``x``.
    directional_derivatives: Callable[[Array, Array], tuple[Array, Array]] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "names", tuple(self.names))
        bounds = (
            ensure_bounds(self.bounds, ndim=len(self.names))
            if self.bounds is not None
            else None
        )
        object.__setattr__(self, "bounds", bounds)
        if self.reference is None:
            reference = (
                bounds_midpoint(bounds)
                if bounds is not None
                else jnp.zeros(len(self.names))
            )
        else:
            reference = self.reference
        reference = jnp.asarray(reference, dtype=jnp.float64)
        if reference.shape != (len(self.names),):
            raise ValueError("reference must have shape (n_fast,)")
        object.__setattr__(self, "reference", reference)
        if self.coordinate_scale is not None:
            coordinate_scale = jnp.asarray(
                self.coordinate_scale,
                dtype=jnp.float64,
            )
            if coordinate_scale.shape != (len(self.names),):
                raise ValueError("coordinate_scale must have shape (n_fast,)")
            if not bool(
                jnp.all(
                    jnp.isfinite(coordinate_scale) & (coordinate_scale > 0.0)
                )
            ):
                raise ValueError("coordinate_scale must be finite and positive")
            object.__setattr__(self, "coordinate_scale", coordinate_scale)

    @property
    def dim(self) -> int:
        return len(self.names)

    def evaluate(self, x: Array) -> float:
        return float(self.log_density(jnp.asarray(x, dtype=jnp.float64)))

    def evaluate_batch(self, xs: Array):
        xs = jnp.asarray(xs, dtype=jnp.float64)
        if xs.ndim != 2 or xs.shape[1] != self.dim:
            raise ValueError("xs must have shape (n_points, n_fast)")
        if self.batch_log_density is not None:
            values = self.batch_log_density(xs)
        else:
            try:
                values = jax.vmap(self.log_density)(xs)
            except Exception:
                values = [self.evaluate(x) for x in xs]
        return jnp.asarray(values, dtype=jnp.float64)

    def gradient_at(self, x: Array):
        x = jnp.asarray(x, dtype=jnp.float64)
        if self.gradient is not None:
            gradient = self.gradient(x)
        else:
            gradient = jax.grad(self.log_density)(x)
        return jnp.asarray(gradient, dtype=jnp.float64)

    def directional_derivatives_at(self, x: Array, directions: Array):
        """Second and fourth derivatives of ``log_density`` along each direction.

        Uses the supplied ``directional_derivatives`` when present. Otherwise
        the generic JAX version is traced for this problem, which compiles on
        every call.
        """

        x = jnp.asarray(x, dtype=jnp.float64)
        directions = jnp.asarray(directions, dtype=jnp.float64)
        if self.directional_derivatives is not None:
            second, fourth = self.directional_derivatives(x, directions)
        else:
            from .utils import JaxDirectionalDerivatives

            second, fourth = JaxDirectionalDerivatives(
                lambda y: self.log_density(y)
            )((), x, directions)
        return (
            jnp.asarray(second, dtype=jnp.float64),
            jnp.asarray(fourth, dtype=jnp.float64),
        )

    def hessian_at(self, x: Array):
        x = jnp.asarray(x, dtype=jnp.float64)
        if self.hessian is not None:
            hessian = self.hessian(x)
        else:
            hessian = jax.hessian(self.log_density)(x)
        return jnp.asarray(hessian, dtype=jnp.float64)


class FastSlowModel(Protocol):
    """Protocol for objects that freeze slow parameters into a fast problem."""

    slow_names: Sequence[str]
    fast_names: Sequence[str]

    def freeze(self, slow_params: Array) -> FastProblem: ...


@dataclass(slots=True)
class IntegratorState:
    """Warm-start state shared between neighbouring slow points."""

    mode: Array | None = None
    random_key: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MarginalResult:
    """Result returned by every fast-space integrator.

    When present, ``samples`` and ``log_weights`` describe weighted draws from
    the normalized fast conditional up to an arbitrary additive weight constant.
    """

    logz: float
    method: str
    logz_err: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    state: IntegratorState | None = None
    mode: Array | None = None
    # ``covariance`` describes fitted local curvature.  Importance samplers
    # expose their actual (possibly scaled) Gaussian through
    # ``proposal_covariance``.
    covariance: Array | None = None
    proposal_covariance: Array | None = None
    samples: Array | None = None
    log_weights: Array | None = None

    def __float__(self) -> float:
        return float(self.logz)
