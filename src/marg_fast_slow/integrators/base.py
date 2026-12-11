"""Base interface and deterministic quadrature integrators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
import math

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from numpy.polynomial.hermite_e import hermegauss
from numpy.polynomial.legendre import leggauss

from marg_fast_slow.optimization import fit_laplace
from marg_fast_slow.types import (
    FastProblem,
    IntegrationFailure,
    IntegratorState,
    MarginalResult,
)
from marg_fast_slow.utils import cholesky_with_jitter


class FastIntegrator(ABC):
    """Abstract base class for fast-parameter marginalisation methods."""

    method = "base"

    @abstractmethod
    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        """Estimate ``log int exp(log_density(f)) df`` for ``problem``."""

    def __call__(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> float:
        return float(self.integrate(problem, state=state).logz)

    def _require_finite_bounds(self, problem: FastProblem) -> jnp.ndarray:
        """Return ``problem.bounds`` as a finite ``(dim, 2)`` JAX array."""

        if problem.bounds is None:
            raise ValueError(f"{type(self).__name__} requires finite bounds")
        bounds = jnp.asarray(problem.bounds, dtype=float)
        if not bool(jnp.all(jnp.isfinite(bounds))):
            raise ValueError(f"{type(self).__name__} requires finite bounds")
        return bounds

    def _validate_optional_finite_bounds(
        self,
        problem: FastProblem,
    ) -> jnp.ndarray | None:
        """Return finite ``(dim, 2)`` bounds or ``None`` if unbounded."""

        if problem.bounds is None:
            return None
        bounds = jnp.asarray(problem.bounds, dtype=float)
        if not bool(jnp.all(jnp.isfinite(bounds))):
            raise ValueError(
                f"{type(self).__name__} supports bounds=None or a fully "
                "finite box; one-sided and partially infinite bounds are "
                "unsupported"
            )
        return bounds

    def _validate_log_weights(
        self,
        log_weights,
        *,
        invalid_reason: str = "invalid_log_weights",
        empty_reason: str = "no_finite_log_weights",
    ) -> int:
        """Validate log-weights and return the count of finite entries."""

        weights = jnp.asarray(log_weights, dtype=float)
        if bool(jnp.any(jnp.isnan(weights) | jnp.isposinf(weights))):
            raise IntegrationFailure(
                f"{type(self).__name__} produced invalid log weights",
                reason=invalid_reason,
            )
        n_finite = int(jnp.sum(jnp.isfinite(weights)))
        if n_finite == 0:
            raise IntegrationFailure(
                f"{type(self).__name__} found no finite log weights",
                reason=empty_reason,
            )
        return n_finite

    @staticmethod
    def _resolve_seed(
        seed: int,
        state: IntegratorState | None,
    ) -> tuple[int, object | None]:
        """Return ``(int_seed, next_random_key)`` from config and state."""

        next_key = state.random_key if state is not None else None
        if next_key is None:
            return int(seed), None
        next_key, seed_key = jax.random.split(next_key)
        resolved = int(
            jax.random.randint(seed_key, (), minval=0, maxval=2**31 - 1)
        )
        return resolved, next_key


class GridIntegrator(FastIntegrator):
    """Tensor quadrature with built-in or problem-dependent 1D axis rules.

    Built-in rules are ``"gauss_legendre"`` (default) and ``"midpoint"`` (a
    uniform midpoint grid). Alternatively, pass a custom ``grid`` callback
    returning one ``(nodes, log_weights)`` pair per fast parameter; weights
    integrate over the physical coordinates and the integrator forms their
    tensor product and evaluates the density once per grid point.
    """

    method = "grid"
    _RULES = ("gauss_legendre", "midpoint")

    def __init__(
        self,
        n_nodes: int = 33,
        max_evals: int = 1_000_000,
        grid: (
            Callable[[FastProblem], Sequence[tuple[jnp.ndarray, jnp.ndarray]]]
            | None
        ) = None,
        *,
        rule: str = "gauss_legendre",
    ) -> None:
        self.n_nodes = int(n_nodes)
        self.max_evals = int(max_evals)
        self.grid = grid
        self.rule = str(rule).strip().lower()
        if self.n_nodes < 1 or self.max_evals < 1:
            raise ValueError("n_nodes and max_evals must be positive")
        if self.rule not in self._RULES:
            raise ValueError(
                f"unknown grid rule {rule!r}; choose from {list(self._RULES)}"
            )
        if self.grid is None:
            if self.rule == "gauss_legendre":
                nodes, weights = leggauss(self.n_nodes)
                self._unit_nodes = jnp.asarray(nodes)
                self._unit_log_weights = jnp.log(jnp.asarray(weights))
            else:
                self._unit_nodes = (
                    jnp.arange(self.n_nodes, dtype=float) + 0.5
                ) / self.n_nodes
                self._unit_log_weights = jnp.full(
                    self.n_nodes,
                    -math.log(self.n_nodes),
                )

    def _default_axes(
        self,
        bounds: jnp.ndarray,
    ) -> list[tuple[jnp.ndarray, jnp.ndarray]]:
        widths = bounds[:, 1] - bounds[:, 0]
        if self.rule == "gauss_legendre":
            halves = 0.5 * widths
            mids = 0.5 * (bounds[:, 0] + bounds[:, 1])
            log_halves = jnp.log(halves)
            return [
                (
                    mids[i] + halves[i] * self._unit_nodes,
                    self._unit_log_weights + log_halves[i],
                )
                for i in range(bounds.shape[0])
            ]
        log_widths = jnp.log(widths)
        return [
            (
                bounds[i, 0] + widths[i] * self._unit_nodes,
                self._unit_log_weights + log_widths[i],
            )
            for i in range(bounds.shape[0])
        ]

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        bounds = self._require_finite_bounds(problem)

        if self.grid is None:
            axes = self._default_axes(bounds)
        else:
            axes = list(self.grid(problem))
            if len(axes) != problem.dim:
                raise ValueError(
                    "custom grid must provide one axis per fast parameter"
                )

        grid_axes = []
        log_weight_axes = []
        for index, (nodes, log_weights) in enumerate(axes):
            nodes = jnp.asarray(nodes, dtype=float)
            log_weights = jnp.asarray(log_weights, dtype=float)
            if (
                nodes.ndim != 1
                or nodes.size == 0
                or log_weights.shape != nodes.shape
                or not bool(jnp.all(jnp.isfinite(nodes)))
                or not bool(jnp.all(jnp.isfinite(log_weights)))
            ):
                raise ValueError(
                    "grid nodes and log weights must be finite, "
                    "nonempty 1D arrays"
                )
            lo, hi = bounds[index, 0], bounds[index, 1]
            if bool(jnp.any((nodes < lo) | (nodes > hi))):
                raise ValueError(
                    "grid nodes must lie within the problem bounds"
                )
            grid_axes.append(nodes)
            log_weight_axes.append(log_weights)

        counts = tuple(int(nodes.shape[0]) for nodes in grid_axes)
        n_evals = math.prod(counts)
        if n_evals > self.max_evals:
            raise ValueError(
                f"grid would require {n_evals} evaluations; "
                "increase max_evals explicitly"
            )
        points = jnp.column_stack(
            [axis.ravel() for axis in jnp.meshgrid(*grid_axes, indexing="ij")]
        )
        log_cell_weights = jnp.sum(
            jnp.stack(
                [
                    axis.ravel()
                    for axis in jnp.meshgrid(*log_weight_axes, indexing="ij")
                ],
                axis=0,
            ),
            axis=0,
        )
        log_weights = (
            jnp.asarray(problem.evaluate_batch(points), dtype=float)
            + log_cell_weights
        )
        n_finite = self._validate_log_weights(
            log_weights,
            invalid_reason="invalid_grid_weights",
            empty_reason="no_finite_grid_nodes",
        )
        return MarginalResult(
            logz=float(logsumexp(log_weights)),
            method=self.method,
            diagnostics={
                "n_evals": n_evals,
                "n_nodes": self.n_nodes if self.grid is None else counts,
                "n_finite": n_finite,
                "rule": self.rule if self.grid is None else "custom",
            },
            state=state,
            samples=points,
            log_weights=log_weights,
        )


class GaussHermiteIntegrator(FastIntegrator):
    """Tensor-product probabilists' Gauss-Hermite rule around a Laplace fit.

    Evaluates the tensor grid in a single ``problem.evaluate_batch`` call.
    When ``problem.bounds`` is finite, nodes falling outside the box are
    masked to ``-inf`` without evaluating the target density there.
    """

    method = "gauss_hermite"

    def __init__(self, n_nodes: int = 15, max_evals: int = 1_000_000) -> None:
        self.n_nodes = int(n_nodes)
        self.max_evals = int(max_evals)
        if self.n_nodes < 1 or self.max_evals < 1:
            raise ValueError("n_nodes and max_evals must be positive")
        nodes, weights = hermegauss(self.n_nodes)
        self._nodes = jnp.asarray(nodes)
        self._log_adjusted_weights = (
            jnp.log(jnp.asarray(weights)) + 0.5 * self._nodes**2
        )

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        bounds = self._validate_optional_finite_bounds(problem)

        n_evals = self.n_nodes**problem.dim
        if n_evals > self.max_evals:
            raise ValueError(
                "Gauss-Hermite would require "
                f"{n_evals} evaluations; increase max_evals explicitly"
            )
        initial = (
            state.mode if state is not None and state.mode is not None else None
        )
        fit = fit_laplace(problem, initial=initial)
        chol_np, jitter = cholesky_with_jitter(fit.covariance)
        chol = jnp.asarray(chol_np)
        mode = jnp.asarray(fit.mode, dtype=float)

        standard_points = jnp.column_stack(
            [
                axis.ravel()
                for axis in jnp.meshgrid(
                    *([self._nodes] * problem.dim), indexing="ij"
                )
            ]
        )
        log_quad_weights = jnp.sum(
            jnp.stack(
                [
                    axis.ravel()
                    for axis in jnp.meshgrid(
                        *([self._log_adjusted_weights] * problem.dim),
                        indexing="ij",
                    )
                ],
                axis=0,
            ),
            axis=0,
        )
        points = mode + standard_points @ chol.T

        if bounds is not None:
            inside = jnp.all(
                (points >= bounds[:, 0]) & (points <= bounds[:, 1]),
                axis=1,
            )
            inside_idx = jnp.nonzero(inside)[0]
            n_inside = int(inside_idx.shape[0])
            logp = jnp.full(n_evals, -jnp.inf)
            if n_inside:
                logp = logp.at[inside_idx].set(
                    jnp.asarray(
                        problem.evaluate_batch(points[inside_idx]),
                        dtype=float,
                    )
                )
        else:
            logp = jnp.asarray(problem.evaluate_batch(points), dtype=float)
            n_inside = n_evals

        logdet_chol = jnp.sum(jnp.log(jnp.abs(jnp.diag(chol))))
        log_weights = logdet_chol + log_quad_weights + logp
        n_finite = self._validate_log_weights(
            log_weights,
            invalid_reason="invalid_gauss_hermite_weights",
            empty_reason="no_finite_gauss_hermite_nodes",
        )
        next_state = IntegratorState(
            mode=fit.mode,
            random_key=state.random_key if state is not None else None,
            metadata=dict(state.metadata) if state is not None else {},
        )
        return MarginalResult(
            logz=float(logsumexp(log_weights)),
            method=self.method,
            diagnostics=fit.diagnostics
            | {
                "n_evals": int(n_inside),
                "n_grid_points": int(n_evals),
                "n_nodes": self.n_nodes,
                "n_finite": n_finite,
                "cholesky_jitter": jitter,
            },
            state=next_state,
            mode=fit.mode,
            covariance=fit.covariance,
            samples=points,
            log_weights=log_weights,
        )
