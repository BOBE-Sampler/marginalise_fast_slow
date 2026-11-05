"""Base interface and deterministic validation integrators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
import itertools
import math

import jax.numpy as jnp
import numpy as np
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

    def __call__(self, problem: FastProblem, state: IntegratorState | None = None) -> float:
        return float(self.integrate(problem, state=state).logz)


class GridIntegrator(FastIntegrator):
    """Tensor quadrature with optional problem-dependent physical-axis grids.

    A custom ``grid`` returns one ``(nodes, log_weights)`` pair per fast
    parameter. Weights integrate over the physical coordinates; the integrator
    forms their tensor product and evaluates the density once per grid point.
    """

    method = "grid"

    def __init__(
        self,
        n_nodes: int = 33,
        max_evals: int = 1_000_000,
        grid: (
            Callable[[FastProblem], Sequence[tuple[np.ndarray, np.ndarray]]]
            | None
        ) = None,
    ) -> None:
        self.n_nodes = int(n_nodes)
        self.max_evals = int(max_evals)
        self.grid = grid
        if self.n_nodes < 1 or self.max_evals < 1:
            raise ValueError("n_nodes and max_evals must be positive")

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        if problem.bounds is None:
            raise ValueError("GridIntegrator requires finite bounds")
        if problem.dim == 0:
            return MarginalResult(
                logz=problem.evaluate([]),
                method=self.method,
                diagnostics={"n_evals": 1},
                state=state,
            )

        if self.grid is None:
            nodes, weights = leggauss(self.n_nodes)
            axes = []
            for lo, hi in np.asarray(problem.bounds):
                half = 0.5 * (hi - lo)
                mid = 0.5 * (hi + lo)
                axes.append(
                    (mid + half * nodes, np.log(weights) + np.log(half))
                )
        else:
            axes = list(self.grid(problem))
            if len(axes) != problem.dim:
                raise ValueError(
                    "custom grid must provide one axis per fast parameter"
                )

        grid_axes = []
        log_weight_axes = []
        for index, (nodes, log_weights) in enumerate(axes):
            nodes = np.asarray(nodes, dtype=float)
            log_weights = np.asarray(log_weights, dtype=float)
            if (
                nodes.ndim != 1
                or nodes.size == 0
                or log_weights.shape != nodes.shape
                or not np.all(np.isfinite(nodes))
                or not np.all(np.isfinite(log_weights))
            ):
                raise ValueError(
                    "grid nodes and log weights must be finite, nonempty 1D arrays"
                )
            lo, hi = np.asarray(problem.bounds[index])
            if np.any((nodes < lo) | (nodes > hi)):
                raise ValueError(
                    "grid nodes must lie within the problem bounds"
                )
            grid_axes.append(nodes)
            log_weight_axes.append(log_weights)

        counts = tuple(len(nodes) for nodes in grid_axes)
        n_evals = math.prod(counts)
        if n_evals > self.max_evals:
            raise ValueError(
                f"grid would require {n_evals} evaluations; increase max_evals explicitly"
            )
        points = np.column_stack(
            [axis.ravel() for axis in np.meshgrid(*grid_axes, indexing="ij")]
        )
        log_cell_weights = sum(
            axis.ravel()
            for axis in np.meshgrid(*log_weight_axes, indexing="ij")
        )
        log_weights = (
            np.asarray(problem.evaluate_batch(points)) + log_cell_weights
        )
        if np.any(np.isnan(log_weights) | np.isposinf(log_weights)):
            raise IntegrationFailure(
                "grid produced invalid log weights",
                reason="invalid_grid_weights",
            )
        if not np.any(np.isfinite(log_weights)):
            raise IntegrationFailure(
                "grid found no finite likelihood nodes",
                reason="no_finite_grid_nodes",
            )
        return MarginalResult(
            logz=float(logsumexp(log_weights)),
            method=self.method,
            diagnostics={
                "n_evals": n_evals,
                "n_nodes": self.n_nodes if self.grid is None else counts,
                "n_finite": int(np.count_nonzero(np.isfinite(log_weights))),
            },
            state=state,
            samples=points,
            log_weights=log_weights,
        )


class UniformGridIntegrator(FastIntegrator):
    """Low-dimensional midpoint-rule reference integrator.

    This deliberately uses a uniform tensor grid rather than Gaussian
    quadrature, making it useful as an independent validation reference.
    """

    method = "uniform_grid"

    def __init__(self, n_nodes: int = 257, max_evals: int = 1_000_000) -> None:
        self.n_nodes = int(n_nodes)
        self.max_evals = int(max_evals)

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        if problem.bounds is None:
            raise ValueError("UniformGridIntegrator requires finite bounds")
        if problem.dim == 0:
            return MarginalResult(
                logz=problem.evaluate([]),
                method=self.method,
                diagnostics={"n_evals": 1},
                state=state,
            )

        n_evals = self.n_nodes**problem.dim
        if n_evals > self.max_evals:
            raise ValueError(
                "uniform grid would require "
                f"{n_evals} evaluations; increase max_evals explicitly"
            )
        unit_nodes = (jnp.arange(self.n_nodes, dtype=float) + 0.5) / self.n_nodes
        axes = [lo + (hi - lo) * unit_nodes for lo, hi in problem.bounds]
        combinations = list(itertools.product(range(self.n_nodes), repeat=problem.dim))
        points = jnp.asarray(
            [[axes[d][i] for d, i in enumerate(combo)] for combo in combinations], dtype=float
        )
        log_weight = jnp.sum(jnp.log((problem.bounds[:, 1] - problem.bounds[:, 0]) / self.n_nodes))
        values = problem.evaluate_batch(points)
        return MarginalResult(
            logz=float(logsumexp(values) + log_weight),
            method=self.method,
            diagnostics={"n_evals": int(n_evals), "n_nodes": self.n_nodes},
            state=state,
        )


class GaussHermiteIntegrator(FastIntegrator):
    """Tensor-product probabilists' Gauss-Hermite rule around a Laplace fit."""

    method = "gauss_hermite"

    def __init__(self, n_nodes: int = 15, max_evals: int = 1_000_000) -> None:
        self.n_nodes = int(n_nodes)
        self.max_evals = int(max_evals)

    def integrate(
        self,
        problem: FastProblem,
        state: IntegratorState | None = None,
    ) -> MarginalResult:
        if problem.dim == 0:
            return MarginalResult(
                logz=problem.evaluate([]),
                method=self.method,
                diagnostics={"n_evals": 1},
                state=state,
            )

        n_evals = self.n_nodes**problem.dim
        if n_evals > self.max_evals:
            raise ValueError(
                "Gauss-Hermite would require "
                f"{n_evals} evaluations; increase max_evals explicitly"
            )
        initial = state.mode if state is not None and state.mode is not None else None
        fit = fit_laplace(problem, initial=initial)
        chol, jitter = cholesky_with_jitter(fit.covariance)
        chol = jnp.asarray(chol)
        nodes, weights = (jnp.asarray(x, dtype=float) for x in hermegauss(self.n_nodes))
        log_weights = jnp.log(weights)
        terms = []
        for combo in itertools.product(range(self.n_nodes), repeat=problem.dim):
            indices = jnp.asarray(combo)
            standard_point = nodes[indices]
            point = fit.mode + chol @ standard_point
            terms.append(
                jnp.sum(log_weights[indices])
                + problem.evaluate(point)
                - fit.logp
                + 0.5 * float(standard_point @ standard_point)
            )
        logdet_chol = float(jnp.sum(jnp.log(jnp.abs(jnp.diag(chol)))))
        next_state = IntegratorState(
            mode=fit.mode,
            random_key=state.random_key if state is not None else None,
            metadata=dict(state.metadata) if state is not None else {},
        )
        return MarginalResult(
            logz=float(logdet_chol + fit.logp + logsumexp(jnp.asarray(terms))),
            method=self.method,
            diagnostics=fit.diagnostics
            | {"n_evals": int(n_evals), "n_nodes": self.n_nodes, "cholesky_jitter": jitter},
            state=next_state,
            mode=fit.mode,
            covariance=fit.covariance,
        )
