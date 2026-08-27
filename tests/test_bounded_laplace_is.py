"""Tests for the Stage 5 BoundedLaplaceISIntegrator (residual IS correction)."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

import marg_fast_slow  # noqa: F401  (enables x64 on import)
from marg_fast_slow import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
    FastProblem,
)
from marg_fast_slow.integrators import GridIntegrator


def gaussian_problem(mean, precision, bounds, constant=0.0, reference=None):
    mean = jnp.asarray(mean, dtype=jnp.float64)
    precision = jnp.asarray(precision, dtype=jnp.float64)
    names = [f"f{i}" for i in range(mean.shape[0])]

    def log_density(x):
        delta = jnp.asarray(x, dtype=jnp.float64) - mean
        return constant - 0.5 * delta @ precision @ delta

    return FastProblem(
        names=names,
        log_density=log_density,
        bounds=jnp.asarray(bounds, dtype=jnp.float64),
        reference=(
            jnp.asarray(reference, dtype=jnp.float64)
            if reference is not None
            else None
        ),
    )


def analytic_gaussian_box_logz(mean, precision, bounds, constant, box_prob):
    dim = len(mean)
    _, logdet = np.linalg.slogdet(np.asarray(precision, dtype=float))
    return (
        constant
        + 0.5 * dim * math.log(2.0 * math.pi)
        - 0.5 * logdet
        + math.log(box_prob)
    )


def test_gaussian_target_residual_is_zero():
    # For a Gaussian conditional l == l_Q, so the residual correction vanishes
    # and bounded_laplace_is reduces to bounded Laplace (and the analytic value).
    from scipy.stats import multivariate_normal

    mean = np.array([0.1, -0.1])
    cov = np.array([[1.0, 0.4], [0.4, 1.2]])
    precision = np.linalg.inv(cov)
    lo = np.array([-1.0, -1.2])
    hi = np.array([1.1, 0.9])
    bounds = [[lo[0], hi[0]], [lo[1], hi[1]]]
    box_prob = float(
        multivariate_normal(mean=mean, cov=cov).cdf(hi, lower_limit=lo)
    )
    analytic = analytic_gaussian_box_logz(mean, precision, bounds, 0.3, box_prob)

    problem = gaussian_problem(mean, precision, bounds, 0.3)
    result = BoundedLaplaceISIntegrator(
        box_probability_draws=1_000_000, n_residual_draws=512
    ).integrate(problem)

    assert result.diagnostics["residual_correction_applied"] is True
    # Residual mean ~ 0 for a Gaussian target.
    assert result.diagnostics["residual_log_mean"] == pytest.approx(0.0, abs=1e-6)
    assert result.logz == pytest.approx(analytic, abs=1e-2)


def test_residual_correction_improves_non_gaussian_target():
    # A clearly non-Gaussian (quartic, light-tailed) 1D target on a box: the
    # Gaussian bounded-Laplace mis-estimates it, and the residual IS correction
    # moves the answer toward the grid reference.
    def log_density(x):
        return -0.5 * x[0] ** 2 - 0.35 * x[0] ** 4

    bounds = [[-3.0, 3.0]]
    problem = FastProblem(
        names=["a"],
        log_density=log_density,
        bounds=jnp.asarray(bounds, dtype=jnp.float64),
        reference=[0.0],
    )
    grid = GridIntegrator(n_nodes=513).integrate(problem).logz
    bounded = BoundedLaplaceIntegrator(
        box_probability_draws=1_000_000
    ).integrate(problem).logz
    bl_is = BoundedLaplaceISIntegrator(
        box_probability_draws=1_000_000, n_residual_draws=512
    ).integrate(problem)

    assert bl_is.diagnostics["residual_correction_applied"] is True
    # The correction must reduce the error relative to the grid reference.
    assert abs(bl_is.logz - grid) < abs(bounded - grid)
    # And land close to the reference; the residual estimate at 512 draws on a
    # strongly non-Gaussian target carries ~0.04 log-unit Monte Carlo noise.
    assert bl_is.logz == pytest.approx(grid, abs=0.06)
    # The reported error bar should be consistent with the residual noise.
    assert bl_is.logz_err > 0.0
    assert abs(bl_is.logz - grid) < 5.0 * bl_is.logz_err


def test_matches_grid_on_2d_non_gaussian():
    def log_density(x):
        return -0.5 * (x[0] ** 2 + x[1] ** 2) - 0.2 * (x[0] ** 4 + x[1] ** 4)

    bounds = [[-3.0, 3.0], [-3.0, 3.0]]
    problem = FastProblem(
        names=["a", "b"],
        log_density=log_density,
        bounds=jnp.asarray(bounds, dtype=jnp.float64),
        reference=[0.0, 0.0],
    )
    grid = GridIntegrator(n_nodes=201).integrate(problem).logz
    bl_is = BoundedLaplaceISIntegrator(
        box_probability_draws=500_000, n_residual_draws=512
    ).integrate(problem)
    assert bl_is.logz == pytest.approx(grid, abs=0.05)


def test_diagnostics_and_true_eval_count():
    problem = gaussian_problem([0.0], [[1.0]], [[-1.0, 1.5]], 0.0)
    result = BoundedLaplaceISIntegrator(
        box_probability_draws=200_000, n_residual_draws=256
    ).integrate(problem)
    d = result.diagnostics
    assert d["residual_correction_applied"] is True
    assert d["n_true_target_evaluations"] == 256
    assert d["n_residual_finite_weights"] <= 256
    assert d["approximation_error_estimated"] is True
    assert d["error_type"] == "box_and_residual_monte_carlo"
    assert "bounded_laplace_logz" in d  # carried through from the core
    assert "residual_ess" in d


def test_determinism_with_fixed_seeds():
    problem = gaussian_problem(
        [0.2, -0.1], [[2.0, 0.3], [0.3, 1.5]], [[-1.0, 1.0], [-1.0, 1.0]], 0.0
    )
    integ = BoundedLaplaceISIntegrator(
        box_probability_draws=100_000, n_residual_draws=256, seed=3
    )
    first = integ.integrate(problem)
    second = integ.integrate(problem)
    assert first.logz == second.logz


def test_falls_back_when_truncated_proposal_cannot_fill():
    # With max_candidate_multiplier = 1, the rejection sampler gets only
    # n_residual candidates; for a box probability ~0.5 it cannot accept
    # n_residual in-box draws, so the integrator must fall back to the plain
    # bounded-Laplace value and flag that no residual correction was applied.
    problem = gaussian_problem([0.0], [[1.0]], [[-0.6, 0.6]], 0.0)
    bounded = BoundedLaplaceIntegrator(
        box_probability_draws=200_000, seed=0
    ).integrate(problem)
    result = BoundedLaplaceISIntegrator(
        box_probability_draws=200_000,
        n_residual_draws=256,
        max_candidate_multiplier=1.0,
        seed=0,
    ).integrate(problem)
    assert result.diagnostics["residual_correction_applied"] is False
    assert result.diagnostics["n_true_target_evaluations"] == 0
    assert result.diagnostics["approximation_error_estimated"] is False
    # Falls back to the bounded-Laplace value exactly.
    assert result.logz == pytest.approx(bounded.logz, abs=1e-9)


def test_requires_bounds():
    problem = FastProblem(
        names=["f0"],
        log_density=lambda x: -0.5 * jnp.sum(jnp.asarray(x) ** 2),
        bounds=None,
    )
    with pytest.raises(ValueError):
        BoundedLaplaceISIntegrator().integrate(problem)
