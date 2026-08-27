"""Tests for the Stage 3 gradient-aware BoundedLaplaceIntegrator."""

import math

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

import marg_fast_slow  # noqa: F401  (enables x64 on import)
from marg_fast_slow import (
    BoundedLaplaceIntegrator,
    FastProblem,
    LaplaceIntegrator,
)


def gaussian_problem(mean, precision, bounds, constant=0.0, reference=None):
    """FastProblem whose log density is an exact multivariate Gaussian."""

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
    _, logdet_precision = np.linalg.slogdet(np.asarray(precision))
    return (
        constant
        + 0.5 * dim * math.log(2.0 * math.pi)
        - 0.5 * logdet_precision
        + math.log(box_prob)
    )


def test_interior_gaussian_matches_analytic():
    # Test 1: interior one-dimensional Gaussian with very wide bounds.
    mean = [0.4]
    sigma = 1.3
    precision = [[1.0 / sigma**2]]
    bounds = [[-100.0, 100.0]]
    constant = 0.9

    result = BoundedLaplaceIntegrator(box_probability_draws=200_000).integrate(
        gaussian_problem(mean, precision, bounds, constant)
    )
    analytic = analytic_gaussian_box_logz(mean, precision, bounds, constant, 1.0)
    assert result.logz == pytest.approx(analytic, abs=1e-3)
    # Interior mode: gradient shift and box correction both ~ 0.
    assert result.diagnostics["gradient_quadratic_shift"] == pytest.approx(
        0.0, abs=1e-6
    )
    assert result.diagnostics["log_box_probability"] == pytest.approx(
        0.0, abs=1e-6
    )


def test_boundary_dominated_matches_truncated_gaussian():
    # Test 2: the unconstrained mean (-1) lies outside the box [0, 5], so the
    # constrained MAP is at x = 0 with a nonzero gradient.
    unconstrained_mean = -1.0
    sigma = 0.5
    precision = [[1.0 / sigma**2]]
    lo, hi = 0.0, 5.0
    bounds = [[lo, hi]]
    constant = 0.0

    # Exact truncated (unnormalised) Gaussian integral over the box.
    box_prob = norm.cdf((hi - unconstrained_mean) / sigma) - norm.cdf(
        (lo - unconstrained_mean) / sigma
    )
    analytic = analytic_gaussian_box_logz(
        [unconstrained_mean], precision, bounds, constant, box_prob
    )

    problem = gaussian_problem(
        [unconstrained_mean], precision, bounds, constant, reference=[0.5]
    )
    bounded = BoundedLaplaceIntegrator(box_probability_draws=2_000_000).integrate(
        problem
    )
    ordinary = LaplaceIntegrator().integrate(problem)

    # Gradient-aware bounded Laplace is exact up to the box-probability Monte
    # Carlo error.  Here P_B ~ 0.023, so the analytic SE of log P_B at 2e6
    # draws is ~0.005; the tolerance covers a few of those.
    assert bounded.logz == pytest.approx(analytic, abs=1.2e-2)
    # Ordinary Laplace integrates outside the interval and is badly wrong.
    assert abs(ordinary.logz - analytic) > 1.5
    # The shifted mean recovers the unconstrained mean, which is outside the box.
    assert bounded.diagnostics["shifted_mean_outside_box"] is True


def test_correlated_multivariate_with_gradient_matches_analytic():
    # Test 3: correlated 2D Gaussian whose unconstrained mean is outside the
    # box, so the MAP sits on the boundary with a nonzero gradient. The
    # gradient-aware formula must recover the exact integral.
    unconstrained_mean = np.array([-0.6, -0.4])
    rho = 0.5
    covariance = np.array([[1.0, rho], [rho, 1.0]])
    precision = np.linalg.inv(covariance)
    lo = np.array([0.0, 0.0])
    hi = np.array([3.0, 3.0])
    bounds = [[lo[0], hi[0]], [lo[1], hi[1]]]
    constant = 0.2

    box_prob = float(
        multivariate_normal(mean=unconstrained_mean, cov=covariance).cdf(
            hi, lower_limit=lo
        )
    )
    analytic = analytic_gaussian_box_logz(
        unconstrained_mean, precision, bounds, constant, box_prob
    )
    problem = gaussian_problem(
        unconstrained_mean, precision, bounds, constant, reference=[0.5, 0.5]
    )
    bounded = BoundedLaplaceIntegrator(box_probability_draws=2_000_000).integrate(
        problem
    )
    assert bounded.logz == pytest.approx(analytic, abs=2e-2)
    assert bounded.diagnostics["gradient_quadratic_shift"] > 0.0


def test_interior_reduction_matches_ordinary_laplace():
    # Test 4: gradient ~ 0 and the Gaussian is many sigma from all bounds, so
    # bounded_laplace_logz == laplace_logz.
    mean = [0.1, -0.2, 0.05]
    precision = [[2.0, 0.3, 0.0], [0.3, 1.5, 0.2], [0.0, 0.2, 1.8]]
    bounds = [[-40.0, 40.0]] * 3

    problem = gaussian_problem(mean, precision, bounds, 0.0)
    bounded = BoundedLaplaceIntegrator(box_probability_draws=200_000).integrate(
        problem
    )
    ordinary = LaplaceIntegrator().integrate(problem)
    assert bounded.logz == pytest.approx(ordinary.logz, abs=1e-4)
    assert bounded.diagnostics["gradient_quadratic_shift"] == pytest.approx(
        0.0, abs=1e-8
    )


def test_coordinate_scaling_invariance():
    # Test 5: the same physical target with the optimizer's coordinate scaling
    # on and off must give the same physical integral (no scaled/physical mix).
    unconstrained_mean = [-0.5]
    precision = [[1.0 / 0.4**2]]
    bounds = [[0.0, 4.0]]

    problem_scaled = gaussian_problem(
        unconstrained_mean, precision, bounds, 0.0, reference=[0.5]
    )
    problem_unscaled = gaussian_problem(
        unconstrained_mean, precision, bounds, 0.0, reference=[0.5]
    )
    scaled = BoundedLaplaceIntegrator(
        box_probability_draws=1_000_000, coordinate_scale=True
    ).integrate(problem_scaled)
    unscaled = BoundedLaplaceIntegrator(
        box_probability_draws=1_000_000, coordinate_scale=False
    ).integrate(problem_unscaled)
    assert scaled.logz == pytest.approx(unscaled.logz, abs=5e-3)


def test_interior_mode_has_zero_gradient_shift():
    # Structural check: bounded_laplace = laplace_logz + gradient_shift
    # + log P_B(shifted mean). With an interior mode the constrained-gradient
    # shift vanishes, so the correction reduces to the box-probability term.
    mean = [0.0]
    precision = [[1.0]]
    bounds = [[-0.6, 0.9]]
    problem = gaussian_problem(mean, precision, bounds, 0.0)
    bounded = BoundedLaplaceIntegrator(
        box_probability_draws=1_000_000, seed=0
    ).integrate(problem)
    assert bounded.diagnostics["gradient_quadratic_shift"] == pytest.approx(
        0.0, abs=1e-6
    )


def test_determinism_and_diagnostics():
    integrator = BoundedLaplaceIntegrator(
        box_probability_draws=50_000, use_common_randoms=True
    )
    problem = gaussian_problem([-0.5], [[4.0]], [[0.0, 3.0]], 0.0, reference=[0.5])
    first = integrator.integrate(problem)
    second = integrator.integrate(problem)
    assert first.logz == second.logz
    diagnostics = first.diagnostics
    assert diagnostics["error_type"] == "box_probability_monte_carlo_only"
    assert diagnostics["approximation_error_estimated"] is False
    assert diagnostics["fallback_used"] is False
    assert "gradient_quadratic_shift" in diagnostics
    assert "precision_logdet" in diagnostics
    assert "precision_symmetry_mismatch" in diagnostics
    assert first.logz_err == diagnostics["log_box_probability_error"]


def test_requires_bounds():
    problem = FastProblem(
        names=["f0"],
        log_density=lambda x: -0.5 * jnp.sum(jnp.asarray(x) ** 2),
        bounds=None,
    )
    with pytest.raises(ValueError):
        BoundedLaplaceIntegrator().integrate(problem)
