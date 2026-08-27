"""Tests for the standalone Gaussian box-probability estimator."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

import marg_fast_slow  # noqa: F401  (enables x64 on import)
from marg_fast_slow.gaussian_box import (
    GaussianBoxProbability,
    estimate_gaussian_box_probability,
)


def _one_dimensional_reference(mean, sigma, lo, hi):
    return norm.cdf((hi - mean) / sigma) - norm.cdf((lo - mean) / sigma)


def test_one_dimensional_interior_probability():
    mean = jnp.array([0.0])
    covariance = jnp.array([[1.0]])
    bounds = jnp.array([[-100.0, 100.0]])
    result = estimate_gaussian_box_probability(
        mean=mean,
        covariance=covariance,
        bounds=bounds,
        key=jax.random.PRNGKey(0),
        n_draws=200_000,
    )
    assert result.success
    assert result.probability == pytest.approx(1.0, abs=1e-6)
    assert result.log_probability == pytest.approx(0.0, abs=1e-6)


def test_one_dimensional_matches_truncated_normal():
    mean_value, sigma = 0.3, 0.7
    lo, hi = -0.2, 1.1
    reference = _one_dimensional_reference(mean_value, sigma, lo, hi)
    result = estimate_gaussian_box_probability(
        mean=jnp.array([mean_value]),
        covariance=jnp.array([[sigma**2]]),
        bounds=jnp.array([[lo, hi]]),
        key=jax.random.PRNGKey(1),
        n_draws=1_000_000,
    )
    assert result.success
    # Monte Carlo error at N = 1e6 is well under 1e-3 in probability here.
    assert result.probability == pytest.approx(reference, abs=3e-3)
    assert result.log_probability == pytest.approx(math.log(reference), abs=5e-3)


def test_covariance_and_precision_cholesky_agree():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(3, 3))
    covariance = a @ a.T + 3.0 * np.eye(3)
    precision = np.linalg.inv(covariance)
    precision_cholesky = np.linalg.cholesky(precision)
    mean = jnp.array([0.1, -0.2, 0.05])
    bounds = jnp.array([[-1.0, 1.0], [-1.5, 0.5], [-0.8, 1.2]])
    # A shared fixed panel makes the two estimates numerically comparable.
    standard = jax.random.normal(jax.random.PRNGKey(7), (400_000, 3))

    from_cov = estimate_gaussian_box_probability(
        mean=mean,
        covariance=jnp.asarray(covariance),
        bounds=bounds,
        n_draws=400_000,
        standard_normals=standard,
    )
    from_prec = estimate_gaussian_box_probability(
        mean=mean,
        precision_cholesky=jnp.asarray(precision_cholesky),
        bounds=bounds,
        n_draws=400_000,
        standard_normals=standard,
    )
    assert from_cov.success and from_prec.success
    # Both draw the same Gaussian from the same standard normals but through
    # different factorisations, so they agree to Monte Carlo tolerance.
    assert from_cov.probability == pytest.approx(from_prec.probability, abs=5e-3)


def test_correlation_requires_joint_probability():
    # A strongly correlated 2D Gaussian: the joint box probability must differ
    # from the product of the marginal one-dimensional probabilities.
    rho = 0.9
    covariance = jnp.array([[1.0, rho], [rho, 1.0]])
    mean = jnp.array([0.0, 0.0])
    bounds = jnp.array([[-0.5, 0.5], [-0.5, 0.5]])
    result = estimate_gaussian_box_probability(
        mean=mean,
        covariance=covariance,
        bounds=bounds,
        key=jax.random.PRNGKey(3),
        n_draws=1_000_000,
    )
    marginal = _one_dimensional_reference(0.0, 1.0, -0.5, 0.5)
    product_of_marginals = marginal**2
    assert result.success
    # With rho = 0.9 the joint probability is materially larger than the
    # independent product, confirming the joint box probability is used.
    assert result.probability > product_of_marginals + 0.02


def test_determinism_with_fixed_standard_normals():
    mean = jnp.array([0.2, -0.1])
    covariance = jnp.array([[1.0, 0.3], [0.3, 0.8]])
    bounds = jnp.array([[-1.0, 1.0], [-1.0, 1.0]])
    standard = jax.random.normal(jax.random.PRNGKey(11), (50_000, 2))
    kwargs = dict(
        mean=mean,
        covariance=covariance,
        bounds=bounds,
        n_draws=50_000,
        standard_normals=standard,
    )
    first = estimate_gaussian_box_probability(**kwargs)
    second = estimate_gaussian_box_probability(**kwargs)
    assert first.probability == second.probability
    assert first.log_probability == second.log_probability
    assert first.n_inside == second.n_inside


def test_zero_count_extends_budget_then_fails():
    # A box far in the tails: essentially no mass. With a tiny initial sample
    # count the estimator must extend its proposal budget and, failing to find
    # any sample, return a failed (not -inf-success) status.
    mean = jnp.array([0.0])
    covariance = jnp.array([[1.0]])
    bounds = jnp.array([[50.0, 51.0]])
    result = estimate_gaussian_box_probability(
        mean=mean,
        covariance=covariance,
        bounds=bounds,
        key=jax.random.PRNGKey(5),
        n_draws=16,
        max_draws=4096,
    )
    assert isinstance(result, GaussianBoxProbability)
    assert not result.success
    assert result.n_inside == 0
    assert math.isinf(result.log_probability) and result.log_probability < 0
    assert result.n_draws > 16  # the budget was extended
    assert result.diagnostics.get("zero_count_doublings", 0) >= 1


def test_zero_count_recovers_when_mass_is_found():
    # A small box with modest but nonzero mass and a tiny starting budget: the
    # doubling guard should eventually find samples and succeed.
    mean = jnp.array([0.0])
    covariance = jnp.array([[1.0]])
    bounds = jnp.array([[1.9, 2.1]])  # ~2 sigma, small but reachable
    result = estimate_gaussian_box_probability(
        mean=mean,
        covariance=covariance,
        bounds=bounds,
        key=jax.random.PRNGKey(9),
        n_draws=8,
        max_draws=1 << 18,
    )
    assert result.success
    assert result.n_inside > 0
    reference = _one_dimensional_reference(0.0, 1.0, 1.9, 2.1)
    # Loose tolerance: the estimate is coarse, but the order of magnitude and
    # sign of log P_B must be right.
    assert result.probability == pytest.approx(reference, rel=0.5)


def test_requires_exactly_one_factorisation():
    mean = jnp.array([0.0])
    bounds = jnp.array([[-1.0, 1.0]])
    with pytest.raises(ValueError):
        estimate_gaussian_box_probability(
            mean=mean,
            bounds=bounds,
            key=jax.random.PRNGKey(0),
            n_draws=100,
        )
    with pytest.raises(ValueError):
        estimate_gaussian_box_probability(
            mean=mean,
            covariance=jnp.array([[1.0]]),
            precision_cholesky=jnp.array([[1.0]]),
            bounds=bounds,
            key=jax.random.PRNGKey(0),
            n_draws=100,
        )


def test_rejects_nonfinite_inputs():
    bounds = jnp.array([[-1.0, 1.0]])
    with pytest.raises(ValueError):
        estimate_gaussian_box_probability(
            mean=jnp.array([jnp.nan]),
            covariance=jnp.array([[1.0]]),
            bounds=bounds,
            key=jax.random.PRNGKey(0),
            n_draws=100,
        )


def test_analytic_error_matches_formula():
    mean = jnp.array([0.0])
    covariance = jnp.array([[1.0]])
    bounds = jnp.array([[-1.0, 1.0]])
    n_draws = 200_000
    result = estimate_gaussian_box_probability(
        mean=mean,
        covariance=covariance,
        bounds=bounds,
        key=jax.random.PRNGKey(2),
        n_draws=n_draws,
    )
    p = result.probability
    expected_error = math.sqrt((1.0 - p) / (n_draws * p))
    assert result.log_probability_error == pytest.approx(expected_error, rel=1e-6)
