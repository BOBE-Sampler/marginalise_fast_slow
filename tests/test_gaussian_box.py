"""Tests for the standalone Gaussian box-probability estimator."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from marg_fast_slow.gaussian_box import estimate_gaussian_box_probability


def _normal_interval_probability(mean, sigma, lo, hi):
    scale = sigma * math.sqrt(2.0)
    return 0.5 * (
        math.erf((hi - mean) / scale) - math.erf((lo - mean) / scale)
    )


def _estimate_one_dimensional(
    lo,
    hi,
    *,
    mean=0.0,
    sigma=1.0,
    n_draws=100_000,
    seed=0,
    **kwargs,
):
    return estimate_gaussian_box_probability(
        mean=jnp.array([mean]),
        covariance=jnp.array([[sigma**2]]),
        bounds=jnp.array([[lo, hi]]),
        key=jax.random.PRNGKey(seed),
        n_draws=n_draws,
        **kwargs,
    )


def test_one_dimensional_matches_truncated_normal():
    mean_value, sigma = 0.3, 0.7
    lo, hi = -0.2, 1.1
    result = _estimate_one_dimensional(
        lo, hi, mean=mean_value, sigma=sigma, n_draws=200_000, seed=1
    )
    reference = _normal_interval_probability(mean_value, sigma, lo, hi)

    assert result.probability == pytest.approx(reference, abs=4e-3)
    expected_error = math.sqrt(
        (1.0 - result.probability) / (result.n_draws * result.probability)
    )
    assert result.log_probability_error == pytest.approx(expected_error)


def test_covariance_and_precision_cholesky_agree():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(3, 3))
    covariance = a @ a.T + 3.0 * np.eye(3)
    precision = np.linalg.inv(covariance)
    precision_cholesky = np.linalg.cholesky(precision)
    mean = jnp.array([0.1, -0.2, 0.05])
    bounds = jnp.array([[-1.0, 1.0], [-1.5, 0.5], [-0.8, 1.2]])
    # A shared fixed panel makes the two estimates numerically comparable.
    standard = jax.random.normal(jax.random.PRNGKey(7), (100_000, 3))

    from_cov = estimate_gaussian_box_probability(
        mean=mean,
        covariance=jnp.asarray(covariance),
        bounds=bounds,
        n_draws=len(standard),
        standard_normals=standard,
    )
    from_prec = estimate_gaussian_box_probability(
        mean=mean,
        precision_cholesky=jnp.asarray(precision_cholesky),
        bounds=bounds,
        n_draws=len(standard),
        standard_normals=standard,
    )
    assert from_cov.success and from_prec.success
    # Both draw the same Gaussian from the same standard normals but through
    # different factorisations, so they agree to Monte Carlo tolerance.
    assert from_cov.probability == pytest.approx(from_prec.probability, abs=1e-2)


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
        n_draws=200_000,
    )
    marginal = _normal_interval_probability(0.0, 1.0, -0.5, 0.5)
    product_of_marginals = marginal**2
    assert result.success
    # With rho = 0.9 the joint probability is materially larger than the
    # independent product, confirming the joint box probability is used.
    assert result.probability > product_of_marginals + 0.02


def test_zero_count_extends_budget_then_fails():
    # A box far in the tails: essentially no mass. With a tiny initial sample
    # count the estimator must extend its proposal budget and, failing to find
    # any sample, return a failed (not -inf-success) status.
    result = _estimate_one_dimensional(
        50.0,
        51.0,
        n_draws=16,
        seed=5,
        max_draws=4096,
    )
    assert not result.success
    assert result.log_probability == -math.inf
    assert result.n_draws == 4096


def test_zero_count_recovers_when_mass_is_found():
    # A small box with modest but nonzero mass and a tiny starting budget: the
    # doubling guard should eventually find samples and succeed.
    result = _estimate_one_dimensional(
        1.9,
        2.1,
        n_draws=8,
        seed=9,
        max_draws=1 << 18,
    )
    assert result.success
    reference = _normal_interval_probability(0.0, 1.0, 1.9, 2.1)
    # Loose tolerance: the estimate is coarse, but the order of magnitude and
    # sign of log P_B must be right.
    assert result.probability == pytest.approx(reference, rel=0.5)


@pytest.mark.parametrize(
    ("covariance", "precision_cholesky"),
    [(None, None), (jnp.eye(1), jnp.eye(1))],
)
def test_requires_exactly_one_factorisation(covariance, precision_cholesky):
    mean = jnp.array([0.0])
    bounds = jnp.array([[-1.0, 1.0]])
    with pytest.raises(ValueError, match="exactly one"):
        estimate_gaussian_box_probability(
            mean=mean,
            covariance=covariance,
            precision_cholesky=precision_cholesky,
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
