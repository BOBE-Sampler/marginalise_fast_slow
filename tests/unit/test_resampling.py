import jax
import jax.numpy as jnp
import numpy as np
import pytest

from marg_fast_slow import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
    FastIntegrator,
    GaussianCovModel,
    MarginalResult,
    resample_joint_posterior,
    systematic_resample,
)
from marg_fast_slow.types import IntegrationFailure


def _two_param_model():
    return GaussianCovModel(
        mean=jnp.zeros(2),
        covariance=jnp.array([[1.0, 0.8], [0.8, 1.0]]),
        param_names=["slow", "fast"],
        slow_names=["slow"],
        fast_names=["fast"],
        bounds={"slow": (-10.0, 10.0), "fast": (-10.0, 10.0)},
    )


class _FlakyIntegrator(FastIntegrator):
    """Return uniform draws except on selected failing calls."""

    method = "flaky"

    def __init__(self, *, fail_on_call=None):
        self.fail_on_call = fail_on_call
        self.calls = 0

    def integrate(self, problem, state=None):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise IntegrationFailure("boom", reason="test")
        key = state.random_key if state is not None else jax.random.PRNGKey(0)
        draws = jax.random.normal(key, (64, problem.dim))
        return MarginalResult(
            logz=0.0,
            method=self.method,
            samples=draws,
            log_weights=jnp.zeros(64),
        )


def test_systematic_resample_reproduces_weight_proportions():
    log_weights = jnp.log(jnp.array([0.1, 0.2, 0.7]))
    indices = systematic_resample(log_weights, 100, jax.random.PRNGKey(2))

    np.testing.assert_array_equal(jnp.bincount(indices, length=3), [10, 20, 70])


def test_joint_resampling_recovers_gaussian_conditionals_reproducibly():
    integrator = BoundedLaplaceISIntegrator(
        n_residual_draws=2048,
        box_probability_draws=4096,
        seed=9,
        use_common_randoms=False,
    )
    kwargs = dict(
        model=_two_param_model(),
        slow_samples=jnp.array([[-1.0], [0.0], [1.0]]),
        slow_weights=jnp.array([0.2, 0.5, 0.3]),
        conditional_integrator=integrator,
        n_slow=100,
        seed=12,
        min_ess=20.0,
        warn_ess_fraction=0.9,
    )

    first = resample_joint_posterior(**kwargs)
    second = resample_joint_posterior(**kwargs)

    assert first.joint_samples.shape == (
        3 * integrator.n_residual_draws,
        2,
    )
    np.testing.assert_array_equal(first.joint_samples, second.joint_samples)
    np.testing.assert_array_equal(first.weights, second.weights)
    np.testing.assert_allclose(jnp.sum(first.weights), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        jnp.average(first.slow_samples[:, 0], weights=first.weights),
        0.1,
        atol=1e-12,
    )

    residual = first.fast_samples[:, 0] - 0.8 * first.slow_samples[:, 0]
    residual_mean = jnp.average(residual, weights=first.weights)
    residual_variance = jnp.average(
        (residual - residual_mean) ** 2, weights=first.weights
    )
    assert abs(float(residual_mean)) < 0.04
    assert abs(float(residual_variance) - 0.36) < 0.04


def test_joint_resampling_requires_sample_producing_integrator():
    with pytest.raises(
        RuntimeError, match="conditional samples and log_weights"
    ):
        resample_joint_posterior(
            _two_param_model(),
            slow_samples=jnp.array([[0.0]]),
            slow_weights=jnp.ones(1),
            conditional_integrator=BoundedLaplaceIntegrator(
                box_probability_draws=4096
            ),
            n_slow=1,
        )


def test_joint_resampling_skips_integration_failures_with_zero_weight():
    # Three unique slow rows are visited in ascending order (calls 1, 2, 3);
    # fail the middle one (slow value 0.0, source row 1).
    integrator = _FlakyIntegrator(fail_on_call=2)
    with pytest.warns(RuntimeWarning, match="failed conditional integration"):
        result = resample_joint_posterior(
            _two_param_model(),
            slow_samples=jnp.array([[-1.0], [0.0], [1.0]]),
            slow_weights=jnp.array([0.3, 0.4, 0.3]),
            conditional_integrator=integrator,
            n_slow=90,
            seed=3,
            min_ess=1.0,
            warn_ess_fraction=0.0,
        )

    assert result.diagnostics["n_failed_slow"] == 1
    np.testing.assert_array_equal(result.diagnostics["failed_source_indices"], [1])
    surviving = np.unique(np.round(np.asarray(result.slow_samples[:, 0]), 6))
    assert set(surviving.tolist()) == {-1.0, 1.0}


class _ConcentratedWeightIntegrator(FastIntegrator):
    method = "concentrated_weights"

    def integrate(self, problem, state=None):
        samples = jnp.linspace(-1.0, 1.0, 100)[:, None]
        log_weights = jnp.concatenate((jnp.zeros(1), jnp.full(99, -20.0)))
        return MarginalResult(
            logz=0.0,
            method=self.method,
            samples=samples,
            log_weights=log_weights,
        )


def test_low_ess_fraction_warns_and_is_recorded():
    with pytest.warns(RuntimeWarning, match="below the warning threshold"):
        result = resample_joint_posterior(
            _two_param_model(),
            slow_samples=jnp.array([[0.0]]),
            slow_weights=jnp.ones(1),
            conditional_integrator=_ConcentratedWeightIntegrator(),
            n_slow=1,
            min_ess=0.0,
            warn_ess_fraction=0.05,
        )

    np.testing.assert_array_equal(result.diagnostics["low_ess_source_indices"], [0])
    assert result.diagnostics["max_normalized_weight"][0] > 0.99


def test_absolute_ess_floor_still_raises():
    with pytest.raises(RuntimeError, match="below the hard minimum"):
        resample_joint_posterior(
            _two_param_model(),
            slow_samples=jnp.array([[0.0]]),
            slow_weights=jnp.ones(1),
            conditional_integrator=_ConcentratedWeightIntegrator(),
            n_slow=1,
            min_ess=20.0,
        )


def test_joint_resampling_skips_freeze_failures_and_supports_unweighted():
    base = _two_param_model()

    class _FlakyFreezeModel:
        slow_names = base.slow_names
        fast_names = base.fast_names

        def freeze(self, slow_params):
            if float(slow_params[0]) == 0.0:
                raise IntegrationFailure("theory failed", reason="theory")
            return base.freeze(slow_params)

    with pytest.warns(RuntimeWarning, match="failed conditional integration"):
        result = resample_joint_posterior(
            _FlakyFreezeModel(),
            slow_samples=jnp.array([[-1.0], [0.0], [1.0]]),
            slow_weights=jnp.array([0.3, 0.4, 0.3]),
            conditional_integrator=_FlakyIntegrator(),
            n_slow=60,
            seed=4,
            min_ess=1.0,
            warn_ess_fraction=0.0,
            show_progress=False,
        )

    assert result.diagnostics["n_failed_slow"] == 1
    np.testing.assert_array_equal(
        result.diagnostics["failed_source_indices"], [1]
    )
    unweighted = result.resample_unweighted(30, seed=5)
    assert unweighted.shape == (30, 2)
