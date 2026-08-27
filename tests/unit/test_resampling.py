import jax
import jax.numpy as jnp
import numpy as np
import pytest

from marg_fast_slow import (
    FastIntegrator,
    GaussianCovModel,
    LaplaceISIntegrator,
    LaplaceIntegrator,
    MarginalResult,
    resample_joint_posterior,
    systematic_resample,
)
from marg_fast_slow.types import IntegrationFailure, IntegratorState


class _FlakyIntegrator(FastIntegrator):
    """Conditional integrator that raises IntegrationFailure on chosen calls.

    Returns 64 uniformly weighted draws on every other call, so the resampler
    can exercise its zero-weight skip path deterministically.
    """

    method = "flaky"

    def __init__(self, *, fail_on_call=None, always_fail=False):
        self.fail_on_call = fail_on_call
        self.always_fail = always_fail
        self.calls = 0

    def integrate(self, problem, state=None):
        self.calls += 1
        if self.always_fail or self.calls == self.fail_on_call:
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
    model = GaussianCovModel(
        mean=jnp.zeros(2),
        covariance=jnp.array([[1.0, 0.8], [0.8, 1.0]]),
        param_names=["slow", "fast"],
        slow_names=["slow"],
        fast_names=["fast"],
        bounds={"slow": (-10.0, 10.0), "fast": (-10.0, 10.0)},
    )
    integrator = LaplaceISIntegrator(
        n_draws=2048,
        seed=9,
        use_common_randoms=False,
    )
    kwargs = dict(
        model=model,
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

    assert first.joint_samples.shape == (3 * integrator.n_draws, 2)
    np.testing.assert_array_equal(first.joint_samples, second.joint_samples)
    np.testing.assert_array_equal(first.weights, second.weights)
    np.testing.assert_allclose(jnp.sum(first.weights), 1.0, atol=1e-12)
    assert float(jnp.max(first.weights)) > float(jnp.min(first.weights))
    np.testing.assert_allclose(
        jnp.average(first.slow_samples[:, 0], weights=first.weights),
        0.1,
        atol=1e-12,
    )

    residual = first.fast_samples[:, 0] - 0.8 * first.slow_samples[:, 0]
    residual_mean = jnp.average(residual, weights=first.weights)
    residual_variance = jnp.average((residual - residual_mean) ** 2, weights=first.weights)
    assert abs(float(residual_mean)) < 0.04
    assert abs(float(residual_variance) - 0.36) < 0.04
    assert float(jnp.min(first.diagnostics["conditional_ess_fraction"])) > 0.99
    assert first.diagnostics["n_unique_slow"] == 3


def test_joint_resampling_requires_sample_producing_integrator():
    model = GaussianCovModel(
        mean=jnp.zeros(2),
        covariance=jnp.eye(2),
        param_names=["slow", "fast"],
        slow_names=["slow"],
        fast_names=["fast"],
    )

    # A non-sample-producing integrator yields no usable draws at every slow
    # point; the fault-tolerant resampler skips them all and then raises a clear
    # error rather than returning an empty posterior.
    with pytest.raises(
        RuntimeError, match="conditional samples and log_weights"
    ):
        resample_joint_posterior(
            model,
            slow_samples=jnp.array([[0.0]]),
            slow_weights=jnp.ones(1),
            conditional_integrator=LaplaceIntegrator(),
            n_slow=1,
        )


def _two_param_model():
    return GaussianCovModel(
        mean=jnp.zeros(2),
        covariance=jnp.array([[1.0, 0.8], [0.8, 1.0]]),
        param_names=["slow", "fast"],
        slow_names=["slow"],
        fast_names=["fast"],
        bounds={"slow": (-10.0, 10.0), "fast": (-10.0, 10.0)},
    )


def test_joint_resampling_skips_integration_failures_with_zero_weight():
    model = _two_param_model()
    # Three unique slow rows are visited in ascending order (calls 1, 2, 3);
    # fail the middle one (slow value 0.0, source row 1).
    integrator = _FlakyIntegrator(fail_on_call=2)
    result = resample_joint_posterior(
        model,
        slow_samples=jnp.array([[-1.0], [0.0], [1.0]]),
        slow_weights=jnp.array([0.3, 0.4, 0.3]),
        conditional_integrator=integrator,
        n_slow=90,
        seed=3,
        min_ess=1.0,
        warn_ess_fraction=0.0,
    )

    assert result.diagnostics["n_unique_slow"] == 3
    assert result.diagnostics["n_failed_slow"] == 1
    assert result.diagnostics["n_succeeded_slow"] == 2
    assert 1 in np.asarray(result.diagnostics["failed_source_indices"]).tolist()
    # No draws survive from the failed slow value (0.0); its mass is redistributed.
    surviving = np.unique(np.round(np.asarray(result.slow_samples[:, 0]), 6))
    assert 0.0 not in surviving.tolist()
    assert set(surviving.tolist()) == {-1.0, 1.0}
    np.testing.assert_allclose(jnp.sum(result.weights), 1.0, atol=1e-12)


def test_joint_resampling_raises_when_every_point_fails():
    model = _two_param_model()
    with pytest.raises(RuntimeError, match="all .* conditional integrations failed"):
        resample_joint_posterior(
            model,
            slow_samples=jnp.array([[-1.0], [1.0]]),
            slow_weights=jnp.array([0.5, 0.5]),
            conditional_integrator=_FlakyIntegrator(always_fail=True),
            n_slow=20,
            seed=1,
        )


def test_laplace_is_advances_independent_random_key():
    model = GaussianCovModel(
        mean=jnp.zeros(2),
        covariance=jnp.eye(2),
        param_names=["slow", "fast"],
        slow_names=["slow"],
        fast_names=["fast"],
    )
    problem = model.freeze(jnp.array([0.0]))
    integrator = LaplaceISIntegrator(n_draws=32, use_common_randoms=False)
    initial = IntegratorState(random_key=jax.random.PRNGKey(5))

    first = integrator.integrate(problem, state=initial)
    second = integrator.integrate(problem, state=first.state)
    repeated = integrator.integrate(problem, state=initial)

    assert not np.array_equal(first.samples, second.samples)
    np.testing.assert_array_equal(first.samples, repeated.samples)


class ConcentratedWeightIntegrator(FastIntegrator):
    method = "concentrated_weights"

    def integrate(self, problem, state=None):
        samples = jnp.linspace(-1.0, 1.0, 100)[:, None]
        log_weights = jnp.concatenate((jnp.zeros(1), jnp.full(99, -20.0)))
        return MarginalResult(
            logz=0.0,
            method=self.method,
            samples=samples,
            log_weights=log_weights,
            state=state,
        )


def test_low_ess_fraction_warns_and_is_recorded():
    model = GaussianCovModel(
        mean=jnp.zeros(2),
        covariance=jnp.eye(2),
        param_names=["slow", "fast"],
        slow_names=["slow"],
        fast_names=["fast"],
    )

    with pytest.warns(RuntimeWarning, match="below the warning threshold"):
        result = resample_joint_posterior(
            model,
            slow_samples=jnp.array([[0.0]]),
            slow_weights=jnp.ones(1),
            conditional_integrator=ConcentratedWeightIntegrator(),
            n_slow=1,
            min_ess=0.0,
            warn_ess_fraction=0.05,
        )

    assert result.diagnostics["n_low_ess"] == 1
    np.testing.assert_array_equal(result.diagnostics["low_ess_source_indices"], [0])
    assert result.diagnostics["max_normalized_weight"][0] > 0.99
    np.testing.assert_allclose(jnp.sum(result.weights), 1.0)


def test_absolute_ess_floor_still_raises():
    model = GaussianCovModel(
        mean=jnp.zeros(2),
        covariance=jnp.eye(2),
        param_names=["slow", "fast"],
        slow_names=["slow"],
        fast_names=["fast"],
    )

    with pytest.raises(RuntimeError, match="below the hard minimum"):
        resample_joint_posterior(
            model,
            slow_samples=jnp.array([[0.0]]),
            slow_weights=jnp.ones(1),
            conditional_integrator=ConcentratedWeightIntegrator(),
            n_slow=1,
            min_ess=20.0,
        )
