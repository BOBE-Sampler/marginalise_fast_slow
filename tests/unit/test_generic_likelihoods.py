"""Unit tests for framework-agnostic JAX fast/slow models and likelihoods."""

from __future__ import annotations

import json
import math

import jax.numpy as jnp
import numpy as np
import pytest

from marg_fast_slow import (
    BoundedLaplaceISIntegrator,
    FastIntegrator,
    IntegrationFailure,
    JaxFastSlowModel,
    MarginalResult,
    MarginalizedLogLikelihood,
    resample_joint_posterior,
)


def test_jax_fast_slow_model_direct_matches_analytic_marginal():
    sigma_f = np.asarray([0.4, 0.7])

    def log_density(slow, fast):
        mean = jnp.asarray([slow[0], 0.5 * slow[0] - 0.2])
        return -0.5 * jnp.sum(((fast - mean) / sigma_f) ** 2) - 0.5 * (
            slow[0] ** 2
        )

    model = JaxFastSlowModel(
        log_density=log_density,
        slow_names=["s"],
        fast_names=["f0", "f1"],
        fast_bounds={"f0": (-8.0, 8.0), "f1": (-8.0, 8.0)},
        slow_bounds={"s": (-5.0, 5.0)},
        slow_labels={"s": r"\theta_s"},
        fast_labels=[r"f_0", r"f_1"],
        batch_size=32,
    )
    assert model.slow_labels == (r"\theta_s",)
    assert model.fast_labels == (r"f_0", r"f_1")

    likelihood = MarginalizedLogLikelihood(
        model,
        {
            "method": "bounded_laplace_is",
            "options": {"n_residual_draws": 128, "seed": 7},
        },
    )
    slow = np.asarray([0.6])
    expected = (
        -0.5 * slow[0] ** 2
        + 0.5 * 2 * math.log(2.0 * math.pi)
        + float(np.sum(np.log(sigma_f)))
    )
    assert likelihood(slow) == pytest.approx(expected, abs=1e-6)
    assert likelihood.last_result is not None
    assert likelihood.last_result.method == "bounded_laplace_is"


def test_jax_fast_slow_model_two_stage_runs_theory_once_per_slow_point():
    theory_calls = 0

    def compute_theory(slow):
        nonlocal theory_calls
        theory_calls += 1
        return jnp.asarray([2.0 * slow[0], -slow[0]])

    def fast_log_density(theory, fast):
        return -0.5 * jnp.sum(((fast - theory) / 0.5) ** 2)

    model = JaxFastSlowModel(
        log_density=fast_log_density,
        theory=compute_theory,
        slow_names=["s"],
        fast_names=["f0", "f1"],
        fast_bounds=[(-6.0, 6.0), (-6.0, 6.0)],
        batch_size=64,
        persistent_jit=False,
    )
    likelihood = MarginalizedLogLikelihood(
        model,
        BoundedLaplaceISIntegrator(n_residual_draws=128, seed=0),
    )

    logz = likelihood([0.25])
    expected = 2 * (0.5 * math.log(2.0 * math.pi) + math.log(0.5))
    assert logz == pytest.approx(expected, abs=1e-6)
    assert theory_calls == 1


def test_jax_fast_slow_model_subclassing_and_unbounded_resampling():
    class _ToyModel(JaxFastSlowModel):
        def __init__(self):
            super().__init__(
                slow_names=["s"],
                fast_names=["f"],
                fast_bounds=None,
                fast_reference=[0.0],
                batch_size=32,
            )

        def compute_theory(self, slow_params):
            return 1.5 * slow_params[0]

        def fast_log_density(self, context, fast_params):
            return -0.5 * ((fast_params[0] - context) / 0.3) ** 2

    model = _ToyModel()
    likelihood = MarginalizedLogLikelihood(model, "bounded_laplace")
    expected = 0.5 * math.log(2.0 * math.pi) + math.log(0.3)
    assert likelihood([0.4]) == pytest.approx(expected, abs=1e-8)

    slow_samples = np.linspace(-0.5, 0.5, 8)[:, None]
    slow_weights = np.ones(8) / 8.0
    recovered = resample_joint_posterior(
        model,
        slow_samples,
        slow_weights,
        BoundedLaplaceISIntegrator(n_residual_draws=64, seed=1),
        n_slow=8,
        seed=2,
        min_ess=10.0,
        show_progress=False,
    )
    assert recovered.joint_samples.shape[1] == 2
    assert np.isclose(np.sum(recovered.weights), 1.0)


def test_jax_fast_slow_model_validation_and_invalid_logz_guard(tmp_path):
    with pytest.raises(TypeError, match="provide log_density"):
        JaxFastSlowModel(slow_names=["s"], fast_names=["f"])

    model = JaxFastSlowModel(
        log_density=lambda s, f: -0.5 * jnp.sum((f - s[0]) ** 2),
        slow_names=["s"],
        fast_names=["f"],
    )
    with pytest.raises(ValueError, match="slow_params shape"):
        model.freeze([0.1, 0.2])

    class _NaNIntegrator(FastIntegrator):
        method = "nan_test"

        def integrate(self, problem, state=None):
            return MarginalResult(logz=float("nan"), method=self.method)

    diag_path = tmp_path / "generic_diag.jsonl"
    likelihood = MarginalizedLogLikelihood(
        model,
        _NaNIntegrator(),
        diagnostic_recorder=diag_path,
    )
    with pytest.raises(IntegrationFailure) as exc_info:
        likelihood([0.1])
    assert exc_info.value.reason == "invalid_marginal_loglike"

    record = json.loads(diag_path.read_text().strip())
    assert record["status"] == "error"
    assert record["integration_failure_reason"] == "invalid_marginal_loglike"
