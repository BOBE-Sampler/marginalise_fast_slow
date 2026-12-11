import json
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from marg_fast_slow import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
    FastProblem,
    GaussHermiteIntegrator,
    GaussianCovModel,
    GridIntegrator,
    IntegrationFailure,
    IntegratorDiagnosticRecorder,
    MarginalizedLogLikelihood,
)


def make_model():
    mean = np.array([0.2, -0.1, 0.3])
    covariance = np.array(
        [
            [1.0, 0.25, -0.10],
            [0.25, 0.7, 0.18],
            [-0.10, 0.18, 0.5],
        ]
    )
    return GaussianCovModel(
        mean=mean,
        covariance=covariance,
        param_names=["s", "f0", "f1"],
        slow_names=["s"],
        fast_names=["f0", "f1"],
        n_sigma_bounds=10.0,
    )


def test_gaussian_integrators_agree_with_analytic_reference():
    model = make_model()
    slow = np.array([0.35])
    problem = model.freeze(slow)
    unbounded = replace(problem, bounds=None)
    exact = model.analytic_marginal_logl(slow)

    laplace = BoundedLaplaceIntegrator().integrate(unbounded).logz
    gh_res = GaussHermiteIntegrator(n_nodes=9).integrate(unbounded)
    grid = GridIntegrator(n_nodes=45).integrate(problem).logz
    midpoint = GridIntegrator(n_nodes=101, rule="midpoint").integrate(problem)
    laplace_is = (
        BoundedLaplaceISIntegrator(n_residual_draws=4096, seed=11)
        .integrate(unbounded)
        .logz
    )

    assert abs(laplace - exact) < 1e-7
    assert abs(gh_res.logz - exact) < 1e-7
    assert gh_res.samples.shape == (81, 2)
    assert gh_res.log_weights.shape == (81,)
    assert abs(grid - exact) < 5e-4
    assert abs(midpoint.logz - exact) < 5e-4
    assert midpoint.diagnostics["rule"] == "midpoint"
    assert abs(laplace_is - exact) < 5e-3


def test_grid_and_gauss_hermite_validation_and_batching():
    with pytest.raises(ValueError, match="at least one fast parameter"):
        FastProblem(names=[], log_density=lambda x: 0.0)
    with pytest.raises(ValueError, match="unknown grid rule"):
        GridIntegrator(rule="simpson")
    with pytest.raises(ValueError, match="positive"):
        GaussHermiteIntegrator(n_nodes=0)

    inf_problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * x[0] ** 2,
        bounds=np.array([[-np.inf, 1.0]]),
    )
    with pytest.raises(ValueError, match="requires finite bounds"):
        GridIntegrator(n_nodes=5).integrate(inf_problem)
    with pytest.raises(ValueError, match="fully finite box"):
        GaussHermiteIntegrator(n_nodes=5).integrate(inf_problem)

    # Gauss-Hermite uses a single batched call and masks out-of-bounds nodes.
    batch_calls = []

    def batch_log_density(points):
        batch_calls.append(np.asarray(points, dtype=float))
        assert np.all((points[:, 0] >= -1.0) & (points[:, 0] <= 1.0))
        return -0.5 * points[:, 0] ** 2

    bounded_problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * x[0] ** 2,
        batch_log_density=batch_log_density,
        bounds=np.array([[-1.0, 1.0]]),
        reference=np.array([0.0]),
    )
    gh = GaussHermiteIntegrator(n_nodes=11).integrate(bounded_problem)
    assert len(batch_calls) == 1
    assert gh.diagnostics["n_grid_points"] == 11
    assert gh.diagnostics["n_evals"] < 11
    assert gh.diagnostics["n_finite"] == gh.diagnostics["n_evals"]

    bad_problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * x[0] ** 2,
        batch_log_density=lambda pts: jnp.full(len(pts), jnp.nan),
        reference=np.array([0.0]),
    )
    with pytest.raises(IntegrationFailure) as caught:
        GaussHermiteIntegrator(n_nodes=5).integrate(bad_problem)
    assert caught.value.reason == "invalid_gauss_hermite_weights"


def test_marginal_likelihood_records_bounded_laplace_is_diagnostics(tmp_path):
    path = tmp_path / "diagnostics.jsonl"
    recorder = IntegratorDiagnosticRecorder(path)
    likelihood = MarginalizedLogLikelihood(
        make_model(),
        BoundedLaplaceISIntegrator(
            n_residual_draws=32,
            box_probability_draws=4096,
            seed=4,
        ),
        keep_state=False,
        diagnostic_recorder=recorder,
    )

    result = likelihood.evaluate(np.array([0.35]))
    records = [json.loads(line) for line in path.read_text().splitlines()]

    assert recorder.n_records == 1
    assert len(records) == 1
    assert records[0]["evaluation"] == 0
    assert records[0]["status"] == "success"
    assert records[0]["s"] == 0.35
    assert records[0]["logz"] == result.logz
    assert records[0]["n_residual_draws"] == 32
    assert records[0]["model_freeze_seconds"] >= 0.0
    assert records[0]["fast_integration_seconds"] >= 0.0
    assert result.diagnostics["model_freeze_seconds"] >= 0.0
    assert result.diagnostics["fast_integration_seconds"] >= 0.0
    assert "residual_ess" in records[0]
    assert "fast_mode_f0" in records[0]
    assert "fast_mode_f1" in records[0]
    assert "log_weights" not in records[0]
