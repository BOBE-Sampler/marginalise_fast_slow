import json

import numpy as np

from marg_fast_slow import (
    AnalyticGaussianIntegrator,
    GaussHermiteIntegrator,
    GaussianCovModel,
    GridIntegrator,
    IntegratorDiagnosticRecorder,
    LaplaceIntegrator,
    LaplaceISIntegrator,
    MarginalizedLogLikelihood,
    UniformGridIntegrator,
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
    problem = make_model().freeze(np.array([0.35]))
    exact = AnalyticGaussianIntegrator().integrate(problem).logz

    laplace = LaplaceIntegrator().integrate(problem).logz
    gh = GaussHermiteIntegrator(n_nodes=9).integrate(problem).logz
    grid = GridIntegrator(n_nodes=45).integrate(problem).logz
    uniform_grid = UniformGridIntegrator(n_nodes=101).integrate(problem).logz
    laplace_is = (
        LaplaceISIntegrator(n_draws=4096, seed=11).integrate(problem).logz
    )

    assert abs(laplace - exact) < 1e-7
    assert abs(gh - exact) < 1e-7
    assert abs(grid - exact) < 5e-4
    assert abs(uniform_grid - exact) < 5e-4
    assert abs(laplace_is - exact) < 5e-3


def test_laplace_is_reuses_common_random_numbers():
    problem = make_model().freeze(np.array([0.35]))
    integrator = LaplaceISIntegrator(n_draws=512, seed=123)
    first = integrator.integrate(problem)
    second = integrator.integrate(problem, state=first.state)

    np.testing.assert_allclose(first.samples, second.samples)
    assert first.logz == second.logz


def test_marginal_likelihood_records_laplace_is_diagnostics(tmp_path):
    path = tmp_path / "diagnostics.jsonl"
    recorder = IntegratorDiagnosticRecorder(path)
    likelihood = MarginalizedLogLikelihood(
        make_model(),
        LaplaceISIntegrator(n_draws=32, seed=4),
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
    assert records[0]["n_draws"] == 32
    assert records[0]["model_freeze_seconds"] >= 0.0
    assert records[0]["fast_integration_seconds"] >= 0.0
    assert result.diagnostics["model_freeze_seconds"] >= 0.0
    assert result.diagnostics["fast_integration_seconds"] >= 0.0
    assert "ess_fraction" in records[0]
    assert "fast_mode_f0" in records[0]
    assert "fast_mode_f1" in records[0]
    assert "log_weights" not in records[0]


def test_laplace_optimizer_records_configured_history_size():
    problem = make_model().freeze(np.array([0.35]))
    result = LaplaceIntegrator(maxcor=2).integrate(problem)

    assert result.diagnostics["optimizer_maxcor"] == 2


def test_gaussian_optimizer_coordinates_support_extensions_and_bounds():
    model = make_model()
    slow = np.array([0.35, -1.0])
    mean, covariance, _ = model.conditional_fast(np.array([slow[0]]))

    optimizer_mean, optimizer_scale = model.optimizer_coordinates(
        slow,
        ["s", "w0"],
        [[-1.0, 1.0], [-1.0, 1.0]],
    )
    np.testing.assert_allclose(optimizer_mean, mean)
    np.testing.assert_allclose(optimizer_scale, np.sqrt(np.diag(covariance)))

    bounded_mean, bounded_scale = model.optimizer_coordinates(
        slow,
        ["s", "w0"],
        [[-0.05, 0.05], [-0.2, 0.2]],
    )
    bounded_mean = np.asarray(bounded_mean)
    bounded_scale = np.asarray(bounded_scale)
    assert np.all(bounded_mean > np.array([-0.05, -0.2]))
    assert np.all(bounded_mean < np.array([0.05, 0.2]))
    assert np.all(bounded_scale <= np.array([0.1, 0.4]))
