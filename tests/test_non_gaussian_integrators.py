import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from marg_fast_slow import (
    FastProblem,
    GridIntegrator,
    LaplaceIntegrator,
    LaplaceISIntegrator,
    NautilusIntegrator,
    VegasIntegrator,
)


def test_truncated_gaussian_grid_and_is_match_reference():
    def log_density(x):
        return -0.5 * x[0] ** 2

    problem = FastProblem(
        names=["x"],
        log_density=log_density,
        bounds=np.array([[0.0, 10.0]]),
        reference=np.array([0.0]),
    )
    exact = np.log(0.5 * np.sqrt(2.0 * np.pi))
    grid = GridIntegrator(n_nodes=257).integrate(problem)
    laplace_is = LaplaceISIntegrator(n_draws=8192, seed=4).integrate(problem)

    assert abs(grid.logz - exact) < 1e-5
    assert abs(laplace_is.logz - exact) < 5e-2
    assert 0.4 < laplace_is.diagnostics["in_box_fraction"] < 0.6


def test_laplace_is_improves_skewed_one_dimensional_integral():
    def log_density(x):
        y = x[0]
        return -0.5 * y**2 + 0.22 * y**3 - 0.045 * y**4

    problem = FastProblem(
        names=["x"],
        log_density=lambda x: log_density(jnp.asarray(x)),
        bounds=np.array([[-4.0, 4.0]]),
        reference=np.array([0.0]),
    )
    reference = GridIntegrator(n_nodes=801).integrate(problem).logz
    laplace = LaplaceIntegrator().integrate(problem).logz
    laplace_is = LaplaceISIntegrator(n_draws=16384, seed=7).integrate(problem).logz

    assert abs(laplace_is - reference) < abs(laplace - reference)


def test_laplace_uses_fused_gradient_and_curvature_scaling():
    mean = jnp.array([20.0, 0.002])
    precision = jnp.diag(jnp.array([0.01, 1.0e6]))

    def log_density(x):
        delta = x - mean
        return -0.5 * delta @ precision @ delta

    problem = FastProblem(
        names=["amplitude", "calibration"],
        log_density=log_density,
        bounds=np.array([[-100.0, 100.0], [-0.1, 0.1]]),
        reference=np.array([0.0, 0.0]),
        value_and_gradient=jax.value_and_grad(log_density),
    )
    result = LaplaceIntegrator(ftol=1e-13, gtol=1e-10).integrate(problem)

    np.testing.assert_allclose(result.mode, mean, atol=1e-8)
    assert result.diagnostics["optimizer_used_gradient"] is True
    assert result.diagnostics["coordinate_scale_min"] < 0.01
    assert result.diagnostics["coordinate_scale_max"] > 1.0
    assert result.diagnostics["n_at_bound"] == 0


def test_laplace_uses_explicit_problem_coordinate_scale():
    mean = jnp.array([12.0, 0.004])
    scale = jnp.array([4.0, 0.002])

    def log_density(x):
        delta = (x - mean) / scale
        return -0.5 * delta @ delta

    problem = FastProblem(
        names=["foreground", "calibration"],
        log_density=log_density,
        reference=jnp.zeros(2),
        coordinate_scale=scale,
    )
    result = LaplaceIntegrator(ftol=1e-13, gtol=1e-10).integrate(problem)

    np.testing.assert_allclose(result.mode, mean, atol=1e-7)
    np.testing.assert_allclose(result.covariance, jnp.diag(scale**2), rtol=1e-5)
    assert result.diagnostics["coordinate_scale_min"] == pytest.approx(0.002)
    assert result.diagnostics["coordinate_scale_max"] == pytest.approx(4.0)


def test_vegas_matches_bounded_gaussian_reference():
    pytest.importorskip("vegas")
    problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * x[0] ** 2,
        bounds=np.array([[-6.0, 6.0]]),
        reference=np.array([0.0]),
    )
    result = VegasIntegrator(
        n_evals=1_000,
        n_iterations=4,
        warmup_iterations=2,
    ).integrate(problem)

    assert abs(result.logz - 0.5 * math.log(2.0 * math.pi)) < 0.03
    assert result.logz_err is not None and result.logz_err < 0.02


def test_vegas_whitens_a_correlated_gaussian():
    pytest.importorskip("vegas")
    covariance = jnp.array([[1.0, 0.95], [0.95, 1.0]])
    precision = jnp.linalg.inv(covariance)

    def log_density(x):
        return -0.5 * x @ precision @ x

    problem = FastProblem(
        names=["x", "y"],
        log_density=log_density,
        bounds=np.array([[-6.0, 6.0], [-6.0, 6.0]]),
        reference=np.zeros(2),
    )
    result = VegasIntegrator(
        n_evals=2_000,
        n_iterations=5,
        warmup_iterations=2,
        whiten=True,
        span=4.0,
    ).integrate(problem)
    exact = math.log(2.0 * math.pi) + 0.5 * float(jnp.linalg.slogdet(covariance)[1])

    assert abs(result.logz - exact) < 0.03
    assert result.diagnostics["whitened"] is True
    assert result.diagnostics["whitened_span"] == 4.0


def test_nautilus_matches_bounded_gaussian_reference():
    pytest.importorskip("nautilus")
    problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * x[0] ** 2,
        bounds=np.array([[-6.0, 6.0]]),
        reference=np.array([0.0]),
    )
    result = NautilusIntegrator(n_live=100, n_eff=300, n_batch=64, seed=3).integrate(problem)

    assert abs(result.logz - 0.5 * math.log(2.0 * math.pi)) < 0.08
    assert result.diagnostics["auxiliary_dimension"] is True
