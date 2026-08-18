import math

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
