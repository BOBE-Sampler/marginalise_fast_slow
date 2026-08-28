import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from marg_fast_slow import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
    FastProblem,
    GridIntegrator,
    IntegrationFailure,
    LaplaceIntegrator,
    LaplaceISIntegrator,
    NautilusIntegrator,
    VegasIntegrator,
)
from marg_fast_slow.optimization import fit_laplace


def gaussian_problem(mean, precision, bounds, *, reference=None):
    mean = jnp.asarray(mean)
    precision = jnp.asarray(precision)

    def log_density(x):
        delta = jnp.asarray(x) - mean
        return -0.5 * delta @ precision @ delta

    return FastProblem(
        names=[f"f{i}" for i in range(len(mean))],
        log_density=log_density,
        bounds=jnp.asarray(bounds),
        reference=None if reference is None else jnp.asarray(reference),
    )


def gaussian_box_logz(precision, box_probability):
    dimension = len(precision)
    _, logdet_precision = np.linalg.slogdet(np.asarray(precision))
    return (
        0.5 * dimension * math.log(2.0 * math.pi)
        - 0.5 * logdet_precision
        + math.log(box_probability)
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
    assert laplace_is.diagnostics["proposal_method"] == "bounded_quadratic"
    assert laplace_is.diagnostics["in_box_fraction"] == 1.0


def test_bounded_laplace_matches_boundary_gaussian():
    mean = -1.0
    sigma = 0.5
    lo, hi = 0.0, 5.0
    precision = [[1.0 / sigma**2]]
    box_probability = 0.5 * (
        math.erf((hi - mean) / (sigma * math.sqrt(2.0)))
        - math.erf((lo - mean) / (sigma * math.sqrt(2.0)))
    )
    exact = gaussian_box_logz(precision, box_probability)
    problem = gaussian_problem(
        [mean], precision, [[lo, hi]], reference=[0.5]
    )

    bounded = BoundedLaplaceIntegrator(
        box_probability_draws=500_000
    ).integrate(problem)
    ordinary = LaplaceIntegrator().integrate(problem)

    assert bounded.logz == pytest.approx(exact, abs=3.0e-2)
    assert abs(ordinary.logz - exact) > 1.5
    assert bounded.diagnostics["shifted_mean_outside_box"] is True


def test_bounded_laplace_is_is_exact_for_gaussian_target():
    mean = 0.1
    sigma = 0.8
    lo, hi = -1.0, 1.1
    precision = [[1.0 / sigma**2]]
    box_probability = 0.5 * (
        math.erf((hi - mean) / (sigma * math.sqrt(2.0)))
        - math.erf((lo - mean) / (sigma * math.sqrt(2.0)))
    )
    problem = gaussian_problem([mean], precision, [[lo, hi]])
    result = BoundedLaplaceISIntegrator(
        box_probability_draws=200_000,
        n_residual_draws=256,
    ).integrate(problem)

    assert result.diagnostics["residual_log_mean"] == pytest.approx(
        0.0, abs=1.0e-6
    )
    assert result.logz == pytest.approx(
        gaussian_box_logz(precision, box_probability), abs=1.5e-2
    )


def test_bounded_laplace_is_improves_non_gaussian_target():
    def log_density(x):
        return -0.5 * x[0] ** 2 - 0.35 * x[0] ** 4

    problem = FastProblem(
        names=["x"],
        log_density=log_density,
        bounds=jnp.array([[-3.0, 3.0]]),
        reference=jnp.zeros(1),
    )
    reference = GridIntegrator(n_nodes=513).integrate(problem).logz
    bounded = BoundedLaplaceIntegrator(
        box_probability_draws=200_000
    ).integrate(problem)
    corrected = BoundedLaplaceISIntegrator(
        box_probability_draws=200_000,
        n_residual_draws=512,
    ).integrate(problem)

    assert abs(corrected.logz - reference) < abs(bounded.logz - reference)
    assert corrected.logz == pytest.approx(reference, abs=6.0e-2)


def test_bounded_laplace_is_falls_back_when_rejection_budget_is_exhausted():
    problem = gaussian_problem([0.0], [[1.0]], [[-0.6, 0.6]])
    bounded = BoundedLaplaceIntegrator(
        box_probability_draws=200_000
    ).integrate(problem)
    corrected = BoundedLaplaceISIntegrator(
        box_probability_draws=200_000,
        n_residual_draws=256,
        max_candidate_multiplier=1.0,
    ).integrate(problem)

    assert corrected.diagnostics["residual_correction_applied"] is False
    assert corrected.logz == pytest.approx(bounded.logz, abs=1.0e-9)


@pytest.mark.parametrize(
    "integrator", [BoundedLaplaceIntegrator(), BoundedLaplaceISIntegrator()]
)
def test_bounded_laplace_integrators_require_bounds(integrator):
    problem = FastProblem(names=["x"], log_density=lambda x: -0.5 * x[0] ** 2)

    with pytest.raises(ValueError, match="requires finite bounds"):
        integrator.integrate(problem)


def test_bounded_quadratic_has_constant_weights_for_boundary_gaussian():
    problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * (x[0] + 1.0) ** 2,
        bounds=np.array([[0.0, 4.0]]),
        reference=np.array([0.5]),
    )
    result = LaplaceISIntegrator(
        n_draws=512,
        seed=9,
        proposal_method="bounded_quadratic",
        box_probability_draws=65_536,
        box_probability_replicates=4,
        max_candidate_multiplier=20.0,
        gtol=1.0e-12,
    ).integrate(problem)
    exact = np.log(
        np.sqrt(2.0 * np.pi)
        * 0.5
        * (math.erf(5.0 / np.sqrt(2.0)) - math.erf(1.0 / np.sqrt(2.0)))
    )

    assert abs(result.logz - exact) < 2.0e-2
    np.testing.assert_allclose(result.log_weights, 0.0, atol=1.0e-10)
    assert result.diagnostics["ess"] == pytest.approx(512.0)
    assert result.diagnostics["in_box_fraction"] == 1.0
    assert result.diagnostics["shifted_mean_outside_box"] is True
    assert result.diagnostics["box_probability"] == pytest.approx(
        0.15865,
        abs=5.0e-3,
    )
    assert np.all(np.asarray(result.samples) >= 0.0)
    assert np.all(np.asarray(result.samples) <= 4.0)


@pytest.mark.parametrize(
    ("use_common_randoms", "reuses_panel"),
    [(True, True), (False, False)],
)
def test_laplace_is_random_panel_state(use_common_randoms, reuses_panel):
    problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * x[0] ** 2,
        bounds=np.array([[-2.0, 2.0]]),
        reference=np.array([0.0]),
    )
    integrator = LaplaceISIntegrator(
        n_draws=128,
        seed=10,
        proposal_method="bounded_quadratic",
        box_probability_draws=4096,
        box_probability_replicates=4,
        use_common_randoms=use_common_randoms,
    )
    first = integrator.integrate(problem)
    second = integrator.integrate(problem, state=first.state)
    repeated = integrator.integrate(problem)

    assert np.array_equal(first.samples, second.samples) is reuses_panel
    np.testing.assert_array_equal(first.samples, repeated.samples)


def test_bounded_quadratic_configuration_validation():
    with pytest.raises(ValueError, match="proposal_method"):
        LaplaceISIntegrator(proposal_method="unknown")
    with pytest.raises(ValueError, match="divisible"):
        LaplaceISIntegrator(
            proposal_method="bounded_quadratic",
            box_probability_draws=10,
            box_probability_replicates=4,
        )


def test_laplace_fit_exposes_consistent_physical_quadratic_geometry():
    mean = jnp.array([1.0, -0.25])
    precision = jnp.array([[4.0, 0.5], [0.5, 2.0]])

    def log_density(x):
        delta = x - mean
        return -0.5 * delta @ precision @ delta

    problem = FastProblem(
        names=["x", "y"],
        log_density=log_density,
        reference=np.array([0.0, 0.0]),
        coordinate_scale=np.array([3.0, 0.1]),
    )
    fit = fit_laplace(problem, gtol=1.0e-12)

    np.testing.assert_allclose(fit.mode, mean, atol=1.0e-8)
    np.testing.assert_allclose(fit.gradient, np.zeros(2), atol=1.0e-8)
    np.testing.assert_allclose(fit.precision, precision, rtol=1.0e-7)
    np.testing.assert_allclose(
        fit.precision @ fit.covariance,
        np.eye(2),
        rtol=1.0e-7,
        atol=1.0e-10,
    )
    np.testing.assert_allclose(fit.coordinate_scale, [3.0, 0.1])


def test_boundary_mode_reports_sign_correct_kkt_diagnostics():
    problem = FastProblem(
        names=["bounded"],
        log_density=lambda x: -0.5 * (x[0] + 1.0) ** 2,
        bounds=np.array([[0.0, 4.0]]),
        reference=np.array([0.5]),
        coordinate_scale=np.array([2.0]),
    )
    result = LaplaceIntegrator(gtol=1.0e-12).integrate(problem)

    np.testing.assert_allclose(result.mode, [0.0], atol=1.0e-10)
    assert result.diagnostics["gradient_norm"] == pytest.approx(1.0)
    assert result.diagnostics["free_gradient_norm"] == 0.0
    assert result.diagnostics["kkt_norm"] == 0.0
    assert result.diagnostics["max_kkt_violation"] == 0.0
    assert result.diagnostics["active_lower_bound_indices"] == [0]
    assert result.diagnostics["active_lower_bound_names"] == ["bounded"]
    assert result.diagnostics["active_upper_bound_indices"] == []
    assert result.diagnostics["scaled_distance_to_nearest_bound"] == [0.0]


@pytest.mark.parametrize(
    ("bad_value", "reason"),
    [
        (jnp.nan, "nonfinite_target_density"),
        (jnp.inf, "nonfinite_target_density"),
    ],
)
def test_laplace_is_raises_typed_failure_for_bad_target_density(
    bad_value,
    reason,
):
    def batch_log_density(points):
        values = -0.5 * points[:, 0] ** 2
        return values.at[0].set(bad_value)

    problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * x[0] ** 2,
        batch_log_density=batch_log_density,
        bounds=np.array([[-6.0, 6.0]]),
        reference=np.array([0.0]),
    )

    with pytest.raises(IntegrationFailure) as caught:
        LaplaceISIntegrator(n_draws=32, seed=3).integrate(problem)
    assert caught.value.reason == reason
    assert caught.value.diagnostics["n_bad_target_density"] == 1


def test_laplace_is_treats_negative_infinity_as_zero_weight():
    def batch_log_density(points):
        values = -0.5 * points[:, 0] ** 2
        return values.at[0].set(-jnp.inf)

    problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * x[0] ** 2,
        batch_log_density=batch_log_density,
        bounds=np.array([[-6.0, 6.0]]),
        reference=np.array([0.0]),
    )
    result = LaplaceISIntegrator(n_draws=32, seed=3).integrate(problem)

    assert result.diagnostics["n_finite_weights"] == 31
    assert int(jnp.sum(jnp.isneginf(result.log_weights))) == 1
    assert np.isfinite(result.logz)


def test_laplace_is_raises_when_all_target_weights_are_zero():
    problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * x[0] ** 2,
        batch_log_density=lambda points: jnp.full(len(points), -jnp.inf),
        bounds=np.array([[-6.0, 6.0]]),
        reference=np.array([0.0]),
    )

    with pytest.raises(IntegrationFailure) as caught:
        LaplaceISIntegrator(n_draws=32, seed=3).integrate(problem)
    assert caught.value.reason == "no_finite_importance_weights"


def test_laplace_is_raises_for_nonfinite_proposal_density(monkeypatch):
    import marg_fast_slow.integrators.laplace as laplace_module

    problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * x[0] ** 2,
        bounds=np.array([[-6.0, 6.0]]),
        reference=np.array([0.0]),
    )
    monkeypatch.setattr(
        laplace_module.GaussianProposal,
        "log_prob",
        lambda self, points: jnp.full(len(points), jnp.nan),
    )

    with pytest.raises(IntegrationFailure) as caught:
        LaplaceISIntegrator(
            n_draws=32,
            seed=3,
            proposal_method="unbounded",
        ).integrate(problem)
    assert caught.value.reason == "nonfinite_proposal_density"


def test_laplace_is_uses_power_of_two_target_batch_shape():
    batch_shapes = []

    def batch_log_density(points):
        batch_shapes.append(points.shape)
        return -0.5 * points[:, 0] ** 2

    problem = FastProblem(
        names=["x"],
        log_density=lambda x: -0.5 * x[0] ** 2,
        batch_log_density=batch_log_density,
        bounds=np.array([[-10.0, 10.0]]),
        reference=np.array([0.0]),
    )
    result = LaplaceISIntegrator(
        n_draws=1000,
        seed=3,
        proposal_method="unbounded",
    ).integrate(problem)

    assert batch_shapes == [(1024, 1)]
    assert result.diagnostics["target_batch_size"] == 1024
    assert result.diagnostics["target_batch_padded"] == 24


def test_laplace_is_rejects_nonpositive_proposal_scale():
    with pytest.raises(ValueError, match="proposal_std_scale"):
        LaplaceISIntegrator(proposal_std_scale=0.0)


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
    laplace_is = (
        LaplaceISIntegrator(n_draws=16384, seed=7).integrate(problem).logz
    )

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
    exact = math.log(2.0 * math.pi) + 0.5 * float(
        jnp.linalg.slogdet(covariance)[1]
    )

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
    result = NautilusIntegrator(
        n_live=100, n_eff=300, n_batch=64, seed=3
    ).integrate(problem)

    assert abs(result.logz - 0.5 * math.log(2.0 * math.pi)) < 0.08
    assert result.diagnostics["auxiliary_dimension"] is True
