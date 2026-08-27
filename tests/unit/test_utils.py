import jax
import jax.numpy as jnp
import numpy as np

from marg_fast_slow.utils import (
    AffineTransform,
    GaussianProposal,
    ParameterBlock,
    StudentTProposal,
    bounds_from_mapping,
    bounds_log_volume,
    bounds_midpoint,
    bounds_scale,
    cholesky_with_jitter,
    covariance_from_hessian,
    effective_sample_size,
    ensure_bounds,
    gaussian_logpdf,
    in_bounds,
    in_box_fraction,
    normalised_log_weights,
    regularise_hessian_precision,
    transform_from_bounds,
)


def test_bounds_and_affine_transforms():
    bounds = ensure_bounds(np.array([[-2.0, 1.0, 4.0], [2.0, 5.0, 8.0]]), ndim=3)
    np.testing.assert_allclose(bounds, [[-2.0, 2.0], [1.0, 5.0], [4.0, 8.0]])
    np.testing.assert_allclose(bounds_midpoint(bounds), [0.0, 3.0, 6.0])
    np.testing.assert_allclose(bounds_scale(bounds), [2.0, 2.0, 2.0])
    assert bounds_log_volume(bounds) == np.log(64.0)
    np.testing.assert_array_equal(
        in_bounds([[0.0, 3.0, 6.0], [3.0, 3.0, 6.0]], bounds), [True, False]
    )

    transform = transform_from_bounds(bounds)
    np.testing.assert_allclose(transform.to_scaled([1.0, 1.0, 5.0]), [0.5, -1.0, -0.5])
    np.testing.assert_allclose(transform.from_scaled([0.5, -1.0, -0.5]), [1.0, 1.0, 5.0])
    assert isinstance(transform, AffineTransform)

    block = ParameterBlock(["x", "y", "z"], bounds=bounds, labels=["X", "Y", "Z"])
    assert block.names == ("x", "y", "z")
    assert block.labels == ("X", "Y", "Z")
    np.testing.assert_allclose(
        bounds_from_mapping(
            ["z", "x", "y"],
            {"x": (-2.0, 2.0), "y": (1.0, 5.0), "z": (4.0, 8.0)},
        ),
        [[4.0, 8.0], [-2.0, 2.0], [1.0, 5.0]],
    )


def test_linear_algebra_helpers():
    hessian = np.array([[4.0, 1.0], [1.0, 3.0]])
    covariance = covariance_from_hessian(hessian)
    np.testing.assert_allclose(covariance @ hessian, np.eye(2), atol=1e-12)

    chol, jitter = cholesky_with_jitter(covariance)
    assert jitter == 0.0
    np.testing.assert_allclose(chol @ chol.T, covariance + jitter * np.eye(2), atol=1e-12)


def test_relative_hessian_regularization_caps_condition_number():
    hessian = np.diag([1.0e-12, 1.0])
    precision, covariance, diagnostics = regularise_hessian_precision(
        hessian,
        absolute_floor=1.0e-16,
        relative_floor=1.0e-6,
        max_condition=1.0e4,
    )

    eigenvalues = np.linalg.eigvalsh(precision)
    assert eigenvalues[-1] / eigenvalues[0] <= 1.0e4 * (1.0 + 1.0e-12)
    assert diagnostics["hessian_n_floored_eigenvalues"] == 1
    assert diagnostics["hessian_raw_condition"] == 1.0e12
    assert diagnostics["hessian_regularized_condition"] == 1.0e4
    np.testing.assert_allclose(covariance @ precision, np.eye(2), atol=1e-12)


def test_all_nonpositive_hessian_uses_scaled_diagonal_fallback():
    precision, covariance, diagnostics = regularise_hessian_precision(
        np.diag([-4.0, -1.0]),
        absolute_floor=1.0e-12,
        relative_floor=1.0e-8,
        max_condition=10.0,
    )

    assert diagnostics["hessian_fallback_used"] is True
    assert diagnostics["hessian_fallback"] == "scaled_diagonal"
    assert diagnostics["hessian_regularized_condition"] <= 10.0
    assert np.all(np.linalg.eigvalsh(precision) > 0.0)
    assert np.all(np.linalg.eigvalsh(covariance) > 0.0)


def test_proposals_and_weight_diagnostics():
    covariance = jnp.array([[2.0]])
    proposal = GaussianProposal(jnp.array([1.0]), covariance)
    samples, standard_normals = proposal.sample(jax.random.PRNGKey(4), 16)
    assert samples.shape == standard_normals.shape == (16, 1)
    np.testing.assert_allclose(gaussian_logpdf([[1.0]], [1.0], covariance), [-0.5 * np.log(4.0 * np.pi)])

    student_samples, scaled = StudentTProposal(jnp.array([1.0]), covariance).sample(
        jax.random.PRNGKey(5), 16
    )
    assert student_samples.shape == scaled.shape == (16, 1)

    log_weights = jnp.array([0.0, -jnp.log(3.0)])
    np.testing.assert_allclose(jnp.sum(jnp.exp(normalised_log_weights(log_weights))), 1.0)
    np.testing.assert_allclose(effective_sample_size(log_weights), 1.6)
    assert in_box_fraction(samples, np.array([[-10.0, 10.0]])) == 1.0
