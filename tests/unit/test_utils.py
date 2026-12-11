import jax
import jax.numpy as jnp
import numpy as np

from marg_fast_slow.utils import (
    GaussianProposal,
    bounds_from_mapping,
    bounds_midpoint,
    cholesky_with_jitter,
    effective_sample_size,
    ensure_bounds,
    in_bounds,
    normalised_log_weights,
    persistent_jit,
    regularise_hessian_precision,
)


def test_bounds_helpers():
    bounds = ensure_bounds(np.array([[-2.0, 1.0, 4.0], [2.0, 5.0, 8.0]]), ndim=3)
    np.testing.assert_allclose(bounds, [[-2.0, 2.0], [1.0, 5.0], [4.0, 8.0]])
    np.testing.assert_allclose(bounds_midpoint(bounds), [0.0, 3.0, 6.0])
    np.testing.assert_array_equal(
        in_bounds([[0.0, 3.0, 6.0], [3.0, 3.0, 6.0]], bounds), [True, False]
    )
    np.testing.assert_allclose(
        bounds_from_mapping(
            ["z", "x", "y"],
            {"x": (-2.0, 2.0), "y": (1.0, 5.0), "z": (4.0, 8.0)},
        ),
        [[4.0, 8.0], [-2.0, 2.0], [1.0, 5.0]],
    )


def test_linear_algebra_helpers():
    hessian = np.array([[4.0, 1.0], [1.0, 3.0]])
    covariance = np.linalg.inv(hessian)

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


def test_gaussian_proposal_and_weight_diagnostics():
    covariance = jnp.array([[2.0]])
    proposal = GaussianProposal(jnp.array([1.0]), covariance)
    samples, standard_normals = proposal.sample(jax.random.PRNGKey(4), 16)
    assert samples.shape == standard_normals.shape == (16, 1)
    np.testing.assert_allclose(
        proposal.log_prob([[1.0]]), [-0.5 * np.log(4.0 * np.pi)]
    )

    prec_proposal = GaussianProposal(
        jnp.array([1.0]),
        precision_cholesky=jnp.array([[1.0 / np.sqrt(2.0)]]),
    )
    assert prec_proposal.covariance is None
    np.testing.assert_allclose(
        prec_proposal.log_prob(samples), proposal.log_prob(samples)
    )

    log_weights = jnp.array([0.0, -jnp.log(3.0)])
    np.testing.assert_allclose(
        jnp.sum(jnp.exp(normalised_log_weights(log_weights))), 1.0
    )
    np.testing.assert_allclose(effective_sample_size(log_weights), 1.6)


def test_persistent_jit_survives_jax_clear_caches():
    traces = {"count": 0}

    @persistent_jit
    def fn(theory, fast):
        traces["count"] += 1
        return jnp.sum(theory["tt"] * fast)

    theory = {"tt": jnp.array([1.0, 2.0, 3.0])}
    fast_jax = jnp.array([0.5, 1.0, 1.5])
    fast_np = np.array([2.0, 3.0, 4.0], dtype=float)

    assert float(fn(theory, fast_jax)) == 7.0
    assert traces["count"] == 1

    jax.clear_caches()
    assert float(fn({"tt": jnp.array([2.0, 2.0, 2.0])}, fast_np)) == 18.0
    assert traces["count"] == 1

    # Distinct shape compiles once and also survives jax.clear_caches().
    assert float(fn({"tt": jnp.ones(2)}, jnp.ones(2))) == 2.0
    assert traces["count"] == 2
    jax.clear_caches()
    assert float(fn({"tt": jnp.ones(2) * 3.0}, jnp.ones(2))) == 6.0
    assert traces["count"] == 2

    # Outer JAX transformations (tracing) fall back cleanly.
    grad_fn = jax.grad(lambda x: fn(theory, x))
    np.testing.assert_allclose(grad_fn(fast_jax), [1.0, 2.0, 3.0])

    # Explicit clear_cache() drops the retained executables.
    fn.clear_cache()
    assert float(fn(theory, fast_jax)) == 7.0
    assert traces["count"] > 2
