"""Unit tests for the CobayaJoint slow/fast extension.

These tests use a simple Cobaya model with an external Gaussian likelihood and
no cosmological theory. Thus they test the slow/fast split and ``evaluate``
without CAMB or any data.
"""

import numpy as np
import pytest

pytest.importorskip("cobaya")

from marg_fast_slow.adapters.cobaya import CobayaJoint


def _gaussian_info():
    """Build three sampled parameters a, b, c with a separable Gaussian likelihood."""

    def loglike(a, b, c):
        return -0.5 * (a**2 + b**2 + c**2)

    return {
        "likelihood": {
            "sep_gauss": {
                "external": loglike,
                "input_params": ["a", "b", "c"],
            }
        },
        "params": {
            "a": {"prior": {"min": -3.0, "max": 3.0}},
            "b": {"prior": {"min": -3.0, "max": 3.0}},
            "c": {"prior": {"min": -3.0, "max": 3.0}},
        },
    }


def test_slow_from_yaml_derives_complement_of_fast():
    joint = CobayaJoint(_gaussian_info(), None, fast_names=("c",))
    assert joint.fast_names == ("c",)
    # slow = every sampled parameter that is not fast, in sampled order.
    assert joint.slow_names == ("a", "b")
    assert joint.slow_bounds.shape == (2, 2)
    assert joint.fast_bounds.shape == (1, 2)


def test_explicit_slow_names_still_supported():
    joint = CobayaJoint(_gaussian_info(), ("a", "b"), fast_names=("c",))
    assert joint.slow_names == ("a", "b")


def test_split_mismatch_raises():
    with pytest.raises(ValueError):
        CobayaJoint(_gaussian_info(), ("a",), fast_names=("c",))  # b unassigned


def test_evaluate_matches_logpost_and_populates_finite():
    joint = CobayaJoint(_gaussian_info(), None, fast_names=("c",))
    slow = np.array([0.5, -0.5])
    fast = np.array([1.0])
    value = joint.evaluate(slow, fast)
    assert np.isfinite(value)
    # With uniform priors, the log-posterior and the log-likelihood differ only by
    # the constant prior normalisation. Thus evaluate must agree with
    # logpost_slow_fast.
    assert value == pytest.approx(joint.logpost_slow_fast(slow, fast), rel=0, abs=1e-9)


def test_evaluate_returns_minus_inf_outside_prior():
    joint = CobayaJoint(_gaussian_info(), None, fast_names=("c",))
    value = joint.evaluate(np.array([10.0, 0.0]), np.array([0.0]))  # a out of [-3, 3]
    assert value == -np.inf


def test_resolve_reference_without_preconditioner_returns_default():
    joint = CobayaJoint(_gaussian_info(), None, fast_names=("c",))
    ref, scale = joint.resolve_reference(
        np.array([0.0, 0.0]), preconditioner=None, default_reference=np.array([0.25])
    )
    assert np.asarray(ref) == pytest.approx(0.25)
    assert scale is None


def test_resolve_reference_requires_a_source():
    joint = CobayaJoint(_gaussian_info(), None, fast_names=("c",))
    with pytest.raises(ValueError):
        joint.resolve_reference(np.array([0.0, 0.0]))
