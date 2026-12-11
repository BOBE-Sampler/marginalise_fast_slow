"""Offline unit tests for marg_fast_slow.cobaya_likelihoods."""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import ndtr

pytest.importorskip("cobaya")

from cobaya.model import get_model  # noqa: E402
from cobaya.yaml import yaml_load_file  # noqa: E402

from marg_fast_slow import (  # noqa: E402
    BoundedLaplaceISIntegrator,
    FastIntegrator,
    FastProblem,
    GridIntegrator,
    IntegrationFailure,
    MarginalResult,
    resample_joint_posterior,
)
from marg_fast_slow.cobaya_likelihoods import (  # noqa: E402
    ACTPlanckJointMarginalized,
    CandlSPTMarginalized,
    ClipyPlanckMarginalized,
    CobayaMarginalizedModel,
    JaxFastConditional,
    MarginalizedCobayaLikelihood,
)
from marg_fast_slow.cobaya_likelihoods.act_planck import (  # noqa: E402
    act_planck_grid,
)
from marg_fast_slow.cobaya_likelihoods.base import (  # noqa: E402
    merge_nested_mapping,
    parse_fast_parameters,
    resolve_integrator,
)
from marg_fast_slow.cobaya_likelihoods.clipy import (  # noqa: E402
    _FAST_PARAMETERS as _CLIPY_FAST_PARAMETERS,
    _preset as _clipy_preset,
)
from marg_fast_slow.cobaya_likelihoods.spt import (  # noqa: E402
    _resolve_fast_parameters as _spt_resolve_fast_parameters,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LIKELIHOOD_CLASSES = {
    "marg_fast_slow.cobaya_likelihoods.ClipyPlanckMarginalized": (
        ClipyPlanckMarginalized
    ),
    "marg_fast_slow.cobaya_likelihoods.CandlSPTMarginalized": (
        CandlSPTMarginalized
    ),
    "marg_fast_slow.cobaya_likelihoods.ACTPlanckJointMarginalized": (
        ACTPlanckJointMarginalized
    ),
}


class _FakeProvider:
    params = {"theta": 1.25}

    def get_param(self, name: str) -> float:
        return float(self.params[name])


class _RecordingIntegrator(FastIntegrator):
    method = "recording"

    def __init__(self, logz: float = -2.5):
        self.logz = logz
        self.calls = 0

    def integrate(self, problem, state=None) -> MarginalResult:
        self.calls += 1
        return MarginalResult(
            logz=self.logz,
            method=self.method,
            mode=np.zeros(problem.dim),
        )


class _DummyMarginalized(MarginalizedCobayaLikelihood):
    integrator = {
        "method": "bounded_laplace_is",
        "options": {
            "n_residual_draws": 1024,
            "maxcor": 21,
            "seed": 42,
            "ftol": 1.0e-11,
        },
    }

    def initialize(self) -> None:
        self.fast_names = ("a", "b")
        self.fast_bounds = np.asarray([[-5.0, 5.0], [-5.0, 5.0]], dtype=float)
        self._initialize_marginalization(description="dummy")

    def get_requirements(self):
        return {"theta": None}

    def make_fast_problem(self) -> FastProblem:
        theta = float(self.provider.get_param("theta"))
        return FastProblem(
            names=self.fast_names,
            log_density=lambda x: -0.5
            * jnp.sum((jnp.asarray(x, dtype=float) - theta) ** 2),
            bounds=self.fast_bounds,
            reference=[0.0, 0.0],
        )


def test_resolve_integrator_merges_options_for_default_method():
    default = {
        "method": "bounded_laplace_is",
        "options": {
            "n_residual_draws": 2048,
            "maxcor": 43,
            "seed": 42,
            "ftol": 1.0e-9,
        },
    }

    merged = resolve_integrator(
        {
            "method": "bounded_laplace_is",
            "options": {"n_residual_draws": 512, "seed": 7},
        },
        default=default,
    )
    assert isinstance(merged, BoundedLaplaceISIntegrator)
    assert merged.n_residual_draws == 512
    assert merged.seed == 7
    assert merged.maxcor == 43
    assert merged.ftol == pytest.approx(1.0e-9)

    omitted_method = resolve_integrator(
        {"options": {"n_residual_draws": 256}},
        default=default,
    )
    assert isinstance(omitted_method, BoundedLaplaceISIntegrator)
    assert omitted_method.n_residual_draws == 256
    assert omitted_method.maxcor == 43

    by_name = resolve_integrator("bounded_laplace_is", default=default)
    assert isinstance(by_name, BoundedLaplaceISIntegrator)
    assert by_name.n_residual_draws == 2048
    assert by_name.maxcor == 43

    switched = resolve_integrator(
        {"method": "grid", "options": {"n_nodes": 12}},
        default=default,
    )
    assert isinstance(switched, GridIntegrator)
    assert switched.n_nodes == 12

    custom = GridIntegrator(n_nodes=9)
    assert resolve_integrator(custom, default=default) is custom

    with pytest.raises(ValueError, match="unsupported keys"):
        resolve_integrator({"method": "grid", "extra": 1}, default=default)
    with pytest.raises(TypeError, match="must be a mapping"):
        resolve_integrator({"options": [1, 2]}, default=default)


@pytest.mark.parametrize("use_persistent_jit", [True, False])
def test_jax_fast_conditional_jit_and_padded_batching(use_persistent_jit):
    traces = 0

    def log_density(theory, fast):
        nonlocal traces
        traces += 1
        return -0.5 * jnp.sum((fast - theory) ** 2)

    conditional = JaxFastConditional(
        log_density,
        fast_reference=jnp.zeros(2),
        batch_size=4,
        persistent_jit=use_persistent_jit,
    )
    theory = jnp.asarray([0.3, -0.7])
    problem = conditional.bind(
        theory,
        names=("x", "y"),
        bounds=np.asarray([[-2.0, 2.0], [-2.0, 2.0]]),
    )

    point = np.asarray([0.5, -0.2])
    points = np.asarray(
        [[0.0, 0.0], [0.5, -0.2], [1.0, 0.3], [-0.4, 0.1], [0.2, -0.7]]
    )
    val1 = problem.evaluate(point)
    vg1 = problem.value_and_gradient(point)
    g1 = problem.gradient(point)
    h1 = problem.hessian(point)
    batch1 = np.asarray(problem.evaluate_batch(points))
    empty = np.asarray(problem.evaluate_batch(np.empty((0, 2))))

    expected_batch = -0.5 * np.sum((points - np.asarray(theory)) ** 2, axis=1)
    np.testing.assert_allclose(batch1, expected_batch)
    assert empty.shape == (0,)

    traces_before_clear = traces
    jax.clear_caches()

    assert problem.evaluate(point) == pytest.approx(val1)
    assert problem.value_and_gradient(point)[0] == pytest.approx(vg1[0])
    np.testing.assert_allclose(problem.value_and_gradient(point)[1], vg1[1])
    np.testing.assert_allclose(problem.gradient(point), g1)
    np.testing.assert_allclose(problem.hessian(point), h1)
    np.testing.assert_allclose(problem.evaluate_batch(points), batch1)

    if use_persistent_jit:
        assert traces == traces_before_clear
    else:
        assert traces > traces_before_clear


def test_marginalized_base_handles_offset_and_failure_diagnostics(
    tmp_path,
):
    diag_path = tmp_path / "base_diag.jsonl"
    integrator = _RecordingIntegrator(logz=-3.0)
    like = _DummyMarginalized(
        {
            "integrator": integrator,
            "logz_offset": -0.5,
            "diagnostics": str(diag_path),
        }
    )
    like.provider = _FakeProvider()

    assert like.persistent_jit is True
    assert like.fast_labels == ("a", "b")
    like.fast_labels = (r"\alpha", r"\beta")
    assert like.fast_labels == (r"\alpha", r"\beta")

    value = like.logp()
    assert value == pytest.approx(-3.5)
    assert like.last_result is not None
    assert like.last_result.logz == pytest.approx(-3.5)
    assert integrator.calls == 1

    # NaN result raises IntegrationFailure and writes an error record.
    integrator.logz = float("nan")
    with pytest.raises(IntegrationFailure) as exc_info:
        like.logp()
    assert exc_info.value.reason == "invalid_marginal_loglike"

    records = [
        json.loads(line) for line in diag_path.read_text().splitlines()
    ]
    assert [record["status"] for record in records] == [
        "success",
        "error",
    ]
    assert records[0]["theta"] == 1.25
    assert records[0]["fast_problem_setup_seconds"] >= 0.0
    assert records[0]["fast_integration_seconds"] >= 0.0
    assert (
        records[0]["slow_point_evaluation_seconds"]
        >= records[0]["fast_integration_seconds"]
    )
    assert records[-1]["integration_failure_reason"] == (
        "invalid_marginal_loglike"
    )


def test_cobaya_marginalized_model_bridges_to_resample_joint_posterior():
    sentinel = _RecordingIntegrator(logz=-1.0)
    info = {
        "likelihood": {
            "dummy": {
                "external": _DummyMarginalized,
                "integrator": sentinel,
            }
        },
        "params": {
            "theta": {
                "prior": {"min": -3.0, "max": 3.0},
                "latex": r"\theta",
            }
        },
    }
    cobaya_model = get_model(info)
    fast_slow = CobayaMarginalizedModel(cobaya_model)

    assert fast_slow.slow_names == ("theta",)
    assert fast_slow.fast_names == ("a", "b")
    assert fast_slow.fast_bounds.shape == (2, 2)

    recovered = resample_joint_posterior(
        fast_slow,
        slow_samples=np.asarray([[-1.0], [1.0]]),
        slow_weights=np.asarray([0.5, 0.5]),
        conditional_integrator=BoundedLaplaceISIntegrator(
            n_residual_draws=256,
            box_probability_draws=2048,
            seed=4,
            use_common_randoms=False,
        ),
        n_slow=20,
        seed=5,
        min_ess=10.0,
        show_progress=False,
    )
    # Freezing through Cobaya must not invoke the likelihood's own integrator.
    assert sentinel.calls == 0
    assert recovered.joint_samples.shape[1] == 3
    residual = recovered.fast_samples[:, 0] - recovered.slow_samples[:, 0]
    assert abs(float(np.average(residual, weights=recovered.weights))) < 0.15

    unweighted = recovered.resample_unweighted(20, seed=6)
    assert unweighted.shape == (20, 3)


def test_subclass_merges_partial_integrator_options_and_persistent_jit():
    like = _DummyMarginalized(
        {
            "persistent_jit": False,
            "integrator": {"options": {"n_residual_draws": 128}},
        }
    )
    assert like.persistent_jit is False
    assert isinstance(like._integrator, BoundedLaplaceISIntegrator)
    assert like._integrator.n_residual_draws == 128
    assert like._integrator.maxcor == 21
    assert like._integrator.ftol == pytest.approx(1.0e-11)


def test_prior_weighted_act_planck_grid_matches_analytic_integral():
    amplitude_mean = 1.0
    amplitude_sigma = 0.003
    polarization_mean = 1.002
    polarization_sigma = 0.0025
    bounds = np.asarray([[0.985, 1.015], [0.9, 1.1]])

    def density(points):
        amplitude, polarization = np.asarray(points).T
        return (
            -0.5 * ((amplitude - amplitude_mean) / amplitude_sigma) ** 2
            - np.log(amplitude_sigma * np.sqrt(2.0 * np.pi))
            - np.log(bounds[1, 1] - bounds[1, 0])
            - 0.5
            * ((polarization - polarization_mean) / polarization_sigma) ** 2
        )

    problem = FastProblem(
        names=("A_act", "P_act"),
        log_density=lambda point: float(density(np.asarray(point)[None, :])[0]),
        batch_log_density=density,
        bounds=bounds,
        metadata={
            "calibration_prior": {
                "loc": amplitude_mean,
                "scale": amplitude_sigma,
            }
        },
    )
    result = GridIntegrator(
        grid=partial(act_planck_grid, n_amplitude=32, n_polarization=256)
    ).integrate(problem)

    amplitude_mass = ndtr(
        (bounds[0, 1] - amplitude_mean) / amplitude_sigma
    ) - ndtr((bounds[0, 0] - amplitude_mean) / amplitude_sigma)
    polarization_integral = (
        polarization_sigma
        * np.sqrt(2.0 * np.pi)
        * (
            ndtr((bounds[1, 1] - polarization_mean) / polarization_sigma)
            - ndtr((bounds[1, 0] - polarization_mean) / polarization_sigma)
        )
        / (bounds[1, 1] - bounds[1, 0])
    )
    assert result.logz == pytest.approx(
        np.log(amplitude_mass * polarization_integral), abs=1e-8
    )
    assert result.diagnostics["n_evals"] == 32 * 256
    assert result.samples.shape == (32 * 256, 2)
    assert len(result.log_weights) == 32 * 256


def test_presets_and_fast_parameter_validation():
    lo, hi = _CLIPY_FAST_PARAMETERS["gal545_A_100"]["bounds"]
    assert lo == pytest.approx(-1.4526256721449382, rel=0.0, abs=1e-15)
    assert hi == pytest.approx(18.652625672059735, rel=0.0, abs=1e-15)

    with pytest.raises(ValueError, match="unknown clipy Planck preset"):
        _clipy_preset("nonexistent")

    with pytest.raises(ValueError, match="does not match candl"):
        _spt_resolve_fast_parameters(
            ("x",),
            preset=None,
            overrides={"not_x": {"reference": 0.0, "min": -1.0, "max": 1.0}},
        )

    merged = merge_nested_mapping(
        {"x": {"reference": 0.5, "min": -1.0, "max": 1.0}},
        {"x": {"prior": {"min": 0.0}}},
        "fast_parameters",
    )
    parsed = parse_fast_parameters(merged, expected_names=("x",))
    np.testing.assert_allclose(parsed["bounds"], [[0.0, 1.0]])

    parsed_norm = parse_fast_parameters(
        {
            "y": {
                "ref": 8.6,
                "prior": {"dist": "norm", "loc": 8.6, "scale": 2.0},
            }
        },
        require_prior=True,
    )
    np.testing.assert_allclose(
        parsed_norm["bounds"][0],
        [-1.4526256721449382, 18.652625672059735],
        rtol=0.0,
        atol=1e-15,
    )


def test_public_example_yamls_match_likelihood_schemas():
    yaml_files = sorted(
        (REPO_ROOT / "examples" / "03_clipy_planck").glob("*.yaml")
    ) + sorted((REPO_ROOT / "examples" / "04_spt_candl").glob("*.yaml"))
    assert yaml_files, "expected public example YAMLs"

    for yaml_path in yaml_files:
        info = yaml_load_file(str(yaml_path))
        likelihoods = info.get("likelihood") or {}
        for name, options in likelihoods.items():
            cls = LIKELIHOOD_CLASSES.get(name)
            if cls is None or options is None:
                continue
            valid_keys = set(cls.get_defaults())
            unknown = set(options) - valid_keys
            assert not unknown, (
                f"{yaml_path.name} has unknown options for {cls.__name__}: "
                f"{sorted(unknown)}"
            )
