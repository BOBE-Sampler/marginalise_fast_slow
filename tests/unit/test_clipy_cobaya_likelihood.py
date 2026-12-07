import json
import math
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("cobaya")

from marg_fast_slow.cobaya_likelihoods import (  # noqa: E402
    ClipyPlanckMarginalized,
)
from marg_fast_slow.cobaya_likelihoods import (  # noqa: E402
    clipy as clipy_module,
)


class _FakeClipyLikelihood:
    _prior = {}

    def __init__(self, name):
        self.name = name
        self.trace_calls = 0
        self.lmax = np.asarray([4, -1, -1, -1, -1, -1])
        self.extra_parameter_names = (
            ("x", "y", "fixed") if name == "highl" else ("y",)
        )

    def __call__(self, theory, nuisance):
        self.trace_calls += 1
        if self.name == "highl":
            return -0.5 * (nuisance["x"] - theory[0, 2]) ** 2
        if self.name == "lowT":
            return -0.25 * nuisance["y"]
        return jnp.asarray(-3.0)


class _FakeProvider:
    params = {"slow": 0.25}

    def get_Cl(self, *, ell_factor, units):
        assert ell_factor is False
        assert units == "FIRASmuK2"
        return {"tt": np.asarray([0.0, 0.0, 0.4, 0.3, 0.2])}


@pytest.fixture
def fake_clipy(monkeypatch, tmp_path):
    files = {}
    likelihoods = {}
    for name in ("highl", "lowT", "lowE"):
        filename = tmp_path / name
        filename.touch()
        files[name] = str(filename)
        likelihoods[str(filename)] = _FakeClipyLikelihood(name)

    module = ModuleType("clipy")
    module.hasjax = True
    module.clik = lambda filename, **options: likelihoods[filename]
    monkeypatch.setattr(clipy_module, "load_clipy", lambda **kwargs: module)
    monkeypatch.setattr(
        clipy_module,
        "get_default_info",
        lambda *args, **kwargs: {"clik_file": "unused", "commands": None},
    )
    monkeypatch.setitem(
        clipy_module._PRESETS,
        "fake",
        {
            "components": {
                "highl": "fake.highl",
                "lowT": "fake.lowT",
                "lowE": "fake.lowE",
            },
            "fast_parameters": {
                "x": {
                    "reference": 0.5,
                    "bounds": [0.0, 2.0],
                    "prior": {"dist": "uniform", "min": 0.0, "max": 2.0},
                },
                "y": {
                    "reference": 0.5,
                    "bounds": [-1.0, 2.0],
                    "prior": {"dist": "norm", "loc": 0.5, "scale": 0.25},
                },
            },
            "fixed_parameters": {"fixed": 1.0},
            "joint_priors": (
                {
                    "name": "joint",
                    "parameters": ("x", "y"),
                    "coefficients": (1.0, -1.0),
                    "loc": 0.0,
                    "scale": 2.0,
                },
            ),
        },
    )
    return files


def _info(files, normalization, diagnostics=None):
    info = {
        "preset": "fake",
        "component_files": files,
        "normalization": normalization,
        "batch_size": 8,
        "integrator": {
            "method": "grid",
            "options": {"n_nodes": 24, "max_evals": 1_000},
        },
    }
    if diagnostics is not None:
        info["diagnostics"] = diagnostics
    return info


def test_clipy_composite_owns_each_prior_once(fake_clipy, tmp_path):
    diagnostic_path = tmp_path / "clipy_diagnostics.jsonl"
    normalized = ClipyPlanckMarginalized(
        _info(
            fake_clipy,
            "normalized",
            {"path": str(diagnostic_path), "overwrite": True},
        )
    )
    raw = ClipyPlanckMarginalized(_info(fake_clipy, "raw"))
    normalized.provider = _FakeProvider()
    raw.provider = _FakeProvider()

    assert normalized.get_requirements() == {"Cl": {"tt": 4}}
    assert normalized.fast_names == ("x", "y")
    assert normalized.fast_labels == ("x", "y")
    assert normalized.normalization_info["uniform_prior_parameters"] == ("x",)
    assert normalized.normalization_info["normal_prior_parameters"] == ("y",)
    assert len(normalized.normalization_info["joint_prior_blocks"]) == 1

    fast = np.asarray([0.5, 0.5])
    components = normalized.component_loglikes(fast)
    assert components == pytest.approx(
        {"highl": -0.005, "lowT": -0.125, "lowE": -3.0}
    )
    expected_raw_prior = 0.0
    assert normalized.fast_logprior(fast, normalized=False) == pytest.approx(
        expected_raw_prior
    )
    expected_offset = -(
        math.log(2.0)
        + math.log(math.sqrt(2.0 * math.pi) * 0.25)
        + math.log(math.sqrt(2.0 * math.pi) * 2.0)
    )
    assert normalized.normalization_offset == pytest.approx(expected_offset)
    assert normalized.fast_logprior(fast) == pytest.approx(expected_offset)

    raw_problem = raw._make_fast_problem()
    assert raw_problem.evaluate(fast) == pytest.approx(
        sum(components.values()) + expected_raw_prior
    )
    assert normalized.logp() - raw.logp() == pytest.approx(expected_offset)

    record = json.loads(diagnostic_path.read_text())
    assert record["status"] == "success"
    assert record["slow"] == 0.25
    assert record["fast_problem_setup_seconds"] >= 0.0
    assert record["fast_integration_seconds"] >= 0.0
    assert (
        record["slow_point_evaluation_seconds"]
        >= record["fast_integration_seconds"]
    )
    assert normalized.last_result.diagnostics[
        "slow_point_evaluation_seconds"
    ] == pytest.approx(record["slow_point_evaluation_seconds"])


def test_clipy_compiled_functions_survive_jax_clear_caches(fake_clipy):
    likelihood = ClipyPlanckMarginalized(_info(fake_clipy, "normalized"))
    likelihood.provider = _FakeProvider()

    fast = np.asarray([0.5, 0.5])
    problem = likelihood._make_fast_problem()
    val1 = problem.evaluate(fast)
    vg1 = problem.value_and_gradient(fast)
    g1 = problem.gradient(fast)
    h1 = problem.hessian(fast)
    logp1 = likelihood.logp()
    comp1 = likelihood.component_loglikes(fast)

    traces_after_first = {
        name: comp.trace_calls
        for name, comp in likelihood.clipy_likelihoods.items()
    }

    jax.clear_caches()

    problem2 = likelihood._make_fast_problem()
    assert problem2.evaluate(fast) == pytest.approx(val1)
    assert problem2.value_and_gradient(fast)[0] == pytest.approx(vg1[0])
    np.testing.assert_allclose(problem2.value_and_gradient(fast)[1], vg1[1])
    np.testing.assert_allclose(problem2.gradient(fast), g1)
    np.testing.assert_allclose(problem2.hessian(fast), h1)
    assert likelihood.logp() == pytest.approx(logp1)
    assert likelihood.component_loglikes(fast) == pytest.approx(comp1)

    traces_after_clear = {
        name: comp.trace_calls
        for name, comp in likelihood.clipy_likelihoods.items()
    }
    assert traces_after_clear == traces_after_first
