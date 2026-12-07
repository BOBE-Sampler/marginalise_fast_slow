import json
import sys
from types import ModuleType, SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

pytest.importorskip("cobaya")

from marg_fast_slow.cobaya_likelihoods import CandlSPTMarginalized  # noqa: E402


class _FakePrior:
    def __init__(self, name, mean, variance):
        self.par_names = (name,)
        self.central_value = jnp.asarray([mean])
        self.prior_covariance = jnp.asarray([[variance]])
        self.multiplicative_par = False

    def log_like(self, parameters):
        delta = parameters[self.par_names[0]] - self.central_value[0]
        return 0.5 * delta**2 / self.prior_covariance[0, 0]


class _FakeCandlLike:
    ell_min = 2
    ell_max = 4
    required_nuisance_parameters = ("x",)
    requirements_dict = {
        "x": None,
        "tau": None,
        "Dl": {"TT": 4},
    }

    def __init__(self, data_set, **options):
        self.data_set = data_set
        self.options = options
        self.trace_calls = 0
        self.priors = [
            _FakePrior("tau", 0.05, 0.01**2),
            _FakePrior("x", 0.1, 0.7**2),
        ]
        self.required_prior_parameters = ["tau", "x"]

    def log_like(self, parameters):
        self.trace_calls += 1
        target = parameters["Dl"]["TT"][0] / 10.0
        data_loglike = -0.5 * (parameters["x"] - target) ** 2
        prior_terms = (prior.log_like(parameters) for prior in self.priors)
        prior_loglike = sum(prior_terms)
        return data_loglike - prior_loglike


class _FakeProvider:
    def __init__(self):
        self.calls = 0
        self.params = {"slow": 0.25}

    def get_Cl(self, *, ell_factor, units):
        self.calls += 1
        assert ell_factor is True
        assert units == "muK2"
        return {
            "ell": np.arange(5),
            "tt": np.asarray([0.0, 0.0, 2.0, 3.0, 4.0]),
        }


@pytest.fixture
def fake_candl(monkeypatch):
    candl = ModuleType("candl")
    candl.Like = _FakeCandlLike
    data = ModuleType("fake_spt_data")
    data.release = SimpleNamespace(name="fake release")
    monkeypatch.setitem(sys.modules, "candl", candl)
    monkeypatch.setitem(sys.modules, "fake_spt_data", data)


def _likelihood_info():
    return {
        "data_set_file": "fake_spt_data.release",
        "external_prior_parameters": ["tau"],
        "fast_parameter_preset": None,
        "fast_parameters": {
            "x": {"ref": 0.0, "prior": {"min": -3.0, "max": 3.0}}
        },
        "batch_size": 8,
        "normalization": "normalized",
        "integrator": {
            "method": "grid",
            "options": {"n_nodes": 80, "max_evals": 100},
        },
    }


def test_spt_likelihood_requests_only_theory_and_integrates_fast_prior(
    fake_candl, tmp_path
):
    diagnostic_path = tmp_path / "spt_diagnostics.jsonl"
    info = _likelihood_info()
    info["diagnostics"] = str(diagnostic_path)
    likelihood = CandlSPTMarginalized(info)
    likelihood.provider = _FakeProvider()

    assert likelihood.get_requirements() == {"Cl": {"tt": 4}}
    assert likelihood.fast_names == ("x",)
    assert tuple(likelihood.candl_like.required_prior_parameters) == ("x",)
    assert [prior.par_names for prior in likelihood.candl_like.priors] == [
        ("x",)
    ]

    actual = likelihood.logp()
    expected = quad(
        lambda x: np.exp(-0.5 * (x - 0.2) ** 2)
        * np.exp(-0.5 * ((x - 0.1) / 0.7) ** 2)
        / np.sqrt(2.0 * np.pi * 0.7**2),
        -3.0,
        3.0,
    )[0]
    assert actual == pytest.approx(np.log(expected), abs=1.0e-10)
    assert likelihood.last_result.logz == pytest.approx(actual)

    # No warm state or advancing random stream is retained by a Cobaya logp.
    assert likelihood.logp() == pytest.approx(actual, abs=0.0)
    assert likelihood.provider.calls == 2

    records = [
        json.loads(line) for line in diagnostic_path.read_text().splitlines()
    ]
    assert len(records) == 2
    assert all(record["status"] == "success" for record in records)
    assert all(record["slow"] == 0.25 for record in records)
    assert all(
        record["fast_problem_setup_seconds"] >= 0.0 for record in records
    )
    assert all(record["fast_integration_seconds"] >= 0.0 for record in records)
    assert all(
        record["slow_point_evaluation_seconds"]
        >= record["fast_integration_seconds"]
        for record in records
    )


def test_fast_configuration_must_match_candl(fake_candl):
    info = _likelihood_info()
    info["fast_parameters"] = {
        "not_x": {"reference": 0.0, "min": -1.0, "max": 1.0}
    }
    with pytest.raises(ValueError, match="does not match candl"):
        CandlSPTMarginalized(info)


def test_spt_compiled_functions_survive_jax_clear_caches(fake_candl):
    likelihood = CandlSPTMarginalized(_likelihood_info())
    likelihood.provider = _FakeProvider()

    fast = np.asarray([0.2])
    problem = likelihood._make_fast_problem()
    val1 = problem.evaluate(fast)
    vg1 = problem.value_and_gradient(fast)
    g1 = problem.gradient(fast)
    h1 = problem.hessian(fast)
    logp1 = likelihood.logp()

    traces_after_first = likelihood.candl_like.trace_calls

    jax.clear_caches()

    problem2 = likelihood._make_fast_problem()
    assert problem2.evaluate(fast) == pytest.approx(val1)
    assert problem2.value_and_gradient(fast)[0] == pytest.approx(vg1[0])
    np.testing.assert_allclose(problem2.value_and_gradient(fast)[1], vg1[1])
    np.testing.assert_allclose(problem2.gradient(fast), g1)
    np.testing.assert_allclose(problem2.hessian(fast), h1)
    assert likelihood.logp() == pytest.approx(logp1)
    assert likelihood.candl_like.trace_calls == traces_after_first
