import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

pytest.importorskip("cobaya")

from marg_fast_slow.cobaya_likelihoods import (  # noqa: E402
    CandlSPTMarginalized,
    Muse3GLikelihood,
)
from marg_fast_slow.cobaya_likelihoods.spt import (  # noqa: E402
    SPT3G_D1_TNE_FAST_PARAMETERS,
)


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
        self.priors = [
            _FakePrior("tau", 0.05, 0.01**2),
            _FakePrior("x", 0.1, 0.7**2),
        ]
        self.required_prior_parameters = ["tau", "x"]

    def log_like(self, parameters):
        target = parameters["Dl"]["TT"][0] / 10.0
        data_loglike = -0.5 * (parameters["x"] - target) ** 2
        prior_terms = (prior.log_like(parameters) for prior in self.priors)
        prior_loglike = sum(prior_terms)
        return data_loglike - prior_loglike


class _FakeProvider:
    def __init__(self):
        self.calls = 0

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
    fake_candl,
):
    likelihood = CandlSPTMarginalized(_likelihood_info())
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


def test_fast_configuration_must_match_candl(fake_candl):
    info = _likelihood_info()
    info["fast_parameters"] = {
        "not_x": {"reference": 0.0, "min": -1.0, "max": 1.0}
    }
    with pytest.raises(ValueError, match="does not match candl"):
        CandlSPTMarginalized(info)


def test_muse_adapter_always_returns_a_python_scalar(monkeypatch):
    class FakeMuse:
        BPWF = {"ℓ": np.arange(1, 4)}

        def __init__(self, filename, components):
            self.filename = filename
            self.components = components

        def loglike(self, inputs):
            return jnp.asarray(-jnp.sum(inputs["ϕϕ"]))

    muse3glike = ModuleType("muse3glike")
    muse3glike.spt3g_2yr_delensed_ee_optimal_pp_muse = FakeMuse
    monkeypatch.setitem(sys.modules, "muse3glike", muse3glike)

    class Provider:
        def get_Cl(self, *, ell_factor):
            assert ell_factor is False
            return {"pp": jnp.arange(5.0)}

    likelihood = Muse3GLikelihood({"components": ["ϕϕ"]})
    likelihood.provider = Provider()
    assert likelihood.get_requirements() == {
        "unlensed_Cl": {"ee": 5_000},
        "Cl": {"pp": 3_000},
    }
    assert type(likelihood.logp()) is float


def test_example_yamls_keep_fast_parameters_private_to_likelihood():
    from cobaya.yaml import yaml_load_file

    example_dir = Path(__file__).parents[2] / "examples" / "04_spt_candl"
    fast_names = {row[0] for row in SPT3G_D1_TNE_FAST_PARAMETERS}
    models = {
        "SPT_D1_TnE_MUSE_marginalized.yaml": {
            "omegabh2",
            "omegach2",
            "theta_s_100",
            "logA",
            "ns",
            "tau",
        },
        "SPT_D1_TnE_MUSE_nnu_yhe_marginalized.yaml": {
            "omegabh2",
            "omegach2",
            "theta_s_100",
            "logA",
            "ns",
            "tau",
            "YHe",
            "Neff",
        },
    }
    for filename, sampled_names in models.items():
        info = yaml_load_file(str(example_dir / filename))
        assert not fast_names.intersection(info["params"])
        assert {
            name
            for name, setting in info["params"].items()
            if "prior" in setting
        } == sampled_names
        marginalized = info["likelihood"][
            "marg_fast_slow.cobaya_likelihoods.CandlSPTMarginalized"
        ]
        assert marginalized["integrator"]["method"] == "bounded_laplace_is"
