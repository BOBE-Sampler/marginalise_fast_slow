from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np


def load_clipy_example_module():
    path = (
        Path(__file__).parents[1]
        / "examples"
        / "03_clipy_planck"
        / "clipy_planck.py"
    )
    spec = importlib.util.spec_from_file_location("clipy_planck_example", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeClipyLikelihood:
    def __init__(self, name: str):
        self.name = name
        self.lmax = np.array([30 if name == "highl" else 29])
        self.extra_parameter_names = (
            ["foreground", "A_planck"] if name == "highl" else ["A_planck"]
        )
        self.priors = None

    def set_priors(self, priors, **options):
        self.priors = (priors, options)

    def __call__(self, theory, nuisance):
        if self.name == "highl":
            prior = -0.5 * nuisance["A_planck"] ** 2 if self.priors else 0.0
            return theory[0, 2] + nuisance["foreground"] + prior
        if self.name == "lowT":
            return 2.0 * theory[0, 2] + nuisance["A_planck"]
        return 3.0 * theory[1, 2] + nuisance["A_planck"]


def test_clipy_composite_sums_components_and_applies_priors_once(monkeypatch):
    module = load_clipy_example_module()
    likelihoods = {}

    def clik(filename):
        likelihood = FakeClipyLikelihood(filename)
        likelihoods[filename] = likelihood
        return likelihood

    monkeypatch.setitem(sys.modules, "clipy", SimpleNamespace(clik=clik))
    model = module.ClipyPlanckModel(
        {"highl": "highl", "lowT": "lowT", "lowE": "lowE"},
        slow_names=("slow",),
        fast_names=("foreground", "A_planck"),
        slow_bounds=np.array([[0.0, 1.0]]),
        fast_bounds=np.array([[0.0, 10.0], [0.9, 1.1]]),
        fixed_nuisance={},
        extra_priors={"A_planck": (1.0, 0.0025)},
        reference=np.array([2.0, 1.0]),
        finite_difference_scale=np.ones(2),
    )
    theory = jnp.zeros((6, 31)).at[0, 2].set(4.0).at[1, 2].set(5.0)
    model.theory_cls = lambda slow: theory

    components = model.component_loglikes(np.array([0.5]), model.reference)
    total = float(model._log_density(theory, model.reference))
    batched = np.asarray(model._batch_log_density(theory, model.reference[None, :]))

    assert components == {"highl": 5.5, "lowT": 9.0, "lowE": 16.0}
    assert total == sum(components.values())
    np.testing.assert_allclose(batched, [total])
    assert likelihoods["highl"].priors is not None
    assert likelihoods["lowT"].priors is None
    assert likelihoods["lowE"].priors is None
    assert model._data_lmax == 30
