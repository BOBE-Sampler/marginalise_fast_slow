import pytest

from marg_fast_slow import FastIntegrator, build_integrator
from marg_fast_slow.integrators import GridIntegrator


def test_build_integrator_from_yaml_mapping():
    integrator = build_integrator(
        {"method": "grid", "options": {"n_nodes": 17, "max_evals": 20}}
    )
    assert isinstance(integrator, GridIntegrator)
    assert integrator.n_nodes == 17
    assert integrator.max_evals == 20


def test_build_integrator_accepts_an_instance():
    integrator = GridIntegrator(n_nodes=5)
    assert build_integrator(integrator) is integrator
    assert isinstance(integrator, FastIntegrator)


@pytest.mark.parametrize(
    "specification, match",
    [
        ({"options": {}}, "requires 'method'"),
        ({"method": "missing"}, "unknown integrator"),
        ({"method": "grid", "extra": 1}, "unsupported keys"),
        ({"method": "grid", "options": []}, "must be a mapping"),
    ],
)
def test_invalid_integrator_configuration_is_rejected(specification, match):
    with pytest.raises((TypeError, ValueError), match=match):
        build_integrator(specification)


@pytest.mark.parametrize("method", ["laplace", "laplace_is"])
def test_removed_laplace_method_identifiers_are_rejected(method):
    with pytest.raises(ValueError, match="unknown integrator"):
        build_integrator(method)
