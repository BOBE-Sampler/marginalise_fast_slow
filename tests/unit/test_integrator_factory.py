import pytest

from marg_fast_slow import FastIntegrator, build_integrator
from marg_fast_slow.integrators import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
    GaussHermiteIntegrator,
    GridIntegrator,
    NautilusIntegrator,
    NessaiIntegrator,
    VegasIntegrator,
)


@pytest.mark.parametrize(
    ("method", "expected_type"),
    [
        ("bounded_laplace", BoundedLaplaceIntegrator),
        ("bounded_laplace_is", BoundedLaplaceISIntegrator),
        ("gauss_hermite", GaussHermiteIntegrator),
        ("grid", GridIntegrator),
        ("nautilus", NautilusIntegrator),
        ("nessai", NessaiIntegrator),
        ("vegas", VegasIntegrator),
    ],
)
def test_build_integrator_constructs_every_registered_method(
    method,
    expected_type,
):
    integrator = build_integrator(method)
    assert isinstance(integrator, expected_type)
    assert isinstance(integrator, FastIntegrator)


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
