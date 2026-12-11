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


def test_build_integrator_from_import_path(monkeypatch, tmp_path):
    module_file = tmp_path / "custom_user_integrator.py"
    module_file.write_text(
        "from marg_fast_slow import FastIntegrator, MarginalResult\n"
        "\n"
        "class DummyIntegrator(FastIntegrator):\n"
        "    method = 'dummy'\n"
        "    def __init__(self, scale=1.0):\n"
        "        self.scale = scale\n"
        "    def integrate(self, problem, state=None):\n"
        "        return MarginalResult(\n"
        "            logz=float(self.scale), method='dummy'\n"
        "        )\n"
        "\n"
        "class NotAnIntegrator:\n"
        "    pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    colon = build_integrator(
        {
            "method": "custom_user_integrator:DummyIntegrator",
            "options": {"scale": 2.5},
        }
    )
    dotted = build_integrator("custom_user_integrator.DummyIntegrator")
    assert isinstance(colon, FastIntegrator)
    assert colon.scale == 2.5
    assert isinstance(dotted, FastIntegrator)
    assert dotted.scale == 1.0

    with pytest.raises(TypeError, match="FastIntegrator subclass"):
        build_integrator("custom_user_integrator:NotAnIntegrator")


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
