"""Construct fast integrators from serialisable configuration."""

from __future__ import annotations

from collections.abc import Mapping

from .analytic import AnalyticGaussianIntegrator
from .base import (
    FastIntegrator,
    GaussHermiteIntegrator,
    GridIntegrator,
    UniformGridIntegrator,
)
from .laplace import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
    LaplaceISIntegrator,
    LaplaceIntegrator,
)
from .nested import NautilusIntegrator
from .vegas import VegasIntegrator

_INTEGRATORS: dict[str, type[FastIntegrator]] = {
    "analytic_gaussian": AnalyticGaussianIntegrator,
    "bounded_laplace": BoundedLaplaceIntegrator,
    "bounded_laplace_is": BoundedLaplaceISIntegrator,
    "gauss_hermite": GaussHermiteIntegrator,
    "grid": GridIntegrator,
    "laplace": LaplaceIntegrator,
    "laplace_is": LaplaceISIntegrator,
    "nautilus": NautilusIntegrator,
    "uniform_grid": UniformGridIntegrator,
    "vegas": VegasIntegrator,
}


def build_integrator(specification) -> FastIntegrator:
    """Build an integrator from a YAML-compatible specification.

    The accepted forms are ``"bounded_laplace_is"`` or a mapping such as::

        method: bounded_laplace_is
        options:
          n_residual_draws: 2048
          seed: 42

    Passing an existing :class:`FastIntegrator` is also supported for Python
    info dictionaries and tests.
    """

    if isinstance(specification, FastIntegrator):
        return specification
    if isinstance(specification, str):
        method = specification
        options = {}
    elif isinstance(specification, Mapping):
        unexpected = set(specification) - {"method", "options"}
        if unexpected:
            raise ValueError(
                "integrator configuration has unsupported keys: "
                f"{sorted(unexpected)}"
            )
        try:
            method = specification["method"]
        except KeyError as error:
            raise ValueError(
                "integrator configuration requires 'method'"
            ) from error
        options = specification.get("options", {})
        if options is None:
            options = {}
        if not isinstance(options, Mapping):
            raise TypeError("integrator 'options' must be a mapping")
        options = dict(options)
    else:
        raise TypeError(
            "integrator must be a method name, a configuration mapping, or "
            "a FastIntegrator instance"
        )

    method = str(method).strip().lower()
    try:
        integrator_type = _INTEGRATORS[method]
    except KeyError as error:
        choices = sorted(_INTEGRATORS)
        raise ValueError(
            f"unknown integrator {method!r}; choose from {choices}"
        ) from error
    return integrator_type(**options)


__all__ = ["build_integrator"]
