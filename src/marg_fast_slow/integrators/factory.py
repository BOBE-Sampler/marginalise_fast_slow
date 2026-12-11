"""Construct fast integrators from serialisable configuration."""

from __future__ import annotations

from collections.abc import Mapping
import importlib
from typing import Any

from .base import (
    FastIntegrator,
    GaussHermiteIntegrator,
    GridIntegrator,
)
from .laplace import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
)
from .nested import NautilusIntegrator, NessaiIntegrator
from .vegas import VegasIntegrator

_INTEGRATORS: dict[str, type[FastIntegrator]] = {
    "bounded_laplace": BoundedLaplaceIntegrator,
    "bounded_laplace_is": BoundedLaplaceISIntegrator,
    "gauss_hermite": GaussHermiteIntegrator,
    "grid": GridIntegrator,
    "nautilus": NautilusIntegrator,
    "nessai": NessaiIntegrator,
    "vegas": VegasIntegrator,
}


def _resolve_integrator_type(method: str) -> type[FastIntegrator]:
    """Resolve a built-in method name or dotted/colon import path."""

    raw = str(method).strip()
    builtin = _INTEGRATORS.get(raw.lower())
    if builtin is not None:
        return builtin

    if ":" in raw:
        module_name, attr_path = raw.split(":", 1)
    elif "." in raw:
        module_name, attr_path = raw.rsplit(".", 1)
    else:
        choices = sorted(_INTEGRATORS)
        raise ValueError(
            f"unknown integrator {raw!r}; choose from {choices} or supply an "
            "import path ('module:ClassName' or 'module.ClassName')"
        )

    if not module_name or not attr_path:
        raise ValueError(f"invalid integrator import path {raw!r}")

    target: Any = importlib.import_module(module_name)
    for attr in attr_path.split("."):
        target = getattr(target, attr)
    if not (isinstance(target, type) and issubclass(target, FastIntegrator)):
        raise TypeError(
            f"integrator {raw!r} must resolve to a FastIntegrator subclass"
        )
    return target


def build_integrator(specification) -> FastIntegrator:
    """Build an integrator from a YAML-compatible specification.

    Accepted forms:

    - A built-in method name (e.g. ``"bounded_laplace_is"``),
    - An import path to a :class:`FastIntegrator` subclass
      (``"my_pkg.my_mod:MyIntegrator"`` or ``"my_pkg.my_mod.MyIntegrator"``),
    - A mapping ``{"method": <name or import path>, "options": {...}}``, or
    - An existing :class:`FastIntegrator` instance.
    """

    if isinstance(specification, FastIntegrator):
        return specification
    if isinstance(specification, str):
        method = specification
        options: dict[str, Any] = {}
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
        raw_options = specification.get("options", {})
        if raw_options is None:
            raw_options = {}
        if not isinstance(raw_options, Mapping):
            raise TypeError("integrator 'options' must be a mapping")
        options = dict(raw_options)
    else:
        raise TypeError(
            "integrator must be a method name, a configuration mapping, or "
            "a FastIntegrator instance"
        )

    integrator_type = _resolve_integrator_type(method)
    return integrator_type(**options)


__all__ = ["build_integrator"]
