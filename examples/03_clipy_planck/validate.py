"""Validate clipy's TTTEEE+lowT+lowE composite likelihood."""

from __future__ import annotations

import numpy as np

import config as cfg
from clipy_planck import build_model


def main() -> None:
    model = build_model(cfg, use_preconditioner=False)
    problem = model.freeze(cfg.SLOW_REFERENCE)
    directions = np.eye(len(cfg.FAST))[:4]
    scale = 0.01 * (cfg.FAST_BOUNDS[:, 1] - cfg.FAST_BOUNDS[:, 0])
    points = np.vstack(
        [
            np.asarray(problem.reference),
            np.asarray(problem.reference)
            + 0.25 * directions * scale,
        ]
    )
    points = np.clip(points, cfg.FAST_BOUNDS[:, 0], cfg.FAST_BOUNDS[:, 1])

    scalar = np.array([problem.evaluate(point) for point in points])
    batched = np.asarray(problem.evaluate_batch(points))
    difference = np.max(np.abs(scalar - batched))
    value, gradient = problem.value_and_gradient(problem.reference)
    components = model.component_loglikes(cfg.SLOW_REFERENCE, problem.reference)
    component_total = sum(components.values())

    print(f"fast dimensions: {problem.dim}")
    print(f"clipy log density at reference: {float(value):.8f}")
    for name, component_value in components.items():
        print(f"  {name}: {component_value:.8f}")
    print(f"component-sum difference: {float(value) - component_total:.3e}")
    print(f"maximum scalar-batch difference: {difference:.3e}")
    print(f"JAX gradient norm: {np.linalg.norm(gradient):.3e}")
    if not np.all(np.isfinite(scalar)) or not np.all(np.isfinite(batched)):
        raise RuntimeError("one or more clipy evaluations are non-finite")
    if difference > 1.0e-8:
        raise RuntimeError("scalar and batched clipy evaluations disagree")
    if not all(np.isfinite(component) for component in components.values()):
        raise RuntimeError("one or more clipy likelihood components are non-finite")
    if not np.isclose(float(value), component_total, rtol=0.0, atol=1.0e-8):
        raise RuntimeError("composite log density does not equal its component sum")
    if not np.all(np.isfinite(gradient)):
        raise RuntimeError("composite clipy fast gradient is non-finite")
    print("validation passed")


if __name__ == "__main__":
    main()
