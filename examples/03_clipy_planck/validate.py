"""Validate clipy's TTTEEE+lowT+lowE composite likelihood."""

from __future__ import annotations

import argparse

import numpy as np

from marg_fast_slow import NautilusIntegrator

import config as cfg
from clipy_planck import build_model


def main(*, run_nautilus: bool = False) -> None:
    model = build_model(cfg)
    problem = model.freeze(cfg.SLOW_REFERENCE)
    directions = np.eye(len(cfg.FAST))[:4]
    points = np.vstack(
        [
            np.asarray(problem.reference),
            np.asarray(problem.reference)
            + 0.25 * directions * np.asarray(problem.coordinate_scale),
        ]
    )
    points = np.clip(points, cfg.FAST_BOUNDS[:, 0], cfg.FAST_BOUNDS[:, 1])

    scalar = np.array([problem.evaluate(point) for point in points])
    batched = np.asarray(problem.evaluate_batch(points))
    difference = np.max(np.abs(scalar - batched))
    value, gradient = problem.value_and_gradient(problem.reference)
    components = model.component_loglikes(cfg.SLOW_REFERENCE, problem.reference)
    component_total = sum(components.values())
    result = cfg.INTEGRATOR.integrate(problem)

    print(f"fast dimensions: {problem.dim}")
    print(f"clipy log density at reference: {float(value):.8f}")
    for name, component_value in components.items():
        print(f"  {name}: {component_value:.8f}")
    print(f"component-sum difference: {float(value) - component_total:.3e}")
    print(f"maximum scalar-batch difference: {difference:.3e}")
    print(f"JAX gradient norm: {np.linalg.norm(gradient):.3e}")
    print(f"{result.method} log integral: {result.logz:.8f}")
    print(f"optimizer source: {problem.metadata['optimizer_source']}")
    print(
        f"optimizer success: {result.diagnostics['optimizer_success']}; "
        f"iterations: {result.diagnostics['optimizer_iterations']}; "
        f"parameters at bounds: {result.diagnostics['n_at_bound']}"
    )
    print(
        "regularized Hessian minimum eigenvalue: "
        f"{result.diagnostics['hessian_regularized_min_eigenvalue']:.3e}"
    )
    if "residual_ess" in result.diagnostics:
        if result.diagnostics["residual_correction_applied"]:
            ess_fraction = (
                result.diagnostics["residual_ess"]
                / result.diagnostics["n_residual_draws"]
            )
            print(f"residual importance ESS/N: {ess_fraction:.4f}")
        else:
            print(
                "residual importance correction: not applied "
                f"({result.diagnostics['residual_correction_reason']})"
            )
    print(
        "Gaussian box probability: "
        f"{result.diagnostics['box_probability']:.4g}"
    )
    if difference > 1.0e-8:
        raise RuntimeError("scalar and batched clipy evaluations disagree")
    if not all(np.isfinite(component) for component in components.values()):
        raise RuntimeError("one or more clipy likelihood components are non-finite")
    if not np.isclose(float(value), component_total, rtol=0.0, atol=1.0e-8):
        raise RuntimeError("composite log density does not equal its component sum")
    if not np.all(np.isfinite(gradient)):
        raise RuntimeError("composite clipy fast gradient is non-finite")
    if not np.isfinite(result.logz):
        raise RuntimeError("clipy marginal integral is not finite")

    if run_nautilus:
        gold = NautilusIntegrator(
            n_live=500,
            n_eff=5_000,
            n_batch=cfg.FAST_BATCH_SIZE,
            seed=42,
        ).integrate(problem)
        difference = result.logz - gold.logz
        print(f"Nautilus log integral: {gold.logz:.8f}")
        print(f"{result.method} - Nautilus: {difference:+.5f} nat")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--nautilus",
        action="store_true",
        help="also run the expensive nested-sampling reference integral",
    )
    main(run_nautilus=parser.parse_args().nautilus)
