"""Validate clipy's TTTEEE batching and locally optimized fast integral."""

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
    result = cfg.INTEGRATOR.integrate(problem)

    print(f"fast dimensions: {problem.dim}")
    print(f"clipy log density at reference: {float(value):.8f}")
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
        "scaled Hessian minimum eigenvalue: "
        f"{result.diagnostics['scaled_hessian_min_eigenvalue']:.3e}"
    )
    print(
        f"importance ESS/N: {result.diagnostics['ess_fraction']:.4f}; "
        f"in-box fraction: {result.diagnostics['in_box_fraction']:.4f}"
    )
    if difference > 1.0e-8:
        raise RuntimeError("scalar and batched clipy evaluations disagree")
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
