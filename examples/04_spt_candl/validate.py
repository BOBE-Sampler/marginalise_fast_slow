"""Validate SPT/candl batching, derivatives, and fast integration."""

from __future__ import annotations

import argparse

import numpy as np

from marg_fast_slow import NautilusIntegrator

import config as cfg
from candl_spt import CandlSptModel, build_camb_theory, build_model


def main(*, compare_camb: bool = False, run_nautilus: bool = False) -> None:
    model = build_model(cfg)
    problem = model.freeze(cfg.SLOW_REFERENCE)
    scale = (
        np.asarray(problem.coordinate_scale)
        if problem.coordinate_scale is not None
        else 0.01 * (cfg.FAST_BOUNDS[:, 1] - cfg.FAST_BOUNDS[:, 0])
    )
    directions = np.eye(len(cfg.FAST))[:4]
    points = np.vstack(
        [
            np.asarray(problem.reference),
            np.asarray(problem.reference) + 0.2 * directions * scale,
        ]
    )
    points = np.clip(points, cfg.FAST_BOUNDS[:, 0], cfg.FAST_BOUNDS[:, 1])

    scalar = np.array([problem.evaluate(point) for point in points])
    batched = np.asarray(problem.evaluate_batch(points))
    batch_difference = float(np.max(np.abs(scalar - batched)))
    value, gradient = problem.value_and_gradient(problem.reference)
    hessian = np.asarray(problem.hessian_at(problem.reference))
    result = cfg.INTEGRATOR.integrate(problem)

    print(f"fast dimensions: {problem.dim}")
    print(f"candl log density at optimizer reference: {float(value):.8f}")
    print(f"maximum scalar-batch difference: {batch_difference:.3e}")
    print(f"JAX gradient norm: {np.linalg.norm(gradient):.3e}")
    print(f"JAX Hessian finite: {np.all(np.isfinite(hessian))}")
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

    if batch_difference > 1.0e-8:
        raise RuntimeError("scalar and batched candl evaluations disagree")
    if not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(hessian)):
        raise RuntimeError("candl produced non-finite JAX derivatives")
    if not np.isfinite(result.logz):
        raise RuntimeError("SPT marginal integral is not finite")

    if compare_camb:
        camb_model = CandlSptModel(
            model.likelihood,
            build_camb_theory(model.likelihood),
            cfg.SLOW,
            cfg.FAST,
            cfg.SLOW_BOUNDS,
            cfg.FAST_BOUNDS,
            reference=cfg.FAST_REFERENCE,
            preconditioner=model.preconditioner,
            slow_labels=cfg.SLOW_LABELS,
            fast_labels=cfg.FAST_LABELS,
            batch_size=cfg.FAST_BATCH_SIZE,
        )
        camb_values = np.asarray(
            camb_model.freeze(cfg.SLOW_REFERENCE).evaluate_batch(points)
        )
        differences = batched - camb_values
        print(f"maximum |CosmoPower - CAMB| in log density: {np.max(np.abs(differences)):.3e}")
        for index, difference in enumerate(differences):
            print(f"  point {index}: {difference:+.6e}")

    if run_nautilus:
        gold = NautilusIntegrator(
            n_live=1_000,
            n_eff=5_000,
            n_batch=cfg.FAST_BATCH_SIZE,
            seed=42,
        ).integrate(problem)
        print(f"Nautilus log integral: {gold.logz:.8f}")
        print(f"{result.method} - Nautilus: {result.logz - gold.logz:+.5f} nat")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--camb",
        action="store_true",
        help="also compare CosmoPower spectra with CAMB at the reference cosmology",
    )
    parser.add_argument(
        "--nautilus",
        action="store_true",
        help="also run the expensive 43D nested-sampling reference integral",
    )
    arguments = parser.parse_args()
    main(compare_camb=arguments.camb, run_nautilus=arguments.nautilus)
