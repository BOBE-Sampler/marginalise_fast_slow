"""Validate CLASS, MUSE, candl batching, derivatives, and fast integration."""

from __future__ import annotations

import argparse

import numpy as np

from marg_fast_slow import NautilusIntegrator

import config as cfg
from candl_spt import build_model, load_reference_samples


def main(*, skip_integral: bool = False, run_nautilus: bool = False) -> None:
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

    print(f"model: {cfg.MODEL_TITLE}")
    print(f"slow dimensions: {len(cfg.SLOW)}; fast dimensions: {problem.dim}")
    print(f"MUSE components: {problem.metadata['muse_components']}")
    print(f"MUSE log likelihood: {problem.metadata['muse_loglike']:.8f}")
    print(f"CLASS derived parameters: {problem.metadata['derived']}")
    print(f"combined log density at optimizer reference: {float(value):.8f}")
    print(f"maximum scalar-batch difference: {batch_difference:.3e}")
    print(f"JAX gradient norm: {np.linalg.norm(gradient):.3e}")
    print(f"JAX Hessian finite: {np.all(np.isfinite(hessian))}")
    print(f"optimizer source: {problem.metadata['optimizer_source']}")

    if batch_difference > 1.0e-8:
        raise RuntimeError("scalar and batched combined evaluations disagree")
    if not np.isfinite(problem.metadata["muse_loglike"]):
        raise RuntimeError("MUSE produced a non-finite likelihood")
    if not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(hessian)):
        raise RuntimeError("candl produced non-finite JAX derivatives")

    reference = load_reference_samples(cfg)
    if reference is None:
        print("released SPT-lite reference chain: unavailable")
    else:
        print(
            "released SPT-lite reference chain: "
            f"{len(reference.samples)} post-burn-in rows"
        )

    if skip_integral:
        return

    result = cfg.INTEGRATOR.integrate(problem)
    print(f"{result.method} log integral: {result.logz:.8f}")
    print(
        f"optimizer success: {result.diagnostics['optimizer_success']}; "
        f"iterations: {result.diagnostics['optimizer_iterations']}; "
        f"parameters at bounds: {result.diagnostics['n_at_bound']}"
    )
    print(
        "regularized Hessian minimum eigenvalue: "
        f"{result.diagnostics['hessian_regularized_min_eigenvalue']:.3e}"
    )
    diagnostics = result.diagnostics
    if "ess_fraction" in diagnostics:
        print(f"importance ESS/N: {diagnostics['ess_fraction']:.4f}")
        if "in_box_fraction" in diagnostics:
            print(
                f"importance in-box fraction: "
                f"{diagnostics['in_box_fraction']:.4f}"
            )
    elif "residual_ess" in diagnostics:
        applied = bool(diagnostics["residual_correction_applied"])
        if applied:
            ess_fraction = (
                diagnostics["residual_ess"] / diagnostics["n_residual_draws"]
            )
            print(f"residual importance ESS/N: {ess_fraction:.4f}")
        else:
            print(
                "residual importance correction: not applied "
                f"({diagnostics['residual_correction_reason']})"
            )
    if "box_probability" in diagnostics:
        print(
            f"Laplace Gaussian box probability: "
            f"{diagnostics['box_probability']:.6f}"
        )
    if not np.isfinite(result.logz):
        raise RuntimeError("SPT marginal integral is not finite")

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
        "--skip-integral",
        action="store_true",
        help="validate theory, likelihoods, batching, and derivatives only",
    )
    parser.add_argument(
        "--nautilus",
        action="store_true",
        help="also run the expensive 43D nested-sampling reference integral",
    )
    arguments = parser.parse_args()
    main(
        skip_integral=arguments.skip_integral,
        run_nautilus=arguments.nautilus,
    )
