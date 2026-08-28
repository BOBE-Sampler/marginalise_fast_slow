"""Validate CLASS, MUSE, and the candl fast likelihood."""

from __future__ import annotations

import numpy as np

import config as cfg
from candl_spt import build_model


def main() -> None:
    model = build_model(cfg, use_preconditioner=False)
    problem = model.freeze(cfg.SLOW_REFERENCE)
    scale = 0.01 * (cfg.FAST_BOUNDS[:, 1] - cfg.FAST_BOUNDS[:, 0])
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
    print(f"combined log density at fast reference: {float(value):.8f}")
    print(f"maximum scalar-batch difference: {batch_difference:.3e}")
    print(f"JAX gradient norm: {np.linalg.norm(gradient):.3e}")
    print(f"JAX Hessian finite: {np.all(np.isfinite(hessian))}")

    if not np.all(np.isfinite(scalar)) or not np.all(np.isfinite(batched)):
        raise RuntimeError("one or more combined evaluations are non-finite")
    if batch_difference > 1.0e-8:
        raise RuntimeError("scalar and batched combined evaluations disagree")
    if not np.isfinite(problem.metadata["muse_loglike"]):
        raise RuntimeError("MUSE produced a non-finite likelihood")
    if not all(
        np.isfinite(derived)
        for derived in problem.metadata["derived"].values()
    ):
        raise RuntimeError("CLASS produced a non-finite derived parameter")
    if not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(hessian)):
        raise RuntimeError("candl produced non-finite JAX derivatives")
    print("validation passed")


if __name__ == "__main__":
    main()
