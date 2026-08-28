"""Compare the JAX CamSpec reconstruction with the Cobaya likelihood."""

from __future__ import annotations

import numpy as np

from marg_fast_slow.adapters.cobaya import CobayaJoint

import config as cfg
from jax_camspec import build_model


N_RANDOM_POINTS = 5
SEED = 42
AGREEMENT_TOLERANCE = 1e-3
BATCH_TOLERANCE = 1e-8
FAST_PERTURBATION_SCALES = np.array(
    [0.0015, 3.0, 3.0, 3.0, 0.3, 0.3, 0.3, 0.006, 0.006]
)


def validation_points(bounds: np.ndarray) -> np.ndarray:
    """Return nearby points inside the fast bounds."""

    rng = np.random.default_rng(SEED)
    reference = np.asarray(cfg.FAST_REFERENCE, dtype=float)
    random_points = reference + rng.normal(
        size=(N_RANDOM_POINTS, len(reference))
    ) * FAST_PERTURBATION_SCALES
    width = bounds[:, 1] - bounds[:, 0]
    random_points = np.clip(
        random_points,
        bounds[:, 0] + 1e-8 * width,
        bounds[:, 1] - 1e-8 * width,
    )
    return random_points


def main() -> None:
    joint = CobayaJoint(cfg.YAML, cfg.SLOW, cfg.FAST)
    model = build_model(joint, cfg, use_preconditioner=False)

    slow = np.asarray(joint.slow_bounds, dtype=float).mean(axis=1)
    problem = model.freeze(slow)
    points = validation_points(np.asarray(joint.fast_bounds, dtype=float))

    jax_batch = np.asarray(problem.evaluate_batch(points), dtype=float)
    jax_scalar = np.array([problem.evaluate(point) for point in points])
    cobaya = np.array(
        [joint.logpost_slow_fast(slow, point) for point in points],
        dtype=float,
    )
    differences = jax_batch - cobaya

    print("Fixed slow point:")
    print("  " + ", ".join(f"{name}={value:.8g}" for name, value in zip(cfg.SLOW, slow)))
    print()
    print(f"{'point':>5} {'Cobaya':>16} {'JAX':>16} {'JAX-Cobaya':>14}")
    for index, (cobaya_value, jax_value, difference) in enumerate(
        zip(cobaya, jax_batch, differences)
    ):
        print(f"{index:5d} {cobaya_value:16.8f} {jax_value:16.8f} {difference:14.3e}")

    max_difference = float(np.max(np.abs(differences)))
    max_batch_difference = float(np.max(np.abs(jax_batch - jax_scalar)))
    print()
    print(f"maximum |JAX - Cobaya|: {max_difference:.3e}")
    print(f"maximum |batch - scalar|: {max_batch_difference:.3e}")

    if not all(
        np.all(np.isfinite(values))
        for values in (cobaya, jax_batch, jax_scalar)
    ):
        raise SystemExit("validation failed: non-finite log posterior")
    if max_batch_difference > BATCH_TOLERANCE:
        raise SystemExit("validation failed: scalar and batched JAX evaluations disagree")
    if max_difference > AGREEMENT_TOLERANCE:
        raise SystemExit(
            "validation failed: JAX and Cobaya differ by more than "
            f"{AGREEMENT_TOLERANCE:.1e}"
        )
    print("validation passed")


if __name__ == "__main__":
    main()
