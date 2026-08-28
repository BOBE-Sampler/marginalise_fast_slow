"""Benchmark one SPT slow-point marginalisation without touching run outputs."""

from __future__ import annotations

import argparse
import copy
import os
import time

os.environ.setdefault(
    "XLA_FLAGS",
    f"--xla_force_host_platform_device_count={os.cpu_count()}",
)

import config as cfg
from candl_spt import build_model


def main(*, repeats: int, residual_draws: int | None) -> None:
    if repeats < 1:
        raise ValueError("repeats must be positive")

    start = time.perf_counter()
    model = build_model(cfg)
    build_seconds = time.perf_counter() - start

    start = time.perf_counter()
    problem = model.freeze(cfg.SLOW_REFERENCE)
    freeze_seconds = time.perf_counter() - start

    integrator = copy.copy(cfg.INTEGRATOR)
    if residual_draws is not None:
        if not hasattr(integrator, "n_residual_draws"):
            raise ValueError(
                "--residual-draws requires the bounded_laplace_is integrator"
            )
        if residual_draws < 1:
            raise ValueError("residual draws must be positive")
        integrator.n_residual_draws = residual_draws

    print(f"model: {cfg.MODEL_TITLE}")
    print(f"integrator: {integrator.method}")
    print(f"fast batch size: {model.batch_size}")
    if hasattr(integrator, "n_residual_draws"):
        print(f"residual draws: {integrator.n_residual_draws}")
    print(f"one-time model construction: {build_seconds:.3f} s")
    print(f"CLASS + MUSE freeze: {freeze_seconds:.3f} s")

    for index in range(repeats):
        start = time.perf_counter()
        result = integrator.integrate(problem)
        integration_seconds = time.perf_counter() - start
        diagnostics = result.diagnostics
        phase = "compile + evaluate" if index == 0 else "steady"
        print(
            f"integral {index + 1}/{repeats} ({phase}): "
            f"{integration_seconds:.3f} s; logZ={result.logz:.8f}"
        )
        print(
            "  optimizer + derivatives: "
            f"{diagnostics['optimization_and_derivatives_seconds']:.3f} s; "
            f"iterations={diagnostics['optimizer_iterations']}; "
            f"maxcor={diagnostics['optimizer_maxcor']}"
        )
        if "box_probability_seconds" in diagnostics:
            print(
                "  box probability: "
                f"{diagnostics['box_probability_seconds']:.3f} s"
            )
        if "residual_seconds" in diagnostics:
            print(
                f"  residual correction: {diagnostics['residual_seconds']:.3f} s; "
                f"ESS={diagnostics['residual_ess']:.1f}; "
                f"logZ error={diagnostics['residual_logz_err']:.4f}"
            )
        if index > 0:
            print(
                "  estimated total per slow point including theory: "
                f"{freeze_seconds + integration_seconds:.3f} s"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repeats",
        type=int,
        default=2,
        help="number of integrations at the fixed reference cosmology",
    )
    parser.add_argument(
        "--residual-draws",
        type=int,
        default=None,
        metavar="N",
        help="benchmark a different residual-draw count without changing config",
    )
    arguments = parser.parse_args()
    main(repeats=arguments.repeats, residual_draws=arguments.residual_draws)
