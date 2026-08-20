"""Compare LCDM-chain and local-Hessian optimizer scaling for clipy TTTEEE."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLES))

from optimizer_preconditioning import (  # noqa: E402
    ConditionalGaussian,
    run_benchmark,
    select_slow_points,
)

import config as cfg  # noqa: E402
from clipy_planck import build_model, load_reference_samples  # noqa: E402


def native_derivative_factory(model, mode: str):
    """Return a problem factory using native clipy JAX derivatives."""

    if mode == "reverse":
        gradient = jax.jit(jax.grad(model._log_density, argnums=1))
        hessian = jax.jit(jax.hessian(model._log_density, argnums=1))
    elif mode == "forward":
        gradient = jax.jit(jax.jacfwd(model._log_density, argnums=1))
        hessian = jax.jit(
            jax.jacfwd(
                jax.jacfwd(model._log_density, argnums=1),
                argnums=1,
            )
        )
    else:
        raise ValueError(mode)

    @jax.jit
    def value_and_gradient(theory, fast):
        return model._log_density(theory, fast), gradient(theory, fast)

    def factory(slow):
        problem = model.freeze(slow)
        theory = model.theory_cls(slow)
        return replace(
            problem,
            value_and_gradient=lambda fast: value_and_gradient(theory, fast),
            gradient=lambda fast: gradient(theory, fast),
            hessian=lambda fast: hessian(theory, fast),
            metadata=dict(problem.metadata) | {"derivative_source": f"jax_{mode}"},
        )

    return factory


def finite_difference_factory(model):
    """Return the retained batched finite differences for comparison only."""

    def factory(slow):
        problem = model.freeze(slow)
        theory = model.theory_cls(slow)

        def value_and_gradient(fast):
            values, gradients = model._finite_difference_values_and_gradients(
                theory,
                fast,
            )
            return values[0], gradients[0]

        return replace(
            problem,
            value_and_gradient=value_and_gradient,
            gradient=lambda fast: value_and_gradient(fast)[1],
            hessian=lambda fast: model._finite_difference_hessian(theory, fast),
            metadata=dict(problem.metadata) | {"derivative_source": "finite_difference"},
        )

    return factory


def derivative_diagnostics(model, factory, slow) -> bool:
    """Compile native derivatives and compare them with the existing FD path."""

    native = factory(slow)
    finite_difference = finite_difference_factory(model)(slow)
    point = jnp.asarray(native.reference)
    value, native_gradient = native.value_and_gradient(point)
    native_hessian = native.hessian_at(point)
    jax.block_until_ready((value, native_gradient, native_hessian))
    native_gradient = np.asarray(native_gradient, dtype=float)
    native_hessian = np.asarray(native_hessian, dtype=float)

    bad_gradient = np.flatnonzero(~np.isfinite(native_gradient))
    bad_hessian = np.flatnonzero(~np.all(np.isfinite(native_hessian), axis=1))
    if len(bad_gradient) or len(bad_hessian):
        print("native JAX derivative check failed")
        print(
            "  non-finite gradient parameters: "
            + str([cfg.FAST[index] for index in bad_gradient])
        )
        print(
            "  non-finite Hessian rows: "
            + str([cfg.FAST[index] for index in bad_hessian])
        )
        return False

    fd_gradient = np.asarray(finite_difference.gradient_at(point), dtype=float)
    fd_hessian = np.asarray(finite_difference.hessian_at(point), dtype=float)
    gradient_relative_error = np.linalg.norm(native_gradient - fd_gradient) / max(
        np.linalg.norm(fd_gradient),
        1.0e-30,
    )
    hessian_relative_error = np.linalg.norm(native_hessian - fd_hessian) / max(
        np.linalg.norm(fd_hessian),
        1.0e-30,
    )
    print("native JAX derivative check passed at the reference point")
    print(f"  gradient relative difference from finite differences: {gradient_relative_error:.3e}")
    print(f"  Hessian relative difference from finite differences: {hessian_relative_error:.3e}")
    return True


def main(n_points: int, seed: int, derivatives: str, strict_jax: bool) -> None:
    reference_samples = load_reference_samples(cfg)
    gaussian = ConditionalGaussian.from_getdist(
        reference_samples,
        cfg.SLOW,
        cfg.FAST,
    )
    slow_points = select_slow_points(
        reference_samples,
        cfg.SLOW,
        gaussian,
        n_points=n_points,
        seed=seed,
    )
    model = build_model(cfg, use_preconditioner=False)

    if derivatives == "finite-difference":
        problem_factory = finite_difference_factory(model)
        derivative_source = "batched finite differences"
    else:
        native_factory = native_derivative_factory(model, derivatives)
        native_ok = derivative_diagnostics(model, native_factory, slow_points[0])
        if not native_ok and strict_jax:
            raise RuntimeError("native clipy JAX derivatives are non-finite")
        if native_ok:
            problem_factory = native_factory
            derivative_source = f"native JAX {derivatives}-mode"
        else:
            print("falling back to the existing batched finite-difference callbacks")
            problem_factory = finite_difference_factory(model)
            derivative_source = "batched finite differences (JAX fallback)"

    # Ensure compilation is excluded from all reported preparation timings,
    # including the finite-difference fallback path.
    warm_problem = problem_factory(slow_points[0])
    warm_problem.value_and_gradient(warm_problem.reference)[1].block_until_ready()
    warm_problem.hessian_at(warm_problem.reference).block_until_ready()

    conditional_covariance = gaussian.conditional(slow_points[0])[1]
    print("\nclipy TTTEEE optimizer preconditioner benchmark")
    print(f"derivatives: {derivative_source}")
    print(f"slow points: {len(slow_points)}; fast dimensions: {len(cfg.FAST)}")
    print(
        "LCDM conditional covariance condition number: "
        f"{np.linalg.cond(conditional_covariance):.3e}"
    )
    print(
        "All methods use cold bounded L-BFGS-B solves. local_hessian is the "
        "fallback when the LCDM covariance is unavailable."
    )
    run_benchmark(
        problem_factory,
        slow_points,
        gaussian,
        np.asarray(cfg.FAST_REFERENCE, dtype=float),
        maxiter=cfg.INTEGRATOR.maxiter,
        ftol=cfg.INTEGRATOR.ftol,
        gtol=cfg.INTEGRATOR.gtol,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-points", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--derivatives",
        choices=("forward", "reverse", "finite-difference"),
        default="forward",
        help="clipy derivative implementation used by every optimizer",
    )
    parser.add_argument(
        "--strict-jax",
        action="store_true",
        help="stop instead of falling back when native JAX derivatives are non-finite",
    )
    arguments = parser.parse_args()
    main(arguments.n_points, arguments.seed, arguments.derivatives, arguments.strict_jax)
