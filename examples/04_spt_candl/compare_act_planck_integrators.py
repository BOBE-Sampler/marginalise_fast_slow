"""Compare default 2D quadrature and Nautilus for ACT/Planck calibration.

This uses one CLASS evaluation at the reference centre from an existing YAML.
It does not change the analysis YAML.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_YAML = HERE / "SPT_D1_TnE_MUSE_PACT_BAODR2_marginalized.yaml"
LIKELIHOOD_NAME = "marg_fast_slow.cobaya_likelihoods.ACTPlanckJointMarginalized"


def quadrature(problem, *, n_amplitude: int, n_polarization: int):
    from marg_fast_slow.cobaya_likelihoods.act_planck import act_planck_grid
    from marg_fast_slow.integrators import GridIntegrator

    result = GridIntegrator(
        grid=partial(
            act_planck_grid,
            n_amplitude=n_amplitude,
            n_polarization=n_polarization,
        )
    ).integrate(problem)
    return result.logz, result.diagnostics["n_evals"]


def frozen_problem(
    yaml_path: Path, overrides: dict[str, float], *, debug_theory: bool = False
):
    """Calculate CLASS once using the YAML's cosmological reference centre."""
    from cobaya.component import resolve_packages_path
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(yaml_path))
    info.pop("sampler", None)
    info.pop("output", None)
    info.pop("timing", None)
    info["packages_path"] = resolve_packages_path()
    if debug_theory:
        info["debug"] = True
        info["theory"]["classy"]["stop_at_error"] = True
    info["likelihood"] = {LIKELIHOOD_NAME: None}
    info["prior"] = {
        name: prior
        for name, prior in info.get("prior", {}).items()
        if name != "cal_dip_prior"
    }
    model = get_model(info)
    point = {
        name: info["params"][name]["ref"]["loc"]
        for name in model.parameterization.sampled_params()
    }
    unknown = set(overrides) - set(point)
    if unknown:
        raise ValueError(f"unknown sampled parameters: {sorted(unknown)}")
    point.update(overrides)
    start = time.perf_counter()
    loglikes = model.loglikes(point, return_derived=False)
    theory_seconds = time.perf_counter() - start
    if not np.all(np.isfinite(loglikes)):
        raise RuntimeError(
            "CLASS or the ACT/Planck likelihood failed at "
            f"{point}; loglikes={loglikes}"
        )
    likelihood = model.likelihood[LIKELIHOOD_NAME]
    start = time.perf_counter()
    problem = likelihood.make_fast_problem()
    setup_seconds = time.perf_counter() - start
    return model, problem, point, theory_seconds, setup_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaml", type=Path, default=DEFAULT_YAML)
    parser.add_argument("--n-live", type=int, default=300)
    parser.add_argument("--n-eff", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--skip-nautilus", action="store_true")
    parser.add_argument("--debug-theory", action="store_true")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override a sampled cosmological parameter at the test point",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    try:
        overrides = {
            name: float(value)
            for name, value in (item.split("=", 1) for item in args.set)
        }
    except (ValueError, TypeError) as error:
        parser.error(f"invalid --set value: {error}")

    from marg_fast_slow.integrators.nested import NautilusIntegrator

    yaml_path = args.yaml.expanduser().resolve()
    model, problem, point, theory_time, setup_time = frozen_problem(
        yaml_path, overrides, debug_theory=args.debug_theory
    )
    print(f"YAML: {yaml_path}", flush=True)
    print(f"Cosmology: {point}", flush=True)
    print(f"CLASS + default quadrature: {theory_time:.3f} s", flush=True)
    print(f"Fast-problem setup: {setup_time:.4f} s", flush=True)

    quadrature_results = []
    for n_a, n_p in ((32, 128), (64, 256), (96, 384)):
        start = time.perf_counter()
        logz, evaluations = quadrature(
            problem, n_amplitude=n_a, n_polarization=n_p
        )
        elapsed = time.perf_counter() - start
        quadrature_results.append(logz)
        print(
            f"Quadrature {n_a}x{n_p}: logZ={logz:.8f}, "
            f"evaluations={evaluations}, time={elapsed:.3f} s",
            flush=True,
        )
    print(
        f"Grid change (64x256 to 96x384): "
        f"{quadrature_results[-1] - quadrature_results[-2]:+.6g}",
        flush=True,
    )

    nested_logz = []
    if args.skip_nautilus:
        return
    for repetition in range(args.repeats):
        seed = args.seed + repetition
        integrator = NautilusIntegrator(
            n_live=args.n_live,
            n_eff=args.n_eff,
            seed=seed,
            verbose=False,
        )
        start = time.perf_counter()
        result = integrator.integrate(problem)
        elapsed = time.perf_counter() - start
        nested_logz.append(result.logz)
        print(
            f"Nautilus seed={seed}: logZ={result.logz:.8f}, "
            f"error={result.logz_err}, n_like={result.diagnostics['n_like']}, "
            f"time={elapsed:.3f} s, "
            f"delta_grid={result.logz - quadrature_results[-1]:+.6g}",
            flush=True,
        )
    if len(nested_logz) > 1:
        print(
            f"Nautilus mean={np.mean(nested_logz):.8f}, "
            f"seed_std={np.std(nested_logz, ddof=1):.6g}",
            flush=True,
        )
    del model  # Keep the Cobaya provider alive until both integrations finish.


if __name__ == "__main__":
    main()
