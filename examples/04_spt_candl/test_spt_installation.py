"""Smoke-test the SPT likelihood installation used by the nnu_yhe run.

The default test initializes the complete Cobaya model and evaluates one
reference point.  It uses fewer Monte Carlo draws than the production YAML so
that this checks installation and runtime compatibility without becoming a
full analysis.
"""

from __future__ import annotations

import argparse
import importlib
import math
from pathlib import Path
import sys
import time
import traceback

import yaml


HERE = Path(__file__).resolve().parent
YAML_PATH = HERE / "SPT_D1_TnE_MUSE_nnu_yhe_marginalized.yaml"

REQUIRED_MODULES = (
    "cobaya",
    "classy",
    "jax",
    "candl",
    "spt_candl_data",
    "muse3glike",
    "marg_fast_slow",
)


def module_location(module) -> str:
    """Return a useful location for a regular or namespace package."""

    location = getattr(module, "__file__", None)
    if location:
        return str(Path(location).resolve())
    paths = list(getattr(module, "__path__", ()))
    return ", ".join(map(str, paths)) or "unknown"


def reference_point(info: dict, sampled_names: list[str]) -> dict[str, float]:
    """Build the test point from the Gaussian reference locations in the YAML."""

    point = {}
    for name in sampled_names:
        definition = info["params"][name]
        reference = definition.get("ref", {})
        if not isinstance(reference, dict) or "loc" not in reference:
            raise ValueError(f"Sampled parameter {name!r} has no ref.loc")
        point[name] = float(reference["loc"])
    return point


def prepare_smoke_info() -> dict:
    """Load the production model while reducing integration draw counts."""

    with YAML_PATH.open("r", encoding="utf-8") as stream:
        info = yaml.safe_load(stream)

    # Construct only the model: never start the YAML sampler or create chains.
    info.pop("sampler", None)
    info.pop("output", None)
    info["timing"] = False

    candl_key = next(
        name
        for name in info["likelihood"]
        if name.endswith("CandlSPTMarginalized")
    )
    candl_config = info["likelihood"][candl_key]
    candl_config["batch_size"] = 64
    options = candl_config["integrator"]["options"]
    options["n_residual_draws"] = 64
    options["box_probability_draws"] = 4_096
    options["box_batch_size"] = 4_096
    return info


def run(initialize_only: bool) -> None:
    start = time.perf_counter()

    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"YAML:   {YAML_PATH}")
    if not YAML_PATH.is_file():
        raise FileNotFoundError(f"SPT YAML not found: {YAML_PATH}")

    print("\n[1/4] Importing required packages")
    modules = {}
    for name in REQUIRED_MODULES:
        module = importlib.import_module(name)
        modules[name] = module
        version = getattr(module, "__version__", "unknown")
        print(f"  PASS {name:<18} version={version}  {module_location(module)}")

    print("\n[2/4] Checking packaged SPT data")
    data_file = Path(
        modules["spt_candl_data"].SPT3G_D1_TnE_multifreq
    ).expanduser()
    if not data_file.is_file():
        raise FileNotFoundError(f"SPT candl data file not found: {data_file}")
    print(f"  PASS candl data: {data_file.resolve()}")
    if not hasattr(
        modules["muse3glike"],
        "spt3g_2yr_delensed_ee_optimal_pp_muse",
    ):
        raise AttributeError("muse3glike does not expose the SPT-3G likelihood")
    print("  PASS MUSE SPT-3G likelihood factory is available")

    print("\n[3/4] Initializing the Cobaya CLASS + SPT model")
    from cobaya.model import get_model

    info = prepare_smoke_info()
    with get_model(info) as model:
        likelihood_names = list(model.likelihood)
        expected = ("CandlSPTMarginalized", "Muse3GLikelihood")
        for component in expected:
            if not any(name.endswith(component) for name in likelihood_names):
                raise RuntimeError(f"Cobaya did not initialize {component}")

        candl_name = next(
            name for name in likelihood_names
            if name.endswith("CandlSPTMarginalized")
        )
        muse_name = next(
            name for name in likelihood_names
            if name.endswith("Muse3GLikelihood")
        )
        candl_like = model.likelihood[candl_name]
        muse_like = model.likelihood[muse_name]
        if len(candl_like.fast_names) != 43:
            raise RuntimeError(
                "Expected 43 marginalized candl nuisance parameters, found "
                f"{len(candl_like.fast_names)}"
            )
        if "ϕϕ" not in muse_like.components:
            raise RuntimeError("MUSE likelihood was not initialized for ϕϕ")
        print(f"  PASS likelihoods: {', '.join(likelihood_names)}")
        print("  PASS candl initialized with 43 nuisance parameters")
        print("  PASS MUSE data initialized for the ϕϕ component")

        if initialize_only:
            print("\n[4/4] Fiducial evaluation skipped (--initialize-only)")
        else:
            print("\n[4/4] Evaluating one nnu_yhe reference point")
            sampled_names = list(model.parameterization.sampled_params())
            point = reference_point(info, sampled_names)
            evaluation_start = time.perf_counter()
            result = model.logposterior(
                point,
                make_finite=False,
                return_derived=True,
                cached=False,
            )
            elapsed = time.perf_counter() - evaluation_start
            if not math.isfinite(float(result.logpost)):
                raise RuntimeError(
                    f"Reference-point log posterior is not finite: {result.logpost}"
                )
            if len(result.loglikes) != len(likelihood_names):
                raise RuntimeError("Cobaya did not return every likelihood component")
            for name, value in zip(likelihood_names, result.loglikes):
                value = float(value)
                if not math.isfinite(value):
                    raise RuntimeError(f"Non-finite log likelihood for {name}: {value}")
                print(f"  PASS {name}: loglike={value:.6f}")
            print(f"  PASS combined log posterior={float(result.logpost):.6f}")
            print(f"  Evaluation time: {elapsed:.1f} s")

    print(f"\nSPT INSTALLATION TEST PASSED in {time.perf_counter() - start:.1f} s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--initialize-only",
        action="store_true",
        help="check imports and likelihood data initialization without running CLASS",
    )
    args = parser.parse_args()
    try:
        run(args.initialize_only)
    except Exception as error:
        print(f"\nSPT INSTALLATION TEST FAILED: {error}", file=sys.stderr)
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
