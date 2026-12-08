"""Run BOBE with a nuisance-marginalised SPT Cobaya YAML input."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE / "results"


def resolve_yaml(value: str) -> Path:
    """Resolve an input relative to the current or example directory."""

    supplied = Path(value).expanduser()
    candidates = (
        (supplied,) if supplied.is_absolute() else (supplied, HERE / supplied)
    )
    for candidate in candidates:
        if candidate.is_file():
            resolved = candidate.resolve()
            if resolved.suffix.lower() not in {".yaml", ".yml"}:
                raise argparse.ArgumentTypeError(
                    f"Cobaya input must be a YAML file: {resolved}"
                )
            return resolved
    raise argparse.ArgumentTypeError(f"Cobaya YAML file not found: {value}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run BOBE directly from a marginalised SPT Cobaya YAML."
    )
    parser.add_argument(
        "yaml",
        type=resolve_yaml,
        help="Cobaya YAML path (absolute, cwd-relative, or example-relative)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "base BOBE output directory; results are written to "
            "<output-dir>/<yaml-stem>/seed_<seed>/clf_<clf>/ "
            f"(default: {DEFAULT_OUTPUT_DIR})"
        ),
    )
    parser.add_argument(
        "--name",
        default=None,
        help=(
            "base run name before appending _seed_<seed>_clf_<clf> "
            "(default: YAML filename without its extension)"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume the matching checkpoint in the output directory",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-cobaya-init", type=int, default=8)
    parser.add_argument("--n-sobol-init", type=int, default=16)
    parser.add_argument("--min-evals", type=int, default=50)
    parser.add_argument("--max-evals", type=int, default=500)
    parser.add_argument(
        "--clf",
        help="classifier type to use",
        choices=["ellipsoid", "svm"],
        default="svm",
    )
    return parser


def load_cobaya_info(yaml_path: Path, output_dir: Path, *, resume: bool) -> dict:
    """Load the Cobaya YAML and redirect integrator diagnostics into output_dir."""

    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(yaml_path))
    for opts in (info.get("likelihood") or {}).values():
        if not isinstance(opts, dict) or not opts.get("diagnostics"):
            continue
        diag = (
            dict(opts["diagnostics"])
            if isinstance(opts["diagnostics"], dict)
            else {}
        )
        if diag.get("enabled", True) is False:
            continue
        diag["path"] = str(output_dir / "integrator_diagnostics.jsonl")
        if resume:
            diag["overwrite"] = False
        opts["diagnostics"] = diag
    return info


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    yaml_stem = args.yaml.stem
    base_name = args.name or yaml_stem
    seed_suffix = f"_seed_{args.seed}"
    clf_suffix = f"_clf_{args.clf}"
    run_name = (
        base_name
        if base_name.endswith(seed_suffix + clf_suffix)
        else f"{base_name}{seed_suffix}{clf_suffix}"
    )
    output_dir = (
        args.output_dir.expanduser().resolve()
        / yaml_stem
        / f"seed_{args.seed}"
        / f"clf_{args.clf}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_root = output_dir / run_name

    # Configure host devices before importing BOBE (and therefore JAX).
    os.environ.setdefault(
        "XLA_FLAGS",
        f"--xla_force_host_platform_device_count={os.cpu_count() or 1}",
    )
    info = load_cobaya_info(args.yaml, output_dir, resume=args.resume)
    from BOBE import (
        BOBE,
        ClassifierGP,
        DynestySampler,
        EllipsoidClassifier,
        NUTSSampler,
        RBFKernel,
        SVMClassifier,
    )
    from BOBE.utils.core import get_threshold_for_nsigma

    ndim = sum(
        1
        for spec in (info.get("params") or {}).values()
        if isinstance(spec, dict) and "prior" in spec
    )
    nsigma = 10
    threshold = float(get_threshold_for_nsigma(nsigma, ndim))

    print(f"Cobaya input: {args.yaml}")
    print(f"BOBE output: {resume_root}")
    print(f"Seed: {args.seed}")
    print(f"Classifier: {args.clf}")
    print(f"Resume: {args.resume}")
    print(f"Classifier/GP threshold ({nsigma} sigma, d={ndim}): {threshold:.3f}")

    kernel = RBFKernel()
    gp = ClassifierGP(
        kernel=kernel,
        classifier=EllipsoidClassifier() if args.clf == "ellipsoid" else SVMClassifier(),
        clf_threshold=threshold,
        gp_threshold=threshold,
    )
    nested_sampler = DynestySampler()
    mcmc_sampler = NUTSSampler(
        warmup_steps=1_024,
        num_samples=4_096,
        num_chains=6,
    )
    bobe = BOBE(
        loglikelihood=info,
        likelihood_name=run_name,
        gp=gp,
        nested_sampler=nested_sampler,
        mcmc_sampler=mcmc_sampler,
        resume=args.resume,
        resume_file=str(resume_root),
        save_dir=str(output_dir),
        n_cobaya_init=args.n_cobaya_init,
        n_sobol_init=args.n_sobol_init,
        seed=args.seed,
    )
    results = bobe.run(
        min_evals=args.min_evals,
        max_evals=args.max_evals,
        max_gp_size=1_000,
        convergence_n_iters=2,
        fit_n_points=10,
        batch_size=5,
        ns_n_points=10,
        mc_points_size=512,
        logz_threshold=0.5,
        kl_convergence_threshold=0.05,
    )

    # MPI workers return no result; the main process reports the summary.
    if results is None:
        return 0
    logz = results.get("logz", {})
    if "mean" in logz:
        print(f"Final logZ: {float(logz['mean']):.6f}")
    samples = results.get("samples", {})
    if "x" in samples:
        print(f"Posterior samples: {len(samples['x'])}")

    results_manager = results.get("results_manager")
    if results_manager is not None:
        timing_data = results_manager.get_timing_summary()
        print("\nDETAILED TIMING ANALYSIS")
        print(
            f"Automatic timing: {timing_data['total_runtime']:.2f} seconds "
            f"({timing_data['total_runtime'] / 60:.2f} minutes)"
        )
        print("Phase Breakdown:")
        print("-" * 40)
        for phase, time_spent in timing_data["phase_times"].items():
            if time_spent > 0:
                percentage = timing_data["percentages"].get(phase, 0)
                print(f"{phase:25s}: {time_spent:8.2f}s ({percentage:5.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
