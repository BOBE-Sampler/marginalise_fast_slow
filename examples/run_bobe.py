"""Run BOBE from a nuisance-marginalized Cobaya YAML input."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import os
from pathlib import Path
from typing import Any

EXAMPLES_DIR = Path(__file__).resolve().parent


def resolve_yaml(
    value: str,
    *,
    search_dirs: Sequence[Path] = (),
) -> Path:
    """Resolve a YAML path against cwd, ``search_dirs``, or ``examples/``."""

    supplied = Path(value).expanduser()
    if supplied.is_absolute():
        candidates: tuple[Path, ...] = (supplied,)
    else:
        candidates = (
            supplied,
            *(Path(directory) / supplied for directory in search_dirs),
            EXAMPLES_DIR / supplied,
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


def sampled_parameters(info: Mapping[str, Any]) -> list[str]:
    """Return sampled parameter names in YAML order (those with a prior)."""

    return [
        name
        for name, spec in (info.get("params") or {}).items()
        if isinstance(spec, Mapping) and "prior" in spec
    ]


def default_output_base(yaml_path: Path, output_dir: Path | None) -> Path:
    """Return the resolved base results directory for a YAML input."""

    if output_dir is not None:
        return output_dir.expanduser().resolve()
    return (yaml_path.parent / "results").resolve()


def default_bobe_root(
    yaml_path: Path,
    output_base: Path,
    *,
    seed: int,
    clf: str,
    name: str | None = None,
) -> Path:
    """Return the standard BOBE result root for a YAML, seed, and clf."""

    yaml_stem = yaml_path.stem
    base_name = name or yaml_stem
    suffix = f"_seed_{seed}_clf_{clf}"
    run_name = (
        base_name if base_name.endswith(suffix) else f"{base_name}{suffix}"
    )
    return (
        output_base.expanduser().resolve()
        / yaml_stem
        / f"seed_{seed}"
        / f"clf_{clf}"
        / run_name
    )


def load_cobaya_info(
    yaml_path: Path,
    output_dir: Path,
    *,
    resume: bool,
) -> dict[str, Any]:
    """Load the Cobaya YAML and redirect integrator diagnostics."""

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


def configure_xla_host_devices() -> None:
    """Expose host CPU cores to JAX before importing BOBE/JAX."""

    os.environ.setdefault(
        "XLA_FLAGS",
        f"--xla_force_host_platform_device_count={os.cpu_count() or 1}",
    )


def add_common_bobe_args(
    parser: argparse.ArgumentParser,
    *,
    default_clf: str = "ellipsoid",
    default_max_evals: int = 500,
    output_layout_hint: str = "<output-dir>/<yaml-stem>/seed_<seed>/clf_<clf>/",
    name_suffix_hint: str = "_seed_<seed>_clf_<clf>",
) -> argparse.ArgumentParser:
    """Attach standard BOBE runner CLI options to ``parser``."""

    parser.add_argument(
        "yaml",
        type=resolve_yaml,
        help="Cobaya YAML path (absolute, cwd-, or examples-relative)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "base BOBE output directory; results are written to "
            f"{output_layout_hint} (default: <yaml-dir>/results)"
        ),
    )
    parser.add_argument(
        "--name",
        default=None,
        help=(
            f"base run name before appending {name_suffix_hint} "
            "(default: YAML filename without its extension)"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume the matching checkpoint in the output directory",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--clf",
        choices=["ellipsoid", "svm"],
        default=default_clf,
        help=f"classifier type to use (default: {default_clf})",
    )
    parser.add_argument("--n-cobaya-init", type=int, default=8)
    parser.add_argument("--n-sobol-init", type=int, default=16)
    parser.add_argument("--min-evals", type=int, default=50)
    parser.add_argument("--max-evals", type=int, default=default_max_evals)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--logz-threshold", type=float, default=0.5)
    parser.add_argument(
        "--kl-convergence-threshold",
        type=float,
        default=0.05,
    )
    return parser


def print_bobe_summary(results: Mapping[str, Any] | None) -> None:
    """Print final logZ, sample count, and timing breakdown if available."""

    if results is None:
        return
    logz = results.get("logz", {})
    if "mean" in logz:
        print(f"Final logZ: {float(logz['mean']):.6f}")
    samples = results.get("samples", {})
    if "x" in samples:
        print(f"Posterior samples: {len(samples['x'])}")

    results_manager = results.get("results_manager")
    if results_manager is not None:
        timing_data = results_manager.get_timing_summary()
        total = timing_data["total_runtime"]
        print("\nDETAILED TIMING ANALYSIS")
        print(
            f"Automatic timing: {total:.2f} seconds ({total / 60:.2f} minutes)"
        )
        print("Phase Breakdown:")
        print("-" * 40)
        for phase, time_spent in timing_data["phase_times"].items():
            if time_spent > 0:
                percentage = timing_data["percentages"].get(phase, 0)
                print(f"{phase:25s}: {time_spent:8.2f}s ({percentage:5.1f}%)")


def run_bobe_analysis(
    *,
    yaml_path: Path,
    info: dict[str, Any],
    run_name: str,
    output_dir: Path,
    args: argparse.Namespace,
    input_transform: Any = None,
    max_gp_size: int | None = None,
    extra_summary: Sequence[tuple[str, Any]] = (),
) -> int:
    """Construct and run BOBE for a prepared Cobaya info dictionary."""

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

    ndim = len(sampled_parameters(info))
    nsigma = 10
    threshold = float(get_threshold_for_nsigma(nsigma, ndim))
    resume_root = output_dir / run_name

    print(f"Cobaya input: {yaml_path}")
    print(f"BOBE output: {resume_root}")
    for label, value in extra_summary:
        print(f"{label}: {value}")
    print(f"Seed: {args.seed}")
    print(f"Classifier: {args.clf}")
    print(f"Resume: {args.resume}")
    print(
        f"Classifier/GP threshold ({nsigma} sigma, d={ndim}): {threshold:.3f}"
    )

    kernel = (
        RBFKernel(input_transform=input_transform)
        if input_transform is not None
        else RBFKernel()
    )
    classifier = (
        EllipsoidClassifier() if args.clf == "ellipsoid" else SVMClassifier()
    )
    gp = ClassifierGP(
        kernel=kernel,
        classifier=classifier,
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
        max_gp_size=(
            max_gp_size
            if max_gp_size is not None
            else max(1_000, args.max_evals)
        ),
        convergence_n_iters=2,
        fit_n_points=args.batch_size,
        batch_size=args.batch_size,
        ns_n_points=args.batch_size,
        mc_points_size=512,
        logz_threshold=args.logz_threshold,
        kl_convergence_threshold=args.kl_convergence_threshold,
    )
    # MPI workers return None; the main process reports the summary.
    print_bobe_summary(results)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run BOBE directly from a marginalized Cobaya YAML."
    )
    return add_common_bobe_args(parser)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    output_base = default_output_base(args.yaml, args.output_dir)
    resume_root = default_bobe_root(
        args.yaml,
        output_base,
        seed=args.seed,
        clf=args.clf,
        name=args.name,
    )
    output_dir = resume_root.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_xla_host_devices()
    info = load_cobaya_info(args.yaml, output_dir, resume=args.resume)
    return run_bobe_analysis(
        yaml_path=args.yaml,
        info=info,
        run_name=resume_root.name,
        output_dir=output_dir,
        args=args,
    )


if __name__ == "__main__":
    raise SystemExit(main())
