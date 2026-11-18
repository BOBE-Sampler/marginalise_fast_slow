"""Run BOBE with a nuisance-marginalised SPT Cobaya YAML input."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

from _resume_guard import converged_summary_path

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
        help=f"BOBE output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="run name (default: YAML filename without its extension)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume the matching checkpoint in the output directory",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-cobaya-init", type=int, default=4)
    parser.add_argument("--n-sobol-init", type=int, default=8)
    parser.add_argument("--min-evals", type=int, default=50)
    parser.add_argument("--max-evals", type=int, default=500)
    return parser


def _positive(parser: argparse.ArgumentParser, name: str, value: int) -> None:
    if value < 1:
        parser.error(f"{name} must be positive")


def _non_negative(
    parser: argparse.ArgumentParser, name: str, value: int
) -> None:
    if value < 0:
        parser.error(f"{name} must be non-negative")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _non_negative(parser, "--n-cobaya-init", args.n_cobaya_init)
    _non_negative(parser, "--n-sobol-init", args.n_sobol_init)
    if args.n_cobaya_init + args.n_sobol_init == 0:
        parser.error("at least one initial point source must be enabled")
    _positive(parser, "--min-evals", args.min_evals)
    _positive(parser, "--max-evals", args.max_evals)
    if args.min_evals > args.max_evals:
        parser.error("--min-evals cannot exceed --max-evals")

    run_name = args.name or args.yaml.stem
    output_dir = args.output_dir.expanduser().resolve()
    resume_root = output_dir / run_name

    if args.resume:
        summary_path = converged_summary_path(resume_root)
        if summary_path is not None:
            print(f"Already converged according to {summary_path}")
            print("Skipping BOBE initialization and BO loop.")
            return 0

    # Configure host devices before importing BOBE (and therefore JAX).
    os.environ.setdefault(
        "XLA_FLAGS",
        f"--xla_force_host_platform_device_count={os.cpu_count() or 1}",
    )
    from BOBE import BOBE

    print(f"Cobaya input: {args.yaml}")
    print(f"BOBE output: {resume_root}")
    print(f"Resume: {args.resume}")

    bobe = BOBE(
        loglikelihood=str(args.yaml),
        likelihood_name=run_name,
        confidence_for_unbounded=0.9999995,
        resume=args.resume,
        resume_file=str(resume_root),
        save_dir=str(output_dir),
        save=True,
        verbosity="INFO",
        n_cobaya_init=args.n_cobaya_init,
        n_sobol_init=args.n_sobol_init,
        optimizer="scipy",
        gp_kwargs={
            "lengthscale_prior": None,
            "lengthscale_bounds": [1.0e-2, 4.0],
            "noise": 1.0e-4,
        },
        use_clf=True,
        clf_type="svm",
        seed=args.seed,
    )
    results = bobe.run(
        acq="wipstd",
        min_evals=args.min_evals,
        max_evals=args.max_evals,
        max_gp_size=1_000,
        convergence_n_iters=2,
        fit_n_points=10,
        batch_size=5,
        ns_n_points=10,
        num_hmc_warmup=1_024,
        num_hmc_samples=4_096,
        mc_points_size=512,
        num_chains=4,
        logz_threshold=1/3,
        do_final_ns=False,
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
