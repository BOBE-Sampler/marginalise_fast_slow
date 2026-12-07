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
    parser.add_argument("--n-cobaya-init", type=int, default=8)
    parser.add_argument("--n-sobol-init", type=int, default=16)
    parser.add_argument("--min-evals", type=int, default=50)
    parser.add_argument("--max-evals", type=int, default=500)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    run_name = args.name or args.yaml.stem
    run_name+= f"_{args.seed}"
    output_dir = args.output_dir.expanduser().resolve()
    resume_root = output_dir / run_name

    # Configure host devices before importing BOBE (and therefore JAX).
    os.environ.setdefault(
        "XLA_FLAGS",
        f"--xla_force_host_platform_device_count={os.cpu_count() or 1}",
    )
    from BOBE import (
        BOBE,
        ClassifierGP,
        DynestySampler,
        NUTSSampler,
        RBFKernel,
        SVMClassifier,
    )

    print(f"Cobaya input: {args.yaml}")
    print(f"BOBE output: {resume_root}")
    print(f"Resume: {args.resume}")

    kernel = RBFKernel()
    gp = ClassifierGP(
        kernel=kernel,
        classifier=SVMClassifier(),
    )
    nested_sampler = DynestySampler()
    mcmc_sampler = NUTSSampler(
        warmup_steps=1_024,
        num_samples=4_096,
        num_chains=6,
    )
    bobe = BOBE(
        loglikelihood=str(args.yaml),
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
