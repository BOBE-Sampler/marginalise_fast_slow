"""Run one BOBE kernel-rotation experiment for an extended SPT CMB-SPA model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE / "results"
DEFAULT_LCDM_YAML = HERE / "SPT_D1_TnE_MUSE_PACT_BAODR2_marginalized.yaml"
DEFAULT_CLF = "svm"
METHODS = ("no_rotation", "static_lcdm", "adaptive_no_initial", "adaptive_lcdm")


def resolve_yaml(value: str) -> Path:
    """Resolve an input YAML relative to the current or example directory."""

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
        description="Run one BOBE kernel-rotation configuration from a Cobaya YAML."
    )
    parser.add_argument(
        "yaml",
        type=resolve_yaml,
        help="extended-model Cobaya YAML path (absolute, cwd-, or example-relative)",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="adaptive_lcdm",
        help="kernel rotation method (default: adaptive_lcdm)",
    )
    parser.add_argument(
        "--lcdm-yaml",
        type=resolve_yaml,
        default=DEFAULT_LCDM_YAML,
        help=f"base LCDM YAML defining base parameters (default: {DEFAULT_LCDM_YAML.name})",
    )
    parser.add_argument(
        "--lcdm-root",
        type=Path,
        default=None,
        help=(
            "explicit BOBE LCDM chain root supplying initial covariance "
            "(default: auto-resolved from --output-dir, --lcdm-yaml, --lcdm-seed, --lcdm-clf)"
        ),
    )
    parser.add_argument(
        "--lcdm-seed",
        type=int,
        default=42,
        help="seed of the baseline LCDM run used for initial covariance (default: 42)",
    )
    parser.add_argument(
        "--lcdm-clf",
        choices=["ellipsoid", "svm"],
        default=None,
        help="classifier of the baseline LCDM run (default: same as --clf)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "base BOBE output directory; results are written to "
            "<output-dir>/<yaml-stem>_rotation/<method>/seed_<seed>/clf_<clf>/ "
            f"(default: {DEFAULT_OUTPUT_DIR})"
        ),
    )
    parser.add_argument(
        "--name",
        default=None,
        help=(
            "base run name before appending _<method>_seed_<seed>_clf_<clf> "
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
        default=DEFAULT_CLF,
        help=f"classifier type to use (default: {DEFAULT_CLF})",
    )
    parser.add_argument("--n-cobaya-init", type=int, default=8)
    parser.add_argument("--n-sobol-init", type=int, default=16)
    parser.add_argument("--min-evals", type=int, default=50)
    parser.add_argument("--max-evals", type=int, default=750)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--logz-threshold", type=float, default=0.5)
    parser.add_argument("--kl-convergence-threshold", type=float, default=0.05)
    parser.add_argument("--rotation-update-step", type=int, default=2)
    parser.add_argument("--rotation-max-updates", type=int, default=10)
    parser.add_argument("--rotation-kl-threshold", type=float, default=0.1)
    parser.add_argument("--rotation-acq-threshold", type=float, default=None)
    return parser


def sampled_parameters(info: dict) -> list[str]:
    """Return sampled parameter names in YAML order (those with a prior)."""

    return [
        name
        for name, spec in (info.get("params") or {}).items()
        if isinstance(spec, dict) and "prior" in spec
    ]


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


def default_lcdm_root(
    output_base: Path, lcdm_yaml: Path, lcdm_seed: int, lcdm_clf: str
) -> Path:
    stem = lcdm_yaml.stem
    return (
        output_base
        / stem
        / f"seed_{lcdm_seed}"
        / f"clf_{lcdm_clf}"
        / f"{stem}_seed_{lcdm_seed}_clf_{lcdm_clf}"
    )


def load_covariance(root: Path, parameters: list[str]) -> np.ndarray:
    """Weighted population covariance of `parameters` from a BOBE posterior export."""

    root = root.expanduser().resolve()
    chain_path, names_path = Path(f"{root}.txt"), Path(f"{root}.paramnames")
    if not (chain_path.is_file() and names_path.is_file()):
        raise FileNotFoundError(
            f"LCDM result not found at {root}.txt/.paramnames. "
            "Run run_bobe.py on the LCDM YAML first or pass --lcdm-root."
        )
    names = [
        line.split()[0].removesuffix("*")
        for line in names_path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    missing = [p for p in parameters if p not in names]
    if missing:
        raise ValueError(f"LCDM chain {root} missing parameters: {missing}")

    chain = np.loadtxt(chain_path, ndmin=2)
    if chain.shape[1] != len(names) + 2:
        raise ValueError(f"LCDM chain columns do not match {names_path}")
    values = chain[:, [2 + names.index(p) for p in parameters]]
    weights = chain[:, 0]
    valid = (weights > 0) & np.isfinite(weights) & np.all(np.isfinite(values), axis=1)
    values, weights = values[valid], weights[valid]
    if len(weights) < 2:
        raise ValueError(f"LCDM chain {root} needs at least two valid samples")

    weights = weights / weights.max()
    weights /= weights.sum()
    delta = values - np.sum(weights[:, None] * values, axis=0)
    cov = (delta * weights[:, None]).T @ delta
    cov = 0.5 * (cov + cov.T)
    if not np.isfinite(cov).all() or np.linalg.eigvalsh(cov)[0] <= 0:
        raise ValueError(f"LCDM covariance from {root} is not positive definite")
    return cov


def build_input_transform(
    args: argparse.Namespace,
    names: list[str],
    output_base: Path,
):
    """Build the PrincipalAxesTransform (or None) for the selected rotation method."""

    if args.method == "no_rotation":
        return None, None

    from BOBE import PrincipalAxesTransform

    kwargs: dict = {}
    lcdm_root: Path | None = None
    if args.method in {"static_lcdm", "adaptive_lcdm"}:
        from cobaya.yaml import yaml_load_file

        lcdm_info = yaml_load_file(str(args.lcdm_yaml))
        base = sampled_parameters(lcdm_info)
        missing = [p for p in base if p not in names]
        if missing:
            raise ValueError(
                f"Extended YAML does not sample base LCDM parameters: {missing}"
            )
        lcdm_clf = args.lcdm_clf or args.clf
        lcdm_root = (
            args.lcdm_root.expanduser().resolve()
            if args.lcdm_root is not None
            else default_lcdm_root(output_base, args.lcdm_yaml, args.lcdm_seed, lcdm_clf)
        )
        kwargs["covariance"] = load_covariance(lcdm_root, base)
        kwargs["initial_dims"] = [names.index(p) for p in base]

    if args.method in {"adaptive_no_initial", "adaptive_lcdm"}:
        kwargs.update(
            update_step=args.rotation_update_step,
            max_updates=args.rotation_max_updates,
            kl_threshold=args.rotation_kl_threshold,
        )
        if args.rotation_acq_threshold is not None:
            kwargs["acq_threshold"] = args.rotation_acq_threshold

    return PrincipalAxesTransform(**kwargs), lcdm_root


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    yaml_stem = args.yaml.stem
    base_name = args.name or yaml_stem
    suffix = f"_{args.method}_seed_{args.seed}_clf_{args.clf}"
    run_name = base_name if base_name.endswith(suffix) else f"{base_name}{suffix}"
    output_base = args.output_dir.expanduser().resolve()
    output_dir = (
        output_base
        / f"{yaml_stem}_rotation"
        / args.method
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
    names = sampled_parameters(info)
    ndim = len(names)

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

    input_transform, lcdm_root = build_input_transform(args, names, output_base)
    nsigma = 10
    threshold = float(get_threshold_for_nsigma(nsigma, ndim))

    print(f"Cobaya input: {args.yaml}")
    print(f"BOBE output: {resume_root}")
    print(f"Method: {args.method}")
    print(f"Seed: {args.seed}")
    print(f"Classifier: {args.clf}")
    if lcdm_root is not None:
        print(f"LCDM covariance source: {lcdm_root}")
    print(f"Resume: {args.resume}")
    print(f"Classifier/GP threshold ({nsigma} sigma, d={ndim}): {threshold:.3f}")

    kernel = RBFKernel(input_transform=input_transform)
    gp = ClassifierGP(
        kernel=kernel,
        classifier=(
            EllipsoidClassifier() if args.clf == "ellipsoid" else SVMClassifier()
        ),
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
        max_gp_size=args.max_evals,
        convergence_n_iters=2,
        fit_n_points=args.batch_size,
        batch_size=args.batch_size,
        ns_n_points=args.batch_size,
        mc_points_size=512,
        logz_threshold=args.logz_threshold,
        kl_convergence_threshold=args.kl_convergence_threshold,
    )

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
