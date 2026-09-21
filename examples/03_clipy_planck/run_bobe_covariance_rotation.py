"""Run an extended Clipy model with a chain-informed GP rotation.

The rotation is estimated from the weighted slow-parameter chain produced by
``Clipy_Planck_LCDM_marginalized``.  It initializes the six shared LCDM
coordinates; optional posterior updates then learn the full extended-model
covariance.  A supplied full-model chain can instead initialize every sampled
coordinate.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from _resume_guard import converged_summary_path


HERE = Path(__file__).resolve().parent
DEFAULT_LCDM_ROOT = HERE / "results" / "Clipy_Planck_LCDM_marginalized"
DEFAULT_OUTPUT_DIR = HERE / "results" / "adaptive_kernel_rotation"
DEFAULT_NO_INITIAL_OUTPUT_DIR = (
    HERE / "results" / "adaptive_kernel_rotation_no_initial_covariance"
)

LCDM_PARAMETERS = (
    "ombh2",
    "omch2",
    "theta_MC_100",
    "tau",
    "ns",
    "logA",
)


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


def read_paramnames(path: Path) -> list[str]:
    """Read parameter names in the column order of a GetDist chain."""

    if not path.is_file():
        raise FileNotFoundError(f"Parameter-name file not found: {path}")

    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            names.append(stripped.split()[0].removesuffix("*"))
    if not names:
        raise ValueError(f"No parameter names found in {path}")
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate parameter names found in {path}")
    return names


def load_chain_covariance(
    chain_root: Path,
    parameters: Sequence[str],
) -> tuple[np.ndarray, float, int]:
    """Compute a weighted population covariance from a GetDist chain.

    GetDist text chains store the sample weight and negative log likelihood in
    their first two columns.  The remaining columns follow the companion
    ``.paramnames`` file.  The returned matrix is explicitly reordered to
    ``parameters`` so it can be paired safely with BOBE's ``rotation_dims``.
    """

    chain_root = chain_root.expanduser().resolve()
    chain_path = chain_root.with_suffix(".txt")
    names_path = chain_root.with_suffix(".paramnames")
    if not chain_path.is_file():
        raise FileNotFoundError(f"Covariance source chain not found: {chain_path}")

    names = read_paramnames(names_path)
    missing = [name for name in parameters if name not in names]
    if missing:
        raise ValueError(
            "Covariance source chain is missing rotation parameters: "
            + ", ".join(missing)
        )

    chain = np.loadtxt(chain_path, ndmin=2)
    expected_columns = len(names) + 2
    if chain.shape[1] != expected_columns:
        raise ValueError(
            f"{chain_path} has {chain.shape[1]} columns; expected "
            f"{expected_columns} from {names_path}"
        )

    weights = chain[:, 0]
    values = chain[:, 2:]
    columns = np.asarray([names.index(name) for name in parameters])
    values = values[:, columns]

    valid = (
        np.isfinite(weights)
        & (weights > 0.0)
        & np.all(np.isfinite(values), axis=1)
    )
    weights = weights[valid]
    values = values[valid]
    if len(weights) < 2:
        raise ValueError(f"Fewer than two valid weighted samples in {chain_path}")

    # Scaling before normalisation protects against very small nested-sampling
    # weights without changing the resulting covariance.
    weights = weights / np.max(weights)
    weights = weights / np.sum(weights)
    mean = np.sum(weights[:, None] * values, axis=0)
    centred = values - mean
    covariance = (centred * weights[:, None]).T @ centred
    covariance = 0.5 * (covariance + covariance.T)

    eigenvalues = np.linalg.eigvalsh(covariance)
    if not np.all(np.isfinite(covariance)) or eigenvalues[0] <= 0.0:
        raise ValueError(
            "LCDM covariance is not finite and positive definite; "
            f"smallest eigenvalue is {eigenvalues[0]:.6e}"
        )

    effective_samples = float(1.0 / np.sum(weights**2))
    return covariance, effective_samples, len(weights)


def sampled_parameters(yaml_path: Path) -> list[str]:
    """Read sampled parameter order from a Cobaya YAML file."""

    import yaml

    with yaml_path.open("r", encoding="utf-8") as stream:
        info = yaml.safe_load(stream)
    return [
        name
        for name, definition in info["params"].items()
        if isinstance(definition, dict) and "prior" in definition
    ]


def rotation_dimensions(yaml_path: Path) -> list[int]:
    """Locate the six shared LCDM parameters in an extended model."""

    names = sampled_parameters(yaml_path)
    missing = [name for name in LCDM_PARAMETERS if name not in names]
    if missing:
        raise ValueError(
            f"{yaml_path} is missing shared LCDM parameters: "
            + ", ".join(missing)
        )
    return [names.index(name) for name in LCDM_PARAMETERS]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run an extended Clipy model with the GP kernel rotated by the "
            "weighted Clipy LCDM covariance."
        )
    )
    parser.add_argument(
        "yaml",
        type=resolve_yaml,
        help="Cobaya YAML path (absolute, cwd-relative, or example-relative)",
    )
    parser.add_argument(
        "--lcdm-root",
        type=Path,
        default=DEFAULT_LCDM_ROOT,
        help=(
            "GetDist root of the weighted Clipy LCDM chain "
            f"(default: {DEFAULT_LCDM_ROOT})"
        ),
    )
    parser.add_argument(
        "--full-covariance-root",
        type=Path,
        default=None,
        help=(
            "GetDist root whose weighted chain supplies the initial covariance "
            "for every sampled YAML parameter; takes precedence over --lcdm-root"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "BOBE output directory (default: results/adaptive_kernel_rotation, "
            "or results/adaptive_kernel_rotation_no_initial_covariance with "
            "--no-initial-covariance)"
        ),
    )
    parser.add_argument(
        "--no-initial-covariance",
        action="store_true",
        help=(
            "start with an identity kernel transform instead of the Clipy LCDM "
            "covariance; adaptive updates still learn all sampled dimensions"
        ),
    )
    parser.add_argument(
        "--name",
        default=None,
        help="run name (default: YAML filename without its extension)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume matching covariance-rotation checkpoints",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and report the covariance setup without starting BOBE",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-cobaya-init", type=int, default=4)
    parser.add_argument("--n-sobol-init", type=int, default=8)
    parser.add_argument("--min-evals", type=int, default=50)
    parser.add_argument("--max-evals", type=int, default=500)
    parser.add_argument("--rotation-acq-threshold", type=float, default=None)
    parser.add_argument("--rotation-update-step", type=int, default=2)
    parser.add_argument("--rotation-max-updates", type=int, default=5)
    parser.add_argument("--rotation-kl-threshold", type=float, default=0.1)
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.no_initial_covariance and args.full_covariance_root is not None:
        parser.error(
            "--no-initial-covariance and --full-covariance-root are mutually exclusive"
        )
    if args.n_cobaya_init < 0 or args.n_sobol_init < 0:
        parser.error("initial point counts must be non-negative")
    if args.n_cobaya_init + args.n_sobol_init == 0:
        parser.error("at least one initial point source must be enabled")
    if args.min_evals < 1 or args.max_evals < 1:
        parser.error("evaluation limits must be positive")
    if args.min_evals > args.max_evals:
        parser.error("--min-evals cannot exceed --max-evals")
    if args.rotation_update_step < 1:
        parser.error("--rotation-update-step must be positive")
    if args.rotation_max_updates < 0:
        parser.error("--rotation-max-updates must be non-negative")
    if args.rotation_kl_threshold < 0:
        parser.error("--rotation-kl-threshold must be non-negative")


def run_model(
    yaml_path: Path,
    run_name: str,
    covariance: np.ndarray | None,
    dimensions: list[int] | None,
    initial_parameters: Sequence[str] | None,
    update_dimensions: list[int],
    args: argparse.Namespace,
) -> None:
    """Run one statically or adaptively kernel-rotated BOBE analysis."""

    from BOBE import BOBE

    output_dir = args.output_dir.expanduser().resolve()
    resume_root = output_dir / run_name
    print(f"\nModel input: {yaml_path}")
    print(f"BOBE output: {resume_root}")
    if covariance is None:
        print("Initial kernel rotation: identity (no covariance matrix)")
    else:
        print(
            f"Initial rotation dimensions: {dimensions} "
            f"({', '.join(initial_parameters)})"
        )
    if args.rotation_max_updates == 0:
        print("Adaptive kernel rotation updates: disabled (static rotation)")
    else:
        print(f"Adaptive update dimensions: {update_dimensions}")
    print(f"Resume: {args.resume}")

    kernel_rotation = {
        "update_dims": update_dimensions,
        "update_step": args.rotation_update_step,
        "max_updates": args.rotation_max_updates,
        "kl_threshold": args.rotation_kl_threshold,
        **(
            {"acq_threshold": args.rotation_acq_threshold}
            if args.rotation_acq_threshold is not None else {}
        ),
    }
    if covariance is not None:
        kernel_rotation.update(
            {
                "initial_covariance": covariance,
                "initial_dims": dimensions,
                # Chain covariances are in physical cosmological units.
                "covariance_space": "physical",
            }
        )

    bobe = BOBE(
        loglikelihood=str(yaml_path),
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
            "kernel_rotation": kernel_rotation,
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
        logz_threshold=1 / 3,
        do_final_ns=False,
    )

    if results is None:
        return
    logz = results.get("logz", {})
    if "mean" in logz:
        print(f"Final logZ: {float(logz['mean']):.6f}")
    samples = results.get("samples", {})
    if "x" in samples:
        print(f"Posterior samples: {len(samples['x'])}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)

    os.environ.setdefault(
        "XLA_FLAGS",
        f"--xla_force_host_platform_device_count={os.cpu_count() or 1}",
    )

    if args.output_dir is None:
        args.output_dir = (
            DEFAULT_NO_INITIAL_OUTPUT_DIR
            if args.no_initial_covariance
            else DEFAULT_OUTPUT_DIR
        )

    run_name = args.name or args.yaml.stem
    resume_root = args.output_dir.expanduser().resolve() / run_name
    if args.resume:
        summary_path = converged_summary_path(resume_root)
        if summary_path is not None:
            print(f"Already converged according to {summary_path}")
            print("Skipping BOBE initialization and BO loop.")
            return 0

    parameter_names = sampled_parameters(args.yaml)
    update_dimensions = list(range(len(parameter_names)))
    shared_dimensions = rotation_dimensions(args.yaml)
    n_extensions = len(parameter_names) - len(shared_dimensions)
    if n_extensions < 1:
        parser.error(
            "the covariance-rotation runner requires an extended model with "
            "at least one non-LCDM sampled parameter"
        )

    if args.no_initial_covariance:
        covariance = None
        dimensions = None
        initial_parameters = None
        print("LCDM covariance: disabled; starting from the identity kernel transform")
    elif args.full_covariance_root is not None:
        covariance, effective_samples, sample_count = load_chain_covariance(
            args.full_covariance_root, parameter_names
        )
        dimensions = update_dimensions.copy()
        initial_parameters = parameter_names
        print(
            "Full-model covariance chain root: "
            f"{args.full_covariance_root.expanduser().resolve()}"
        )
        print(
            f"Full-model covariance: {covariance.shape[0]}x{covariance.shape[1]} "
            f"from {sample_count} weighted samples (ESS {effective_samples:.1f})"
        )
    else:
        covariance, effective_samples, sample_count = load_chain_covariance(
            args.lcdm_root, LCDM_PARAMETERS
        )
        dimensions = shared_dimensions
        initial_parameters = LCDM_PARAMETERS
        print(f"LCDM chain root: {args.lcdm_root.expanduser().resolve()}")
        print(
            f"LCDM covariance: {covariance.shape[0]}x{covariance.shape[1]} "
            f"from {sample_count} weighted samples (ESS {effective_samples:.1f})"
        )

    if args.rotation_max_updates == 0:
        if covariance is None:
            print(
                f"{args.yaml.name}: use the identity kernel transform; "
                "adaptive updates disabled"
            )
        else:
            print(
                f"{args.yaml.name}: initialize dimensions {dimensions}; "
                "adaptive updates disabled"
            )
    elif covariance is None:
        print(
            f"{args.yaml.name}: start unrotated; learn all "
            f"{len(update_dimensions)} dimensions at the first accepted update"
        )
    else:
        print(
            f"{args.yaml.name}: initialize dimensions {dimensions}; "
            f"learn all {len(update_dimensions)} dimensions, including "
            f"{n_extensions} extension dimensions"
        )

    if args.dry_run:
        print(f"Run name: {run_name}")
        print(f"BOBE output: {resume_root}")
        return 0

    run_model(
        args.yaml,
        run_name,
        covariance,
        dimensions,
        initial_parameters,
        update_dimensions,
        args,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
