"""Run an SPT model with an adaptive LCDM-informed GP-kernel rotation.

The initial rotation is read from the released SPT LCDM ``CLASS.covmat``.
Posterior updates then learn the full selected model, including extensions such
as ``YHe`` and ``Neff``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from _resume_guard import converged_summary_path


HERE = Path(__file__).resolve().parent
DEFAULT_LCDM_COVMAT = (
    HERE / "chains" / "LCDM" / "S1920lite_MPP_No_OLE" / "CLASS.covmat"
)
DEFAULT_OUTPUT_DIR = HERE / "results" / "adaptive_kernel_rotation"
DEFAULT_NO_INITIAL_OUTPUT_DIR = (
    HERE / "results" / "adaptive_kernel_rotation_no_initial_covariance"
)

# Target-YAML names mapped to the corresponding SPT covmat column names.
LCDM_PARAMETER_MAP = {
    "omegabh2": "omega_b",
    "omegach2": "omega_cdm",
    "theta_s_100": "theta_s_1e2",
    "logA": "logA",
    "ns": "n_s",
    "tau": "tau_reio",
}

FULL_MODEL_PARAMETER_MAP = {
    **LCDM_PARAMETER_MAP,
    "YHe": "YHe",
    # The target YAML samples Neff and passes N_ur=Neff-1 to CLASS.  A
    # constant coordinate shift leaves its covariance unchanged.
    "Neff": "N_ur",
}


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


def load_covariance(
    covmat_path: Path,
    parameter_map: dict[str, str],
) -> np.ndarray:
    """Load and reorder an SPT Cobaya covariance for target YAML names."""

    covmat_path = covmat_path.expanduser().resolve()
    if not covmat_path.is_file():
        raise FileNotFoundError(f"SPT covariance not found: {covmat_path}")

    with covmat_path.open("r", encoding="utf-8") as stream:
        header = stream.readline().strip()
    if not header.startswith("#"):
        raise ValueError(f"Covariance header is missing parameter names: {covmat_path}")

    covmat_names = header.removeprefix("#").split()
    if not covmat_names or len(covmat_names) != len(set(covmat_names)):
        raise ValueError(f"Invalid covariance parameter header: {covmat_path}")

    covariance = np.loadtxt(covmat_path, comments="#", ndmin=2)
    expected_shape = (len(covmat_names), len(covmat_names))
    if covariance.shape != expected_shape:
        raise ValueError(
            f"{covmat_path} has shape {covariance.shape}; expected {expected_shape}"
        )

    missing = [name for name in parameter_map.values() if name not in covmat_names]
    if missing:
        raise ValueError(
            "SPT covariance is missing parameters: " + ", ".join(missing)
        )

    columns = [
        covmat_names.index(covmat_name)
        for covmat_name in parameter_map.values()
    ]
    covariance = covariance[np.ix_(columns, columns)]
    covariance = 0.5 * (covariance + covariance.T)

    eigenvalues = np.linalg.eigvalsh(covariance)
    if not np.all(np.isfinite(covariance)) or eigenvalues[0] <= 0.0:
        raise ValueError(
            "SPT covariance is not finite and positive definite; "
            f"smallest eigenvalue is {eigenvalues[0]:.6e}"
        )
    return covariance


def load_lcdm_covariance(covmat_path: Path) -> np.ndarray:
    """Load the six-dimensional released SPT LCDM covariance."""

    return load_covariance(covmat_path, LCDM_PARAMETER_MAP)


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
    """Locate the six shared LCDM parameters in the selected SPT model."""

    names = sampled_parameters(yaml_path)
    missing = [name for name in LCDM_PARAMETER_MAP if name not in names]
    if missing:
        raise ValueError(
            f"{yaml_path} is missing shared LCDM parameters: "
            + ", ".join(missing)
        )
    return [names.index(name) for name in LCDM_PARAMETER_MAP]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run an SPT model with its GP kernel rotated by the released "
            "SPT LCDM covariance."
        )
    )
    parser.add_argument(
        "yaml",
        type=resolve_yaml,
        help="Cobaya YAML path (absolute, cwd-relative, or example-relative)",
    )
    parser.add_argument(
        "--lcdm-covmat",
        type=Path,
        default=DEFAULT_LCDM_COVMAT,
        help=f"SPT LCDM Cobaya covariance (default: {DEFAULT_LCDM_COVMAT})",
    )
    parser.add_argument(
        "--full-covariance-covmat",
        type=Path,
        default=None,
        help=(
            "SPT covariance supplying every sampled YAML parameter; takes "
            "precedence over --lcdm-covmat"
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
        "--name",
        default=None,
        help="run name (default: YAML filename without its extension)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume the matching covariance-rotation checkpoint",
    )
    parser.add_argument(
        "--no-initial-covariance",
        action="store_true",
        help=(
            "start with an identity kernel transform instead of an SPT "
            "covariance; adaptive updates still learn all sampled dimensions"
        ),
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
    parser.add_argument("--max-evals", type=int, default=750)
    parser.add_argument("--rotation-acq-threshold", type=float, default=None)
    parser.add_argument("--rotation-update-step", type=int, default=2)
    parser.add_argument("--rotation-max-updates", type=int, default=10)
    parser.add_argument("--rotation-kl-threshold", type=float, default=0.1)
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.no_initial_covariance and args.full_covariance_covmat is not None:
        parser.error(
            "--no-initial-covariance and --full-covariance-covmat are "
            "mutually exclusive"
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
    """Run one covariance-rotated SPT BOBE analysis."""

    from BOBE import BOBE

    output_dir = args.output_dir.expanduser().resolve()
    resume_root = output_dir / run_name
    print(f"\nCobaya input: {yaml_path}")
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
                # SPT .covmat files use physical cosmological coordinates.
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

    os.environ.setdefault(
        "XLA_FLAGS",
        f"--xla_force_host_platform_device_count={os.cpu_count() or 1}",
    )

    names = sampled_parameters(args.yaml)
    update_dimensions = list(range(len(names)))

    if args.no_initial_covariance:
        covariance = None
        dimensions = None
        initial_parameters = None
        print("SPT covariance: disabled; starting from the identity kernel transform")
    elif args.full_covariance_covmat is not None:
        missing_mappings = [
            name for name in names if name not in FULL_MODEL_PARAMETER_MAP
        ]
        if missing_mappings:
            parser.error(
                "no SPT covariance-column mapping for sampled parameters: "
                + ", ".join(missing_mappings)
            )
        parameter_map = {
            name: FULL_MODEL_PARAMETER_MAP[name] for name in names
        }
        covariance = load_covariance(
            args.full_covariance_covmat,
            parameter_map,
        )
        dimensions = update_dimensions.copy()
        initial_parameters = names
        print(
            "SPT full-model covariance: "
            f"{args.full_covariance_covmat.expanduser().resolve()}"
        )
        print(
            f"Selected covariance: {covariance.shape[0]}x{covariance.shape[1]} "
            f"for {', '.join(names)}"
        )
    else:
        covariance = load_lcdm_covariance(args.lcdm_covmat)
        dimensions = rotation_dimensions(args.yaml)
        initial_parameters = list(LCDM_PARAMETER_MAP)
        extension_names = [
            name for index, name in enumerate(names) if index not in dimensions
        ]
        print(f"SPT LCDM covariance: {args.lcdm_covmat.expanduser().resolve()}")
        print(
            f"Selected covariance: {covariance.shape[0]}x{covariance.shape[1]} "
            f"for {', '.join(LCDM_PARAMETER_MAP)}"
        )
        if extension_names:
            print(
                "Learn extension dimensions on update: "
                + ", ".join(extension_names)
            )

    if covariance is None:
        print(f"{args.yaml.name}: start unrotated")
    else:
        print(f"{args.yaml.name}: initialize dimensions {dimensions}")
    if args.rotation_max_updates == 0:
        print("Adaptive updates disabled")
    else:
        print(
            f"Adaptive updates learn all {len(update_dimensions)} dimensions "
            f"every {args.rotation_update_step} eligible BO iterations"
        )

    if args.dry_run:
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
