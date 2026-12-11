"""Run one BOBE kernel-rotation experiment for an extended Cobaya model."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

try:
    from . import run_bobe
except ImportError:
    import run_bobe

METHODS = (
    "no_rotation",
    "static_lcdm",
    "adaptive_no_initial",
    "adaptive_lcdm",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one BOBE kernel-rotation configuration from a Cobaya YAML."
        )
    )
    run_bobe.add_common_bobe_args(
        parser,
        default_max_evals=750,
        output_layout_hint=(
            "<output-dir>/<yaml-stem>_rotation/<method>/"
            "seed_<seed>/clf_<clf>/"
        ),
        name_suffix_hint="_<method>_seed_<seed>_clf_<clf>",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="adaptive_lcdm",
        help="kernel rotation method (default: adaptive_lcdm)",
    )
    parser.add_argument(
        "--lcdm-yaml",
        default=None,
        help=(
            "base LCDM YAML defining base parameters (required for "
            "static_lcdm and adaptive_lcdm; resolved against cwd, "
            "the extended YAML directory, or examples/)"
        ),
    )
    parser.add_argument(
        "--lcdm-root",
        type=Path,
        default=None,
        help=(
            "explicit BOBE LCDM chain root supplying initial covariance "
            "(default: auto-resolved from --output-dir, --lcdm-yaml, "
            "--lcdm-seed, --lcdm-clf)"
        ),
    )
    parser.add_argument(
        "--lcdm-seed",
        type=int,
        default=42,
        help=(
            "seed of the baseline LCDM run used for initial covariance "
            "(default: 42)"
        ),
    )
    parser.add_argument(
        "--lcdm-clf",
        choices=["ellipsoid", "svm"],
        default=None,
        help="classifier of the baseline LCDM run (default: same as --clf)",
    )
    parser.add_argument("--rotation-update-step", type=int, default=2)
    parser.add_argument("--rotation-max-updates", type=int, default=10)
    parser.add_argument("--rotation-kl-threshold", type=float, default=0.1)
    parser.add_argument("--rotation-acq-threshold", type=float, default=None)
    return parser


def load_covariance(root: Path, parameters: list[str]) -> np.ndarray:
    """Weighted population covariance from a BOBE posterior export."""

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
    missing = [param for param in parameters if param not in names]
    if missing:
        raise ValueError(f"LCDM chain {root} missing parameters: {missing}")

    chain = np.loadtxt(chain_path, ndmin=2)
    if chain.shape[1] != len(names) + 2:
        raise ValueError(f"LCDM chain columns do not match {names_path}")
    values = chain[:, [2 + names.index(param) for param in parameters]]
    weights = chain[:, 0]
    valid = (
        (weights > 0)
        & np.isfinite(weights)
        & np.all(np.isfinite(values), axis=1)
    )
    values, weights = values[valid], weights[valid]
    if len(weights) < 2:
        raise ValueError(f"LCDM chain {root} needs at least two valid samples")

    weights = weights / weights.max()
    weights /= weights.sum()
    delta = values - np.sum(weights[:, None] * values, axis=0)
    cov = (delta * weights[:, None]).T @ delta
    cov = 0.5 * (cov + cov.T)
    if not np.isfinite(cov).all() or np.linalg.eigvalsh(cov)[0] <= 0:
        raise ValueError(
            f"LCDM covariance from {root} is not positive definite"
        )
    return cov


def build_input_transform(
    args: argparse.Namespace,
    names: list[str],
    output_base: Path,
    lcdm_yaml: Path | None,
):
    """Build the PrincipalAxesTransform (or None) for the chosen method."""

    if args.method == "no_rotation":
        return None, None

    from BOBE import PrincipalAxesTransform

    kwargs: dict = {}
    lcdm_root: Path | None = None
    if args.method in {"static_lcdm", "adaptive_lcdm"}:
        from cobaya.yaml import yaml_load_file

        if lcdm_yaml is None:
            raise ValueError(
                f"--lcdm-yaml is required for method {args.method!r}"
            )
        lcdm_info = yaml_load_file(str(lcdm_yaml))
        base = run_bobe.sampled_parameters(lcdm_info)
        missing = [param for param in base if param not in names]
        if missing:
            raise ValueError(
                "Extended YAML does not sample base LCDM parameters: "
                f"{missing}"
            )
        lcdm_clf = args.lcdm_clf or args.clf
        lcdm_root = (
            args.lcdm_root.expanduser().resolve()
            if args.lcdm_root is not None
            else run_bobe.default_bobe_root(
                lcdm_yaml,
                output_base,
                seed=args.lcdm_seed,
                clf=lcdm_clf,
            )
        )
        kwargs["covariance"] = load_covariance(lcdm_root, base)
        kwargs["initial_dims"] = [names.index(param) for param in base]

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

    lcdm_yaml: Path | None = None
    if args.lcdm_yaml is not None:
        try:
            lcdm_yaml = run_bobe.resolve_yaml(
                args.lcdm_yaml,
                search_dirs=(args.yaml.parent,),
            )
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))
    elif args.method in {"static_lcdm", "adaptive_lcdm"}:
        parser.error(f"--lcdm-yaml is required for --method {args.method}")

    yaml_stem = args.yaml.stem
    base_name = args.name or yaml_stem
    suffix = f"_{args.method}_seed_{args.seed}_clf_{args.clf}"
    run_name = (
        base_name if base_name.endswith(suffix) else f"{base_name}{suffix}"
    )
    output_base = run_bobe.default_output_base(args.yaml, args.output_dir)
    output_dir = (
        output_base
        / f"{yaml_stem}_rotation"
        / args.method
        / f"seed_{args.seed}"
        / f"clf_{args.clf}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    run_bobe.configure_xla_host_devices()
    info = run_bobe.load_cobaya_info(args.yaml, output_dir, resume=args.resume)
    names = run_bobe.sampled_parameters(info)
    input_transform, lcdm_root = build_input_transform(
        args, names, output_base, lcdm_yaml
    )

    extra_summary: list[tuple[str, object]] = [("Method", args.method)]
    if lcdm_root is not None:
        extra_summary.append(("LCDM covariance source", lcdm_root))

    return run_bobe.run_bobe_analysis(
        yaml_path=args.yaml,
        info=info,
        run_name=run_name,
        output_dir=output_dir,
        args=args,
        input_transform=input_transform,
        max_gp_size=args.max_evals,
        extra_summary=extra_summary,
    )


if __name__ == "__main__":
    raise SystemExit(main())
