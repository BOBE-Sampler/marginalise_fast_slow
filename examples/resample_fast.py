"""Recover and save fast nuisance parameters for a slow-only BOBE chain."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

from getdist import MCSamples, loadMCSamples
import numpy as np

from marg_fast_slow import BoundedLaplaceISIntegrator, resample_joint_posterior
from marg_fast_slow.cobaya_likelihoods import (
    CobayaMarginalizedModel,
    MarginalizedCobayaLikelihood,
)
from marg_fast_slow.cobaya_likelihoods.base import resolve_integrator

try:
    from . import run_bobe
except ImportError:
    import run_bobe


def resolve_bobe_root(
    value: str | Path,
    *,
    search_dirs: Sequence[Path] = (),
) -> Path:
    """Resolve a GetDist chain root against cwd or ``search_dirs``."""

    supplied = Path(value).expanduser()
    if supplied.is_absolute():
        candidates: tuple[Path, ...] = (supplied,)
    else:
        candidates = (
            supplied,
            *(Path(directory) / supplied for directory in search_dirs),
            run_bobe.EXAMPLES_DIR / supplied,
        )
    for candidate in candidates:
        if candidate.is_file() and candidate.name.endswith(".txt"):
            return candidate.with_name(candidate.name[:-4]).resolve()
        if (
            Path(f"{candidate}.txt").is_file()
            or Path(f"{candidate}_1.txt").is_file()
            or (candidate.is_dir() and (candidate / "1.txt").is_file())
        ):
            return candidate.resolve()
    raise FileNotFoundError(f"BOBE GetDist chain not found for root: {value}")


def _build_model_and_integrator(
    yaml_path: Path,
    n_fast: int,
    seed: int,
    *,
    likelihood_name: str | None = None,
):
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(yaml_path))
    info.pop("sampler", None)
    info.pop("output", None)

    likelihood_specs = info.get("likelihood") or {}
    for name, raw_opts in list(likelihood_specs.items()):
        if isinstance(raw_opts, Mapping) and "diagnostics" in raw_opts:
            updated = dict(raw_opts)
            updated["diagnostics"] = False
            likelihood_specs[name] = updated

    model = get_model(info)
    marginalized = {
        name: like
        for name, like in model.likelihood.items()
        if isinstance(like, MarginalizedCobayaLikelihood)
    }
    if not marginalized:
        raise ValueError(
            f"{yaml_path} has no MarginalizedCobayaLikelihood component"
        )
    if likelihood_name is not None:
        if likelihood_name not in marginalized:
            available = ", ".join(sorted(marginalized))
            raise ValueError(
                f"likelihood {likelihood_name!r} not found among marginalized "
                f"components ({available})"
            )
        chosen_name = likelihood_name
    elif len(marginalized) == 1:
        chosen_name = next(iter(marginalized))
    else:
        available = ", ".join(sorted(marginalized))
        raise ValueError(
            f"{yaml_path} has multiple marginalized likelihoods "
            f"({available}); select one with --likelihood"
        )

    likelihood = marginalized[chosen_name]
    raw_likelihood_info = likelihood_specs.get(chosen_name)
    yaml_integrator = (
        raw_likelihood_info.get("integrator")
        if isinstance(raw_likelihood_info, Mapping)
        else None
    )
    if isinstance(likelihood._integrator, BoundedLaplaceISIntegrator):
        base_options = (
            dict(yaml_integrator.get("options") or {})
            if isinstance(yaml_integrator, Mapping)
            and str(yaml_integrator.get("method", "bounded_laplace_is"))
            .strip()
            .lower()
            == "bounded_laplace_is"
            else {}
        )
        base_options.update(
            {
                "n_residual_draws": n_fast,
                "seed": seed,
                "use_common_randoms": False,
            }
        )
        integrator = resolve_integrator(
            {"method": "bounded_laplace_is", "options": base_options},
            default=type(likelihood).integrator,
        )
    else:
        integrator = likelihood._integrator

    return CobayaMarginalizedModel(model, chosen_name), integrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "yaml",
        type=run_bobe.resolve_yaml,
        help="Cobaya YAML path (absolute, cwd-, or examples-relative)",
    )
    parser.add_argument(
        "bobe_root",
        nargs="?",
        type=Path,
        default=None,
        help=(
            "explicit input GetDist root for slow posterior samples "
            "(default: <results-dir>/<yaml-stem>/seed_<seed>/clf_<clf>/"
            "<name>_seed_<seed>_clf_<clf>)"
        ),
    )
    parser.add_argument(
        "--bobe-root",
        dest="bobe_root_flag",
        metavar="BOBE_ROOT",
        type=Path,
        default=None,
        help="explicit input GetDist root (alternative to positional arg)",
    )
    parser.add_argument(
        "--likelihood",
        default=None,
        help=(
            "marginalized Cobaya likelihood name when the YAML defines "
            "more than one"
        ),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=(
            "base BOBE results directory used with --seed and --clf "
            "(default: <yaml-dir>/results)"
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
        "--seed",
        type=int,
        default=42,
        help="BOBE run seed to load (default: 42)",
    )
    parser.add_argument(
        "--clf",
        choices=["ellipsoid", "svm"],
        default="ellipsoid",
        help="classifier type of the BOBE run to load (default: ellipsoid)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="output GetDist root (default: beside the BOBE chain)",
    )
    parser.add_argument("--n-slow", type=int, default=256)
    parser.add_argument("--n-fast", type=int, default=512)
    parser.add_argument(
        "--resample-seed",
        type=int,
        default=123,
        help="random seed for conditional nuisance resampling (default: 123)",
    )
    parser.add_argument("--min-ess", type=float, default=0.25)
    parser.add_argument("--warn-ess-fraction", type=float, default=0.01)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bobe_root is not None and args.bobe_root_flag is not None:
        parser.error(
            "specify the BOBE root either positionally or with --bobe-root, "
            "not both"
        )
    if args.n_slow < 1 or args.n_fast < 1:
        raise ValueError("--n-slow and --n-fast must be positive")
    if args.min_ess < 0.0:
        raise ValueError("--min-ess must be non-negative")
    if not 0.0 <= args.warn_ess_fraction <= 1.0:
        raise ValueError("--warn-ess-fraction must lie in [0, 1]")

    results_dir = run_bobe.default_output_base(args.yaml, args.results_dir)
    supplied_bobe_root = (
        args.bobe_root
        if args.bobe_root is not None
        else args.bobe_root_flag
    )
    bobe_root = resolve_bobe_root(
        supplied_bobe_root
        if supplied_bobe_root is not None
        else run_bobe.default_bobe_root(
            args.yaml,
            results_dir,
            seed=args.seed,
            clf=args.clf,
            name=args.name,
        ),
        search_dirs=(args.yaml.parent,),
    )
    print(f"Cobaya input: {args.yaml}")
    print(f"BOBE input: {bobe_root}")

    bobe_load_root = f"{bobe_root}/" if bobe_root.is_dir() else str(bobe_root)
    bobe = loadMCSamples(
        bobe_load_root, no_cache=True, settings={"ignore_rows": 0}
    )
    fast_slow, conditional_integrator = _build_model_and_integrator(
        args.yaml,
        args.n_fast,
        args.resample_seed,
        likelihood_name=args.likelihood,
    )
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root is not None
        else bobe_root.parent
        / f"{bobe_root.name}_joint_resampled_{conditional_integrator.method}"
    )
    print(f"Output root: {output_root}")

    bobe_names = bobe.getParamNames().list()
    missing = [
        name for name in fast_slow.slow_names if name not in bobe_names
    ]
    if missing:
        raise KeyError(f"BOBE chain is missing slow parameters: {missing}")
    slow_columns = [bobe_names.index(name) for name in fast_slow.slow_names]
    slow_samples = np.asarray(bobe.samples[:, slow_columns], dtype=float)
    slow_weights = np.asarray(bobe.weights, dtype=float)

    recovered = resample_joint_posterior(
        fast_slow,
        slow_samples,
        slow_weights,
        conditional_integrator,
        n_slow=args.n_slow,
        seed=args.resample_seed,
        min_ess=args.min_ess,
        warn_ess_fraction=args.warn_ess_fraction,
    )
    unweighted_joint = recovered.resample_unweighted(
        args.n_slow, seed=args.resample_seed + 2
    )

    names = fast_slow.slow_names + fast_slow.fast_names
    labels = fast_slow.slow_labels + fast_slow.fast_labels
    bounds = np.vstack((fast_slow.slow_bounds, fast_slow.fast_bounds))
    ranges = {
        name: tuple(map(float, bound))
        for name, bound in zip(names, bounds, strict=True)
    }
    posterior = MCSamples(
        samples=np.asarray(unweighted_joint),
        names=list(names),
        labels=list(labels),
        ranges=ranges,
        label="BOBE recovered",
        sampler="uncorrelated",
    )
    posterior.saveAsText(str(output_root), make_dirs=True)

    ess = np.asarray(recovered.diagnostics["conditional_ess"])
    n_unique = recovered.diagnostics["n_unique_slow"]
    n_failed = recovered.diagnostics["n_failed_slow"]
    print(
        f"saved {len(unweighted_joint)} unweighted joint draws "
        f"(systematically resampled from {len(recovered.weights)} weighted "
        f"candidates across {n_unique} unique slow points) to "
        f"{output_root}.txt"
    )
    print(
        f"conditional ESS: min={np.min(ess):.2f}, "
        f"median={np.median(ess):.2f}; failures={n_failed}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
