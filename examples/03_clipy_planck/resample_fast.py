"""Recover and save Planck nuisance parameters for a slow-only BOBE chain."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Sequence
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from getdist import MCSamples, loadMCSamples
from tqdm.auto import tqdm  # noqa: E402

from marg_fast_slow import (  # noqa: E402
    IntegratorState,
    systematic_resample,
)
from marg_fast_slow.utils import (  # noqa: E402
    effective_sample_size,
    normalised_log_weights,
)

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = HERE / "results"
LIKELIHOOD_NAME = "marg_fast_slow.cobaya_likelihoods.ClipyPlanckMarginalized"

def resolve_yaml(value: str) -> Path:
    supplied = Path(value).expanduser()
    candidates = (
        (supplied,) if supplied.is_absolute() else (supplied, HERE / supplied)
    )
    for candidate in candidates:
        if candidate.is_file() and candidate.suffix.lower() in {
            ".yaml",
            ".yml",
        }:
            return candidate.resolve()
    raise argparse.ArgumentTypeError(f"Cobaya YAML file not found: {value}")


def resolve_bobe_root(value: str | Path) -> Path:
    supplied = Path(value).expanduser()
    candidates = (
        (supplied,) if supplied.is_absolute() else (supplied, HERE / supplied)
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


def _integrator_options(likelihood_info: Mapping) -> dict:
    from marg_fast_slow.cobaya_likelihoods import ClipyPlanckMarginalized

    default_options = deepcopy(ClipyPlanckMarginalized.integrator["options"])
    yaml_integrator = likelihood_info.get("integrator")
    if isinstance(yaml_integrator, Mapping):
        method = str(yaml_integrator.get("method", "")).strip().lower()
        if method == "bounded_laplace_is":
            return deepcopy(dict(yaml_integrator.get("options") or {}))
    return default_options


def _build_model(yaml_path: Path, n_fast: int, seed: int):
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(yaml_path))
    info.pop("sampler", None)
    info.pop("output", None)
    try:
        raw_likelihood_info = info["likelihood"][LIKELIHOOD_NAME]
    except KeyError as error:
        raise ValueError(
            f"{yaml_path} does not contain {LIKELIHOOD_NAME}"
        ) from error
    likelihood_info = dict(raw_likelihood_info or {})
    info["likelihood"][LIKELIHOOD_NAME] = likelihood_info
    likelihood_info["diagnostics"] = False

    options = _integrator_options(likelihood_info)
    options.update(
        {
            "n_residual_draws": n_fast,
            "seed": seed,
            "residual_seed": seed,
            "use_common_randoms": False,
        }
    )
    likelihood_info["integrator"] = {
        "method": "bounded_laplace_is",
        "options": options,
    }
    return get_model(info)


def _recover(
    model,
    likelihood,
    slow_samples,
    slow_weights,
    *,
    n_slow: int,
    seed: int,
    min_ess: float,
    warn_ess_fraction: float,
):
    log_slow_weights = jnp.where(
        slow_weights > 0.0, jnp.log(slow_weights), -jnp.inf
    )
    selected = np.asarray(
        systematic_resample(  # noqa: E501
            log_slow_weights, n_slow, jax.random.PRNGKey(seed)
        ),
        dtype=int,
    )
    source_counts = Counter(map(int, selected))
    random_key = jax.random.PRNGKey(seed + 1)
    joint_chunks = []
    weight_chunks = []
    ess_values = []
    failures = []

    for source_row, count in tqdm(
        source_counts.items(), desc="Recovering nuisance parameters"
    ):
        random_key, integration_key = jax.random.split(random_key)
        likelihood.set_next_integration_state(
            IntegratorState(random_key=integration_key)
        )
        slow = np.asarray(slow_samples[source_row], dtype=float)
        previous_result = likelihood.last_result
        try:
            loglikes = model.loglikes(
                slow,
                return_derived=False,
                make_finite=False,
                cached=False,
            )
        except Exception as error:  # Cobaya can wrap integration failures.
            likelihood.set_next_integration_state(None)
            failures.append((source_row, f"{type(error).__name__}: {error}"))
            continue
        result = likelihood.last_result
        if not np.all(np.isfinite(loglikes)) or result is previous_result:
            likelihood.set_next_integration_state(None)
            failures.append(
                (
                    source_row,
                    "theory or likelihood evaluation returned non-finite "
                    "loglike",
                )
            )
            continue
        if (
            result is None
            or result.samples is None
            or result.log_weights is None
        ):
            failures.append(
                (source_row, "integrator returned no samples/weights")
            )
            continue

        fast = jnp.asarray(result.samples, dtype=float)
        log_weights = jnp.ravel(jnp.asarray(result.log_weights, dtype=float))
        finite = jnp.isfinite(log_weights)
        if not bool(jnp.any(finite)):
            failures.append((source_row, "no finite conditional weights"))
            continue
        all_log_weights = jnp.where(finite, log_weights, -jnp.inf)
        ess = float(effective_sample_size(all_log_weights))
        ess_fraction = ess / len(all_log_weights)
        if ess < min_ess:
            raise RuntimeError(
                f"conditional ESS {ess:.2f} is below {min_ess:.2f} at "
                f"BOBE row {source_row}"
            )
        if ess_fraction < warn_ess_fraction:
            warnings.warn(
                f"conditional ESS/N={ess_fraction:.4f} at BOBE row "
                f"{source_row}",
                RuntimeWarning,
                stacklevel=2,
            )

        fast = fast[finite]
        conditional_weights = jnp.exp(
            normalised_log_weights(log_weights[finite])
        )
        repeated_slow = jnp.broadcast_to(
            jnp.asarray(slow), (len(fast), len(slow))
        )
        joint_chunks.append(jnp.concatenate((repeated_slow, fast), axis=1))
        weight_chunks.append((count / n_slow) * conditional_weights)
        ess_values.append(ess)

    if not joint_chunks:
        reason = failures[0][1] if failures else "unknown failure"
        raise RuntimeError(f"all conditional recoveries failed: {reason}")
    if failures:
        warnings.warn(
            f"{len(failures)} of {len(source_counts)} unique slow points "
            "failed and were assigned zero weight; first failure: "
            f"{failures[0][1]}",
            RuntimeWarning,
            stacklevel=2,
        )
    joint = jnp.concatenate(joint_chunks)
    weights = jnp.concatenate(weight_chunks)
    weights = weights / jnp.sum(weights)
    return joint, weights, np.asarray(ess_values), len(source_counts), failures


def _resample_unweighted(joint, weights, n_samples: int, seed: int):
    log_weights = jnp.where(weights > 0.0, jnp.log(weights), -jnp.inf)
    indices = systematic_resample(
        log_weights, n_samples, jax.random.PRNGKey(seed)
    )
    return joint[indices]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yaml", type=resolve_yaml)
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
        help="explicit input GetDist root (alternative to the positional argument)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=(
            "base BOBE results directory used with --seed and --clf "
            f"(default: {DEFAULT_RESULTS_DIR})"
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


def default_bobe_root(
    yaml_path: Path,
    results_dir: Path,
    *,
    seed: int,
    clf: str,
    name: str | None = None,
) -> Path:
    yaml_stem = yaml_path.stem
    base_name = name or yaml_stem
    suffix = f"_seed_{seed}_clf_{clf}"
    run_name = base_name if base_name.endswith(suffix) else f"{base_name}{suffix}"
    return (
        results_dir.expanduser().resolve()
        / yaml_stem
        / f"seed_{seed}"
        / f"clf_{clf}"
        / run_name
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bobe_root is not None and args.bobe_root_flag is not None:
        parser.error("specify the BOBE root either positionally or with --bobe-root, not both")
    if args.n_slow < 1 or args.n_fast < 1:
        raise ValueError("--n-slow and --n-fast must be positive")
    if args.min_ess < 0.0:
        raise ValueError("--min-ess must be non-negative")
    if not 0.0 <= args.warn_ess_fraction <= 1.0:
        raise ValueError("--warn-ess-fraction must lie in [0, 1]")

    supplied_bobe_root = (
        args.bobe_root
        if args.bobe_root is not None
        else args.bobe_root_flag
    )
    bobe_root = resolve_bobe_root(
        supplied_bobe_root
        if supplied_bobe_root is not None
        else default_bobe_root(
            args.yaml,
            args.results_dir,
            seed=args.seed,
            clf=args.clf,
            name=args.name,
        )
    )
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root is not None
        else bobe_root.parent
        / f"{bobe_root.name}_joint_resampled_bounded_laplace_is"
    )
    print(f"Cobaya input: {args.yaml}")
    print(f"BOBE input: {bobe_root}")
    print(f"Output root: {output_root}")

    bobe_load_root = f"{bobe_root}/" if bobe_root.is_dir() else str(bobe_root)
    bobe = loadMCSamples(
        bobe_load_root, no_cache=True, settings={"ignore_rows": 0}
    )
    model = _build_model(args.yaml, args.n_fast, args.resample_seed)
    likelihood = model.likelihood[LIKELIHOOD_NAME]
    slow_names = tuple(model.parameterization.sampled_params())
    bobe_names = bobe.getParamNames().list()
    missing = [name for name in slow_names if name not in bobe_names]
    if missing:
        raise KeyError(f"BOBE chain is missing slow parameters: {missing}")
    slow_columns = [bobe_names.index(name) for name in slow_names]
    slow_samples = np.asarray(bobe.samples[:, slow_columns], dtype=float)
    slow_weights = np.asarray(bobe.weights, dtype=float)

    joint, weights, ess, n_unique, failures = _recover(
        model,
        likelihood,
        slow_samples,
        slow_weights,
        n_slow=args.n_slow,
        seed=args.resample_seed,
        min_ess=args.min_ess,
        warn_ess_fraction=args.warn_ess_fraction,
    )
    unweighted_joint = _resample_unweighted(
        joint, weights, args.n_slow, args.resample_seed + 2
    )
    labels = model.parameterization.labels()
    slow_labels = tuple(labels.get(name, name) for name in slow_names)
    fast_names = tuple(likelihood.fast_names)
    fast_labels = tuple(likelihood.fast_labels)
    names = slow_names + fast_names
    all_labels = slow_labels + fast_labels
    slow_bounds = np.asarray(model.prior.bounds(), dtype=float)
    fast_bounds = np.asarray(likelihood.fast_bounds, dtype=float)
    bounds = np.vstack((slow_bounds, fast_bounds))
    ranges = {
        name: tuple(map(float, bound))
        for name, bound in zip(names, bounds, strict=True)
    }
    posterior = MCSamples(
        samples=np.asarray(unweighted_joint),
        names=list(names),
        labels=list(all_labels),
        ranges=ranges,
        label="BOBE recovered",
        sampler="uncorrelated",
    )
    posterior.saveAsText(str(output_root), make_dirs=True)
    print(
        f"saved {len(unweighted_joint)} unweighted joint draws "
        f"(systematically resampled from {len(joint)} weighted candidates "
        f"across {n_unique} unique slow points) to {output_root}.txt"
    )
    print(
        f"conditional ESS: min={np.min(ess):.2f}, "
        f"median={np.median(ess):.2f}; failures={len(failures)}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
