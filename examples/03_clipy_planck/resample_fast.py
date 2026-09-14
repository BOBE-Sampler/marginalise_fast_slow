"""Recover Planck nuisance parameters from a slow-only BOBE chain."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Sequence
import warnings

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
from getdist import MCSamples, loadMCSamples, plots  # noqa: E402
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
LIKELIHOOD_NAME = "marg_fast_slow.cobaya_likelihoods.ClipyPlanckMarginalized"

REFERENCE_ROOTS = {
    "Clipy_Planck_LCDM_marginalized": (
        "base",
        "base_plikHM_TTTEEE_lowl_lowE",
    ),
    "Clipy_Planck_omegak_marginalized": (
        "base_omegak",
        "base_omegak_plikHM_TTTEEE_lowl_lowE",
    ),
    "Clipy_Planck_nnu_mnu_marginalized": (
        "base_nnu_mnu",
        "base_nnu_mnu_plikHM_TTTEEE_lowl_lowE",
    ),
    "Clipy_Planck_nnu_nrun_marginalized": (
        "base_nnu_nrun",
        "base_nnu_nrun_plikHM_TTTEEE_lowl_lowE",
    ),
    "Clipy_Planck_nnu_yhe_marginalized": (
        "base_nnu_yhe",
        "base_nnu_yhe_plikHM_TTTEEE_lowl_lowE",
    ),
    "Clipy_Planck_nrun_nrunrun_marginalized": (
        "base_nrun_nrunrun",
        "base_nrun_nrunrun_plikHM_TTTEEE_lowl_lowE",
    ),
}

REFERENCE_NAMES = {
    "ombh2": "omegabh2",
    "omch2": "omegach2",
    "theta_MC_100": "theta",
    "omk": "omegak",
    "YHe": "yhe",
    "A_cib_217": "acib217",
    "xi_sz_cib": "xi",
    "A_sz": "asz143",
    "ps_A_100_100": "aps100",
    "ps_A_143_143": "aps143",
    "ps_A_143_217": "aps143217",
    "ps_A_217_217": "aps217",
    "ksz_norm": "aksz",
    "gal545_A_100": "kgal100",
    "gal545_A_143": "kgal143",
    "gal545_A_143_217": "kgal143217",
    "gal545_A_217": "kgal217",
    "galf_TE_A_100": "galfTE100",
    "galf_TE_A_100_143": "galfTE100143",
    "galf_TE_A_100_217": "galfTE100217",
    "galf_TE_A_143": "galfTE143",
    "galf_TE_A_143_217": "galfTE143217",
    "galf_TE_A_217": "galfTE217",
    "calib_100T": "cal0",
    "calib_217T": "cal2",
    "A_planck": "calPlanck",
}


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


def _reference_root(yaml_path: Path, override: Path | None) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    try:
        directory, root = REFERENCE_ROOTS[yaml_path.stem]
    except KeyError as error:
        raise ValueError(
            "no bundled reference chain is known for this YAML; pass "
            "--reference-root"
        ) from error
    return HERE / "chains" / directory / "plikHM_TTTEEE_lowl_lowE" / root


def _canonical_reference(
    root: Path,
    names: Sequence[str],
    labels: Sequence[str],
    ranges: dict[str, tuple[float, float]],
) -> MCSamples:
    source = loadMCSamples(
        str(root), no_cache=True, settings={"ignore_rows": 0.3}
    )
    source_names = source.getParamNames().list()
    columns = []
    for name in names:
        source_name = REFERENCE_NAMES.get(name, name)
        if source_name not in source_names:
            raise KeyError(
                f"reference chain {root} has no column for {name!r} "
                f"(expected {source_name!r})"
            )
        columns.append(source_names.index(source_name))
    return MCSamples(
        samples=source.samples[:, columns],
        weights=source.weights,
        names=list(names),
        labels=list(labels),
        ranges=ranges,
        label="mcmc reference",
        sampler="mcmc",
    )


def _build_model(yaml_path: Path, n_fast: int, seed: int):
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(yaml_path))
    info.pop("sampler", None)
    info.pop("output", None)
    try:
        likelihood_info = info["likelihood"][LIKELIHOOD_NAME]
    except KeyError as error:
        raise ValueError(
            f"{yaml_path} does not contain {LIKELIHOOD_NAME}"
        ) from error
    options = dict(likelihood_info["integrator"].get("options", {}))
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
        try:
            model.loglikes(
                slow,
                return_derived=False,
                make_finite=False,
                cached=False,
            )
        except Exception as error:  # Cobaya can wrap integration failures.
            failures.append((source_row, f"{type(error).__name__}: {error}"))
            continue
        result = likelihood.last_result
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yaml", type=resolve_yaml)
    parser.add_argument(
        "--bobe-root",
        type=Path,
        default=None,
        help="input GetDist root (default: results/<YAML stem>)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="output GetDist root (default: beside the BOBE chain)",
    )
    parser.add_argument("--reference-root", type=Path, default=None)
    parser.add_argument("--n-slow", type=int, default=256)
    parser.add_argument("--n-fast", type=int, default=512)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--min-ess", type=float, default=0.25)
    parser.add_argument("--warn-ess-fraction", type=float, default=0.01)
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.n_slow < 1 or args.n_fast < 1:
        raise ValueError("--n-slow and --n-fast must be positive")
    if args.min_ess < 0.0:
        raise ValueError("--min-ess must be non-negative")
    if not 0.0 <= args.warn_ess_fraction <= 1.0:
        raise ValueError("--warn-ess-fraction must lie in [0, 1]")

    bobe_root = (
        args.bobe_root.expanduser().resolve()
        if args.bobe_root is not None
        else HERE / "results" / args.yaml.stem
    )
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root is not None
        else bobe_root.parent
        / f"{bobe_root.name}_joint_resampled_bounded_laplace_is"
    )
    bobe = loadMCSamples(
        str(bobe_root), no_cache=True, settings={"ignore_rows": 0}
    )
    model = _build_model(args.yaml, args.n_fast, args.seed)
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
        seed=args.seed,
        min_ess=args.min_ess,
        warn_ess_fraction=args.warn_ess_fraction,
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
        samples=np.asarray(joint),
        weights=np.asarray(weights),
        names=list(names),
        labels=list(all_labels),
        ranges=ranges,
        label="BOBE recovered",
        sampler="uncorrelated",
    )
    posterior.saveAsText(str(output_root), make_dirs=True)
    print(
        f"saved {len(joint)} weighted joint draws from {n_unique} unique "
        f"slow points to {output_root}.txt"
    )
    print(
        f"conditional ESS: min={np.min(ess):.2f}, "
        f"median={np.median(ess):.2f}; failures={len(failures)}"
    )

    if args.no_plots:
        return 0
    reference = _canonical_reference(
        _reference_root(args.yaml, args.reference_root),
        names,
        all_labels,
        ranges,
    )
    plot_samples = [posterior, reference]
    plot_options = {
        "filled": [True, False],
        "contour_colors": ["#006FED", "black"],
        "contour_lws": [1.3, 1.6],
        "legend_labels": [posterior.label, reference.label],
    }

    fast_plotter = plots.get_subplot_plotter(subplot_size=1.2)
    fast_plotter.settings.legend_fontsize = 13
    fast_plotter.triangle_plot(
        plot_samples, params=list(fast_names), **plot_options
    )
    fast_path = Path(f"{output_root}_fast.pdf")
    fast_plotter.export(str(fast_path))

    plot_indices = systematic_resample(
        jnp.log(weights), args.n_slow, jax.random.PRNGKey(args.seed + 2)
    )
    unweighted = MCSamples(
        samples=np.asarray(joint[plot_indices]),
        names=list(names),
        labels=list(all_labels),
        ranges=ranges,
        label=posterior.label,
        sampler="uncorrelated",
    )
    joint_plotter = plots.get_subplot_plotter(subplot_size=1.0)
    joint_plotter.settings.legend_fontsize = 13
    joint_plotter.triangle_plot(
        [unweighted, reference], params=list(names), **plot_options
    )
    joint_path = Path(f"{output_root}_joint.pdf")
    joint_plotter.export(str(joint_path))
    print(f"saved nuisance plot to {fast_path}")
    print(f"saved slow+nuisance plot to {joint_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
