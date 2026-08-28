"""Run BOBE on full SPT-3G D1 T&E + MUSE with fast nuisances marginalized."""

from __future__ import annotations

import argparse
import os

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count={}".format(
    os.cpu_count()
)

import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
from getdist import MCSamples, plots

from marg_fast_slow import IntegratorDiagnosticRecorder
from marg_fast_slow.adapters.bobe import build_bobe_marginal_likelihood

import config as cfg
from candl_spt import (
    build_model,
    load_reference_samples,
    resolve_logz_offset,
)


def reference_slow_gaussian() -> tuple[np.ndarray, np.ndarray]:
    """Return the weighted lite-reference Gaussian in cfg.SLOW order."""

    reference = load_reference_samples(cfg)
    if reference is None:
        raise FileNotFoundError(
            f"SPT-lite reference chain is unavailable at {cfg.REFERENCE_CHAIN_ROOT}"
        )
    reference_names = reference.getParamNames().list()
    columns = [reference_names.index(name) for name in cfg.SLOW]
    samples = np.asarray(reference.samples[:, columns], dtype=float)
    weights = np.asarray(reference.weights, dtype=float)
    weights = weights / np.sum(weights)
    mean = weights @ samples
    delta = samples - mean
    denominator = 1.0 - np.sum(weights**2)
    if denominator <= 0.0:
        raise ValueError("reference chain has insufficient effective samples")
    covariance = (delta * weights[:, None]).T @ delta / denominator
    covariance = 0.5 * (covariance + covariance.T)
    if np.min(np.linalg.eigvalsh(covariance)) <= 0.0:
        raise ValueError("reference slow covariance is not positive definite")
    return mean, covariance


def draw_reference_slow_points(n_points: int, seed: int) -> np.ndarray:
    """Draw the reference Gaussian, rejecting points outside slow bounds."""

    if n_points < 0:
        raise ValueError("n_points must be non-negative")
    if n_points == 0:
        return np.empty((0, len(cfg.SLOW)), dtype=float)

    mean, covariance = reference_slow_gaussian()
    bounds = np.asarray(cfg.SLOW_BOUNDS, dtype=float)
    rng = np.random.default_rng(seed)
    accepted: list[np.ndarray] = []
    n_accepted = 0
    n_generated = 0
    max_generated = max(10_000, 1_000 * n_points)
    while n_accepted < n_points and n_generated < max_generated:
        batch_size = max(32, 2 * (n_points - n_accepted))
        candidates = rng.multivariate_normal(mean, covariance, size=batch_size)
        n_generated += batch_size
        inside = np.all(
            (candidates >= bounds[:, 0]) & (candidates <= bounds[:, 1]),
            axis=1,
        )
        if np.any(inside):
            batch = candidates[inside]
            accepted.append(batch)
            n_accepted += len(batch)
    if n_accepted < n_points:
        raise RuntimeError(
            "could not draw enough reference-Gaussian points inside the slow "
            f"bounds: accepted {n_accepted} from {n_generated} candidates"
        )
    points = np.vstack(accepted)[:n_points]
    print(
        f"drew {n_points} bounded reference-Gaussian slow points "
        f"from {n_generated} candidates (seed={seed})"
    )
    return points


def evaluate_reference_points(likelihood, points: np.ndarray) -> np.ndarray:
    """Evaluate user-supplied BOBE training values in physical coordinates."""

    values = np.empty(len(points), dtype=float)
    for index, point in enumerate(points):
        start = time.time()
        values[index] = likelihood(point)
        print(
            f"reference init {index + 1}/{len(points)}: "
            f"logL={values[index]:.8f} ({time.time() - start:.2f} s)"
        )
    if not np.all(np.isfinite(values)):
        raise RuntimeError(
            "one or more reference initial likelihoods are non-finite"
        )
    return values


def main(*, n_reference_init: int = 0, reference_init_seed: int = 0) -> None:
    from BOBE import BOBE

    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    model = build_model(cfg)
    logz_offset, normalization = resolve_logz_offset(
        cfg,
        model.primary_likelihood,
    )
    diagnostic_path = os.path.join(
        cfg.RESULTS_DIR,
        f"{cfg.NAME}_integrator_diagnostics.jsonl",
    )
    diagnostic_recorder = IntegratorDiagnosticRecorder(diagnostic_path)
    likelihood = build_bobe_marginal_likelihood(
        model,
        cfg.INTEGRATOR,
        name=cfg.NAME,
        keep_state=False,
        diagnostic_recorder=diagnostic_recorder,
        logz_offset=logz_offset,
    )
    print(f"recording integrator diagnostics -> {diagnostic_path}")
    print(
        f"prior-normalization mode={normalization['mode']}; "
        f"logz_offset={logz_offset:.6f}; "
        f"log fast-prior volume={normalization['log_fast_prior_volume']:.6f}; "
        f"tau measure correction={normalization['tau_measure_correction']:.6f}"
    )

    train_x = draw_reference_slow_points(n_reference_init, reference_init_seed)
    train_y = evaluate_reference_points(likelihood, train_x)
    if not len(train_x):
        train_x = None
        train_y = None

    print(
        f"=== BOBE: full SPT-3G D1 T&E + MUSE ϕϕ, {cfg.MODEL_TITLE} "
        f"({cfg.INTEGRATOR.method}, {len(cfg.FAST)} marginalized nuisances) ==="
    )
    start = time.time()
    bobe = BOBE(
        loglikelihood=likelihood,
        likelihood_name=cfg.NAME,
        resume=True,
        resume_file=os.path.join(cfg.RESULTS_DIR, cfg.NAME),
        save_dir=cfg.RESULTS_DIR,
        save=True,
        verbosity="INFO",
        n_sobol_init=16,
        init_train_x=train_x,
        init_train_y=train_y,
        optimizer="scipy",
        gp_kwargs={
            "lengthscale_prior": None,
            "lengthscale_bounds": [1.0e-2, 4.0],
            "noise": 1.0e-4,
        },
        use_clf=True,
        clf_type="svm",
        seed=42,
    )
    results = bobe.run(
        acq="wipstd",
        min_evals=75,
        max_evals=500,
        max_gp_size=1_000,
        convergence_n_iters=2,
        fit_n_points=20,
        batch_size=5,
        ns_n_points=10,
        num_hmc_warmup=1_024,
        num_hmc_samples=8_192,
        mc_points_size=512,
        num_chains=4,
        logz_threshold=0.5,
        do_final_ns=False,
    )
    print(
        f"saved {diagnostic_recorder.n_records} integrator diagnostic records "
        f"-> {diagnostic_path}"
    )
    if results is None:
        return
    samples = results.get("samples")
    if not samples or "x" not in samples or len(samples["x"]) == 0:
        print("BOBE did not produce posterior samples; no plot was made")
        return

    result_likelihood = results["likelihood"]
    posterior = MCSamples(
        samples=samples["x"],
        weights=samples["weights"],
        names=list(result_likelihood.param_list),
        labels=list(result_likelihood.param_labels),
        ranges=dict(
            zip(
                result_likelihood.param_list,
                result_likelihood.param_bounds.T,
            )
        ),
        label=f"BOBE marginalized ({cfg.INTEGRATOR.method})",
    )
    reference = load_reference_samples(cfg)
    plot_samples = [posterior]
    filled = [True]
    colors = ["#006FED"]
    line_widths = [1.3]
    legend_labels = [posterior.label]
    if reference is not None:
        plot_samples.append(reference)
        filled.append(False)
        colors.append("black")
        line_widths.append(1.6)
        legend_labels.append(reference.label)

    plotter = plots.get_subplot_plotter(subplot_size=2.0)
    plotter.settings.legend_fontsize = 14
    plotter.triangle_plot(
        plot_samples,
        params=list(cfg.SLOW),
        filled=filled,
        contour_colors=colors,
        contour_lws=line_widths,
        legend_labels=legend_labels,
    )
    plot_path = os.path.join(cfg.RESULTS_DIR, f"{cfg.NAME}_vs_reference.pdf")
    plotter.export(plot_path)
    print(f"run finished in {(time.time() - start) / 60.0:.2f} min")
    print(f"saved BOBE chain -> {os.path.join(cfg.RESULTS_DIR, cfg.NAME)}.txt")
    print(f"saved slow-parameter comparison -> {plot_path}")

    if cfg.RUN_FAST_RESAMPLING:
        from resample_fast import main as resample_fast

        resample_fast()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run BOBE on full SPT T&E + MUSE, optionally initialized with "
            "bounded Gaussian draws from the selected lite reference chain."
        )
    )
    parser.add_argument(
        "--reference-init-points",
        type=int,
        default=0,
        metavar="N",
        help="pre-evaluate N bounded reference-Gaussian points (default: 0)",
    )
    parser.add_argument(
        "--reference-init-seed",
        type=int,
        default=0,
        help="random seed for reference-Gaussian draws (default: 0)",
    )
    arguments = parser.parse_args()
    main(
        n_reference_init=arguments.reference_init_points,
        reference_init_seed=arguments.reference_init_seed,
    )
