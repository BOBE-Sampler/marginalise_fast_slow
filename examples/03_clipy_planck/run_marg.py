"""Run BOBE after marginalising the Planck TTTEEE+lowT+lowE nuisance space."""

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
from clipy_planck import build_model, load_reference_samples


def reference_slow_gaussian() -> tuple[np.ndarray, np.ndarray]:
    """Return the weighted reference-chain Gaussian in ``cfg.SLOW`` order."""

    reference = load_reference_samples(cfg)
    reference_names = reference.getParamNames().list()
    columns = [reference_names.index(name) for name in cfg.SLOW]
    samples = np.asarray(reference.samples[:, columns], dtype=float)
    weights = np.asarray(reference.weights, dtype=float)
    weights = weights / np.sum(weights)

    mean = weights @ samples
    delta = samples - mean
    # Unbiased weighted covariance. For equal weights this is the usual N-1
    # estimate; for MCMC multiplicity weights it uses the effective sample size.
    denominator = 1.0 - np.sum(weights**2)
    if denominator <= 0.0:
        raise ValueError("reference chain has insufficient effective samples")
    covariance = (delta * weights[:, None]).T @ delta / denominator
    covariance = 0.5 * (covariance + covariance.T)
    if np.min(np.linalg.eigvalsh(covariance)) <= 0.0:
        raise ValueError(
            "reference-chain slow covariance is not positive definite"
        )
    return mean, covariance


def draw_reference_slow_points(n_points: int, seed: int) -> np.ndarray:
    """Draw the reference Gaussian, rejecting points outside the slow priors."""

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
            f"prior box: accepted {n_accepted} from {n_generated} candidates"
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
    diagnostic_path = os.path.join(
        cfg.RESULTS_DIR, f"{cfg.NAME}_integrator_diagnostics.jsonl"
    )
    diagnostic_recorder = IntegratorDiagnosticRecorder(diagnostic_path)
    likelihood = build_bobe_marginal_likelihood(
        model,
        cfg.INTEGRATOR,
        name=cfg.NAME,
        keep_state=False,
        diagnostic_recorder=diagnostic_recorder,
        logz_offset=cfg.LOGZ_OFFSET,
    )
    print(f"recording integrator diagnostics -> {diagnostic_path}")
    print(
        f"prior-normalisation offset: logz_offset={cfg.LOGZ_OFFSET:.6f} "
        f"(log fast-prior volume={cfg.LOG_FAST_PRIOR_VOLUME:.6f}); "
        "BOBE logZ is on the Cobaya/PolyChord scale"
        if cfg.LOGZ_OFFSET
        else "prior-normalisation offset disabled (raw unnormalised marginal)"
    )

    train_x = draw_reference_slow_points(n_reference_init, reference_init_seed)
    train_y = evaluate_reference_points(likelihood, train_x)
    if not len(train_x):
        train_x = None
        train_y = None

    print(
        "=== BOBE: Planck plik TTTEEE + Commander lowT + SimAll lowE "
        f"({cfg.INTEGRATOR.method}, {len(cfg.FAST)} marginalised nuisance "
        "parameters) ==="
    )
    start = time.time()
    bobe = BOBE(
        loglikelihood=likelihood,
        likelihood_name=cfg.NAME,
        resume=False,
        resume_file=os.path.join(cfg.RESULTS_DIR, cfg.NAME),
        save_dir=cfg.RESULTS_DIR,
        save=True,
        verbosity="INFO",
        n_sobol_init=16,
        # BOBE calls user-provided physical-space training arrays
        # init_train_x/init_train_y, then combines them with its Sobol points.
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
        num_hmc_warmup=1024,
        num_hmc_samples=4096,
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

    samples = results["samples"]
    result_likelihood = results["likelihood"]
    posterior = MCSamples(
        samples=samples["x"],
        weights=samples["weights"],
        names=list(result_likelihood.param_list),
        labels=list(result_likelihood.param_labels),
        ranges=dict(
            zip(result_likelihood.param_list, result_likelihood.param_bounds.T)
        ),
        label=f"BOBE marginalised ({cfg.INTEGRATOR.method})",
    )
    reference = load_reference_samples(cfg)

    plotter = plots.get_subplot_plotter(subplot_size=2.0)
    plotter.settings.legend_fontsize = 14
    plotter.triangle_plot(
        [posterior, reference],
        params=list(cfg.SLOW),
        filled=[True, False],
        contour_colors=["#006FED", "black"],
        contour_lws=[1.3, 1.6],
        legend_labels=[posterior.label, reference.label],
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
            "Run BOBE on the nuisance-marginalised clipy likelihood, optionally "
            "seeding it with points from the selected model's reference chain."
        )
    )
    parser.add_argument(
        "--reference-init-points",
        type=int,
        default=0,
        metavar="N",
        help=(
            "draw and pre-evaluate N bounded points from the weighted Gaussian "
            "fit to the reference chain (default: 0)"
        ),
    )
    parser.add_argument(
        "--reference-init-seed",
        type=int,
        default=0,
        help="random seed for the reference-Gaussian draws (default: 0)",
    )
    arguments = parser.parse_args()
    main(
        n_reference_init=arguments.reference_init_points,
        reference_init_seed=arguments.reference_init_seed,
    )
