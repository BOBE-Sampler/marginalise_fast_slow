"""Run BOBE after marginalising the Planck TTTEEE+lowT+lowE nuisance space."""

from __future__ import annotations

import os
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count={}".format(os.cpu_count())

import time

import matplotlib

matplotlib.use("Agg")
from getdist import MCSamples, plots

from marg_fast_slow.adapters.bobe import build_bobe_marginal_likelihood

import config as cfg
from clipy_planck import build_model, load_reference_samples


def main() -> None:
    from BOBE import BOBE

    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    model = build_model(cfg)
    likelihood = build_bobe_marginal_likelihood(
        model,
        cfg.INTEGRATOR,
        name=cfg.NAME,
        keep_state=False,
    )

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
        n_sobol_init=64,
        optimizer="scipy",
        gp_kwargs={
            "lengthscale_prior": None,
            "lengthscale_bounds": [1.0e-2, 4.0],
            "noise": 1.0e-6,
        },
        use_clf=True,
        clf_type="svm",
        seed=0,
    )
    results = bobe.run(
        acq="wipstd",
        min_evals=75,
        max_evals=750,
        max_gp_size=1_000,
        convergence_n_iters=2,
        fit_n_points=20,
        batch_size=10,
        ns_n_points=10,
        num_hmc_warmup=512,
        num_hmc_samples=4_096,
        mc_points_size=512,
        num_chains=6,
        logz_threshold=0.5,
        do_final_ns=True,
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
    main()
