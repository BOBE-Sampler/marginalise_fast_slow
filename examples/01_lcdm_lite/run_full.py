"""Run the full LCDM + A_planck BOBE baseline."""

from __future__ import annotations

import os
import time

from marg_fast_slow.adapters.cobaya import load_cobaya_info

import config as cfg


def main() -> None:
    from BOBE import BOBE
    import matplotlib

    matplotlib.use("Agg")
    from getdist import MCSamples, loadMCSamples, plots

    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    info = load_cobaya_info(cfg.YAML, drop_params=cfg.DROP)
    start = time.time()
    bobe = BOBE(
        loglikelihood=info,
        likelihood_name=cfg.NAME,
        confidence_for_unbounded=0.9999995,
        resume=True,
        resume_file=os.path.join(cfg.RESULTS_DIR, cfg.NAME),
        save_dir=cfg.RESULTS_DIR,
        save=True,
        verbosity="INFO",
        n_cobaya_init=8,
        n_sobol_init=32,
        optimizer="scipy",
        gp_kwargs={"lengthscale_prior": None, "lengthscale_bounds": [1e-2, 4.0]},
        use_clf=True,
        clf_type="svm",
        seed=42,
    )
    results = bobe.run(
        acq="wipstd",
        min_evals=150,
        max_evals=1500,
        max_gp_size=1200,
        convergence_n_iters=2,
        fit_n_points=10,
        batch_size=5,
        ns_n_points=10,
        num_hmc_warmup=512,
        num_hmc_samples=4096,
        mc_points_size=512,
        num_chains=6,
        logz_threshold=0.5,
        do_final_ns=True,
    )
    if results is None:
        return

    likelihood = results["likelihood"]
    samples = results["samples"]
    posterior = MCSamples(
        samples=samples["x"],
        names=list(likelihood.param_list),
        labels=list(likelihood.param_labels),
        weights=samples["weights"],
        ranges=dict(zip(likelihood.param_list, likelihood.param_bounds.T)),
        label="BOBE full",
    )
    print(f"full run finished in {(time.time() - start) / 60.0:.2f} min")
    print(f"saved BOBE chain -> {os.path.join(cfg.RESULTS_DIR, cfg.NAME)}.txt")

    plotter = plots.get_subplot_plotter(subplot_size=2.0)
    plotter.settings.legend_fontsize = 14
    plot_samples = [posterior]
    filled = [True]
    contour_colors = ["#006FED"]
    contour_lws = [1.3]
    legend_labels = [posterior.label]
    if cfg.MCMC_CHAIN_ROOT is not None:
        reference = loadMCSamples(
            cfg.MCMC_CHAIN_ROOT,
            settings={"ignore_rows": cfg.MCMC_IGNORE_ROWS},
        )
        reference.label = "MCMC reference"
        plot_samples.insert(0, reference)
        filled.insert(0, False)
        contour_colors.insert(0, "black")
        contour_lws.insert(0, 1.6)
        legend_labels.insert(0, reference.label)
    plotter.triangle_plot(
        plot_samples,
        params=list(cfg.SLOW),
        filled=filled,
        contour_colors=contour_colors,
        contour_lws=contour_lws,
        legend_labels=legend_labels,
    )
    plot_name = f"{cfg.NAME}_vs_mcmc.pdf" if cfg.MCMC_CHAIN_ROOT is not None else f"{cfg.NAME}.pdf"
    plot_path = os.path.join(cfg.RESULTS_DIR, plot_name)
    plotter.export(plot_path)
    print(f"saved plot -> {plot_path}")


if __name__ == "__main__":
    main()
