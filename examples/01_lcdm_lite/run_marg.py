"""Run BOBE on LCDM with the fast A_planck parameter marginalised."""

from __future__ import annotations

import os
import time

from marg_fast_slow import GridIntegrator
from marg_fast_slow.adapters.bobe import build_bobe_marginal_likelihood
from marg_fast_slow.adapters.cobaya import CobayaJoint

import config as cfg


def main() -> None:
    from BOBE import (
        BOBE,
        ClassifierGP,
        DynestySampler,
        NUTSSampler,
        RBFKernel,
        SVMClassifier,
    )
    import matplotlib

    matplotlib.use("Agg")
    from getdist import MCSamples, loadMCSamples, plots

    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    joint = CobayaJoint(cfg.YAML, cfg.SLOW, cfg.FAST, drop_params=cfg.DROP)
    likelihood = build_bobe_marginal_likelihood(
        joint,
        GridIntegrator(n_nodes=129),
        name=cfg.NAME,
    )
    start = time.time()
    kernel = RBFKernel()
    gp = ClassifierGP(
        kernel=kernel,
        classifier=SVMClassifier(),
    )
    nested_sampler = DynestySampler()
    mcmc_sampler = NUTSSampler(
        warmup_steps=1024,
        num_samples=4096,
        num_chains=6,
    )
    bobe = BOBE(
        loglikelihood=likelihood,
        likelihood_name=cfg.NAME,
        gp=gp,
        nested_sampler=nested_sampler,
        mcmc_sampler=mcmc_sampler,
        resume=True,
        resume_file=os.path.join(cfg.RESULTS_DIR, cfg.NAME),
        save_dir=cfg.RESULTS_DIR,
        n_sobol_init=32,
        seed=42,
    )
    results = bobe.run(
        min_evals=150,
        max_evals=1500,
        max_gp_size=1200,
        convergence_n_iters=2,
        fit_n_points=10,
        batch_size=5,
        ns_n_points=10,
        mc_points_size=512,
        logz_threshold=0.5,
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
        label="BOBE marginalised",
    )
    print(f"marginalised run finished in {(time.time() - start) / 60.0:.2f} min")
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
        plot_samples.append(reference)
        filled.append(False)
        contour_colors.append("black")
        contour_lws.append(1.6)
        legend_labels.append(reference.label)
    plotter.triangle_plot(
        plot_samples,
        params=list(cfg.SLOW),
        filled=filled,
        contour_colors=contour_colors,
        contour_lws=contour_lws,
        legend_labels=legend_labels,
    )
    plot_name = (
        f"{cfg.NAME}_vs_mcmc.pdf" if cfg.MCMC_CHAIN_ROOT is not None else f"{cfg.NAME}.pdf"
    )
    plot_path = os.path.join(cfg.RESULTS_DIR, plot_name)
    plotter.export(plot_path)
    print(f"saved plot -> {plot_path}")


if __name__ == "__main__":
    main()
