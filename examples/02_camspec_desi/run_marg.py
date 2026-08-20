"""Run BOBE after marginalising the CamSpec foreground parameters."""

from __future__ import annotations

import os
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count={}".format(os.cpu_count())

import time

import numpy as np

from marg_fast_slow import resample_joint_posterior
from marg_fast_slow.adapters.bobe import build_bobe_marginal_likelihood
from marg_fast_slow.adapters.cobaya import CobayaJoint

import config as cfg
from jax_camspec import build_model


def main() -> None:
    from BOBE import BOBE
    import matplotlib

    matplotlib.use("Agg")
    from getdist import MCSamples, loadMCSamples, plots

    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    joint = CobayaJoint(cfg.YAML, cfg.SLOW, cfg.FAST)
    model = build_model(joint, cfg)
    likelihood = build_bobe_marginal_likelihood(
        model,
        cfg.INTEGRATOR,
        name=cfg.NAME,
        keep_state=False,
    )

    print(
        "=== BOBE: high-l CamSpec TTTEEE + DESI "
        f"({cfg.INTEGRATOR.method} fast marginalisation) ==="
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
        optimizer="scipy",
        gp_kwargs={
            "lengthscale_prior": None,
            "lengthscale_bounds": [1e-2, 4.0],
            "noise": 1e-6,
        },
        use_clf=True,
        clf_type="svm",
        seed=42,
    )
    results = bobe.run(
        acq="wipstd",
        min_evals=150,
        max_evals=500,
        max_gp_size=1000,
        convergence_n_iters=2,
        fit_n_points=10,
        batch_size=5,
        ns_n_points=10,
        num_hmc_warmup=512,
        num_hmc_samples=4096,
        mc_points_size=512,
        num_chains=6,
        logz_threshold=0.25,
        do_final_ns=True,
    )
    if results is None:
        return

    result_likelihood = results["likelihood"]
    samples = results["samples"]
    posterior = MCSamples(
        samples=samples["x"],
        names=list(result_likelihood.param_list),
        labels=list(result_likelihood.param_labels),
        weights=samples["weights"],
        ranges=dict(zip(result_likelihood.param_list, result_likelihood.param_bounds.T)),
        label=f"BOBE marginalised ({cfg.INTEGRATOR.method})",
    )
    print(f"run finished in {(time.time() - start) / 60.0:.2f} min")
    print(f"saved BOBE chain -> {os.path.join(cfg.RESULTS_DIR, cfg.NAME)}.txt")

    plot_samples = [posterior]
    filled = [True]
    contour_colors = ["#006FED"]
    contour_lws = [1.3]
    legend_labels = [posterior.label]
    reference = None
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

    plotter = plots.get_subplot_plotter(subplot_size=2.0)
    plotter.settings.legend_fontsize = 14
    plotter.triangle_plot(
        plot_samples,
        params=list(cfg.SLOW),
        filled=filled,
        contour_colors=contour_colors,
        contour_lws=contour_lws,
        legend_labels=legend_labels,
    )
    plot_name = (
        f"{cfg.NAME}_vs_mcmc.pdf"
        if cfg.MCMC_CHAIN_ROOT is not None
        else f"{cfg.NAME}.pdf"
    )
    plot_path = os.path.join(cfg.RESULTS_DIR, plot_name)
    plotter.export(plot_path)
    print(f"saved plot -> {plot_path}")

if __name__ == "__main__":
    main()
