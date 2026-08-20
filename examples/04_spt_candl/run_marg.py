"""Run BOBE after marginalising the SPT-3G D1 nuisance parameters."""

from __future__ import annotations

import os
import time

import matplotlib

matplotlib.use("Agg")
from getdist import MCSamples, plots

from marg_fast_slow.adapters.bobe import build_bobe_marginal_likelihood

import config as cfg
from candl_spt import build_model, load_reference_samples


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
        "=== BOBE: SPT-3G D1 TTTEEE "
        f"({cfg.INTEGRATOR.method}, {len(cfg.FAST)} marginalised nuisance parameters) ==="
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
            "lengthscale_bounds": [1.0e-2, 4.0],
            "noise": 1.0e-6,
        },
        use_clf=True,
        clf_type="svm",
        seed=42,
    )
    results = bobe.run(
        acq="wipstd",
        min_evals=100,
        max_evals=500,
        max_gp_size=1_000,
        convergence_n_iters=2,
        fit_n_points=10,
        batch_size=5,
        ns_n_points=10,
        num_hmc_warmup=512,
        num_hmc_samples=4_096,
        mc_points_size=512,
        num_chains=6,
        logz_threshold=0.25,
        do_final_ns=True,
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
        ranges=dict(zip(result_likelihood.param_list, result_likelihood.param_bounds.T)),
        label=f"BOBE marginalised ({cfg.INTEGRATOR.method})",
    )

    plot_samples = [posterior]
    filled = [True]
    colors = ["#006FED"]
    line_widths = [1.3]
    legend_labels = [posterior.label]
    reference = load_reference_samples(cfg)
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
    suffix = "_vs_nuts.pdf" if reference is not None else ".pdf"
    plot_path = os.path.join(cfg.RESULTS_DIR, f"{cfg.NAME}{suffix}")
    plotter.export(plot_path)

    print(f"run finished in {(time.time() - start) / 60.0:.2f} min")
    print(f"saved BOBE chain -> {os.path.join(cfg.RESULTS_DIR, cfg.NAME)}.txt")
    print(f"saved slow-parameter comparison -> {plot_path}")

    if cfg.RUN_FAST_RESAMPLING:
        from resample_fast import main as resample_fast

        resample_fast()


if __name__ == "__main__":
    main()
