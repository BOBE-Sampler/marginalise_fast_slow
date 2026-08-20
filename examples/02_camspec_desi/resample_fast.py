"""Recover CamSpec fast parameters from the stored slow-space BOBE chain."""

from __future__ import annotations

import os
import time

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
from getdist import MCSamples, loadMCSamples, plots

from marg_fast_slow import resample_joint_posterior, systematic_resample
from marg_fast_slow.adapters.cobaya import CobayaJoint

import config as cfg
from jax_camspec import build_model


def main() -> None:
    start = time.time()
    bobe_root = os.path.join(cfg.RESULTS_DIR, cfg.NAME)
    bobe = loadMCSamples(bobe_root, no_cache=True, settings={"ignore_rows": 0})
    bobe_names = bobe.getParamNames().list()
    slow_columns = [bobe_names.index(name) for name in cfg.SLOW]
    slow_samples = bobe.samples[:, slow_columns]

    print(f"loaded {len(slow_samples)} weighted BOBE slow samples from {bobe_root}")
    joint = CobayaJoint(cfg.YAML, cfg.SLOW, cfg.FAST)
    model = build_model(joint, cfg)
    recovered = resample_joint_posterior(
        model,
        slow_samples,
        bobe.weights,
        cfg.RESAMPLING_INTEGRATOR,
        n_slow=cfg.N_RESAMPLED_SLOW,
        seed=cfg.RESAMPLING_SEED,
        min_ess=cfg.MIN_CONDITIONAL_ESS,
        warn_ess_fraction=cfg.WARN_CONDITIONAL_ESS_FRACTION,
        low_ess_action=cfg.LOW_ESS_ACTION,
    )

    names = list(cfg.SLOW) + list(cfg.FAST)
    labels = list(joint.slow_labels) + list(joint.fast_labels)
    bounds = np.vstack((np.asarray(joint.slow_bounds), np.asarray(joint.fast_bounds)))
    posterior = MCSamples(
        samples=np.asarray(recovered.joint_samples),
        weights=np.asarray(recovered.weights),
        names=names,
        labels=labels,
        ranges=dict(zip(names, bounds)),
        label=f"BOBE recovered ({cfg.RESAMPLING_INTEGRATOR.method})",
        sampler="uncorrelated",
    )
    posterior.saveAsText(cfg.RESAMPLED_CHAIN_ROOT, make_dirs=True)

    ess = np.asarray(recovered.diagnostics["conditional_ess"])
    ess_fraction = np.asarray(recovered.diagnostics["conditional_ess_fraction"])
    max_weight = np.asarray(recovered.diagnostics["max_normalized_weight"])
    in_box = np.asarray(recovered.diagnostics["in_box_fraction"])
    finite_in_box = in_box[np.isfinite(in_box)]
    in_box_summary = (
        f"{np.mean(finite_in_box):.3f}" if len(finite_in_box) else "unavailable"
    )
    print(
        f"recovered {len(posterior.samples)} weighted joint draws from "
        f"{recovered.diagnostics['n_unique_slow']} unique slow points"
    )
    print(
        "conditional ESS: "
        f"min={np.min(ess):.1f}, median={np.median(ess):.1f}; "
        f"ESS/N min={np.min(ess_fraction):.3f}, "
        f"median={np.median(ess_fraction):.3f}; "
        f"mean in-box fraction={in_box_summary}"
    )
    if recovered.diagnostics["n_low_ess"]:
        print(
            f"warning: {recovered.diagnostics['n_low_ess']} conditionals were below "
            f"ESS/N={cfg.WARN_CONDITIONAL_ESS_FRACTION:.3f}; "
            f"largest normalized weight={np.max(max_weight):.3f}"
        )
    print(f"saved recovered joint chain -> {cfg.RESAMPLED_CHAIN_ROOT}.txt")

    plot_samples = [posterior]
    filled = [True]
    colors = ["#006FED"]
    line_widths = [1.3]
    legend_labels = [posterior.label]
    reference = None
    if cfg.MCMC_CHAIN_ROOT is not None:
        reference = loadMCSamples(
            cfg.MCMC_CHAIN_ROOT,
            no_cache=True,
            settings={"ignore_rows": cfg.MCMC_IGNORE_ROWS},
        )
        reference.label = "MCMC reference"
        plot_samples.append(reference)
        filled.append(False)
        colors.append("black")
        line_widths.append(1.6)
        legend_labels.append(reference.label)

    plotter = plots.get_subplot_plotter(subplot_size=1.6)
    plotter.settings.legend_fontsize = 13
    plotter.triangle_plot(
        plot_samples,
        params=list(cfg.FAST),
        filled=filled,
        contour_colors=colors,
        contour_lws=line_widths,
        legend_labels=legend_labels,
    )
    plot_path = f"{cfg.RESAMPLED_CHAIN_ROOT}_fast.pdf"
    plotter.export(plot_path)
    print(f"saved fast-parameter comparison -> {plot_path}")

    plot_log_weights = jnp.where(
        recovered.weights > 0.0,
        jnp.log(recovered.weights),
        -jnp.inf,
    )
    joint_plot_indices = systematic_resample(
        plot_log_weights,
        cfg.N_RESAMPLED_SLOW,
        jax.random.PRNGKey(cfg.RESAMPLING_SEED + 1),
    )
    joint_posterior = MCSamples(
        samples=np.asarray(recovered.joint_samples[joint_plot_indices]),
        names=names,
        labels=labels,
        ranges=dict(zip(names, bounds)),
        label=posterior.label,
        sampler="uncorrelated",
    )
    joint_plot_samples = [joint_posterior]
    if reference is not None:
        joint_plot_samples.append(reference)

    joint_plotter = plots.get_subplot_plotter(subplot_size=1.3)
    joint_plotter.settings.legend_fontsize = 13
    joint_plotter.triangle_plot(
        joint_plot_samples,
        params=names,
        filled=filled,
        contour_colors=colors,
        contour_lws=line_widths,
        legend_labels=legend_labels,
    )
    joint_plot_path = f"{cfg.RESAMPLED_CHAIN_ROOT}_joint.pdf"
    joint_plotter.export(joint_plot_path)
    print(f"saved slow+fast comparison -> {joint_plot_path}")
    print(f"finished in {(time.time() - start) / 60.0:.2f} min")


if __name__ == "__main__":
    main()
