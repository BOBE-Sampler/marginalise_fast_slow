"""Recover full-SPT nuisance parameters for either combined SPT example."""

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

import config as cfg
from candl_spt import build_model, load_reference_samples


def main() -> None:
    start = time.time()
    bobe_root = os.path.join(cfg.RESULTS_DIR, cfg.NAME)
    bobe = loadMCSamples(bobe_root, no_cache=True, settings={"ignore_rows": 0})
    bobe_names = bobe.getParamNames().list()
    slow_columns = [bobe_names.index(name) for name in cfg.SLOW]
    slow_samples = bobe.samples[:, slow_columns]
    print(
        f"loaded {len(slow_samples)} weighted BOBE slow samples from {bobe_root}"
    )

    model = build_model(cfg)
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
    labels = list(cfg.SLOW_LABELS) + list(cfg.FAST_LABELS)
    bounds = np.vstack((cfg.SLOW_BOUNDS, cfg.FAST_BOUNDS))
    ranges = dict(zip(names, bounds, strict=True))
    posterior = MCSamples(
        samples=np.asarray(recovered.joint_samples),
        weights=np.asarray(recovered.weights),
        names=names,
        labels=labels,
        ranges=ranges,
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

    fast_plotter = plots.get_subplot_plotter(subplot_size=1.0)
    fast_plotter.settings.legend_fontsize = 12
    fast_plotter.triangle_plot(
        [posterior],
        params=list(cfg.FAST),
        filled=True,
        contour_colors=["#006FED"],
        contour_lws=[1.2],
        legend_labels=[posterior.label],
    )
    fast_plot_path = f"{cfg.RESAMPLED_CHAIN_ROOT}_fast.pdf"
    fast_plotter.export(fast_plot_path)
    print(f"saved fast-parameter comparison -> {fast_plot_path}")

    plot_log_weights = jnp.where(
        recovered.weights > 0.0,
        jnp.log(recovered.weights),
        -jnp.inf,
    )
    joint_indices = systematic_resample(
        plot_log_weights,
        cfg.N_RESAMPLED_SLOW,
        jax.random.PRNGKey(cfg.RESAMPLING_SEED + 1),
    )
    joint_posterior = MCSamples(
        samples=np.asarray(recovered.joint_samples[joint_indices]),
        names=names,
        labels=labels,
        ranges=ranges,
        label=posterior.label,
        sampler="uncorrelated",
    )
    joint_plotter = plots.get_subplot_plotter(subplot_size=0.9)
    joint_plotter.settings.legend_fontsize = 12
    joint_plotter.triangle_plot(
        [joint_posterior],
        params=names,
        filled=True,
        contour_colors=["#006FED"],
        contour_lws=[1.2],
        legend_labels=[posterior.label],
    )
    joint_plot_path = f"{cfg.RESAMPLED_CHAIN_ROOT}_joint.pdf"
    joint_plotter.export(joint_plot_path)
    print(f"saved slow+fast comparison -> {joint_plot_path}")

    reference = load_reference_samples(cfg)
    if reference is not None:
        slow_plotter = plots.get_subplot_plotter(subplot_size=1.8)
        slow_plotter.settings.legend_fontsize = 12
        slow_plotter.triangle_plot(
            [posterior, reference],
            params=list(cfg.SLOW),
            filled=[True, False],
            contour_colors=["#006FED", "black"],
            contour_lws=[1.2, 1.5],
            legend_labels=[posterior.label, reference.label],
        )
        slow_plot_path = f"{cfg.RESAMPLED_CHAIN_ROOT}_slow_vs_spt_lite.pdf"
        slow_plotter.export(slow_plot_path)
        print(f"saved slow reference comparison -> {slow_plot_path}")
    print(f"finished in {(time.time() - start) / 60.0:.2f} min")


if __name__ == "__main__":
    main()
