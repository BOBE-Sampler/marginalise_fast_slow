"""GetDist plots of one w0wa rotation-comparison run against reference MCMC.

Writes two PDFs next to the comparison results:
  corner_<method>_seed_<seed>.pdf  w0, wa, then the base LCDM parameters
  w0wa_<method>_seed_<seed>.pdf    w0 and wa only, LCDM (w0=-1, wa=0) dashed in the 2D panel

Styling follows examples/03_clipy_planck/plot.ipynb (BOBE filled #006FED,
MCMC reference unfilled #202020, serif LaTeX text).

Usage:
    python plot_rotation_corner.py --method adaptive_lcdm --seed 42
"""

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from getdist import MCSamples, loadMCSamples, plots

from run_rotation_comparison import CLASSIFIERS, default_output, read_names

HERE = Path(__file__).resolve().parent
DEFAULT_REFERENCE = (
    HERE.parents[3]
    / "CMB_SPA_DESI_Fixed/w0wa/S1920lite_MPP_PACT_PR4lens_actdr6lens_BAODR2_No_OLE/CLASS"
)
BOBE_COLOR = "#006FED"
REFERENCE_COLOR = "#202020"
LCDM_VALUES = {"w0_fld": -1.0, "wa_fld": 0.0}
# BOBE name -> (reference Cobaya name, LaTeX label); plotting order.
PARAMETERS = {
    "w0_fld": ("w0_fld", r"w_0"),
    "wa_fld": ("wa_fld", r"w_a"),
    "omegabh2": ("omega_b", r"\Omega_{\mathrm{b}} h^2"),
    "omegach2": ("omega_cdm", r"\Omega_{\mathrm{c}} h^2"),
    "theta_s_100": ("theta_s_1e2", r"100\theta_{\mathrm{s}}"),
    "logA": ("logA", r"\ln(10^{10} A_{\mathrm{s}})"),
    "ns": ("n_s", r"n_{\mathrm{s}}"),
    "tau": ("tau_reio", r"\tau"),
}
# Only true uniform priors get hard GetDist ranges; the BOBE .ranges for the
# LCDM parameters are truncation boxes, not physical boundaries.
HARD_RANGES = {"w0_fld": [-2.0, 1.0], "wa_fld": [-3.0, 2.0]}
# Plot ranges: central 99% of both chains plus padding, clipped to the prior
# (as in the 03_clipy_planck notebook).
RANGE_QUANTILES = (0.005, 0.995)
RANGE_PADDING = 0.25


def apply_style():
    mpl.rcParams.update(
        {
            "font.size": 15,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.usetex": shutil.which("latex") is not None,
            "font.family": "serif",
        }
    )


def make_samples(values, weights, label):
    return MCSamples(
        samples=values,
        weights=weights,
        names=list(PARAMETERS),
        labels=[latex for _, latex in PARAMETERS.values()],
        ranges=HARD_RANGES,
        label=label,
        settings={"ignore_rows": 0},
    )


def bobe_samples(root):
    names = read_names(f"{root}.paramnames")
    chain = np.loadtxt(f"{root}.txt", ndmin=2)
    values = chain[:, [2 + names.index(name) for name in PARAMETERS]]
    weights = chain[:, 0]
    valid = (weights > 0) & np.isfinite(weights) & np.isfinite(values).all(1)
    return make_samples(values[valid], weights[valid], "GP")


def reference_samples(root, burn_in):
    mcmc = loadMCSamples(
        str(root), no_cache=True, settings={"ignore_rows": burn_in}
    )
    columns = mcmc.getParams()
    values = np.column_stack(
        [getattr(columns, ref) for ref, _ in PARAMETERS.values()]
    )
    return make_samples(values, mcmc.weights, "MCMC reference")


def weighted_quantile(values, weights, quantiles):
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = (np.cumsum(weights) - 0.5 * weights) / np.sum(weights)
    return np.interp(quantiles, cumulative, values)


def plot_ranges(samples_list, params, include=None):
    limits = {}
    for name in params:
        intervals = [
            weighted_quantile(
                samples.samples[:, samples.index[name]],
                samples.weights,
                RANGE_QUANTILES,
            )
            for samples in samples_list
        ]
        lower = min(i[0] for i in intervals)
        upper = max(i[1] for i in intervals)
        if include and name in include:
            lower, upper = min(lower, include[name]), max(upper, include[name])
        margin = RANGE_PADDING * (upper - lower)
        lower, upper = lower - margin, upper + margin
        if name in HARD_RANGES:
            lower = max(lower, HARD_RANGES[name][0])
            upper = min(upper, HARD_RANGES[name][1])
        limits[name] = (lower, upper)
    return limits


def triangle(samples_list, params, out, width, markers=None):
    plotter = plots.get_subplot_plotter(width_inch=width)
    settings = plotter.settings
    settings.axes_fontsize = 16
    settings.axes_labelsize = 16
    settings.legend_fontsize = 16
    settings.num_plot_contours = 2
    settings.linewidth = 1.5
    settings.linewidth_contour = 1.5
    settings.solid_contour_palefactor = 0.65
    plotter.triangle_plot(
        samples_list,
        params=params,
        filled=[True, False],
        contour_colors=[BOBE_COLOR, REFERENCE_COLOR],
        contour_lws=[1.25, 1.5],
        legend_labels=["GP", "MCMC"],
        legend_loc="upper right",
        param_limits=plot_ranges(samples_list, params, include=markers),
    )
    for axis in plotter.fig.axes:
        axis.tick_params(
            axis="both", which="major", labelsize=14, width=0.9, length=3.5
        )
    if markers:
        # LCDM lines only in the 2D w0-wa panel, not the 1D marginals.
        axis = plotter.subplots[1, 0]
        style = dict(color="gray", linestyle="--", linewidth=1.2, zorder=0)
        axis.axvline(markers["w0_fld"], **style)
        axis.axhline(markers["wa_fld"], **style)
    plotter.fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(plotter.fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clf-type", choices=CLASSIFIERS, default="svm")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Default: the comparison directory for --clf-type",
    )
    parser.add_argument("--method", default="adaptive_lcdm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--burn-in", type=float, default=0.3)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = default_output(args.clf_type)

    apply_style()
    output = args.output_dir.expanduser().resolve()
    root = (
        output
        / args.method
        / f"seed_{args.seed}"
        / f"w0wa_spa_bao_seed_{args.seed}"
    )
    samples = [bobe_samples(root), reference_samples(args.reference, args.burn_in)]
    tag = f"{args.method}_seed_{args.seed}"
    params = list(PARAMETERS)
    triangle(samples, params, output / f"corner_{tag}.pdf", 1.25 * len(params))
    triangle(
        samples,
        ["w0_fld", "wa_fld"],
        output / f"w0wa_{tag}.pdf",
        4.5,
        markers=LCDM_VALUES,
    )


if __name__ == "__main__":
    main()
