"""Histogram of per-slow-point logZ errors from an integrator diagnostics file.

The total ``logz_err`` of the bounded Laplace + IS integrator is the quadrature
sum of the importance-sampling error (``residual_logz_err``) and the Gaussian
box-probability error (``log_box_probability_error``). This script plots all
three on shared logarithmic bins, in the style of the paper figures.

Usage (from this directory):
    python plot_integrator_errors.py [DIAGNOSTICS.jsonl] [-o OUTPUT.pdf]
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = (
    HERE
    / "results"
    / "SPT_D1_TnE_MUSE_PACT_BAODR2_marginalized_integrator_diagnostics.jsonl"
)


def load(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    ok = [r for r in rows if r.get("status") == "success"]
    errors = {
        key: np.array([r[key] for r in ok], dtype=float)
        for key in ("logz_err", "residual_logz_err", "log_box_probability_error")
    }
    return errors, len(rows), len(ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("diagnostics", nargs="?", default=DEFAULT, type=Path)
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.diagnostics.with_name(
        args.diagnostics.name.replace(
            "_integrator_diagnostics.jsonl", "_logz_err_hist.pdf"
        )
    )

    plt.rcParams.update(
        {
            "font.size": 15,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.usetex": shutil.which("latex") is not None,
            "font.family": "serif",
        }
    )

    errors, n_total, n_ok = load(args.diagnostics)
    total = errors["logz_err"]
    is_err = errors["residual_logz_err"]
    box_err = errors["log_box_probability_error"]

    lo = min(a.min() for a in errors.values())
    hi = max(a.max() for a in errors.values())
    bins = np.logspace(np.log10(lo / 1.2), np.log10(hi * 1.2), 36)

    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    series = [
        (box_err, "C1", r"Box probability, $\sigma_{\mathrm{Box}}$"),
        (is_err, "#006FED", r"Importance sampling, $\sigma_{\mathrm{IS}}$"),
    ]
    for values, color, label in series:
        axis.hist(values, bins=bins, color=color, alpha=0.35, linewidth=0)
        axis.hist(
            values, bins=bins, histtype="step", color=color, linewidth=1.5,
            label=label,
        )
    axis.hist(
        total, bins=bins, histtype="step", color="#202020", linewidth=1.5,
        linestyle="--",
        label=r"Total, $\sigma_{\log Z} =(\sigma_{\mathrm{IS}}^2"
        r" + \sigma_{\mathrm{Box}}^2)^{1/2}$",
    )
    for values, color, style in (
        (box_err, "C1", "-"),
        (is_err, "#006FED", "-"),
        (total, "#202020", "--"),
    ):
        axis.axvline(
            np.median(values), color=color, linestyle=style, linewidth=1.0,
            alpha=0.8,
        )

    axis.set_xscale("log")
    axis.set_xlabel("Error per slow point")
    axis.set_ylabel("Slow points")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper left", fontsize=12, frameon=False)
    axis.set_ylim(top=axis.get_ylim()[1] * 1.3)
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    print(f"Saved {output}")
    print(f"{n_ok} of {n_total} slow points integrated successfully")
    for name, values in (("total", total), ("IS", is_err), ("box", box_err)):
        print(
            f"{name:5s} median {np.median(values):.4f}  "
            f"p95 {np.percentile(values, 95):.4f}  max {values.max():.4f}"
        )


if __name__ == "__main__":
    main()
