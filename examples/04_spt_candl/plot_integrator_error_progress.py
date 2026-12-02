"""Per-slow-point logZ errors against evaluation number, as a BOBE run progresses.

Plots the importance-sampling error (``residual_logz_err``), the Gaussian
box-probability error (``log_box_probability_error``) and their quadrature sum
(``logz_err``) for every slow point, in the order BOBE evaluated them.
Failed integrations are marked along the bottom.
The style matches the paper figures and ``plot_integrator_errors.py``.

Usage (from this directory):
    python plot_integrator_error_progress.py [DIAGNOSTICS.jsonl] [-o OUTPUT.pdf]
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = (
    HERE
    / "results"
    / "SPT_D1_TnE_MUSE_PACT_BAODR2_marginalized_integrator_diagnostics.jsonl"
)


def load(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows.sort(key=lambda r: r["evaluation"])
    ok = [r for r in rows if r.get("status") == "success"]
    failed = np.array(
        [r["evaluation"] for r in rows if r.get("status") != "success"], dtype=int
    )
    data = {"evaluation": np.array([r["evaluation"] for r in ok], dtype=int)}
    for key in ("logz_err", "residual_logz_err", "log_box_probability_error"):
        data[key] = np.array([r[key] for r in ok], dtype=float)
    return data, failed, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("diagnostics", nargs="?", default=DEFAULT, type=Path)
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.diagnostics.with_name(
        args.diagnostics.name.replace(
            "_integrator_diagnostics.jsonl", "_logz_err_progress.pdf"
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

    data, failed, n_total = load(args.diagnostics)
    x = data["evaluation"]
    total = data["logz_err"]
    is_err = data["residual_logz_err"]
    box_err = data["log_box_probability_error"]

    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.scatter(
        x, box_err, s=14, color="C1", alpha=0.75, linewidths=0,
        label=r"Box probability, $\sigma_{\mathrm{Box}}$",
    )
    axis.scatter(
        x, is_err, s=14, color="#006FED", alpha=0.75, linewidths=0,
        label=r"Importance sampling, $\sigma_{\mathrm{IS}}$",
    )
    axis.scatter(
        x, total, s=22, facecolors="none", edgecolors="#202020",
        linewidths=0.8,
        label=r"Total, $\sigma_{\log Z} =(\sigma_{\mathrm{IS}}^2"
        r" + \sigma_{\mathrm{Box}}^2)^{1/2}$",
    )

    axis.set_yscale("log")
    lo = min(box_err.min(), is_err.min())
    hi = total.max()
    # Extra decades below the data leave room for the legend (bottom right).
    axis.set_ylim(lo / 25.0, hi * 1.8)

    if failed.size:
        # Failed integrations sit along the bottom edge, in axes coordinates.
        transform = mtransforms.blended_transform_factory(
            axis.transData, axis.transAxes
        )
        axis.scatter(
            failed, np.full(failed.size, 0.04), marker="x", s=22,
            color="C3", linewidths=1.0, transform=transform, clip_on=False,
            label="Failed integration",
        )

    axis.set_xlim(-2, max(x.max(), failed.max() if failed.size else 0) + 2)
    axis.set_xlabel("Slow-point evaluation")
    axis.set_ylabel("Error per slow point")
    axis.grid(axis="y", which="major", alpha=0.25)
    axis.legend(
        loc="lower right", fontsize=11, frameon=False, handletextpad=0.4,
    )
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    print(f"Saved {output}")
    print(
        f"{len(x)} of {n_total} slow points integrated successfully; "
        f"{failed.size} failed (last failure at evaluation "
        f"{failed.max() if failed.size else '-'})"
    )
    for lo_e, hi_e in ((0, 50), (50, 100), (100, 150), (150, n_total)):
        sel = (x >= lo_e) & (x < hi_e)
        if sel.any():
            print(
                f"evaluations {lo_e:3d}-{hi_e - 1:3d}: n={sel.sum():3d}  "
                f"median total {np.median(total[sel]):.4f}  "
                f"IS {np.median(is_err[sel]):.4f}  "
                f"box {np.median(box_err[sel]):.4f}  "
                f"max total {total[sel].max():.4f}"
            )


if __name__ == "__main__":
    main()
