"""Summarize rotation runs, retaining failed and unconverged cases."""

import argparse
import csv
import json
import math
from pathlib import Path

from run_rotation_comparison import (
    DEFAULT_OUTPUT,
    METHODS,
    PARAMETERS,
    read_names,
)

METHOD_LABELS = {
    "no_rotation": "No rotation",
    "static_lcdm": "Static LCDM",
    "adaptive_no_initial": "Adaptive, identity start",
    "adaptive_lcdm": "Adaptive, LCDM start",
}


def finite_number(value):
    # BOBE writes NaN evidence when a short run never reaches nested sampling.
    return value if value is not None and math.isfinite(value) else None


def collect(output):
    rows = []
    for entry in json.loads((output / "manifest.json").read_text()):
        root = Path(entry["result_root"])
        summary_path = Path(f"{root}_summary.json")
        summary = (
            json.loads(summary_path.read_text())
            if summary_path.exists()
            else {}
        )
        status_path = root.parent / "status.json"
        status = (
            json.loads(status_path.read_text()) if status_path.exists() else {}
        )
        convergence = summary.get("convergence", {})
        evidence = summary.get("evidence", {})
        gp = summary.get("gp_info", {})
        state = status.get("state", "pending")
        if summary and state not in ("failed", "running"):
            state = (
                "converged" if convergence.get("converged") else "unconverged"
            )
        rows.append(
            {
                "method": entry["method"],
                "seed": entry["seed"],
                "status": state,
                "objective_evals": gp.get("total_objective_evals"),
                "runtime_hours": summary.get("run_info", {}).get(
                    "runtime_hours"
                ),
                "last_attempt_seconds": status.get("attempt_seconds"),
                "logz": finite_number(evidence.get("logz")),
                "logz_err": finite_number(evidence.get("logz_err")),
                "kernel_rotation_updates": gp.get(
                    "kernel_rotation_update_count"
                ),
                "termination_reason": convergence.get("termination_reason"),
                "result_root": str(root),
            }
        )
    return rows


def make_plots(output, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from getdist import MCSamples, plots

    colors = dict(zip(METHODS, ["C0", "C1", "C2", "C3"]))
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, key in zip(axes, ["objective_evals", "runtime_hours", "logz"]):
        for method in METHODS:
            selected = [
                r for r in rows if r["method"] == method and r[key] is not None
            ]
            for row in selected:
                axis.errorbar(
                    row["seed"],
                    row[key],
                    yerr=row["logz_err"] if key == "logz" else None,
                    marker="o" if row["status"] == "converged" else "x",
                    color=colors[method],
                    linestyle="none",
                )
            axis.plot(
                [], [], "o", color=colors[method], label=METHOD_LABELS[method]
            )
        axis.set(xlabel="Seed", ylabel=key.replace("_", " "))
    axes[0].legend(fontsize=8)
    figure.suptitle("Circles: converged; crosses: other completed/partial runs")
    figure.tight_layout()
    figure.savefig(output / "metrics.pdf")
    plt.close(figure)

    labels = [
        r"\Omega_b h^2",
        r"\Omega_c h^2",
        r"100\theta_s",
        r"\ln(10^{10}A_s)",
        r"n_s",
        r"\tau",
        r"w_0",
        r"w_a",
    ]
    for seed in sorted({r["seed"] for r in rows}):
        samples, legends, contour_colors = [], [], []
        for row in rows:
            root = Path(row["result_root"])
            if row["seed"] != seed or row["status"] not in (
                "converged",
                "unconverged",
            ):
                continue
            if not Path(f"{root}.txt").is_file():
                continue
            names = read_names(f"{root}.paramnames")
            chain = np.loadtxt(f"{root}.txt", ndmin=2)
            values = chain[:, [2 + names.index(name) for name in PARAMETERS]]
            valid = (
                (chain[:, 0] > 0)
                & np.isfinite(chain[:, 0])
                & np.isfinite(values).all(axis=1)
            )
            if valid.sum() < 2:
                continue
            ranges = {}
            ranges_path = Path(f"{root}.ranges")
            if ranges_path.is_file():
                for line in ranges_path.read_text().splitlines():
                    fields = line.split()
                    if fields and fields[0] in PARAMETERS:
                        ranges[fields[0]] = [
                            None if v == "N" else float(v) for v in fields[1:3]
                        ]
            samples.append(
                MCSamples(
                    samples=values[valid],
                    weights=chain[valid, 0],
                    names=PARAMETERS,
                    labels=labels,
                    ranges=ranges,
                    settings={"ignore_rows": 0},
                )
            )
            suffix = "\n(unconverged)" if row["status"] != "converged" else ""
            legends.append(METHOD_LABELS[row["method"]] + suffix)
            contour_colors.append(colors[row["method"]])
        if not samples:
            continue
        for parameters, name in (
            (PARAMETERS, "posteriors"),
            (["w0_fld", "wa_fld"], "w0wa"),
        ):
            plotter = plots.get_subplot_plotter(subplot_size=2.5)
            plotter.settings.legend_fontsize = 9
            plotter.settings.figure_legend_frame = False
            plotter.triangle_plot(
                samples,
                parameters,
                filled=False,
                legend_labels=legends,
                contour_colors=contour_colors,
            )
            plotter.export(str(output / f"{name}_seed_{seed}.pdf"))
            plt.close(plotter.fig)


def summarize(output, plots=False):
    output = Path(output).expanduser().resolve()
    rows = collect(output)
    if not rows:
        return
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Comparison table: {output / 'comparison.csv'}")
    for row in rows:
        print(
            f"{row['method']:22} seed={row['seed']:3} {row['status']:12} "
            f"evals={row['objective_evals']} logZ={row['logz']} +/- {row['logz_err']}"
        )
    if plots:
        make_plots(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    summarize(args.output_dir, plots=args.plots)
