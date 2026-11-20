"""Summarize rotation runs, retaining failed and unconverged cases."""

import argparse
import csv
import json
import math
from pathlib import Path

from run_rotation_comparison import (
    CLASSIFIERS,
    METHODS,
    PARAMETERS,
    default_output,
    parser as run_parser,
    read_names,
)

# The plots default to the first five seeds of the run script's seed list
# (the original comparison); --all-seeds includes the later ones too.
DEFAULT_PLOT_SEEDS = run_parser().get_default("seeds")[:5]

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


EVAL_PLOT_LABELS = {
    "no_rotation": "No rotation",
    "static_lcdm": "Static\n(LCDM)",
    "adaptive_no_initial": "Adaptive\n(no initial)",
    "adaptive_lcdm": "Adaptive\n(LCDM initial)",
}


def plot_objective_evaluations(output, rows, filename="objective_evaluations.pdf"):
    """Per-seed objective evaluations to convergence, one column per method.

    Matches the paper's nrun_nrunrun_kernel_rotation_objective_evaluations
    figure: pale per-seed points, median (x) and mean (diamond) in each
    method's colour, legend inside the axes. Only converged runs are plotted;
    any others are listed on stdout so they are not silently dropped.
    """
    import shutil

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    # Per-method colours (C0-C3) as in the paper's nrun_nrunrun figure; the
    # legend uses neutral grey/black markers.
    legend_seed, legend_stat = "0.5", "k"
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
    skipped = [r for r in rows if r["status"] != "converged"]
    for row in skipped:
        print(
            f"Not plotted ({row['status']}): {row['method']} seed {row['seed']}"
        )
    rng = np.random.default_rng(0)
    figure, axis = plt.subplots(figsize=(10.5, 4.5))
    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    table = []
    for index, method in enumerate(methods):
        color = f"C{METHODS.index(method)}"
        values = np.array(
            [
                r["objective_evals"]
                for r in rows
                if r["method"] == method
                and r["status"] == "converged"
                and r["objective_evals"] is not None
            ]
        )
        statuses = [r["status"] for r in rows if r["method"] == method]
        table.append(
            (method, values, statuses.count("unconverged"),
             len(statuses) - len(values) - statuses.count("unconverged"))
        )
        if not len(values):
            continue
        axis.scatter(
            index + rng.uniform(-0.08, 0.08, len(values)),
            values,
            s=60,
            color=color,
            alpha=0.3,
            linewidths=0,
            zorder=2,
        )
        axis.scatter(
            index, np.median(values), marker="x", s=200, color=color,
            linewidths=3, zorder=3,
        )
        axis.scatter(
            index, values.mean(), marker="d", s=200, color=color, zorder=3
        )
    axis.set_xticks(range(len(methods)))
    axis.set_xticklabels([EVAL_PLOT_LABELS[m] for m in methods])
    axis.set_xlim(-0.5, len(methods) - 0.5)
    axis.set_ylabel("Objective evaluations")
    axis.set_title(r"$w_0 w_a\mathrm{CDM}$")
    axis.grid(axis="y", alpha=0.25)
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=legend_seed,
               alpha=0.6, markersize=9, markeredgewidth=0,
               label="Individual seeds"),
        Line2D([], [], marker="x", linestyle="none", color=legend_stat,
               markersize=14, markeredgewidth=3, label="Median"),
        Line2D([], [], marker="d", linestyle="none", color=legend_stat,
               markersize=14, label="Mean"),
    ]
    axis.legend(handles=handles, loc="upper right")
    figure.tight_layout()
    path = output / filename
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    plt.rcdefaults()
    print(f"Objective-evaluation plot: {path}")
    print_evaluation_table(table)
    return path


def print_evaluation_table(table):
    """Mean/median objective evaluations over converged runs, per method."""
    import numpy as np

    print("\nObjective evaluations, converged runs only")
    print("(unconverged = hit max_evals; unfinished = pending, running or failed)")
    header = (f"{'Method':22} {'Converged':>9} {'Unconverged':>11}"
              f" {'Unfinished':>10} {'Mean':>8} {'Median':>8} {'Min':>6}"
              f" {'Max':>6}")
    print(header)
    print("-" * len(header))
    for method, values, unconverged, unfinished in table:
        counts = f"{method:22} {len(values):>9} {unconverged:>11} {unfinished:>10}"
        if len(values):
            print(f"{counts} {values.mean():8.1f}"
                  f" {float(np.median(values)):8.1f} {values.min():6.0f}"
                  f" {values.max():6.0f}")
        else:
            print(f"{counts} {'-':>8} {'-':>8} {'-':>6} {'-':>6}")


def plot_rows(rows, seeds):
    """Rows for the plots: only `seeds` (in run order), or all when None."""
    if seeds is None:
        return rows
    selected = [r for r in rows if r["seed"] in seeds]
    print(f"Plotting seeds {list(seeds)} (use --all-seeds for every seed)")
    return selected


def summarize(output, plots=False, seeds=None):
    """Write comparison.csv for every run; plots use only `seeds` if given."""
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
        selected = plot_rows(rows, seeds)
        make_plots(output, selected)
        plot_objective_evaluations(output, selected)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clf-type", choices=CLASSIFIERS, default="svm")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Default: the comparison directory for --clf-type",
    )
    parser.add_argument("--plots", action="store_true")
    parser.add_argument(
        "--eval-plot",
        action="store_true",
        help="Only write the objective-evaluations plot (no GetDist plots)",
    )
    parser.add_argument(
        "--all-seeds",
        action="store_true",
        help=f"Plot every seed (default: the first five, {DEFAULT_PLOT_SEEDS})",
    )
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = default_output(args.clf_type)
    seeds = None if args.all_seeds else DEFAULT_PLOT_SEEDS
    rows = summarize(args.output_dir, plots=args.plots, seeds=seeds)
    if args.eval_plot and not args.plots and rows:
        plot_objective_evaluations(
            args.output_dir.expanduser().resolve(), plot_rows(rows, seeds)
        )
