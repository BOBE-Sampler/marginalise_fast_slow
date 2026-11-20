"""Summarize a Clipy rotation comparison and plot objective evaluations.

Writes comparison.csv (every run, including failed and unconverged ones) and,
with --eval-plot, <model>_kernel_rotation_objective_evaluations.pdf in the
style of the paper's nrun_nrunrun figure, followed by a mean/median table.

    python summarize_rotation_comparison.py Clipy_Planck_nrun_nrunrun_marginalized.yaml --eval-plot

The model can be given as its YAML or its short key (e.g. nrun_nrunrun). The
plot and table use the first five seeds by default; --all-seeds uses all.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from run_rotation_comparison import (
    CLASSIFIERS,
    DEFAULT_SEEDS,
    METHODS,
    default_output,
    model_key,
)

# The plot defaults to the first five seeds of the runner's seed list;
# --all-seeds includes the later ones too.
DEFAULT_PLOT_SEEDS = DEFAULT_SEEDS[:5]
EVAL_PLOT_LABELS = {
    "no_rotation": "No rotation",
    "static_lcdm": "Static\n(LCDM)",
    "adaptive_no_initial": "Adaptive\n(no initial)",
    "adaptive_lcdm": "Adaptive\n(LCDM initial)",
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


def study_info(output):
    """(model key, 'LCDM + <extension labels>' title) from a stored config."""
    for entry in json.loads((output / "manifest.json").read_text()):
        path = Path(entry["config"])
        if path.is_file():
            config = json.loads(path.read_text())
            labels = config["extension_labels"]
            title = r"$\Lambda\mathrm{CDM} + " + " + ".join(labels) + "$"
            return config["model_key"], title
    model = output.name.split("_rotation_comparison")[0]
    return model, model


def plot_rows(rows, seeds):
    """Rows for the plot: only `seeds`, or all when None."""
    if seeds is None:
        return rows
    print(f"Plotting seeds {list(seeds)} (use --all-seeds for every seed)")
    return [r for r in rows if r["seed"] in seeds]


def plot_objective_evaluations(output, rows):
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
    for row in rows:
        if row["status"] != "converged":
            print(
                f"Not plotted ({row['status']}): {row['method']}"
                f" seed {row['seed']}"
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
        unconverged = statuses.count("unconverged")
        table.append(
            (method, values, unconverged,
             len(statuses) - len(values) - unconverged)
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
    model, title = study_info(output)
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    handles = [
        Line2D([], [], marker="o", linestyle="none", color="0.5",
               alpha=0.6, markersize=9, markeredgewidth=0,
               label="Individual seeds"),
        Line2D([], [], marker="x", linestyle="none", color="k",
               markersize=14, markeredgewidth=3, label="Median"),
        Line2D([], [], marker="d", linestyle="none", color="k",
               markersize=14, label="Mean"),
    ]
    axis.legend(handles=handles, loc="upper right")
    figure.tight_layout()
    path = output / f"{model}_kernel_rotation_objective_evaluations.pdf"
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


def summarize(output, eval_plot=False, seeds=None, plots=None):
    """Write comparison.csv for every run; the plot uses only `seeds` if given.

    `plots` is accepted for the runner's call signature and ignored: this
    example has no corner plots.
    """
    output = Path(output).expanduser().resolve()
    rows = collect(output)
    if not rows:
        return rows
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
    if eval_plot:
        plot_objective_evaluations(output, plot_rows(rows, seeds))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "model",
        help="extended-model YAML or its short key, e.g. nrun_nrunrun",
    )
    parser.add_argument("--clf-type", choices=CLASSIFIERS, default="svm")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Default: the comparison directory for the model and --clf-type",
    )
    parser.add_argument(
        "--eval-plot",
        action="store_true",
        help="Write the objective-evaluations plot and mean/median table",
    )
    parser.add_argument(
        "--all-seeds",
        action="store_true",
        help=f"Plot every seed (default: the first five, {DEFAULT_PLOT_SEEDS})",
    )
    args = parser.parse_args(argv)
    model = (
        model_key(args.model)
        if args.model.endswith((".yaml", ".yml"))
        else args.model
    )
    output = args.output_dir or default_output(model, args.clf_type)
    if not (output / "manifest.json").is_file():
        parser.error(f"No comparison manifest in {output}")
    summarize(
        output,
        eval_plot=args.eval_plot,
        seeds=None if args.all_seeds else DEFAULT_PLOT_SEEDS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
