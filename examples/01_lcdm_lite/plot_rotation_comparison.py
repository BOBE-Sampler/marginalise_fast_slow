"""Plot converged w0wa rotation runs in the Clipy seed-comparison style.

Read BOBE summaries directly, so the plot can be refreshed while the launcher
is still running. Circles show seeds, crosses the median, and diamonds the
mean. Incomplete and unconverged runs never enter these statistics.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "results/rotation_comparison"
METHODS = {
    "no_rotation": ("No rotation", "C0"),
    "static_lcdm": ("Static\n(LCDM)", "C1"),
    "adaptive_no_initial": ("Adaptive\n(no initial)", "C2"),
    "adaptive_lcdm": ("Adaptive\n(LCDM initial)", "C3"),
}
DEFAULT_TITLE = r"$w_0w_a$CDM: Planck-lite + DESI DR2"


def collect_counts(results_dir, seeds=None, matched_seeds=False):
    """Return sorted (seed, evaluation count) pairs for converged runs only."""
    selected = None if seeds is None else set(seeds)
    data = {method: [] for method in METHODS}
    messages = []
    for method in METHODS:
        directory = results_dir / "w0wa" / method
        for seed_dir in directory.glob("seed_*"):
            try:
                seed = int(seed_dir.name.removeprefix("seed_"))
            except ValueError:
                continue
            if selected is not None and seed not in selected:
                continue
            path = (
                seed_dir / f"Planck_lite_DESIDR2_w0wa_seed_{seed}_summary.json"
            )
            if not path.is_file():
                messages.append(f"No summary yet: {seed_dir}")
                continue
            try:
                summary = json.loads(path.read_text())
            except (OSError, ValueError) as error:
                messages.append(
                    f"Skipping unreadable summary: {path} ({error})"
                )
                continue
            if not isinstance(summary, dict):
                messages.append(f"Skipping invalid summary: {path}")
                continue
            if summary.get("convergence", {}).get("converged") is not True:
                messages.append(f"Skipping non-converged result: {path}")
                continue
            count = summary.get("gp_info", {}).get("total_objective_evals")
            if (
                isinstance(count, bool)
                or not isinstance(count, (int, float))
                or not math.isfinite(count)
                or count <= 0
                or int(count) != count
            ):
                messages.append(
                    f"Skipping invalid objective evaluation count: {path}"
                )
                continue
            data[method].append((seed, int(count)))
        data[method].sort()

    if matched_seeds:
        common = set.intersection(
            *({seed for seed, _ in rows} for rows in data.values())
        )
        data = {
            method: [(seed, count) for seed, count in rows if seed in common]
            for method, rows in data.items()
        }
        messages.append(
            f"Seeds converged for all four methods: {sorted(common)}"
        )
    if not any(data.values()):
        detail = " shared by all four methods" if matched_seeds else ""
        raise ValueError(
            f"No converged results{detail} found under {results_dir}"
        )
    return data, messages


def print_statistics(data):
    print(
        f"{'Method':22} {'N':>3} {'Median':>8} {'Mean':>8}  Seeds -> evaluations"
    )
    for method, rows in data.items():
        counts = [count for _, count in rows]
        if counts:
            print(
                f"{method:22} {len(counts):3d} {np.median(counts):8.1f} "
                f"{np.mean(counts):8.1f}  "
                + ", ".join(f"{seed} -> {count}" for seed, count in rows)
            )
        else:
            print(f"{method:22} {0:3d} {'-':>8} {'-':>8}  No converged results")
    seed_sets = [{seed for seed, _ in rows} for rows in data.values()]
    if any(seeds != seed_sets[0] for seeds in seed_sets[1:]):
        print(
            "Available converged seeds differ by method; use --matched-seeds for a common subset."
        )


def create_plot(data, output, title=DEFAULT_TITLE):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    style = {
        "font.size": 15,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": True,
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        for position, (method, (_, color)) in enumerate(METHODS.items()):
            counts = np.asarray(
                [count for _, count in data[method]], dtype=float
            )
            if not len(counts):
                ax.text(
                    position,
                    0.45,
                    "No converged\nresults",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="0.55",
                )
                continue
            offsets = (
                np.linspace(-0.08, 0.08, len(counts))
                if len(counts) > 1
                else np.zeros(1)
            )
            ax.scatter(
                position + offsets,
                counts,
                s=55,
                color=color,
                alpha=0.28,
                edgecolors="none",
                zorder=2,
            )
            ax.scatter(
                position,
                np.median(counts),
                s=120,
                marker="x",
                color=color,
                linewidths=3.0,
                zorder=4,
            )
            ax.scatter(
                position,
                np.mean(counts),
                s=120,
                marker="d",
                color=color,
                linewidths=3.0,
                zorder=3,
            )
        ax.scatter(
            [],
            [],
            s=55,
            color="k",
            alpha=0.28,
            edgecolors="none",
            label="Individual seeds",
        )
        ax.scatter(
            [], [], s=150, marker="x", color="k", linewidths=2.5, label="Median"
        )
        ax.scatter(
            [], [], s=150, marker="d", color="k", linewidths=2.5, label="Mean"
        )
        ax.set_xticks(
            range(len(METHODS)), [label for label, _ in METHODS.values()]
        )
        ax.set_ylabel("Objective evaluations")
        ax.set_title(title)
        ax.set_xlim(-0.5, len(METHODS) - 0.5)
        ax.set_ylim(bottom=max(0, ax.get_ylim()[0]))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=True, loc="best")
        fig.tight_layout()
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--output",
        type=Path,
        help="output PDF path (default: RESULTS/w0wa_kernel_rotation_objective_evaluations.pdf)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="restrict to these seeds; otherwise use all available",
    )
    parser.add_argument(
        "--matched-seeds",
        action="store_true",
        help="use only seeds converged for all four methods",
    )
    parser.add_argument("--title", default=DEFAULT_TITLE)
    args = parser.parse_args(argv)
    results = args.results_dir.expanduser().resolve()
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else results / "w0wa_kernel_rotation_objective_evaluations.pdf"
    )
    if output.suffix.lower() != ".pdf":
        parser.error("--output must have a .pdf extension")
    try:
        data, messages = collect_counts(results, args.seeds, args.matched_seeds)
    except ValueError as error:
        parser.error(str(error))
    for message in messages:
        print(message)
    print_statistics(data)
    create_plot(data, output, args.title)
    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
