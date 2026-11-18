"""Launch matched w0wa Planck-lite + DESI DR2 rotation tests sequentially.

Additional options are forwarded to run_bobe_covariance_rotation.py. Each run
uses the current Python interpreter in a fresh process; no worker-config option
is used. Logs and a comparison.csv are written under --output-dir.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import run_bobe_covariance_rotation as runner


def validate_comparison(configs):
    """Prevent comparisons mixing evaluation controls or covariance sources."""
    common = source = controls = None
    for config in configs:
        bobe = deepcopy(config["bobe"])
        for key in ("seed", "save_dir", "likelihood_name"):
            bobe.pop(key)
        rotation = bobe["gp_kwargs"].pop("kernel_rotation", None)
        signature = (config["cobaya"], config["run"], bobe)
        if common is not None and signature != common:
            raise ValueError(
                "Comparison settings differ; use a separate --output-dir"
            )
        common = signature
        if config["covariance_source"] is not None:
            if source is not None and config["covariance_source"] != source:
                raise ValueError(
                    "LCDM covariance sources differ within the comparison"
                )
            source = config["covariance_source"]
        if rotation and rotation["max_updates"] > 0:
            for key in (
                "initial_covariance",
                "initial_dims",
                "covariance_space",
            ):
                rotation.pop(key, None)
            if controls is not None and rotation != controls:
                raise ValueError(
                    "Adaptive controls differ within the comparison"
                )
            controls = rotation


def build_plan(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[11, 23, 42, 71, 101]
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=runner.METHODS,
        default=list(runner.METHODS),
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="refresh comparison.csv without running BOBE",
    )
    args, forwarded = parser.parse_known_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(
        args.methods
    ):
        parser.error("Seeds and methods must be unique")
    single = runner.build_parser()
    common = single.parse_args(forwarded)
    common.summarize_only = args.summarize_only
    if args.summarize_only:
        return common, []
    if common.model != "w0wa" or any(
        option.split("=")[0] in ("--seed", "--method") for option in forwarded
    ):
        parser.error(
            "The comparison uses w0wa; select runs with --seeds and --methods"
        )
    plan = []
    try:
        for seed in args.seeds:
            for method in args.methods:
                options = ["--seed", str(seed), "--method", method, *forwarded]
                parsed = single.parse_args(options)
                config = runner.build_config(parsed)
                runner.check_existing(config, parsed.resume)
                plan.append((options, config))
        existing = [
            json.loads(path.read_text())
            for path in common.output_dir.expanduser()
            .resolve()
            .glob("w0wa/*/seed_*/config.json")
        ]
        validate_comparison([config for _, config in plan] + existing)
    except (OSError, ValueError, IndexError) as error:
        parser.error(str(error))
    return common, plan


def summarize(output):
    """Include every saved run, retaining unconverged/incomplete results."""
    columns = [
        "method",
        "seed",
        "converged",
        "objective_evals",
        "runtime_hours",
        "logz",
        "logz_err",
        "kernel_rotation_updates",
        "termination_reason",
        "result_root",
    ]
    rows = []
    for path in sorted((output / "w0wa").glob("*/seed_*/config.json")):
        config = json.loads(path.read_text())
        root = runner.result_root(config)
        summary_path = Path(f"{root}_summary.json")
        summary = (
            json.loads(summary_path.read_text())
            if summary_path.is_file()
            else {}
        )
        convergence = summary.get("convergence", {})
        gp = summary.get("gp_info", {})
        evidence = summary.get("evidence", {})
        row = {
            "method": config["method"],
            "seed": config["seed"],
            "converged": convergence.get("converged", False),
            "objective_evals": gp.get("total_objective_evals"),
            "runtime_hours": summary.get("run_info", {}).get("runtime_hours"),
            "logz": evidence.get("logz"),
            "logz_err": evidence.get("logz_err"),
            "kernel_rotation_updates": gp.get("kernel_rotation_update_count"),
            "termination_reason": convergence.get(
                "termination_reason", "incomplete"
            ),
            "result_root": str(root),
        }
        for key, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                row[key] = None
        rows.append(row)
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    common, plan = build_plan(argv)
    if common.summarize_only:
        output = common.output_dir.expanduser().resolve()
        if not output.is_dir():
            raise SystemExit(f"Output directory does not exist: {output}")
        summarize(output)
        print(f"Comparison table: {output / 'comparison.csv'}")
        return 0
    print(f"Python: {sys.executable}\nRuns: {len(plan)}", flush=True)
    for _, config in plan:
        print(
            f"{config['method']:22} seed={config['seed']}: {runner.result_root(config)}"
        )
    if common.dry_run:
        print(
            "Dry run complete; no files written and no likelihoods evaluated."
        )
        return 0
    output = common.output_dir.expanduser().resolve()
    try:
        for options, config in plan:
            directory = Path(config["bobe"]["save_dir"])
            if runner.check_existing(config, common.resume) == "converged":
                print(f"Already converged: {directory}", flush=True)
                continue
            directory.mkdir(parents=True, exist_ok=True)
            # The audit config also records failed initialization attempts.
            (directory / "config.json").write_text(
                json.dumps(config, indent=2, allow_nan=False) + "\n"
            )
            log_path = directory / "run.log"
            print(
                f"Running {config['method']} seed {config['seed']}; log: {log_path}",
                flush=True,
            )
            with log_path.open("a") as stream:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(Path(runner.__file__).resolve()),
                        *options,
                        "--resume",
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
    finally:
        output.mkdir(parents=True, exist_ok=True)
        summarize(output)
    print(f"Comparison table: {output / 'comparison.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
