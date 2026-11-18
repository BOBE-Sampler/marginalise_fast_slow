"""Run one Planck-lite + DESI DR2 BOBE kernel-rotation test.

Uses the cov-rotation branch's direct CLI structure: one invocation calls BOBE
once. The companion comparison launcher runs methods/seeds in fresh processes.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path

# Configure host devices before any BOBE/JAX import.
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "results/rotation_comparison"
LCDM_PARAMETERS = ("omch2", "logA", "ns", "H0", "ombh2", "tau")
METHODS = ("no_rotation", "static_lcdm", "adaptive_no_initial", "adaptive_lcdm")
DEFAULT_LCDM_ROOT = HERE / "results/Planck_lite_LCDM"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_covariance(covariance, names):
    """Select the shared LCDM block by name, in physical coordinates."""
    if len(names) != len(set(names)) or not set(LCDM_PARAMETERS) <= set(names):
        raise ValueError(
            f"Covariance must contain unique names including {LCDM_PARAMETERS}"
        )
    covariance = np.asarray(covariance)
    if covariance.shape != (len(names), len(names)):
        raise ValueError("Covariance shape does not match its parameter names")
    columns = [names.index(name) for name in LCDM_PARAMETERS]
    covariance = covariance[np.ix_(columns, columns)]
    if not np.isfinite(covariance).all():
        raise ValueError("Covariance must be finite")
    if not np.allclose(covariance, covariance.T, rtol=1e-8, atol=1e-15):
        raise ValueError("Covariance must be symmetric")
    covariance = (covariance + covariance.T) / 2
    if np.linalg.eigvalsh(covariance)[0] <= 0:
        raise ValueError("Covariance must be positive definite")
    return covariance


def load_covariance(args):
    if args.lcdm_covmat is not None:
        path = args.lcdm_covmat.expanduser().resolve()
        header = path.read_text().splitlines()[0]
        if not header.startswith("#"):
            raise ValueError(
                "Cobaya .covmat needs a '# name1 name2 ...' header"
            )
        covariance = select_covariance(
            np.loadtxt(path, ndmin=2), header[1:].split()
        )
        return covariance, {"covmat": str(path), "sha256": file_hash(path)}

    root = args.lcdm_root.expanduser().resolve()
    summary_path = Path(f"{root}_summary.json")
    if not summary_path.is_file() or not json.loads(
        summary_path.read_text()
    ).get("convergence", {}).get("converged"):
        raise ValueError(
            f"A converged LCDM reference is required at {root}. "
            "Supply --lcdm-root /path/to/reference or --lcdm-covmat /path/to/matrix."
        )
    chain_path, names_path = Path(f"{root}.txt"), Path(f"{root}.paramnames")
    names = [
        line.split()[0].removesuffix("*")
        for line in names_path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(names) != len(set(names)) or not set(LCDM_PARAMETERS) <= set(names):
        raise ValueError(
            "LCDM reference is missing parameters or has duplicate names"
        )
    chain = np.loadtxt(chain_path, ndmin=2)
    if chain.shape[1] != len(names) + 2:
        raise ValueError("LCDM chain columns do not match .paramnames")
    values = chain[:, [2 + names.index(name) for name in LCDM_PARAMETERS]]
    weights = chain[:, 0]
    valid = (
        (weights > 0) & np.isfinite(weights) & np.isfinite(values).all(axis=1)
    )
    values, weights = values[valid], weights[valid]
    if len(weights) < len(LCDM_PARAMETERS) + 1:
        raise ValueError("LCDM reference has too few valid weighted samples")
    weights = weights / weights.max()
    weights /= weights.sum()
    centred = values - np.sum(values * weights[:, None], axis=0)
    covariance = (centred * weights[:, None]).T @ centred
    return select_covariance(covariance, list(LCDM_PARAMETERS)), {
        "chain": str(chain_path),
        "chain_sha256": file_hash(chain_path),
        "names_sha256": file_hash(names_path),
        "summary_sha256": file_hash(summary_path),
        "valid_samples": len(weights),
        "effective_samples": float(1 / (weights @ weights)),
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("w0wa", "lcdm"), default="w0wa")
    parser.add_argument("--method", choices=METHODS, default="adaptive_lcdm")
    parser.add_argument(
        "--yaml", type=Path, help="override the selected model YAML"
    )
    parser.add_argument(
        "--lcdm-root",
        type=Path,
        help=f"converged LCDM chain root, without .txt (default: {DEFAULT_LCDM_ROOT})",
    )
    parser.add_argument("--lcdm-covmat", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-cobaya-init", type=int, default=16)
    parser.add_argument("--n-sobol-init", type=int, default=32)
    parser.add_argument("--min-evals", type=int, default=50)
    parser.add_argument("--max-evals", type=int, default=750)
    parser.add_argument(
        "--clf-type", choices=("ellipsoid", "svm", "nn"), default="ellipsoid"
    )
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--logz-threshold", type=float, default=0.5)
    parser.add_argument("--rotation-update-step", type=int, default=2)
    parser.add_argument("--rotation-max-updates", type=int, default=10)
    parser.add_argument("--rotation-kl-threshold", type=float, default=0.1)
    parser.add_argument("--rotation-acq-threshold", type=float)
    parser.add_argument("--num-hmc-warmup", type=int, default=1024)
    parser.add_argument("--num-hmc-samples", type=int, default=4096)
    parser.add_argument("--num-chains", type=int, default=4)
    parser.add_argument("--mc-points-size", type=int, default=512)
    return parser


def build_config(args):
    for key in (
        "min_evals",
        "max_evals",
        "batch_size",
        "rotation_update_step",
        "num_hmc_warmup",
        "num_hmc_samples",
        "num_chains",
        "mc_points_size",
    ):
        if getattr(args, key) < 1:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    if args.n_cobaya_init < 0 or args.n_sobol_init < 2:
        raise ValueError(
            "Need non-negative Cobaya points and at least 2 Sobol points"
        )
    if (
        args.min_evals > args.max_evals
        or args.max_evals < args.n_cobaya_init + args.n_sobol_init
    ):
        raise ValueError(
            "Evaluation limits must cover initialization and min-evals"
        )
    if not 0 <= args.seed < 2**32 or args.rotation_max_updates < 0:
        raise ValueError(
            "Seed must be uint32 and rotation-max-updates non-negative"
        )
    for key in (
        "logz_threshold",
        "rotation_kl_threshold",
        "rotation_acq_threshold",
    ):
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(
                f"--{key.replace('_', '-')} must be finite and non-negative"
            )
    if args.logz_threshold == 0:
        raise ValueError("logz-threshold must be positive")
    if args.method.startswith("adaptive") and args.rotation_max_updates == 0:
        raise ValueError("Adaptive methods require rotation-max-updates > 0")
    if args.lcdm_root is not None and args.lcdm_covmat is not None:
        raise ValueError("Choose either --lcdm-root or --lcdm-covmat")
    source = (
        (
            args.yaml
            or HERE
            / (
                "w0wa_lite_DESIDR2.yaml"
                if args.model == "w0wa"
                else "LCDM_lite_DESIDR2.yaml"
            )
        )
        .expanduser()
        .resolve()
    )
    model = yaml.safe_load(source.read_text())
    model.pop("sampler", None)
    model.pop("output", None)
    names = [
        k
        for k, v in model["params"].items()
        if isinstance(v, dict) and "prior" in v
    ]
    expected = set(LCDM_PARAMETERS) | (
        {"w", "wa"} if args.model == "w0wa" else set()
    )
    if set(names) != expected:
        raise ValueError(
            f"Expected sampled parameters {sorted(expected)}; found {names}"
        )
    directory = (
        args.output_dir.expanduser().resolve()
        / args.model
        / args.method
        / f"seed_{args.seed}"
    )
    gp = {
        "lengthscale_prior": None,
        "lengthscale_bounds": [0.01, 4.0],
        "noise": 1e-4,
    }
    provenance = None
    if args.method != "no_rotation":
        rotation = {
            "update_dims": list(range(len(names))),
            "update_step": args.rotation_update_step,
            "max_updates": (
                0 if args.method == "static_lcdm" else args.rotation_max_updates
            ),
            "kl_threshold": args.rotation_kl_threshold,
        }
        if args.rotation_acq_threshold is not None:
            rotation["acq_threshold"] = args.rotation_acq_threshold
        if args.method in ("static_lcdm", "adaptive_lcdm"):
            # The reference is independent of the comparison output location.
            if args.lcdm_root is None:
                args = deepcopy(args)
                args.lcdm_root = DEFAULT_LCDM_ROOT
            covariance, provenance = load_covariance(args)
            rotation.update(
                initial_covariance=covariance.tolist(),
                initial_dims=[names.index(name) for name in LCDM_PARAMETERS],
                covariance_space="physical",
            )
        gp["kernel_rotation"] = rotation
    return {
        "model": args.model,
        "method": args.method,
        "seed": args.seed,
        "source_yaml": str(source),
        "source_sha256": file_hash(source),
        "cobaya": model,
        "covariance_source": provenance,
        "bobe": {
            "likelihood_name": f"Planck_lite_DESIDR2_{args.model}_seed_{args.seed}",
            "save_dir": str(directory),
            "save": True,
            "verbosity": "INFO",
            "n_cobaya_init": args.n_cobaya_init,
            "n_sobol_init": args.n_sobol_init,
            "optimizer": "scipy",
            "gp_kwargs": gp,
            "use_clf": True,
            "clf_type": args.clf_type,
            "seed": args.seed,
        },
        "run": {
            "acq": "wipstd",
            "min_evals": args.min_evals,
            "max_evals": args.max_evals,
            "max_gp_size": 1000,
            "convergence_n_iters": 2,
            "fit_n_points": 10,
            "batch_size": args.batch_size,
            "ns_n_points": 10,
            "num_hmc_warmup": args.num_hmc_warmup,
            "num_hmc_samples": args.num_hmc_samples,
            "num_chains": args.num_chains,
            "mc_points_size": args.mc_points_size,
            "logz_threshold": args.logz_threshold,
            "do_final_ns": False,
        },
    }


def result_root(config):
    return Path(config["bobe"]["save_dir"]) / config["bobe"]["likelihood_name"]


def check_existing(config, resume):
    directory = Path(config["bobe"]["save_dir"])
    if not directory.exists() or not any(directory.iterdir()):
        return "new"
    if not resume:
        raise ValueError(
            f"Existing output at {directory}; use --resume or another --output-dir"
        )
    path = directory / "config.json"
    if not path.is_file() or json.loads(path.read_text()) != config:
        raise ValueError(f"Resume settings differ or config is missing: {path}")
    summary = Path(f"{result_root(config)}_summary.json")
    if (
        summary.is_file()
        and json.loads(summary.read_text())
        .get("convergence", {})
        .get("converged")
        is True
    ):
        return "converged"
    return "resume" if Path(f"{result_root(config)}.pkl").is_file() else "retry"


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = build_config(args)
        state = check_existing(config, args.resume)
    except (OSError, ValueError, IndexError) as error:
        parser.error(str(error))
    print(
        f"Model: {config['source_yaml']}\nMethod: {args.method}; seed: {args.seed}; state: {state}"
    )
    print(f"Output: {result_root(config)}")
    display = deepcopy(config["bobe"]["gp_kwargs"].get("kernel_rotation"))
    if display and "initial_covariance" in display:
        display["initial_covariance"] = (
            "6x6 physical LCDM covariance (validated)"
        )
    print("kernel_rotation:", json.dumps(display))
    if args.dry_run or state == "converged":
        return 0

    print(f"XLA_FLAGS: {os.environ['XLA_FLAGS']}", flush=True)
    from BOBE import BOBE
    import jax

    if args.num_chains == 1 and jax.device_count() != 1:
        parser.error(
            "One chain requires setting the XLA device count at the top of this script to 1"
        )
    directory = Path(config["bobe"]["save_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n"
    )
    analysis = BOBE(
        loglikelihood=deepcopy(config["cobaya"]),
        confidence_for_unbounded=0.9999995,
        resume=state == "resume",
        resume_file=str(result_root(config)),
        **config["bobe"],
    )
    analysis.run(**config["run"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
