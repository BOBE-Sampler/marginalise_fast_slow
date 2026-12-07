"""Compare four BOBE kernel-rotation methods for any extended Clipy Planck model.

Pass an extended-model YAML in the usual style of this example, e.g.

    python run_rotation_comparison.py Clipy_Planck_nrun_nrunrun_marginalized.yaml

The base parameters are the sampled parameters of the LCDM YAML
(Clipy_Planck_LCDM_marginalized.yaml); every other sampled parameter of the
extended YAML is an extension. For each seed four runs are made:

  no_rotation          plain kernel
  static_lcdm          fixed rotation from the LCDM posterior covariance
  adaptive_no_initial  identity start, posterior-driven rotation updates
  adaptive_lcdm        LCDM covariance start, posterior-driven updates

The LCDM covariance is read from a finished BOBE LCDM run (--lcdm-root,
default results/Clipy_Planck_LCDM_marginalized, made by run_bobe.py).

Each run uses a fresh subprocess of the same interpreter, avoiding shared
JAX/model state. --dry-run validates the full plan without writing files.
--clf-type picks BOBE's classifier; each model and classifier writes to its
own comparison directory (see default_output), so studies never share a
manifest or resume each other.
"""

from __future__ import annotations
import os
num_threads=os.environ.get("NUM_THREADS", "1")
os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={num_threads}" #modify per requirements

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_LCDM_YAML = HERE / "Clipy_Planck_LCDM_marginalized.yaml"
DEFAULT_LCDM_ROOT = HERE / "results/Clipy_Planck_LCDM_marginalized"
METHODS = ["no_rotation", "static_lcdm", "adaptive_no_initial", "adaptive_lcdm"]
CLASSIFIERS = ["svm", "ellipsoid", "nn"]
DEFAULT_SEEDS = [11, 23, 42, 71, 101, 285, 394, 638, 743, 867]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    """Atomically replace small metadata files."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_names(path):
    names = [
        line.split()[0].removesuffix("*")
        for line in Path(path).read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not names or len(names) != len(set(names)):
        raise ValueError(f"Empty or duplicate parameter names: {path}")
    return names


def resolve_yaml(value):
    """Resolve a YAML relative to the current or the example directory."""
    supplied = Path(value).expanduser()
    for candidate in (supplied,) if supplied.is_absolute() else (
        supplied, HERE / supplied
    ):
        if candidate.is_file():
            return candidate.resolve()
    raise argparse.ArgumentTypeError(f"Cobaya YAML file not found: {value}")


def model_key(yaml_path):
    """Short model name: Clipy_Planck_nrun_nrunrun_marginalized -> nrun_nrunrun."""
    stem = Path(yaml_path).stem
    return stem.removeprefix("Clipy_Planck_").removesuffix("_marginalized")


def default_output(model, clf_type="svm"):
    """Comparison directory for one model and classifier type."""
    suffix = "" if clf_type == "svm" else f"_{clf_type}"
    return HERE / "results" / f"{model}_rotation_comparison{suffix}"


def sampled_parameters(info):
    """Sampled parameter names in YAML order (those with a prior)."""
    return [
        name
        for name, value in info["params"].items()
        if isinstance(value, dict) and "prior" in value
    ]


def load_covariance(root, parameters):
    """Weighted population covariance of `parameters`, in that order.

    Input is a BOBE/GetDist posterior export, not a raw unburned MCMC chain.
    Append suffixes so chain roots containing dots are preserved.
    """
    root = Path(root).expanduser().resolve()
    chain_path, names_path = Path(f"{root}.txt"), Path(f"{root}.paramnames")
    if not (chain_path.is_file() and names_path.is_file()):
        raise ValueError(
            f"LCDM result not found at {root}.txt/.paramnames. Run"
            " 'python run_bobe.py Clipy_Planck_LCDM_marginalized.yaml' first,"
            " pass --lcdm-root, or use --methods no_rotation"
            " adaptive_no_initial"
        )
    names = read_names(names_path)
    missing = set(parameters) - set(names)
    if missing:
        raise ValueError(f"LCDM chain missing parameters: {sorted(missing)}")
    chain = np.loadtxt(chain_path, ndmin=2)
    if chain.shape[1] != len(names) + 2:
        raise ValueError("LCDM chain columns do not match its .paramnames file")
    values = chain[:, [2 + names.index(name) for name in parameters]]
    weights = chain[:, 0]
    valid = np.isfinite(weights) & (weights > 0)
    valid &= np.all(np.isfinite(values), axis=1)
    values, weights = values[valid], weights[valid]
    if len(weights) < 2:
        raise ValueError("LCDM chain needs at least two valid weighted samples")
    weights = weights / weights.max()
    weights /= weights.sum()
    delta = values - np.sum(weights[:, None] * values, axis=0)
    covariance = (delta * weights[:, None]).T @ delta
    covariance = (covariance + covariance.T) / 2
    if (
        not np.isfinite(covariance).all()
        or np.linalg.eigvalsh(covariance)[0] <= 0
    ):
        raise ValueError("LCDM covariance must be finite and positive definite")
    provenance = {
        "root": str(root),
        "parameters": list(parameters),
        "chain_sha256": digest(chain_path),
        "paramnames_sha256": digest(names_path),
        "valid_samples": len(weights),
        "effective_samples": float(1 / (weights @ weights)),
    }
    return covariance.tolist(), provenance


def rotation_config(method, names, base, covariance, args):
    if method == "no_rotation":
        return None
    if method == "static_lcdm":
        return {
            "covariance": covariance,
            "initial_dims": [names.index(name) for name in base],
        }
    config = {
        "update_step": args.rotation_update_step,
        "max_updates": args.rotation_max_updates,
        "kl_threshold": args.rotation_kl_threshold,
    }
    if args.rotation_acq_threshold is not None:
        config["acq_threshold"] = args.rotation_acq_threshold
    if method == "adaptive_lcdm":
        config.update(
            covariance=covariance,
            initial_dims=[names.index(name) for name in base],
        )
    return config


def parser():
    result = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    result.add_argument(
        "yaml",
        nargs="?",
        type=resolve_yaml,
        help="extended-model Cobaya YAML (cwd- or example-relative)",
    )
    result.add_argument(
        "--lcdm-yaml",
        type=resolve_yaml,
        default=DEFAULT_LCDM_YAML,
        help="LCDM YAML whose sampled parameters are the base parameters",
    )
    result.add_argument(
        "--lcdm-root",
        type=Path,
        default=DEFAULT_LCDM_ROOT,
        help="BOBE LCDM result root supplying the initial covariance",
    )
    result.add_argument(
        "--clf-type",
        choices=CLASSIFIERS,
        default="svm",
        help="BOBE classifier type (default: svm)",
    )
    result.add_argument(
        "--output-dir",
        type=Path,
        help="Default: a directory per model and classifier (see default_output)",
    )
    result.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    result.add_argument(
        "--methods", nargs="+", choices=METHODS, default=METHODS
    )
    result.add_argument("--resume", action="store_true")
    result.add_argument("--dry-run", action="store_true")
    result.add_argument("--n-cobaya-init", type=int, default=4)
    result.add_argument("--n-sobol-init", type=int, default=8)
    result.add_argument("--min-evals", type=int, default=50)
    result.add_argument("--max-evals", type=int, default=750)
    result.add_argument("--logz-threshold", type=float, default=0.5)
    result.add_argument("--rotation-update-step", type=int, default=2)
    result.add_argument("--rotation-max-updates", type=int, default=10)
    result.add_argument("--rotation-kl-threshold", type=float, default=0.1)
    result.add_argument("--rotation-acq-threshold", type=float)
    result.add_argument("--num-hmc-warmup", type=int, default=1024)
    result.add_argument("--num-hmc-samples", type=int, default=4096)
    result.add_argument("--mc-points-size", type=int, default=512)
    result.add_argument("--num-chains", type=int, default=6)
    result.add_argument("--batch-size", type=int, default=5)
    result.add_argument("--worker-config", type=Path, help=argparse.SUPPRESS)
    return result


def validate(args):
    if len(set(args.seeds)) != len(args.seeds) or any(
        s < 0 or s >= 2**32 for s in args.seeds
    ):
        raise ValueError("Seeds must be unique integers in [0, 2**32)")
    if len(set(args.methods)) != len(args.methods):
        raise ValueError("Methods must be unique")


def model_parameters(info, lcdm_info):
    """(sampled names, base names, extension names) for the extended model."""
    names = sampled_parameters(info)
    base = sampled_parameters(lcdm_info)
    missing = [name for name in base if name not in names]
    if missing:
        raise ValueError(
            f"Extended YAML does not sample the LCDM parameters {missing}"
        )
    extension = [name for name in names if name not in base]
    if not extension:
        raise ValueError(
            "YAML samples no parameters beyond LCDM; pass an extended model"
        )
    return names, base, extension


def build_plan(args):
    validate(args)
    if args.yaml is None:
        raise ValueError("Pass an extended-model YAML")
    source = args.yaml.expanduser().resolve()
    info = yaml.safe_load(source.read_text())
    lcdm_info = yaml.safe_load(args.lcdm_yaml.read_text())
    names, base, extension = model_parameters(info, lcdm_info)
    model = model_key(source)
    output = (
        args.output_dir
        if args.output_dir is not None
        else default_output(model, args.clf_type)
    )
    covariance = provenance = None
    if any(
        method in ("static_lcdm", "adaptive_lcdm") for method in args.methods
    ):
        covariance, provenance = load_covariance(args.lcdm_root, base)
    runs = []
    for seed in args.seeds:
        for method in args.methods:
            directory = (
                output.expanduser().resolve() / method / f"seed_{seed}"
            )
            run_model = deepcopy(info)
            # Only redirect outputs: parameters, priors and likelihood settings
            # are identical to the supplied YAML for every method.
            run_model["output"] = str(directory / "cobaya")
            for index, options in enumerate(run_model["likelihood"].values()):
                if isinstance(options, dict) and options.get("diagnostics"):
                    options["diagnostics"] = dict(options["diagnostics"])
                    options["diagnostics"].update(
                        path=str(directory / f"integrator_{index}.jsonl"),
                        overwrite=False,
                    )
            kernel = {
                "type": "rbf",
            }
            transform = rotation_config(method, names, base, covariance, args)
            if transform is not None:
                kernel["input_transform"] = transform
            config = {
                "schema_version": 1,
                "method": method,
                "seed": seed,
                "model_key": model,
                "source_yaml": str(source),
                "source_sha256": digest(source),
                "python": sys.executable,
                "runner_sha256": digest(__file__),
                "parameter_names": names,
                "base_parameters": base,
                "extension_parameters": extension,
                "extension_labels": [
                    info["params"][name].get("latex", name)
                    for name in extension
                ],
                "model": run_model,
                "covariance_source": (
                    provenance
                    if method in ("static_lcdm", "adaptive_lcdm")
                    else None
                ),
                "surrogate": {
                    "type": "classifier_gp",
                    "kernel": kernel,
                    "classifier": args.clf_type,
                },
                "nested_sampler": {
                    "type": "dynesty",
                },
                "mcmc_sampler": {
                    "type": "nuts",
                    "warmup_steps": args.num_hmc_warmup,
                    "num_samples": args.num_hmc_samples,
                    "num_chains": args.num_chains,
                },
                "bobe": {
                    "likelihood_name": f"{model}_seed_{seed}",
                    "save_dir": str(directory),
                    "n_cobaya_init": args.n_cobaya_init,
                    "n_sobol_init": args.n_sobol_init,
                    "seed": seed,
                },
                "run": {
                    "min_evals": args.min_evals,
                    "max_evals": args.max_evals,
                    "max_gp_size": args.max_evals,
                    "convergence_n_iters": 2,
                    "fit_n_points": args.batch_size,
                    "batch_size": args.batch_size,
                    "ns_n_points": args.batch_size, # do ns at each step to get a more accurate convergence nevals estimate
                    "mc_points_size": args.mc_points_size,
                    "logz_threshold": args.logz_threshold,
                },
            }
            runs.append(config)
    return runs


def comparison_dir(config):
    """The comparison directory holding this run (output/<method>/seed_N)."""
    return Path(config["bobe"]["save_dir"]).parent.parent


def result_root(config):
    return Path(config["bobe"]["save_dir"]) / config["bobe"]["likelihood_name"]


def resume_key(config):
    """Config fields that must match to resume a run.

    ``max_evals`` may be raised to continue unconverged runs, and edits to this
    runner do not invalidate stored runs, so neither is compared.
    """
    key = deepcopy(config)
    key.pop("runner_sha256", None)
    key["run"].pop("max_evals", None)
    return key


def shared_settings(config):
    """Settings that must agree even when adding methods/seeds later."""
    surrogate = deepcopy(config["surrogate"])
    surrogate["kernel"].pop("input_transform", None)
    bobe = deepcopy(config["bobe"])
    for key in ("likelihood_name", "save_dir", "seed"):
        bobe.pop(key)
    run = dict(config["run"])
    run.pop("max_evals", None)
    return {
        "model_key": config["model_key"],
        "source_sha256": config["source_sha256"],
        "python": config["python"],
        "surrogate": surrogate,
        "nested_sampler": deepcopy(config["nested_sampler"]),
        "mcmc_sampler": deepcopy(config["mcmc_sampler"]),
        "bobe": bobe,
        "run": run,
    }


def validate_comparison(plan, entries):
    configs = list(plan)
    for entry in entries:
        path = Path(entry["config"])
        if path.is_file():
            configs.append(json.loads(path.read_text()))
    first = configs[0]
    common = shared_settings(first)
    covariance_source = adaptive = None
    for config in configs:
        if config["model_key"] != first["model_key"]:
            raise ValueError(
                f"Output directory already holds {config['model_key']} runs,"
                f" not {first['model_key']}; drop --output-dir to use the"
                " per-model default"
            )
        if config["surrogate"]["classifier"] != first["surrogate"]["classifier"]:
            raise ValueError(
                f"Output directory already holds"
                f" {config['surrogate']['classifier']} runs, not"
                f" {first['surrogate']['classifier']}; drop --output-dir"
                " to use the per-classifier default"
            )
        if shared_settings(config) != common:
            raise ValueError(
                "Comparison settings differ; use a separate --output-dir"
            )
        source = config["covariance_source"]
        if source is not None:
            if covariance_source is not None and source != covariance_source:
                raise ValueError(
                    "LCDM covariance sources differ within the comparison"
                )
            covariance_source = source
        transform = config["surrogate"]["kernel"].get("input_transform")
        if transform and transform.get("max_updates", 0) > 0:
            controls = {
                k: v
                for k, v in transform.items()
                if k not in ("covariance", "initial_dims")
            }
            if adaptive is not None and controls != adaptive:
                raise ValueError(
                    "Adaptive controls differ within the comparison"
                )
            adaptive = controls


def run_state(config, resume):
    """Check every selected run before creating or overwriting any files."""
    directory = Path(config["bobe"]["save_dir"])
    if not directory.exists() or not any(directory.iterdir()):
        return "new"
    if not resume:
        raise ValueError(
            f"Existing run: {directory}; use --resume or another --output-dir"
        )
    config_path = directory / "config.json"
    if (
        not config_path.is_file()
        or resume_key(json.loads(config_path.read_text())) != resume_key(config)
    ):
        raise ValueError(
            f"Resume configuration differs or is missing: {config_path}"
        )
    model_path = directory / "model.yaml"
    if (
        not model_path.is_file()
        or yaml.safe_load(model_path.read_text()) != config["model"]
    ):
        raise ValueError(
            f"Generated model has changed or is missing: {model_path}"
        )
    summary_path = Path(f"{result_root(config)}_summary.json")
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        if summary.get("convergence", {}).get("converged") is True:
            return "converged"
    return "resume" if Path(f"{result_root(config)}.pkl").is_file() else "retry"


def build_classifier(clf_type):
    from BOBE import EllipsoidClassifier, MLPClassifier, SVMClassifier

    classifiers = {
        "svm": SVMClassifier,
        "ellipsoid": EllipsoidClassifier,
        "nn": MLPClassifier,
    }
    if clf_type not in classifiers:
        raise ValueError(f"Unsupported classifier type: {clf_type}")
    return classifiers[clf_type]()


def build_surrogate(surrogate_cfg):
    from BOBE import ClassifierGP, PrincipalAxesTransform, RBFKernel

    kernel_cfg = deepcopy(surrogate_cfg["kernel"])
    transform_cfg = kernel_cfg.pop("input_transform", None)
    input_transform = (
        PrincipalAxesTransform(**transform_cfg)
        if transform_cfg is not None
        else None
    )
    kernel_type = kernel_cfg.pop("type", "rbf")
    if kernel_type != "rbf":
        raise ValueError(f"Unsupported kernel type: {kernel_type}")
    kernel = RBFKernel(**kernel_cfg, input_transform=input_transform)
    return ClassifierGP(
        kernel=kernel,
        classifier=build_classifier(surrogate_cfg["classifier"]),
    )


def build_nested_sampler(sampler_cfg):
    from BOBE import DynestySampler

    cfg = deepcopy(sampler_cfg)
    sampler_type = cfg.pop("type", "dynesty")
    if sampler_type != "dynesty":
        raise ValueError(f"Unsupported nested sampler type: {sampler_type}")
    return DynestySampler(**cfg)


def build_mcmc_sampler(sampler_cfg):
    from BOBE import NUTSSampler

    cfg = deepcopy(sampler_cfg)
    sampler_type = cfg.pop("type", "nuts")
    if sampler_type != "nuts":
        raise ValueError(f"Unsupported MCMC sampler type: {sampler_type}")
    return NUTSSampler(**cfg)


def run_worker(path, resume):
    config = json.loads(path.read_text())
    num_chains = config["mcmc_sampler"]["num_chains"]
    host_devices = 1 if num_chains == 1 else (os.cpu_count() or 1)
    os.environ.setdefault(
        "XLA_FLAGS",
        f"--xla_force_host_platform_device_count={host_devices}",
    )
    from BOBE import BOBE

    gp = build_surrogate(config["surrogate"])
    nested_sampler = build_nested_sampler(config["nested_sampler"])
    mcmc_sampler = build_mcmc_sampler(config["mcmc_sampler"])
    kwargs = deepcopy(config["bobe"])
    kwargs.update(
        loglikelihood=str(path.parent / "model.yaml"),
        gp=gp,
        nested_sampler=nested_sampler,
        mcmc_sampler=mcmc_sampler,
        resume=resume,
        resume_file=str(result_root(config)),
    )
    analysis = BOBE(**kwargs)
    analysis.run(**config["run"])
    return 0


def execute(config, state):
    directory = Path(config["bobe"]["save_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    if state == "converged":
        print(f"Already converged: {directory}", flush=True)
        return
    if state == "new":
        (directory / "model.yaml").write_text(
            yaml.safe_dump(config["model"], sort_keys=False)
        )
    # The worker reads config.json, so a resume must store the current
    # max_evals and runner hash rather than those of the earlier attempt.
    write_json(config_path, config)
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker-config",
        str(config_path),
    ]
    if state == "resume":
        command.append("--resume")
    status_path = directory / "status.json"
    write_json(status_path, {"state": "running"})
    start = time.monotonic()
    print(
        f"Running {config['method']} seed {config['seed']} ({state});"
        f" log: {directory / 'run.log'}",
        flush=True,
    )
    try:
        with (directory / "run.log").open(
            "a" if state != "new" else "w"
        ) as log:
            subprocess.run(
                command,
                cwd=HERE,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    except BaseException:
        write_json(
            status_path,
            {"state": "failed", "attempt_seconds": time.monotonic() - start},
        )
        raise
    write_json(
        status_path,
        {"state": "finished", "attempt_seconds": time.monotonic() - start},
    )
    print(f"Finished {config['method']} seed {config['seed']}", flush=True)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.worker_config:
        return run_worker(args.worker_config, args.resume)
    if args.yaml is None:
        cli.error("pass an extended-model YAML")
    try:
        plan = build_plan(args)
        output = comparison_dir(plan[0])
        manifest_path = output / "manifest.json"
        entries = (
            json.loads(manifest_path.read_text())
            if manifest_path.exists()
            else []
        )
        validate_comparison(plan, entries)
        states = [run_state(config, args.resume) for config in plan]
    except (ValueError, OSError) as error:
        cli.error(str(error))
    first = plan[0]
    print(
        f"Python: {sys.executable}\nModel: {first['model_key']}"
        f" (extension: {', '.join(first['extension_parameters'])})"
        f"\nClassifier: {first['surrogate']['classifier']}\nOutput: {output}"
        f"\nRuns: {len(plan)}",
        flush=True,
    )
    for config, state in zip(plan, states):
        transform = config["surrogate"]["kernel"].get("input_transform")
        print(
            f"{config['method']:22} seed={config['seed']} {state}: {result_root(config)}"
        )
        if args.dry_run:
            display = deepcopy(transform)
            if display and "covariance" in display:
                size = len(display["covariance"])
                display["covariance"] = (
                    f"{size}x{size} physical covariance (validated)"
                )
            print("  input_transform:", json.dumps(display))
    if args.dry_run:
        print(
            "Dry run complete; no files written and no likelihoods evaluated."
        )
        return 0
    if importlib.util.find_spec("BOBE") is None:
        cli.error(
            "BOBE is unavailable; launch this script in the BOBE conda environment"
        )
    output.mkdir(parents=True, exist_ok=True)
    for config in plan:
        entry = {
            "method": config["method"],
            "seed": config["seed"],
            "config": str(Path(config["bobe"]["save_dir"]) / "config.json"),
            "result_root": str(result_root(config)),
        }
        if entry not in entries:
            entries.append(entry)
    write_json(manifest_path, entries)
    from summarize_rotation_comparison import summarize

    try:
        for config, state in zip(plan, states):
            execute(config, state)
    finally:
        summarize(output, plots=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
