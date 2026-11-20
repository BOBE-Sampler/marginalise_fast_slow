"""Scientific configuration and restart safety for the example comparison."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/04_spt_candl"
spec = importlib.util.spec_from_file_location(
    "rotation_comparison", EXAMPLE / "run_rotation_comparison.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.fixture
def inputs(tmp_path):
    # Deliberately shuffle chain columns relative to the target model.
    names = runner.LCDM_PARAMETERS[::-1]
    values = np.random.default_rng(13).normal(size=(80, 6))
    weights = np.arange(1, 81, dtype=float)
    root = tmp_path / "lcdm.posterior"
    Path(f"{root}.paramnames").write_text("\n".join(names))
    np.savetxt(f"{root}.txt", np.column_stack([weights, np.zeros(80), values]))
    args = runner.parser().parse_args(
        [
            "--lcdm-root",
            str(root),
            "--output-dir",
            str(tmp_path / "runs"),
            "--seeds",
            "11",
        ]
    )
    return args, values, weights


def test_covariance_uses_weights_and_parameter_names(inputs):
    args, values, weights = inputs
    actual, provenance = runner.load_covariance(args.lcdm_root)
    expected = np.cov(values[:, ::-1], rowvar=False, aweights=weights, ddof=0)
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert provenance["effective_samples"] == pytest.approx(
        weights.sum() ** 2 / (weights @ weights)
    )
    np.savetxt(f"{args.lcdm_root}.txt", np.ones((10, 8)))
    with pytest.raises(ValueError, match="positive definite"):
        runner.load_covariance(args.lcdm_root)


def test_four_methods_preserve_model_and_share_controls(inputs):
    args, _, _ = inputs
    plan = runner.build_plan(args)
    original = yaml.safe_load(args.yaml.read_text())
    assert "prior" not in original  # No separate w0 + wa prior is introduced.
    assert [run["method"] for run in plan] == runner.METHODS
    for config in plan:
        model = deepcopy(config["model"])
        model["output"] = original["output"]
        for name, options in model["likelihood"].items():
            if isinstance(options, dict) and options.get("diagnostics"):
                assert options["diagnostics"]["overwrite"] is False
                assert options["diagnostics"]["path"].startswith(
                    config["bobe"]["save_dir"]
                )
                options["diagnostics"] = original["likelihood"][name][
                    "diagnostics"
                ]
        assert model == original
        assert config["run"] == plan[0]["run"]
        common = deepcopy(config["bobe"])
        baseline = deepcopy(plan[0]["bobe"])
        for item in (common, baseline):
            item.pop("save_dir")
            item["gp_kwargs"].pop("kernel_rotation", None)
        assert common == baseline
    rotations = [p["bobe"]["gp_kwargs"].get("kernel_rotation") for p in plan]
    assert rotations[0] is None
    assert rotations[1]["max_updates"] == 0
    assert "initial_covariance" not in rotations[2]
    assert rotations[2]["max_updates"] == rotations[3]["max_updates"] == 5
    assert (
        rotations[1]["initial_covariance"] == rotations[3]["initial_covariance"]
    )
    for rotation in rotations[1:]:
        assert rotation["update_dims"] == list(range(8))
    assert rotations[1]["initial_dims"] == list(range(6))
    assert rotations[1]["covariance_space"] == "physical"
    assert not args.output_dir.exists()


def test_identity_methods_do_not_require_lcdm_chain(inputs):
    args, _, _ = inputs
    args.lcdm_root = Path("/missing/lcdm")
    args.methods = ["no_rotation", "adaptive_no_initial"]
    assert len(runner.build_plan(args)) == 2


def test_cannot_mix_comparison_settings_or_adaptive_controls(inputs):
    args, _, _ = inputs
    plan = runner.build_plan(args)
    runner.validate_comparison(plan, [])
    changed = deepcopy(plan)
    changed[1]["run"]["min_evals"] += 1
    with pytest.raises(ValueError, match="Comparison settings differ"):
        runner.validate_comparison(changed, [])
    # max_evals may be raised to continue unconverged runs, and edits to the
    # runner itself do not invalidate a comparison.
    changed = deepcopy(plan)
    changed[1]["run"]["max_evals"] += 1
    changed[1]["runner_sha256"] = "different"
    runner.validate_comparison(changed, [])
    changed = deepcopy(plan)
    changed[1]["bobe"]["clf_type"] = "nn"
    with pytest.raises(ValueError, match="holds nn runs"):
        runner.validate_comparison(changed, [])
    changed = deepcopy(plan)
    changed[3]["bobe"]["gp_kwargs"]["kernel_rotation"]["max_updates"] += 1
    with pytest.raises(ValueError, match="Adaptive controls differ"):
        runner.validate_comparison(changed, [])
    changed = deepcopy(plan)
    changed[3]["covariance_source"] = dict(
        changed[3]["covariance_source"], chain_sha256="different"
    )
    with pytest.raises(ValueError, match="covariance sources differ"):
        runner.validate_comparison(changed, [])
    args.n_sobol_init = 0
    with pytest.raises(ValueError, match="BOBE's minimum"):
        runner.build_plan(args)


def test_dimension_mapping_follows_yaml_order(inputs, tmp_path):
    args, _, _ = inputs
    info = yaml.safe_load(args.yaml.read_text())
    info["params"] = dict(reversed(list(info["params"].items())))
    args.yaml = tmp_path / "reordered.yaml"
    args.yaml.write_text(yaml.safe_dump(info, sort_keys=False))
    config = runner.build_plan(args)[1]
    rotation = config["bobe"]["gp_kwargs"]["kernel_rotation"]
    assert [
        config["parameter_names"][i] for i in rotation["initial_dims"]
    ] == runner.LCDM_PARAMETERS


def test_resume_guards_and_worker_configuration(inputs, monkeypatch):
    args, _, _ = inputs
    config = runner.build_plan(args)[3]
    directory = Path(config["bobe"]["save_dir"])
    calls = []

    class FakeBOBE:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def run(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setitem(sys.modules, "BOBE", SimpleNamespace(BOBE=FakeBOBE))

    def subprocess_run(command, **kwargs):
        path = Path(command[command.index("--worker-config") + 1])
        runner.run_worker(path, "--resume" in command)

    monkeypatch.setattr(runner.subprocess, "run", subprocess_run)
    assert runner.run_state(config, False) == "new"
    runner.execute(config, "new")
    assert calls[0]["gp_kwargs"] == config["bobe"]["gp_kwargs"]
    assert calls[0]["resume"] is False
    assert calls[1] == config["run"]
    assert (
        yaml.safe_load(Path(calls[0]["loglikelihood"]).read_text())
        == config["model"]
    )
    with pytest.raises(ValueError, match="Existing run"):
        runner.run_state(config, False)
    assert runner.run_state(config, True) == "retry"
    Path(f"{runner.result_root(config)}.pkl").touch()
    assert runner.run_state(config, True) == "resume"
    runner.execute(config, "resume")
    assert calls[-2]["resume"] is True
    changed = deepcopy(config)
    changed["run"]["logz_threshold"] = 0.1
    with pytest.raises(ValueError, match="differs"):
        runner.run_state(changed, True)
    runner.write_json(
        f"{runner.result_root(config)}_summary.json",
        {"convergence": {"converged": True}},
    )
    assert runner.run_state(config, True) == "converged"
    runner.execute(config, "converged")
    assert len(calls) == 4
    (directory / "model.yaml").write_text("params: {}\n")
    with pytest.raises(ValueError, match="Generated model"):
        runner.run_state(config, True)


def test_summary_keeps_failed_and_unconverged_runs(inputs, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from summarize_rotation_comparison import collect, summarize

    args, _, _ = inputs
    plan = runner.build_plan(args)
    entries = []
    for index, config in enumerate(plan):
        root = runner.result_root(config)
        root.parent.mkdir(parents=True)
        entries.append(
            {"method": config["method"], "seed": 11, "result_root": str(root)}
        )
        if index < 2:
            runner.write_json(
                f"{root}_summary.json",
                {
                    "convergence": {"converged": index == 0},
                    "gp_info": {
                        "total_objective_evals": 50,
                        "kernel_rotation_update_count": 0,
                    },
                },
            )
        if index == 2:
            runner.write_json(root.parent / "status.json", {"state": "failed"})
    runner.write_json(args.output_dir / "manifest.json", entries)
    # Real short BOBE runs emit NaN when no evidence estimate is available.
    summary_path = Path(f"{entries[0]['result_root']}_summary.json")
    summary = json.loads(summary_path.read_text())
    summary["evidence"] = {"logz": float("nan"), "logz_err": float("nan")}
    summary_path.write_text(json.dumps(summary))
    assert collect(args.output_dir)[0]["logz"] is None
    assert collect(args.output_dir)[0]["logz_err"] is None
    assert [r["status"] for r in collect(args.output_dir)] == [
        "converged",
        "unconverged",
        "failed",
        "pending",
    ]
    summarize(args.output_dir)
    assert (
        len((args.output_dir / "comparison.csv").read_text().splitlines()) == 5
    )
