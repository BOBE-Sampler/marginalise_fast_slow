"""Generic Clipy rotation comparison: model detection, plan, restart safety."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/03_clipy_planck"
EXTENDED = {
    "nrun_nrunrun": ["nrun", "nrunrun"],
    "nrun_r": ["nrun", "r"],
    "omegak": ["omk"],
}


def load(name, path):
    # Unique module names: examples/04_spt_candl has scripts of the same name.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load("clipy_rotation_runner", EXAMPLE / "run_rotation_comparison.py")
BASE = runner.sampled_parameters(
    yaml.safe_load(runner.DEFAULT_LCDM_YAML.read_text())
)


@pytest.fixture
def summarizer(monkeypatch):
    monkeypatch.setitem(sys.modules, "run_rotation_comparison", runner)
    return load(
        "clipy_rotation_summary", EXAMPLE / "summarize_rotation_comparison.py"
    )


@pytest.fixture
def inputs(tmp_path):
    # Deliberately shuffle chain columns relative to the target model.
    names = BASE[::-1] + ["extra"]
    values = np.random.default_rng(13).normal(size=(80, len(names)))
    weights = np.arange(1, 81, dtype=float)
    root = tmp_path / "lcdm"
    Path(f"{root}.paramnames").write_text("\n".join(names))
    np.savetxt(f"{root}.txt", np.column_stack([weights, np.zeros(80), values]))
    args = runner.parser().parse_args(
        [
            "Clipy_Planck_nrun_nrunrun_marginalized.yaml",
            "--lcdm-root",
            str(root),
            "--output-dir",
            str(tmp_path / "runs"),
            "--seeds",
            "11",
        ]
    )
    return args, values[:, :len(BASE)][:, ::-1], weights


@pytest.mark.parametrize("model, extension", EXTENDED.items())
def test_extension_parameters_come_from_the_yaml(model, extension):
    path = EXAMPLE / f"Clipy_Planck_{model}_marginalized.yaml"
    info = yaml.safe_load(path.read_text())
    lcdm = yaml.safe_load(runner.DEFAULT_LCDM_YAML.read_text())
    names, base, found = runner.model_parameters(info, lcdm)
    assert base == BASE and found == extension
    assert names == runner.sampled_parameters(info)
    assert runner.model_key(path) == model
    assert runner.default_output(model).name == f"{model}_rotation_comparison"
    assert runner.default_output(model, "nn").name.endswith("_nn")


def test_lcdm_yaml_is_rejected_as_extended_model():
    lcdm = yaml.safe_load(runner.DEFAULT_LCDM_YAML.read_text())
    with pytest.raises(ValueError, match="no parameters beyond LCDM"):
        runner.model_parameters(lcdm, lcdm)
    missing = deepcopy(lcdm)
    del missing["params"]["tau"]["prior"]
    missing["params"]["tau"] = 0.05
    with pytest.raises(ValueError, match="does not sample"):
        runner.model_parameters(missing, lcdm)


def test_covariance_uses_weights_and_parameter_names(inputs):
    args, values, weights = inputs
    actual, provenance = runner.load_covariance(args.lcdm_root, BASE)
    expected = np.cov(values, rowvar=False, aweights=weights, ddof=0)
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert provenance["parameters"] == BASE
    np.savetxt(f"{args.lcdm_root}.txt", np.ones((10, len(BASE) + 3)))
    with pytest.raises(ValueError, match="positive definite"):
        runner.load_covariance(args.lcdm_root, BASE)


def test_four_methods_preserve_model_and_share_controls(inputs):
    args, _, _ = inputs
    plan = runner.build_plan(args)
    original = yaml.safe_load(args.yaml.read_text())
    assert [run["method"] for run in plan] == runner.METHODS
    for config in plan:
        model = deepcopy(config["model"])
        model["output"] = original["output"]
        assert model == original
        assert config["run"] == plan[0]["run"]
        assert config["bobe"]["likelihood_name"] == "nrun_nrunrun_seed_11"
        assert config["extension_parameters"] == ["nrun", "nrunrun"]
        assert config["extension_labels"] == [
            r"n_\mathrm{run}", r"n_\mathrm{run,run}"
        ]
    rotations = [p["bobe"]["gp_kwargs"].get("kernel_rotation") for p in plan]
    names = plan[0]["parameter_names"]
    assert rotations[0] is None
    assert rotations[1]["max_updates"] == 0
    assert "initial_covariance" not in rotations[2]
    assert rotations[2]["max_updates"] == rotations[3]["max_updates"] == 5
    for rotation in rotations[1:]:
        assert rotation["update_dims"] == list(range(len(names)))
    assert [names[i] for i in rotations[1]["initial_dims"]] == BASE
    assert np.shape(rotations[1]["initial_covariance"]) == (6, 6)
    assert not args.output_dir.exists()


def test_default_output_follows_model_and_classifier(inputs):
    args, _, _ = inputs
    args.output_dir = None
    args.clf_type = "ellipsoid"
    config = runner.build_plan(args)[0]
    assert runner.comparison_dir(config) == runner.default_output(
        "nrun_nrunrun", "ellipsoid"
    )
    assert config["bobe"]["clf_type"] == "ellipsoid"


def test_identity_methods_do_not_require_lcdm_chain(inputs):
    args, _, _ = inputs
    args.lcdm_root = Path("/missing/lcdm")
    args.methods = ["no_rotation", "adaptive_no_initial"]
    assert len(runner.build_plan(args)) == 2


def test_cannot_mix_models_classifiers_or_settings(inputs):
    args, _, _ = inputs
    plan = runner.build_plan(args)
    runner.validate_comparison(plan, [])
    changed = deepcopy(plan)
    changed[1]["run"]["max_evals"] += 1
    changed[1]["runner_sha256"] = "different"
    runner.validate_comparison(changed, [])
    for key, value, message in (
        ("model_key", "omegak", "holds omegak runs"),
        ("clf_type", "nn", "holds nn runs"),
    ):
        changed = deepcopy(plan)
        target = changed[1] if key == "model_key" else changed[1]["bobe"]
        target[key] = value
        with pytest.raises(ValueError, match=message):
            runner.validate_comparison(changed, [])
    changed = deepcopy(plan)
    changed[1]["run"]["min_evals"] += 1
    with pytest.raises(ValueError, match="Comparison settings differ"):
        runner.validate_comparison(changed, [])
    changed = deepcopy(plan)
    changed[3]["bobe"]["gp_kwargs"]["kernel_rotation"]["max_updates"] += 1
    with pytest.raises(ValueError, match="Adaptive controls differ"):
        runner.validate_comparison(changed, [])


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
    with pytest.raises(ValueError, match="Existing run"):
        runner.run_state(config, False)
    assert runner.run_state(config, True) == "retry"
    Path(f"{runner.result_root(config)}.pkl").touch()
    assert runner.run_state(config, True) == "resume"
    raised = deepcopy(config)
    raised["run"]["max_evals"] += 250
    assert runner.run_state(raised, True) == "resume"
    runner.execute(raised, "resume")
    assert calls[-2]["resume"] is True and calls[-1]["max_evals"] == 1000
    changed = deepcopy(config)
    changed["run"]["logz_threshold"] = 0.1
    with pytest.raises(ValueError, match="differs"):
        runner.run_state(changed, True)
    runner.write_json(
        f"{runner.result_root(config)}_summary.json",
        {"convergence": {"converged": True}},
    )
    assert runner.run_state(config, True) == "converged"
    (directory / "model.yaml").write_text("params: {}\n")
    with pytest.raises(ValueError, match="Generated model"):
        runner.run_state(config, True)


def test_summary_table_and_plot(inputs, summarizer, monkeypatch, capsys):
    monkeypatch.setattr("shutil.which", lambda _: None)  # skip slow LaTeX
    args, _, _ = inputs
    args.seeds = [11, 23]
    plan = runner.build_plan(args)
    entries = []
    for index, config in enumerate(plan):
        root = runner.result_root(config)
        root.parent.mkdir(parents=True)
        runner.write_json(root.parent / "config.json", config)
        entries.append(
            {
                "method": config["method"],
                "seed": config["seed"],
                "config": str(root.parent / "config.json"),
                "result_root": str(root),
            }
        )
        if config["method"] == "adaptive_lcdm" and config["seed"] == 23:
            runner.write_json(root.parent / "status.json", {"state": "failed"})
            continue
        # Real short BOBE runs emit NaN when no evidence estimate exists.
        Path(f"{root}_summary.json").write_text(
            json.dumps(
                {
                    "convergence": {"converged": index != 0},
                    "gp_info": {"total_objective_evals": 100 + 10 * index},
                    "evidence": {"logz": float("nan"), "logz_err": 0.4},
                }
            )
        )
    runner.write_json(args.output_dir / "manifest.json", entries)
    rows = summarizer.summarize(args.output_dir, eval_plot=True, seeds=None)
    assert [r["status"] for r in rows][:2] == ["unconverged", "converged"]
    assert rows[0]["logz"] is None
    assert len((args.output_dir / "comparison.csv").read_text().splitlines()) == 9
    pdf = args.output_dir / "nrun_nrunrun_kernel_rotation_objective_evaluations.pdf"
    assert pdf.is_file()
    out = capsys.readouterr().out
    assert "Not plotted (unconverged): no_rotation seed 11" in out
    assert "Not plotted (failed): adaptive_lcdm seed 23" in out
    table = {line.split()[0]: line.split() for line in out.splitlines()
             if line.split() and line.split()[0] in runner.METHODS
             and "seed=" not in line}
    # no_rotation: seed 11 unconverged, seed 23 converged with 140 evals.
    assert table["no_rotation"][1:4] == ["1", "1", "0"]
    assert table["no_rotation"][4] == "140.0"
    assert table["adaptive_lcdm"][1:4] == ["1", "0", "1"]
    assert summarizer.study_info(args.output_dir) == (
        "nrun_nrunrun",
        r"$\Lambda\mathrm{CDM} + n_\mathrm{run} + n_\mathrm{run,run}$",
    )
