"""Scientific configuration and output-safety checks for the rotation example."""

import importlib.util
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

HERE = Path(__file__).resolve().parents[2] / "examples/01_lcdm_lite"
spec = importlib.util.spec_from_file_location(
    "planck_lite_rotation", HERE / "run_bobe_covariance_rotation.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.fixture
def covmat(tmp_path):
    names = list(reversed(runner.LCDM_PARAMETERS))
    rng = np.random.default_rng(13)
    matrix = rng.normal(size=(6, 6))
    matrix = matrix @ matrix.T
    path = tmp_path / "lcdm.covmat"
    np.savetxt(path, matrix, header=" ".join(names))
    return path, matrix, names


def test_covariance_named_selection_and_validation(covmat, tmp_path):
    path, matrix, names = covmat
    args = runner.build_parser().parse_args(["--lcdm-covmat", str(path)])
    covariance, _ = runner.load_covariance(args)
    np.testing.assert_allclose(covariance, matrix[::-1, ::-1])
    with pytest.raises(ValueError, match="unique names"):
        runner.select_covariance(matrix, names[:-1] + [names[0]])
    with pytest.raises(ValueError, match="positive definite"):
        runner.select_covariance(np.zeros((6, 6)), names)
    with pytest.raises(ValueError, match="symmetric"):
        runner.select_covariance(np.triu(matrix), names)


def test_weighted_reference_covariance_and_convergence(tmp_path, monkeypatch):
    root = tmp_path / "reference.v1"
    rng = np.random.default_rng(21)
    names = list(reversed(runner.LCDM_PARAMETERS))
    samples = rng.normal(size=(100, 6))
    weights = rng.uniform(0.1, 5, size=100)
    np.savetxt(
        f"{root}.txt", np.column_stack([weights, np.zeros(100), samples])
    )
    Path(f"{root}.paramnames").write_text(
        "\n".join(f"{name} {name}" for name in names)
    )
    args = runner.build_parser().parse_args(["--lcdm-root", str(root)])
    with pytest.raises(ValueError, match="converged LCDM"):
        runner.load_covariance(args)
    Path(f"{root}_summary.json").write_text(
        json.dumps({"convergence": {"converged": True}})
    )
    actual, provenance = runner.load_covariance(args)
    expected = np.cov(
        samples[:, ::-1], rowvar=False, aweights=weights, bias=True
    )
    np.testing.assert_allclose(actual, expected)
    assert provenance["valid_samples"] == 100
    monkeypatch.setattr(runner, "DEFAULT_LCDM_ROOT", root)
    default_config = runner.build_config(
        runner.build_parser().parse_args(
            [
                "--output-dir",
                str(tmp_path / "other_outputs"),
            ]
        )
    )
    assert default_config["covariance_source"] == provenance
    np.testing.assert_allclose(
        default_config["bobe"]["gp_kwargs"]["kernel_rotation"][
            "initial_covariance"
        ],
        expected,
    )
    assert not (tmp_path / "other_outputs").exists()


def test_four_methods_share_the_model_and_common_settings(covmat, tmp_path):
    configs = []
    for method in runner.METHODS:
        args = runner.build_parser().parse_args(
            [
                "--method",
                method,
                "--lcdm-covmat",
                str(covmat[0]),
                "--output-dir",
                str(tmp_path / "results"),
            ]
        )
        configs.append(runner.build_config(args))
    baseline = configs[0]
    assert "kernel_rotation" not in baseline["bobe"]["gp_kwargs"]
    assert baseline["run"]["max_evals"] == 750
    assert baseline["bobe"]["clf_type"] == "ellipsoid"
    for config in configs:
        assert config["cobaya"] == baseline["cobaya"]
        assert config["run"] == baseline["run"]
        for key in (
            "seed",
            "n_cobaya_init",
            "n_sobol_init",
            "optimizer",
            "clf_type",
        ):
            assert config["bobe"][key] == baseline["bobe"][key]
    names = [
        k
        for k, v in baseline["cobaya"]["params"].items()
        if isinstance(v, dict) and "prior" in v
    ]
    static, identity, adaptive = [
        c["bobe"]["gp_kwargs"]["kernel_rotation"] for c in configs[1:]
    ]
    assert static["max_updates"] == 0
    assert "initial_covariance" not in identity
    assert identity["max_updates"] == adaptive["max_updates"] == 10
    assert identity["update_dims"] == adaptive["update_dims"] == list(range(8))
    for rotation in (static, adaptive):
        assert rotation["initial_dims"] == [
            names.index(n) for n in runner.LCDM_PARAMETERS
        ]
        assert rotation["covariance_space"] == "physical"
    assert len({c["bobe"]["save_dir"] for c in configs}) == 4


def test_bundled_models_match_dataset_and_prior_choices():
    lcdm = yaml.safe_load((HERE / "LCDM_lite_DESIDR2.yaml").read_text())
    w0wa = yaml.safe_load((HERE / "w0wa_lite_DESIDR2.yaml").read_text())
    assert lcdm["likelihood"] == w0wa["likelihood"]
    assert set(w0wa["likelihood"]) == {
        "planck_2018_lowl.TT",
        "planck_2018_lowl.EE",
        "planck_2018_highl_plik.TTTEEE_lite_native",
        "planck_2018_lensing.native",
        "bao.desi_dr2.desi_bao_all",
    }
    assert "prior" not in w0wa
    assert w0wa["theory"]["camb"]["extra_args"]["dark_energy_model"] == "ppf"
    assert w0wa["params"]["A_planck"] == {"value": 1.0}
    assert w0wa["params"]["logA"]["drop"] is True
    for name in runner.LCDM_PARAMETERS:
        assert lcdm["params"][name] == w0wa["params"][name]
    assert lcdm["params"]["w"] == -1 and lcdm["params"]["wa"] == 0


def test_resume_and_dry_run_protect_results(tmp_path, capsys):
    options = [
        "--method",
        "no_rotation",
        "--output-dir",
        str(tmp_path / "outputs"),
    ]
    assert runner.main([*options, "--dry-run"]) == 0
    assert not (tmp_path / "outputs").exists()
    config = runner.build_config(runner.build_parser().parse_args(options))
    directory = Path(config["bobe"]["save_dir"])
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Existing output"):
        runner.check_existing(config, False)
    assert runner.check_existing(config, True) == "retry"
    Path(f"{runner.result_root(config)}.pkl").touch()
    assert runner.check_existing(config, True) == "resume"
    Path(f"{runner.result_root(config)}_summary.json").write_text(
        json.dumps({"convergence": {"converged": True}})
    )
    assert runner.check_existing(config, True) == "converged"
    config["run"]["max_evals"] += 1
    with pytest.raises(ValueError, match="Resume settings differ"):
        runner.check_existing(config, True)


def test_comparison_preflights_all_runs_without_writes(
    tmp_path, covmat, monkeypatch
):
    monkeypatch.syspath_prepend(str(HERE))
    spec = importlib.util.spec_from_file_location(
        "lite_comparison", HERE / "run_rotation_comparison.py"
    )
    comparison = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparison)
    output = tmp_path / "comparison"
    common, plan = comparison.build_plan(
        [
            "--lcdm-covmat",
            str(covmat[0]),
            "--output-dir",
            str(output),
            "--dry-run",
        ]
    )
    assert common.dry_run and len(plan) == 20
    assert not output.exists()
    assert {c["seed"] for _, c in plan} == {11, 23, 42, 71, 101}
    assert {c["method"] for _, c in plan} == set(runner.METHODS)
    assert len({str(runner.result_root(c)) for _, c in plan}) == 20
    existing = deepcopy(plan[0][1])
    existing["run"]["max_evals"] += 1
    with pytest.raises(ValueError, match="Comparison settings differ"):
        comparison.validate_comparison([plan[0][1], existing])
    adaptive = next(c for _, c in plan if c["method"] == "adaptive_lcdm")
    changed = deepcopy(adaptive)
    changed["bobe"]["gp_kwargs"]["kernel_rotation"]["kl_threshold"] = 0.9
    with pytest.raises(ValueError, match="Adaptive controls differ"):
        comparison.validate_comparison([adaptive, changed])
    changed = deepcopy(adaptive)
    changed["covariance_source"]["sha256"] = "different"
    with pytest.raises(ValueError, match="covariance sources differ"):
        comparison.validate_comparison([adaptive, changed])

    # Missing summaries and unavailable evidence must not look converged.
    incomplete = plan[0][1]
    complete = next(c for _, c in plan if c["method"] == "static_lcdm")
    for config in (incomplete, complete):
        directory = Path(config["bobe"]["save_dir"])
        directory.mkdir(parents=True)
        (directory / "config.json").write_text(json.dumps(config))
    Path(f"{runner.result_root(complete)}_summary.json").write_text(
        json.dumps(
            {
                "convergence": {
                    "converged": False,
                    "termination_reason": "Maximum evaluations reached",
                },
                "evidence": {"logz": float("nan"), "logz_err": float("nan")},
                "gp_info": {
                    "total_objective_evals": 6,
                    "kernel_rotation_update_count": 0,
                },
            }
        )
    )
    comparison.summarize(output)
    with (output / "comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert all(row["converged"] == "False" for row in rows)
    assert all(row["logz"] == "" for row in rows)
    assert {row["termination_reason"] for row in rows} == {
        "incomplete",
        "Maximum evaluations reached",
    }
