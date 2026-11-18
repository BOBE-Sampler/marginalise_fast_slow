"""Keep unfinished runs out of objective-evaluation comparison statistics."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples/01_lcdm_lite/plot_rotation_comparison.py"
)
spec = importlib.util.spec_from_file_location("lite_rotation_plot", SCRIPT)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def write_summary(root, method, seed, count, converged=True):
    path = (
        root
        / "w0wa"
        / method
        / f"seed_{seed}"
        / f"Planck_lite_DESIDR2_w0wa_seed_{seed}_summary.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "convergence": {"converged": converged},
                "gp_info": {"total_objective_evals": count},
            }
        )
    )
    return path


def test_statistics_exclude_unconverged_missing_and_invalid_counts(tmp_path):
    write_summary(tmp_path, "no_rotation", 42, 374)
    write_summary(tmp_path, "no_rotation", 11, 474)
    write_summary(tmp_path, "no_rotation", 23, 750, converged=False)
    for seed, count in enumerate(
        (float("nan"), -1, True, 12.5, None), start=100
    ):
        write_summary(tmp_path, "static_lcdm", seed, count)
    write_summary(tmp_path, "static_lcdm", 23, 14).write_text("{unfinished")
    (tmp_path / "w0wa/adaptive_lcdm/seed_11").mkdir(parents=True)
    data, messages = plot.collect_counts(tmp_path)
    assert data["no_rotation"] == [(11, 474), (42, 374)]
    assert all(
        not rows for method, rows in data.items() if method != "no_rotation"
    )
    assert len(messages) == 8
    filtered, _ = plot.collect_counts(tmp_path, seeds=[42])
    assert filtered["no_rotation"] == [(42, 374)]


def test_matched_seeds_require_convergence_for_every_method(tmp_path):
    for index, method in enumerate(plot.METHODS):
        write_summary(tmp_path, method, 42, 200 + index)
        write_summary(tmp_path, method, 11, 300 + index, converged=index != 3)
    data, _ = plot.collect_counts(tmp_path, matched_seeds=True)
    assert all([seed for seed, _ in rows] == [42] for rows in data.values())
    with pytest.raises(ValueError, match="shared by all four"):
        plot.collect_counts(tmp_path, seeds=[11], matched_seeds=True)
    with pytest.raises(ValueError, match="No converged"):
        plot.collect_counts(tmp_path, seeds=[999])
