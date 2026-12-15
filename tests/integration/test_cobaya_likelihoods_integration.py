"""End-to-end integration tests comparing marginalised Cobaya likelihoods
against direct likelihood and prior evaluation using real CAMB + Cobaya.

Each test skips automatically if its required cosmology code, likelihood
package, or data files are not installed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
CLIPY_YAML = (
    REPO_ROOT
    / "examples"
    / "CMB_Planck"
    / "Clipy_Planck_LCDM_marginalized.yaml"
)


def _reference_point(info: dict, sampled_names) -> dict[str, float]:
    point = {}
    for name in sampled_names:
        ref = info["params"][name]["ref"]
        point[name] = float(ref["loc"] if isinstance(ref, dict) else ref)
    return point


def _perturb_inside(
    reference: np.ndarray,
    bounds: np.ndarray,
    fraction: float,
) -> np.ndarray:
    width = bounds[:, 1] - bounds[:, 0]
    margin = 1.0e-6 * width
    return np.clip(
        reference + fraction * width,
        bounds[:, 0] + margin,
        bounds[:, 1] - margin,
    )


def _lcdm_camb_info(
    *,
    likelihood: dict,
    lmax: int,
    packages_path: str | None = None,
) -> dict:
    info: dict = {
        "likelihood": likelihood,
        "theory": {
            "camb": {
                "extra_args": {
                    "lens_potential_accuracy": 1,
                    "lmax": lmax,
                }
            }
        },
        "params": {
            "ombh2": {"prior": {"min": 0.02, "max": 0.025}, "ref": 0.02237},
            "omch2": {"prior": {"min": 0.10, "max": 0.14}, "ref": 0.1200},
            "H0": {"prior": {"min": 60.0, "max": 75.0}, "ref": 67.36},
            "tau": {"prior": {"min": 0.01, "max": 0.12}, "ref": 0.0544},
            "ns": {"prior": {"min": 0.90, "max": 1.02}, "ref": 0.9649},
            "logA": {
                "prior": {"min": 2.9, "max": 3.2},
                "ref": 3.044,
                "drop": True,
            },
            "As": {"value": "lambda logA: 1e-10*np.exp(logA)"},
        },
    }
    if packages_path is not None:
        info["packages_path"] = packages_path
    return info


@pytest.mark.parametrize("use_lensing", [False, True])
def test_clipy_planck_matches_direct_cobaya(use_lensing):
    pytest.importorskip("cobaya")
    pytest.importorskip("camb")

    from cobaya.component import resolve_packages_path
    from cobaya.input import get_default_info
    from cobaya.likelihoods.base_classes.planck_clik import load_clipy
    from cobaya.model import get_model
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from cobaya.yaml import yaml_load_file

    packages_path = resolve_packages_path()
    if not packages_path:
        pytest.skip("Cobaya packages_path is not configured")

    install_path = Path(packages_path) / "code" / "planck"
    try:
        clipy = load_clipy(
            install_path=str(install_path) if install_path.exists() else None,
            default_global=True,
        )
    except Exception as exc:
        pytest.skip(f"clipy is not available: {exc}")
    if not bool(getattr(clipy, "hasjax", False)):
        pytest.skip("clipy is not running in JAX mode")

    info = yaml_load_file(str(CLIPY_YAML))
    info.pop("sampler", None)
    info.pop("output", None)
    info.pop("timing", None)
    info["packages_path"] = packages_path
    like_name = "marg_fast_slow.cobaya_likelihoods.ClipyPlanckMarginalized"
    info["likelihood"][like_name]["diagnostics"] = False
    if use_lensing:
        info["likelihood"][like_name]["use_lensing"] = True

    try:
        model = get_model(info)
    except FileNotFoundError as exc:
        pytest.skip(f"Planck .clik data files are not installed: {exc}")

    point = _reference_point(info, model.parameterization.sampled_params())
    loglikes = model.loglikes(point, return_derived=False)
    assert np.all(np.isfinite(loglikes))

    like = model.likelihood[like_name]
    assert ("pp" in like.get_requirements()["Cl"]) is use_lensing
    problem = like.make_fast_problem()

    # In-process reference: direct clipy.clik + Cobaya's upstream Planck Prior.
    plik_defaults = get_default_info(
        "planck_2018_highl_plik.TTTEEE", "likelihood", return_yaml=False
    )
    paramz = Parameterization(plik_defaults["params"])
    cobaya_prior = Prior(paramz, plik_defaults["prior"])
    prior_order = list(paramz.sampled_params())
    fixed_values = dict(paramz.constant_params())

    direct_cliks = {}
    for short_name, component_name in like.components.items():
        comp_defaults = get_default_info(
            component_name, "likelihood", return_yaml=False
        )
        commands = comp_defaults.get("commands")
        options = {"crop": commands} if commands else {}
        direct_cliks[short_name] = clipy.clik(
            like.component_files[short_name], **options
        )

    spectra = like.provider.get_Cl(ell_factor=False, units="FIRASmuK2")
    cmb_order = ("tt", "ee", "bb", "te", "tb", "eb")
    lensing_order = ("pp", *cmb_order)
    ref = np.asarray(like.fast_reference, dtype=float)
    bounds = np.asarray(like.fast_bounds, dtype=float)
    assert ("lensing" in like.component_loglikes(ref)) is use_lensing
    test_points = [
        ref,
        _perturb_inside(ref, bounds, 0.01),
        _perturb_inside(ref, bounds, -0.01),
    ]

    for fast in test_points:
        nuisance = dict(fixed_values)
        nuisance.update(zip(like.fast_names, map(float, fast)))

        direct_data = 0.0
        for clik_like in direct_cliks.values():
            lmax_array = np.asarray(clik_like.lmax, dtype=int)
            lmax = int(np.max(lmax_array))
            cl_order = lensing_order if len(lmax_array) == 7 else cmb_order
            cls = np.stack(
                [
                    (
                        np.asarray(spectra[name][: lmax + 1], dtype=float)
                        if ell_max >= 0 and name in spectra
                        else np.zeros(lmax + 1, dtype=float)
                    )
                    for name, ell_max in zip(cl_order, lmax_array)
                ]
            )
            direct_data += float(clik_like(cls, nuisance))

        prior_vec = np.asarray(
            [nuisance[name] for name in prior_order], dtype=float
        )
        direct_total = direct_data + float(cobaya_prior.logp(prior_vec))
        wrapped_total = (
            float(problem.evaluate(fast)) + like.normalization_offset
        )
        assert wrapped_total == pytest.approx(direct_total, rel=0.0, abs=1e-7)

    # Default BoundedLaplaceISIntegrator runs cleanly and is deterministic.
    logp1 = like.logp()
    logp2 = like.logp()
    assert np.isfinite(logp1)
    assert logp1 == pytest.approx(logp2, rel=0.0, abs=0.0)


def test_spt_candl_matches_direct_cobaya():
    pytest.importorskip("cobaya")
    pytest.importorskip("camb")
    candl = pytest.importorskip("candl")
    spt_data = pytest.importorskip("spt_candl_data")

    from cobaya.model import get_model

    like_name = "marg_fast_slow.cobaya_likelihoods.CandlSPTMarginalized"
    info = _lcdm_camb_info(
        likelihood={
            like_name: {
                "data_set_file": "spt_candl_data.SPT3G_D1_TnE_multifreq",
                "preset": "spt3g_d1_tne",
                "external_prior_parameters": ["tau"],
                "normalization": "normalized",
                "diagnostics": False,
            }
        },
        lmax=4200,
    )
    model = get_model(info)
    point = _reference_point(info, model.parameterization.sampled_params())
    loglikes = model.loglikes(point, return_derived=False)
    assert np.all(np.isfinite(loglikes))

    like = model.likelihood[like_name]
    problem = like.make_fast_problem()

    # Independent direct candl.Like reference evaluated on the same CAMB D_l.
    direct_candl = candl.Like(spt_data.SPT3G_D1_TnE_multifreq)
    dls = like.provider.get_Cl(ell_factor=True, units="muK2")
    ells = np.asarray(dls["ell"], dtype=int)
    ell_min = int(direct_candl.ell_min)
    ell_max = int(direct_candl.ell_max)
    start = int(np.searchsorted(ells, ell_min))
    stop = int(np.searchsorted(ells, ell_max)) + 1
    direct_dl = {
        "ell": ells[start:stop],
        "TT": np.asarray(dls["tt"][start:stop], dtype=float),
        "TE": np.asarray(dls["te"][start:stop], dtype=float),
        "EE": np.asarray(dls["ee"][start:stop], dtype=float),
    }

    tau_prior = next(
        p for p in direct_candl.priors if set(p.par_names) == {"tau"}
    )
    tau_value = float(point["tau"])
    tau_var = float(np.asarray(tau_prior.prior_covariance).item())
    tau_mean = float(np.asarray(tau_prior.central_value).item())
    tau_unnorm_penalty = 0.5 * (tau_value - tau_mean) ** 2 / tau_var

    bounds = np.asarray(like.fast_bounds, dtype=float)
    gauss_names: set[str] = set()
    gauss_log_norm = 0.0
    for prior in direct_candl.priors:
        names = tuple(map(str, prior.par_names))
        if set(names) == {"tau"}:
            continue
        cov = np.asarray(prior.prior_covariance, dtype=float)
        _, logdet = np.linalg.slogdet(cov)
        gauss_log_norm += 0.5 * (len(names) * math.log(2.0 * math.pi) + logdet)
        gauss_names.update(names)
    uniform_idx = [
        i for i, n in enumerate(like.fast_names) if n not in gauss_names
    ]
    uniform_log_vol = float(
        np.sum(np.log(bounds[uniform_idx, 1] - bounds[uniform_idx, 0]))
    )
    expected_norm_offset = -gauss_log_norm - uniform_log_vol

    ref = np.asarray(like.fast_reference, dtype=float)
    test_points = [
        ref,
        _perturb_inside(ref, bounds, 0.01),
        _perturb_inside(ref, bounds, -0.01),
    ]
    for fast in test_points:
        pars = dict(zip(like.fast_names, map(float, fast)))
        pars["tau"] = tau_value
        pars["Dl"] = direct_dl
        direct_raw = float(direct_candl.log_like(pars)) + tau_unnorm_penalty
        assert float(problem.evaluate(fast)) == pytest.approx(
            direct_raw, rel=0.0, abs=1e-7
        )
        assert (
            float(problem.evaluate(fast)) + like.normalization_offset
        ) == pytest.approx(
            direct_raw + expected_norm_offset, rel=0.0, abs=1e-7
        )

    logp1 = like.logp()
    logp2 = like.logp()
    assert np.isfinite(logp1)
    assert logp1 == pytest.approx(logp2, rel=0.0, abs=0.0)


def test_act_planck_matches_direct_cobaya():
    pytest.importorskip("cobaya")
    pytest.importorskip("act_dr6_cmbonly")
    pytest.importorskip("camb")

    from cobaya.component import resolve_packages_path
    from cobaya.model import get_model

    from marg_fast_slow import GridIntegrator
    from marg_fast_slow.cobaya_likelihoods.act_planck import act_planck_grid

    packages_path = resolve_packages_path()
    if not packages_path:
        pytest.skip("Cobaya packages_path is not configured")
    required = (
        "data/ACTDR6CMBonly/v1.0/dr6_data_cmbonly.fits",
        "data/planck_2018_pliklite_native/plik_lite_v22.dataset",
        "data/planck_2018_lowT_native/mu_sigma.txt",
    )
    if any(not (Path(packages_path) / name).exists() for name in required):
        pytest.skip("native ACT/Planck data are not installed")

    like_name = "marg_fast_slow.cobaya_likelihoods.ACTPlanckJointMarginalized"
    info = _lcdm_camb_info(
        likelihood={like_name: None},
        lmax=9600,
        packages_path=packages_path,
    )
    model = get_model(info)
    point = _reference_point(info, model.parameterization.sampled_params())
    loglikes = model.loglikes(point, return_derived=False)
    assert np.all(np.isfinite(loglikes))

    like = model.likelihood[like_name]
    problem = like.make_fast_problem()
    spectra = like.provider.get_Cl(ell_factor=True)

    points = np.asarray([[1.0, 1.0], [1.002, 1.003], [0.998, 1.005]])
    actual = np.asarray(problem.evaluate_batch(points))
    expected = []
    for amplitude, polarization in points:
        act = like.act_like.loglike(spectra, amplitude, polarization)
        planck = -0.5 * like.planck_like.get_chi_squared(
            0,
            spectra["tt"],
            spectra["te"],
            spectra["ee"],
            amplitude,
        )
        lowt = like.lowt_like.log_likelihood(spectra["tt"], amplitude)
        calibration_prior = -0.5 * ((amplitude - 1.0) / 0.003) ** 2 - np.log(
            0.003 * np.sqrt(2.0 * np.pi)
        )
        uniform_prior = -np.log((1.5 - 0.5) * (1.1 - 0.9))
        expected.append(act + planck + lowt + calibration_prior + uniform_prior)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(
        [problem.evaluate(p) for p in points], expected, rtol=0.0, atol=1e-7
    )
    assert np.isneginf(problem.evaluate([0.4, 1.0]))
    assert np.isneginf(problem.evaluate([1.0, 1.2]))

    expected_marginal = (
        GridIntegrator(grid=act_planck_grid).integrate(problem).logz
    )
    marginal = like.logp()
    assert np.isfinite(marginal)
    assert marginal == pytest.approx(expected_marginal, abs=1e-10)
    assert like.last_result.method == "grid"
    assert like.last_result.diagnostics["n_evals"] == 64 * 256
