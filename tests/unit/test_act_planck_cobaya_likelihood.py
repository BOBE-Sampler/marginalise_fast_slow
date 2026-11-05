"""Native-likelihood comparisons for the ACT/Planck fast conditional."""

from functools import partial
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

pytest.importorskip("cobaya")
pytest.importorskip("act_dr6_cmbonly")

from cobaya.component import resolve_packages_path  # noqa: E402
from marg_fast_slow import FastProblem, GridIntegrator  # noqa: E402
from marg_fast_slow.cobaya_likelihoods import (  # noqa: E402
    ACTPlanckJointMarginalized,
)
from marg_fast_slow.cobaya_likelihoods.act_planck import (
    act_planck_grid,
)  # noqa: E402


class _Provider:
    def __init__(self, spectra):
        self.spectra = spectra
        self.calls = 0

    def get_Cl(self, *, ell_factor):
        assert ell_factor is True
        self.calls += 1
        return self.spectra


def _packages_path():
    path = resolve_packages_path()
    if not path:
        pytest.skip("Cobaya packages path is not configured")
    required = (
        "data/ACTDR6CMBonly/v1.0/dr6_data_cmbonly.fits",
        "data/planck_2018_pliklite_native/plik_lite_v22.dataset",
        "data/planck_2018_lowT_native/mu_sigma.txt",
    )
    if any(not (Path(path) / name).exists() for name in required):
        pytest.skip("native ACT/Planck data are not installed")
    return path


def test_prior_weighted_grid_matches_analytic_integral():
    amplitude_mean = 1.0
    amplitude_sigma = 0.003
    polarization_mean = 1.002
    polarization_sigma = 0.0025
    bounds = np.asarray([[0.985, 1.015], [0.9, 1.1]])

    def density(points):
        amplitude, polarization = np.asarray(points).T
        return (
            -0.5 * ((amplitude - amplitude_mean) / amplitude_sigma) ** 2
            - np.log(amplitude_sigma * np.sqrt(2.0 * np.pi))
            - np.log(bounds[1, 1] - bounds[1, 0])
            - 0.5
            * ((polarization - polarization_mean) / polarization_sigma) ** 2
        )

    problem = FastProblem(
        names=("A_act", "P_act"),
        log_density=lambda point: float(density(np.asarray(point)[None, :])[0]),
        batch_log_density=density,
        bounds=bounds,
        metadata={
            "calibration_prior": {
                "loc": amplitude_mean,
                "scale": amplitude_sigma,
            }
        },
    )
    result = GridIntegrator(
        grid=partial(act_planck_grid, n_amplitude=32, n_polarization=256)
    ).integrate(problem)

    amplitude_mass = ndtr(
        (bounds[0, 1] - amplitude_mean) / amplitude_sigma
    ) - ndtr((bounds[0, 0] - amplitude_mean) / amplitude_sigma)
    polarization_integral = (
        polarization_sigma
        * np.sqrt(2.0 * np.pi)
        * (
            ndtr((bounds[1, 1] - polarization_mean) / polarization_sigma)
            - ndtr((bounds[1, 0] - polarization_mean) / polarization_sigma)
        )
        / (bounds[1, 1] - bounds[1, 0])
    )
    assert result.logz == pytest.approx(
        np.log(amplitude_mass * polarization_integral), abs=1e-8
    )
    assert result.diagnostics["n_evals"] == 32 * 256
    assert result.samples.shape == (32 * 256, 2)
    assert len(result.log_weights) == 32 * 256


def test_joint_conditional_matches_native_likelihoods_and_priors():
    packages_path = _packages_path()
    likelihood = ACTPlanckJointMarginalized({}, packages_path=packages_path)
    spectra = {name: np.ones(9502) for name in ("tt", "te", "ee")}
    lowt_mean = np.loadtxt(
        Path(packages_path) / "data/planck_2018_lowT_native/mu_sigma.txt"
    )
    spectra["tt"][2:30] = lowt_mean[:28]
    provider = _Provider(spectra)
    likelihood.provider = provider

    assert likelihood.get_requirements() == {
        "Cl": {"tt": 9501, "te": 9501, "ee": 9501}
    }
    problem = likelihood.make_fast_problem()
    assert provider.calls == 1
    assert problem.names == ("A_act", "P_act")

    points = np.asarray([[1.0, 1.0], [1.002, 1.003], [0.998, 1.005]])
    actual = np.asarray(problem.evaluate_batch(points))
    expected = []
    for amplitude, polarization in points:
        act = likelihood.act_like.loglike(spectra, amplitude, polarization)
        planck = -0.5 * likelihood.planck_like.get_chi_squared(
            0,
            spectra["tt"],
            spectra["te"],
            spectra["ee"],
            amplitude,
        )
        lowt = likelihood.lowt_like.log_likelihood(spectra["tt"], amplitude)
        calibration_prior = -0.5 * ((amplitude - 1.0) / 0.003) ** 2 - np.log(
            0.003 * np.sqrt(2.0 * np.pi)
        )
        uniform_prior = -np.log((1.5 - 0.5) * (1.1 - 0.9))
        expected.append(act + planck + lowt + calibration_prior + uniform_prior)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
    np.testing.assert_allclose(
        [problem.evaluate(point) for point in points],
        expected,
        rtol=0,
        atol=1e-7,
    )
    assert np.isneginf(problem.evaluate([0.4, 1.0]))
    assert np.isneginf(problem.evaluate([1.0, 1.2]))
    assert provider.calls == 1

    expected_marginal = (
        GridIntegrator(grid=act_planck_grid).integrate(problem).logz
    )
    marginal = likelihood.logp()
    assert np.isfinite(marginal)
    assert marginal == pytest.approx(expected_marginal, abs=1e-10)
    assert likelihood.last_result.method == "grid"
    assert likelihood.last_result.diagnostics["n_evals"] == 64 * 256
