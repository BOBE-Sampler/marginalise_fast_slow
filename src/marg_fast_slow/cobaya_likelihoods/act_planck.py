"""Joint ACT DR6 and Planck primary-CMB fast-parameter conditional."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr, ndtri

try:
    from cobaya.likelihood import Likelihood
except ImportError as error:  # pragma: no cover - optional dependency guard
    raise ImportError(
        "ACTPlanckJointMarginalized requires Cobaya. Install this package "
        "with `pip install .[cobaya]`."
    ) from error

from marg_fast_slow.integrators.base import GridIntegrator
from marg_fast_slow.integrators.factory import build_integrator
from marg_fast_slow.types import FastProblem, MarginalResult


@dataclass(frozen=True)
class _QuadraticBandpowers:
    """Chi-square after projecting theory through fixed bandpower windows."""

    constant: float
    linear: np.ndarray
    gram: np.ndarray

    @classmethod
    def from_data(cls, data, inverse_covariance, templates):
        residual = np.asarray(data, dtype=float) - np.sum(templates, axis=1)
        weighted_residual = inverse_covariance @ residual
        weighted_templates = inverse_covariance @ templates
        return cls(
            constant=float(residual @ weighted_residual),
            linear=templates.T @ weighted_residual,
            gram=templates.T @ weighted_templates,
        )

    def chi_square(self, coefficient_changes):
        changes = np.asarray(coefficient_changes, dtype=float)
        return (
            self.constant
            - 2.0 * (changes @ self.linear)
            + np.einsum("...i,ij,...j->...", changes, self.gram, changes)
        )


def _act_templates(likelihood, cls: Mapping[str, np.ndarray]) -> np.ndarray:
    templates = np.zeros((len(likelihood.data_vec), 3), dtype=float)
    columns = {"tt": 0, "te": 1, "ee": 2}
    for spectrum in likelihood.spec_meta:
        pol = spectrum["pol"]
        window = spectrum["window"]
        templates[spectrum["idx"], columns[pol]] = (
            window.weight.T @ cls[pol][window.values]
        )
    return templates


def _planck_template(likelihood, cls: Mapping[str, np.ndarray]) -> np.ndarray:
    template = np.empty(len(likelihood.X_data), dtype=float)
    position = 0
    for spectrum_index, name in enumerate(("tt", "te", "ee")):
        cell = cls[name]
        for bin_index in likelihood.used_bins[spectrum_index]:
            lo = likelihood.blmin[bin_index]
            hi = likelihood.blmax[bin_index] + 1
            template[position] = cell[lo:hi] @ likelihood.weights[lo:hi]
            position += 1
    if position != len(template):
        raise ValueError("Planck bandpower template has the wrong length")
    return template[:, None]


def act_planck_grid(
    problem: FastProblem,
    *,
    n_amplitude: int = 64,
    n_polarization: int = 256,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Physical quadrature axes, concentrated around the A_act prior.

    Each axis contains nodes and log integration weights. The amplitude
    quantile Jacobian converts its weights back to physical A_act measure;
    the FastProblem density already contains the normalized priors.
    """
    if problem.names != ("A_act", "P_act") or problem.bounds is None:
        raise ValueError(
            "ACT/Planck grid requires bounded (A_act, P_act) parameters"
        )
    if n_amplitude < 1 or n_polarization < 1:
        raise ValueError("quadrature node counts must be positive")
    try:
        prior = problem.metadata["calibration_prior"]
        mean = float(prior["loc"])
        sigma = float(prior["scale"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "FastProblem metadata needs calibration_prior loc and scale"
        ) from error
    if not np.isfinite(mean) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("calibration prior needs a finite mean and sigma > 0")

    (lo_a, hi_a), (lo_p, hi_p) = np.asarray(problem.bounds, dtype=float)
    cdf_lo = ndtr((lo_a - mean) / sigma)
    cdf_width = ndtr((hi_a - mean) / sigma) - cdf_lo
    if not np.isfinite(cdf_width) or cdf_width <= 0:
        raise ValueError("A_act bounds contain no resolvable Gaussian mass")

    a_unit, a_weights = leggauss(int(n_amplitude))
    p_unit, p_weights = leggauss(int(n_polarization))
    amplitude = mean + sigma * ndtri(cdf_lo + cdf_width * (a_unit + 1.0) / 2.0)
    polarization = lo_p + (hi_p - lo_p) * (p_unit + 1.0) / 2.0
    standardized = (amplitude - mean) / sigma
    log_normal_density = -0.5 * standardized**2 - math.log(
        sigma * math.sqrt(2.0 * math.pi)
    )
    log_a_weights = (
        np.log(a_weights / 2.0) + math.log(cdf_width) - log_normal_density
    )
    log_p_weights = np.log(p_weights * (hi_p - lo_p) / 2.0)
    return (amplitude, log_a_weights), (polarization, log_p_weights)


@dataclass(frozen=True)
class _ACTPlanckConditional:
    act: _QuadraticBandpowers
    planck: _QuadraticBandpowers
    lowt: Any
    tt: np.ndarray
    bounds: np.ndarray
    calibration_mean: float
    calibration_sigma: float

    def evaluate_batch(self, points) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must have shape (n_points, 2)")
        result = np.full(len(points), -np.inf)
        inside = np.all(
            (points >= self.bounds[:, 0]) & (points <= self.bounds[:, 1]),
            axis=1,
        )
        if not np.any(inside):
            return result

        values = points[inside]
        amplitude, polarization = values.T
        amplitude_inverse_squared = amplitude**-2
        act_coefficients = np.column_stack(
            (
                amplitude_inverse_squared,
                amplitude_inverse_squared / polarization,
                amplitude_inverse_squared / polarization**2,
            )
        )
        act_chi2 = self.act.chi_square(act_coefficients - 1.0)
        planck_chi2 = self.planck.chi_square(
            (amplitude_inverse_squared - 1.0)[:, None]
        )

        # On a tensor grid, each A_act occurs at many P_act nodes. Evaluate the
        # non-Gaussian low-ell likelihood only once per distinct A_act.
        distinct_amplitudes, inverse = np.unique(amplitude, return_inverse=True)
        lowt_values = np.asarray(
            [
                self.lowt.log_likelihood(self.tt, value)
                for value in distinct_amplitudes
            ],
            dtype=float,
        )[inverse]
        normal_logprior = -0.5 * (
            (amplitude - self.calibration_mean) / self.calibration_sigma
        ) ** 2 - np.log(self.calibration_sigma * np.sqrt(2.0 * np.pi))
        uniform_logprior = -np.log(np.prod(np.diff(self.bounds, axis=1)))
        result[inside] = (
            -0.5 * (act_chi2 + planck_chi2)
            + lowt_values
            + normal_logprior
            + uniform_logprior
        )
        return result

    def evaluate(self, point) -> float:
        return float(self.evaluate_batch(np.asarray(point)[None, :])[0])


class ACTPlanckJointMarginalized(Likelihood):
    """Marginalize ACT/Planck calibration with prior-weighted 2D quadrature."""

    act_options: Mapping[str, Any] = {
        "ell_cuts": {
            "TT": [600, 8500],
            "TE": [600, 8500],
            "EE": [600, 8500],
        },
        "input_file": "dr6_data_cmbonly.fits",
        "lmax_theory": 9500,
    }
    planck_options: Mapping[str, Any] = {
        "dataset_params": {
            "use_cl": "tt te ee",
            "lmin_cuts": "0 0 0",
            "lmax_cuts": "1000 600 600",
        }
    }
    lowt_options: Mapping[str, Any] = {}
    fast_bounds: Mapping[str, tuple[float, float]] = {
        "A_act": (0.5, 1.5),
        "P_act": (0.9, 1.1),
    }
    calibration_mean: float = 1.0
    calibration_sigma: float = 0.003
    integrator: Any = None

    def initialize(self) -> None:
        try:
            from act_dr6_cmbonly.act_dr6_cmbonly import ACTDR6CMBonly
            from act_dr6_cmbonly.PlanckActCut import PlanckActCut
            from cobaya.likelihoods.planck_2018_lowl.TT import TT
        except ImportError as error:
            raise ImportError(
                "ACTPlanckJointMarginalized requires act_dr6_cmbonly and "
                "Cobaya's native Planck likelihoods."
            ) from error

        self.fast_names = ("A_act", "P_act")
        if set(self.fast_bounds) != set(self.fast_names):
            raise ValueError("fast_bounds must contain A_act and P_act")
        self._bounds = np.asarray(
            [self.fast_bounds[name] for name in self.fast_names], dtype=float
        )
        if not np.all(np.isfinite(self._bounds)) or not np.all(
            self._bounds[:, 0] < self._bounds[:, 1]
        ):
            raise ValueError("fast_bounds must be finite and increasing")
        if np.any(self._bounds <= 0):
            raise ValueError("A_act and P_act bounds must be positive")
        if not np.isfinite(self.calibration_mean) or not (
            np.isfinite(self.calibration_sigma) and self.calibration_sigma > 0
        ):
            raise ValueError(
                "calibration prior must have a finite mean and positive sigma"
            )

        self.act_like = ACTDR6CMBonly(
            dict(self.act_options), packages_path=self.packages_path
        )
        self.planck_like = PlanckActCut(
            dict(self.planck_options), packages_path=self.packages_path
        )
        self.lowt_like = TT(
            dict(self.lowt_options), packages_path=self.packages_path
        )
        requirements = (
            self.act_like.get_requirements(),
            self.planck_like.get_requirements(),
            self.lowt_like.get_requirements(),
        )
        cl_requirements: dict[str, int] = {}
        for requirement in requirements:
            for name, ell_max in requirement["Cl"].items():
                key = name.lower()
                cl_requirements[key] = max(
                    cl_requirements.get(key, 0), int(ell_max)
                )
        self._requirements = {"Cl": cl_requirements}
        self._last_cl_index = {name: -1 for name in cl_requirements}
        for spectrum in self.act_like.spec_meta:
            name = spectrum["pol"]
            self._last_cl_index[name] = max(
                self._last_cl_index[name],
                int(np.max(spectrum["window"].values)),
            )
        for name, used_bins in zip(
            ("tt", "te", "ee"), self.planck_like.used_bins
        ):
            if len(used_bins):
                self._last_cl_index[name] = max(
                    self._last_cl_index[name],
                    int(np.max(self.planck_like.blmax[used_bins])),
                )
        self._last_cl_index["tt"] = max(
            self._last_cl_index["tt"], int(self.lowt_like.lmax)
        )
        self._integrator = (
            GridIntegrator(grid=act_planck_grid)
            if self.integrator is None
            else build_integrator(self.integrator)
        )
        self._last_result: MarginalResult | None = None

    def get_requirements(self):
        """Request spectra, with both calibration parameters kept private."""
        return {"Cl": dict(self._requirements["Cl"])}

    def make_fast_problem(self) -> FastProblem:
        """Freeze CLASS spectra into the ACT/Planck calibration conditional."""
        spectra = self.provider.get_Cl(ell_factor=True)
        cls = {
            name: np.asarray(spectra[name], dtype=float)
            for name in ("tt", "te", "ee")
        }
        for name, ell_max in self._last_cl_index.items():
            if len(cls[name]) <= ell_max:
                raise ValueError(
                    f"theory {name} spectrum does not reach ell {ell_max}"
                )
        act = _QuadraticBandpowers.from_data(
            self.act_like.data_vec,
            self.act_like.inv_cov,
            _act_templates(self.act_like, cls),
        )
        planck = _QuadraticBandpowers.from_data(
            self.planck_like.X_data,
            self.planck_like.invcov,
            _planck_template(self.planck_like, cls),
        )
        conditional = _ACTPlanckConditional(
            act=act,
            planck=planck,
            lowt=self.lowt_like,
            tt=cls["tt"],
            bounds=self._bounds,
            calibration_mean=float(self.calibration_mean),
            calibration_sigma=float(self.calibration_sigma),
        )
        return FastProblem(
            names=self.fast_names,
            log_density=conditional.evaluate,
            batch_log_density=conditional.evaluate_batch,
            bounds=self._bounds,
            reference=np.asarray([self.calibration_mean, 1.0], dtype=float),
            metadata={
                "derivative_source": "none",
                "calibration_prior": {
                    "loc": float(self.calibration_mean),
                    "scale": float(self.calibration_sigma),
                },
            },
        )

    @property
    def last_result(self) -> MarginalResult | None:
        return self._last_result

    def logp(self, _derived=None, **params_values):
        del _derived, params_values
        result = self._integrator.integrate(self.make_fast_problem())
        self._last_result = result
        return float(result.logz)


__all__ = ["ACTPlanckJointMarginalized", "act_planck_grid"]
