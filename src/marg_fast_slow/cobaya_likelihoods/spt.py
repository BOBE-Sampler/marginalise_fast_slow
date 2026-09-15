"""Cobaya likelihood for nuisance-marginalised SPT candl data sets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
import importlib
import math
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

try:
    from cobaya.likelihood import Likelihood
except ImportError as error:  # pragma: no cover - exercised without the extra
    raise ImportError(
        "CandlSPTMarginalized requires Cobaya. Install this package with "
        "`pip install .[cobaya,spt]`."
    ) from error

from marg_fast_slow.integrators.factory import build_integrator
from marg_fast_slow.cobaya_likelihoods._diagnostics import (
    build_diagnostic_recorder,
    record_diagnostic,
)
from marg_fast_slow.types import (
    FastProblem,
    IntegrationFailure,
    MarginalResult,
)

# name, reference, lower bound, upper bound. The order is the order exposed by
# spt_candl_data.SPT3G_D1_TnE_multifreq and is deliberately kept explicit.
SPT3G_D1_TNE_FAST_PARAMETERS = (
    ("EE_PolGalDust_Alpha", -2.4168015133765848, -5.0, -1.0),
    ("EE_PolGalDust_Amp", 0.05699852696787985, 0.0, 10.0),
    ("EE_PolGalDust_Beta", 1.5081006277777447, 1.0, 2.0),
    ("Ecal_ext150", 1.0096200923085388, 0.8, 1.2),
    ("Ecal_rel220", 0.9956889292218284, 0.8, 1.2),
    ("Ecal_rel90", 0.9986226815717356, 0.8, 1.2),
    ("Kappa", 4.877458809121052e-06, -0.05, 0.05),
    ("T2P2_150", -0.014640193719050228, -1.0, 1.0),
    ("T2P2_220", -0.02843082802353394, -1.0, 1.0),
    ("T2P2_90", -0.006901264844123428, -1.0, 1.0),
    ("TE_PolGalDust_Alpha", -2.4336574063512777, -5.0, -1.0),
    ("TE_PolGalDust_Amp", 0.10359042604110852, 0.0, 10.0),
    ("TE_PolGalDust_Beta", 1.5116017911414021, 1.0, 2.0),
    ("TT_CIBClustering_Alpha", 0.514063166365708, 0.0, 2.0),
    ("TT_CIB_150x150", 1.8755978848053552, 0.0, 200.0),
    ("TT_CIB_150x220", 7.504893191091496, 0.0, 200.0),
    ("TT_CIB_220x220", 35.42066847355289, 0.0, 200.0),
    ("TT_GalCirrus_Alpha", -2.530208854730539, -5.0, -1.0),
    ("TT_GalCirrus_Amp", 1.985474379353584, 0.0, 50.0),
    ("TT_GalCirrus_Beta", 1.480057747327629, 1.0, 2.0),
    ("TT_Poisson_150x150", 11.872619988472335, 0.0, 200.0),
    ("TT_Poisson_150x220", 32.07434864862036, 0.0, 200.0),
    ("TT_Poisson_220x220", 95.02467452315211, 0.0, 200.0),
    ("TT_Poisson_90x150", 8.61952796282032, 0.0, 200.0),
    ("TT_Poisson_90x220", 16.63736541350286, 0.0, 200.0),
    ("TT_Poisson_90x90", 10.697261369590473, 0.0, 200.0),
    ("TT_kSZ_Amp", 2.3025333954649527, 0.0, 50.0),
    ("TT_tSZ_Amp", 0.939226633133669, 0.0, 50.0),
    ("Tcal_ext150", 1.0002829087744192, 0.8, 1.2),
    ("Tcal_rel220", 1.0086625222429995, 0.8, 1.2),
    ("Tcal_rel90", 1.0002057473508388, 0.8, 1.2),
    ("beta_1", -0.45016583748734634, -5.0, 5.0),
    ("beta_2", -0.6286753829117221, -5.0, 5.0),
    ("beta_3", 0.48764987966697554, -5.0, 5.0),
    ("beta_4", -0.8644823173092157, -5.0, 5.0),
    ("beta_5", -0.037168925950716754, -5.0, 5.0),
    ("beta_6", -1.1023662943162276, -5.0, 5.0),
    ("beta_7", 0.12926663836645239, -5.0, 5.0),
    ("beta_8", -0.3697908684339112, -5.0, 5.0),
    ("beta_9", 0.21868843569596694, -5.0, 5.0),
    ("beta_pol_150", 0.6158363026993121, 0.0, 1.0),
    ("beta_pol_220", 0.6149421853281525, 0.0, 1.0),
    ("beta_pol_90", 0.48319396965451367, 0.0, 1.0),
)


_FAST_PARAMETER_PRESETS = {
    "spt3g_d1_tne": SPT3G_D1_TNE_FAST_PARAMETERS,
}


def _preset_as_mapping(name: str | None) -> dict[str, dict[str, float]]:
    if name is None:
        return {}
    try:
        rows = _FAST_PARAMETER_PRESETS[str(name).strip().lower()]
    except KeyError as error:
        raise ValueError(
            f"unknown fast-parameter preset {name!r}; choose from "
            f"{sorted(_FAST_PARAMETER_PRESETS)} or use null with a complete "
            "fast_parameters mapping"
        ) from error
    return {
        parameter: {"reference": reference, "min": lower, "max": upper}
        for parameter, reference, lower, upper in rows
    }


def _merge_fast_parameter_settings(
    preset: str | None,
    overrides: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    settings = _preset_as_mapping(preset)
    if overrides is None:
        return settings
    if not isinstance(overrides, Mapping):
        raise TypeError("fast_parameters must be a mapping")
    for name, override in overrides.items():
        if not isinstance(override, Mapping):
            raise TypeError(f"fast parameter {name!r} must be a mapping")
        current = deepcopy(settings.get(str(name), {}))
        for key, value in override.items():
            if key == "prior" and isinstance(value, Mapping):
                prior = dict(current.get("prior") or {})
                if "min" in current:
                    prior.setdefault("min", current["min"])
                if "max" in current:
                    prior.setdefault("max", current["max"])
                prior.update(value)
                current["prior"] = prior
            else:
                current[key] = value
        settings[str(name)] = current
    return settings


def _read_fast_parameter(
    name: str,
    setting: Mapping[str, Any],
) -> tuple[float, float, float]:
    reference = setting.get("reference", setting.get("ref"))
    if "bounds" in setting:
        bounds = setting["bounds"]
        if not isinstance(bounds, Sequence) or len(bounds) != 2:
            raise ValueError(
                f"fast parameter {name!r} bounds must have length two"
            )
        lower, upper = bounds
    elif isinstance(setting.get("prior"), Mapping):
        prior = setting["prior"]
        lower = prior.get("min", setting.get("min"))
        upper = prior.get("max", setting.get("max"))
    else:
        lower, upper = setting.get("min"), setting.get("max")
    if reference is None or lower is None or upper is None:
        raise ValueError(
            f"fast parameter {name!r} requires a reference/ref and finite "
            "min/max bounds"
        )
    reference, lower, upper = map(float, (reference, lower, upper))
    if not np.all(np.isfinite([reference, lower, upper])) or lower >= upper:
        raise ValueError(f"fast parameter {name!r} has invalid values")
    if not lower <= reference <= upper:
        raise ValueError(
            f"fast parameter {name!r} reference is outside its bounds"
        )
    return reference, lower, upper


def _resolve_fast_parameters(
    expected_names: Sequence[str],
    *,
    preset: str | None,
    overrides: Mapping[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray]:
    settings = _merge_fast_parameter_settings(preset, overrides)
    expected_names = tuple(map(str, expected_names))
    mismatch = set(settings) ^ set(expected_names)
    if mismatch:
        missing = sorted(set(expected_names) - set(settings))
        extra = sorted(set(settings) - set(expected_names))
        raise ValueError(
            "fast parameter configuration does not match candl; "
            f"missing={missing}, extra={extra}"
        )
    values = [
        _read_fast_parameter(name, settings[name]) for name in expected_names
    ]
    reference = np.asarray([value[0] for value in values], dtype=float)
    bounds = np.asarray(
        [[value[1], value[2]] for value in values],
        dtype=float,
    )
    return reference, bounds


def _resolve_data_set(data_set_file):
    if not isinstance(data_set_file, str):
        return data_set_file
    try:
        module_name, attribute = data_set_file.rsplit(".", 1)
        return getattr(importlib.import_module(module_name), attribute)
    except (AttributeError, ImportError, ValueError):
        return data_set_file


def _remove_internal_priors(
    likelihood, names: Sequence[str]
) -> tuple[str, ...]:
    if isinstance(names, str):
        names = (names,)
    names = set(map(str, names))
    kept = []
    removed: list[str] = []
    for prior in likelihood.priors:
        prior_names = set(map(str, prior.par_names))
        if prior_names.intersection(names):
            if not prior_names.issubset(names):
                raise ValueError(
                    "cannot separate a candl prior that mixes internally and "
                    f"externally managed parameters: {sorted(prior_names)}"
                )
            removed.extend(sorted(prior_names))
        else:
            kept.append(prior)
    likelihood.priors = kept
    likelihood.required_prior_parameters = sorted(
        {str(parameter) for prior in kept for parameter in prior.par_names}
    )
    return tuple(removed)


def _normalization_offset(
    likelihood,
    fast_names: Sequence[str],
    fast_bounds,
    mode: str,
) -> tuple[float, dict[str, Any]]:
    fast_names = tuple(map(str, fast_names))
    fast_name_set = set(fast_names)
    gaussian_names: set[str] = set()
    gaussian_log_normalization = 0.0
    prior_blocks = []
    for prior in likelihood.priors:
        names = tuple(map(str, prior.par_names))
        if not set(names).issubset(fast_name_set):
            raise ValueError(
                "candl retains an internal prior outside the integrated fast "
                f"space: {names}"
            )
        overlap = gaussian_names.intersection(names)
        if overlap:
            raise ValueError(
                f"overlapping candl fast-prior blocks: {sorted(overlap)}"
            )
        if bool(getattr(prior, "multiplicative_par", False)):
            raise ValueError(
                "normalization of multiplicative candl priors is not supported"
            )
        covariance = np.asarray(prior.prior_covariance, dtype=float)
        if covariance.shape != (len(names), len(names)):
            raise ValueError(f"invalid candl prior covariance for {names}")
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0:
            message = f"non-positive candl prior covariance for {names}"
            raise ValueError(message)
        log_normalization = 0.5 * (
            len(names) * math.log(2.0 * math.pi) + logdet
        )
        gaussian_log_normalization += log_normalization
        gaussian_names.update(names)
        prior_blocks.append(names)

    bounds = np.asarray(fast_bounds, dtype=float)
    uniform_names = tuple(
        name for name in fast_names if name not in gaussian_names
    )
    uniform_indices = [fast_names.index(name) for name in uniform_names]
    uniform_log_volume = float(
        np.sum(np.log(bounds[uniform_indices, 1] - bounds[uniform_indices, 0]))
    )
    mode = str(mode).strip().lower()
    if mode == "normalized":
        offset = -gaussian_log_normalization - uniform_log_volume
    elif mode == "raw":
        offset = 0.0
    else:
        raise ValueError("normalization must be 'normalized' or 'raw'")
    return float(offset), {
        "mode": mode,
        "gaussian_prior_blocks": tuple(prior_blocks),
        "uniform_prior_parameters": uniform_names,
        "gaussian_log_normalization": float(gaussian_log_normalization),
        "uniform_log_volume": uniform_log_volume,
    }


class CandlSPTMarginalized(Likelihood):
    """Marginalise a candl SPT likelihood over its nuisance parameters.

    The fast parameters are private configuration, not Cobaya parameters. The
    class requests CMB spectra from Cobaya's outer theory provider, constructs
    the 43-dimensional conditional, and returns its prior-normalised integral.
    Slow-only likelihoods such as MUSE should be separate likelihood entries.
    """

    data_set_file: Any = "spt_candl_data.SPT3G_D1_TnE_multifreq"
    variant: str | None = None
    feedback: bool = False
    add_logdet: bool = False
    data_selection: Any = None
    additional_args: Mapping[str, Any] = {}

    # Internal candl priors for these slow parameters are removed. They belong
    # in the outer Cobaya params/prior block instead.
    external_prior_parameters: Sequence[str] = ("tau",)

    fast_parameter_preset: str | None = "spt3g_d1_tne"
    fast_parameters: Mapping[str, Any] | None = None
    batch_size: int = 512
    normalization: str = "normalized"
    logz_offset: float = 0.0
    diagnostics: Any = None
    integrator: Any = {
        "method": "bounded_laplace_is",
        "options": {
            "n_residual_draws": 2_048,
            "max_candidate_multiplier": 2_000.0,
            "seed": 42,
            "residual_seed": 42,
            "use_common_randoms": True,
            "maxiter": 2_000,
            "maxcor": 43,
            "hessian_floor": 1.0e-4,
            "hessian_relative_floor": 1.0e-4,
            "ftol": 1.0e-9,
            "gtol": 1.0e-8,
        },
    }

    def initialize(self) -> None:
        try:
            import candl
        except ImportError as error:
            raise ImportError(
                "CandlSPTMarginalized requires candl. Install this package "
                "with `pip install .[cobaya,spt]`."
            ) from error

        init_args = dict(self.additional_args or {})
        init_args.update(
            variant=self.variant,
            feedback=bool(self.feedback),
            add_logdet=bool(self.add_logdet),
        )
        if self.data_selection is not None:
            init_args["data_selection"] = self.data_selection
        self.candl_like = candl.Like(
            _resolve_data_set(self.data_set_file),
            **init_args,
        )

        removed = _remove_internal_priors(
            self.candl_like,
            self.external_prior_parameters,
        )
        self.fast_names = tuple(
            map(str, self.candl_like.required_nuisance_parameters)
        )
        reference, bounds = _resolve_fast_parameters(
            self.fast_names,
            preset=self.fast_parameter_preset,
            overrides=self.fast_parameters,
        )
        self.fast_reference = jnp.asarray(reference, dtype=float)
        self.fast_bounds = jnp.asarray(bounds, dtype=float)
        self.batch_size = int(self.batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

        automatic_offset, normalization_info = _normalization_offset(
            self.candl_like,
            self.fast_names,
            self.fast_bounds,
            self.normalization,
        )
        self.normalization_offset = automatic_offset + float(self.logz_offset)
        self.normalization_info = normalization_info | {
            "removed_internal_priors": removed,
            "explicit_logz_offset": float(self.logz_offset),
            "total_logz_offset": self.normalization_offset,
        }
        self._integrator = build_integrator(self.integrator)
        self._diagnostic_recorder = build_diagnostic_recorder(self.diagnostics)
        self._last_result: MarginalResult | None = None
        self._requirements = self._build_requirements()
        self._build_fast_functions()

        self.log.info(
            "Marginalising %d candl nuisance parameters with %s; "
            "normalization offset %.8g",
            len(self.fast_names),
            self._integrator.method,
            self.normalization_offset,
        )
        if self._diagnostic_recorder is not None:
            self.log.info(
                "Recording integrator diagnostics in %s",
                self._diagnostic_recorder.path,
            )

    def _build_requirements(self) -> dict[str, dict[str, int]]:
        try:
            dl_requirements = self.candl_like.requirements_dict["Dl"]
        except (AttributeError, KeyError) as error:
            raise ValueError(
                "candl likelihood does not expose Dl requirements"
            ) from error
        cl_requirements = {}
        for spectrum, ell_max in dl_requirements.items():
            spectrum = str(spectrum).lower()
            cl_requirements["pp" if spectrum == "kk" else spectrum] = int(
                ell_max
            )
        return {"Cl": cl_requirements}

    def get_requirements(self):
        """Request theory spectra, but no marginalised nuisance parameters."""

        return deepcopy(self._requirements)

    def _build_fast_functions(self) -> None:
        likelihood = self.candl_like
        fast_names = self.fast_names

        def log_density(theory, fast):
            parameters = {
                name: fast[index] for index, name in enumerate(fast_names)
            }
            parameters["Dl"] = theory
            return likelihood.log_like(parameters)

        self._log_density = jax.jit(log_density)
        self._value_and_gradient = jax.jit(
            jax.value_and_grad(log_density, argnums=1)
        )
        self._gradient = jax.jit(jax.grad(log_density, argnums=1))
        self._hessian = jax.jit(jax.hessian(log_density, argnums=1))
        self._batch_log_density = jax.jit(
            jax.vmap(log_density, in_axes=(None, 0))
        )

    @staticmethod
    def _spectrum(dls: Mapping[str, Any], name: str):
        for candidate in (name, name.lower(), name.upper()):
            if candidate in dls:
                return dls[candidate]
        raise KeyError(f"Cobaya theory provider did not return {name!r}")

    def _theory_dls(self) -> dict[str, jax.Array]:
        dls = self.provider.get_Cl(ell_factor=True, units="muK2")
        ells = np.asarray(self._spectrum(dls, "ell"), dtype=int)
        ell_min = int(self.candl_like.ell_min)
        ell_max = int(self.candl_like.ell_max)
        start = int(np.searchsorted(ells, ell_min))
        stop = int(np.searchsorted(ells, ell_max)) + 1
        if (
            start >= len(ells)
            or stop > len(ells)
            or ells[start] != ell_min
            or ells[stop - 1] != ell_max
        ):
            raise ValueError(
                "Cobaya theory spectra do not cover candl's multipole range "
                f"[{ell_min}, {ell_max}]"
            )
        result = {"ell": jnp.asarray(ells[start:stop])}
        for spectrum in self._requirements["Cl"]:
            if spectrum == "pp":
                output_name = "kk"
                values = self._spectrum(dls, "pp") * jnp.pi / 2.0
            else:
                output_name = spectrum.upper()
                values = self._spectrum(dls, spectrum)
            result[output_name] = jnp.asarray(values[start:stop])
        return result

    def _evaluate_batch(self, theory, points):
        points = jnp.asarray(points, dtype=float)
        values = []
        for start in range(0, len(points), self.batch_size):
            chunk = points[start : start + self.batch_size]  # noqa: E203
            n_chunk = len(chunk)
            if n_chunk < self.batch_size:
                padding = jnp.broadcast_to(
                    self.fast_reference,
                    (self.batch_size - n_chunk, len(self.fast_names)),
                )
                chunk = jnp.concatenate((chunk, padding))
            values.append(self._batch_log_density(theory, chunk)[:n_chunk])
        return (
            jnp.concatenate(values) if values else jnp.empty((0,), dtype=float)
        )

    def _make_fast_problem(self) -> FastProblem:
        theory = self._theory_dls()

        return FastProblem(
            names=self.fast_names,
            log_density=lambda fast: self._log_density(theory, fast),
            bounds=self.fast_bounds,
            reference=self.fast_reference,
            batch_log_density=lambda points: self._evaluate_batch(
                theory, points
            ),
            value_and_gradient=lambda fast: self._value_and_gradient(
                theory, fast
            ),
            gradient=lambda fast: self._gradient(theory, fast),
            hessian=lambda fast: self._hessian(theory, fast),
            metadata={
                "derivative_source": "JAX candl fast conditional",
                "normalization": self.normalization_info,
            },
        )

    @property
    def last_result(self) -> MarginalResult | None:
        """The latest result, including diagnostics and fast samples."""

        return self._last_result

    def logp(self, _derived=None, **params_values):
        """Return the deterministic, slow-only marginal log likelihood."""

        del _derived, params_values
        start = time.perf_counter()
        problem: FastProblem | None = None
        integration_start: float | None = None
        try:
            problem = self._make_fast_problem()
            integration_start = time.perf_counter()
            result = self._integrator.integrate(problem, state=None)
            finished = time.perf_counter()
            diagnostics = dict(result.diagnostics)
            diagnostics.update(
                {
                    "fast_problem_setup_seconds": integration_start - start,
                    "fast_integration_seconds": finished - integration_start,
                    "slow_point_evaluation_seconds": finished - start,
                }
            )
            logz = float(result.logz + self.normalization_offset)
            result = replace(result, logz=logz, diagnostics=diagnostics)
            if math.isnan(logz) or logz == math.inf:
                raise IntegrationFailure(
                    "SPT nuisance marginalisation returned an invalid log "
                    "value",
                    reason="invalid_marginal_loglike",
                    diagnostics=dict(result.diagnostics),
                )
        except Exception as error:
            failed = time.perf_counter()
            record_diagnostic(
                self._diagnostic_recorder,
                provider=self.provider,
                problem=problem,
                result=None,
                elapsed_seconds=failed - start,
                error=error,
                evaluation_diagnostics={
                    "fast_problem_setup_seconds": (
                        (integration_start or failed) - start
                    ),
                    "fast_integration_seconds": (
                        failed - integration_start
                        if integration_start is not None
                        else 0.0
                    ),
                    "slow_point_evaluation_seconds": failed - start,
                },
            )
            raise
        self._last_result = result
        record_diagnostic(
            self._diagnostic_recorder,
            provider=self.provider,
            problem=problem,
            result=result,
            elapsed_seconds=finished - start,
        )
        return logz


class Muse3GLikelihood(Likelihood):
    """Thin Cobaya adapter for the released MUSE likelihood.

    This mirrors ``muse3glike.cobaya`` but guarantees a Python ``float``
    return. Some JAX/Cobaya combinations otherwise expose a scalar JAX array
    whose ``__len__`` attribute makes Cobaya index a zero-dimensional value.
    """

    filename: str | None = None
    components: Sequence[str] = ("ϕϕ",)

    def initialize(self) -> None:
        try:
            import muse3glike
        except ImportError as error:
            raise ImportError(
                "Muse3GLikelihood requires the official muse3glike package. "
                "Install this package with `pip install .[cobaya,spt]`."
            ) from error
        if isinstance(self.components, str):
            self.components = (self.components,)
        else:
            self.components = tuple(self.components)
        self.muse_like = muse3glike.spt3g_2yr_delensed_ee_optimal_pp_muse(
            filename=self.filename,
            components=list(self.components),
        )

    def get_requirements(self):
        # Retain the upstream wrapper's unlensed-EE request. Its authors note
        # that Cobaya may otherwise fail while finding a starting point, even
        # for a phi-phi-only likelihood.
        requirements = {"unlensed_Cl": {"ee": 5_000}}
        if "ϕϕ" in self.components:
            requirements["Cl"] = {"pp": 3_000}
        return requirements

    def logp(self, _derived=None, **params_values):
        del _derived, params_values
        ell_min = int(self.muse_like.BPWF["ℓ"][0])
        ell_max = int(self.muse_like.BPWF["ℓ"][-1])
        ell_slice = slice(ell_min, ell_max + 1)
        inputs = {}
        if "EE" in self.components:
            inputs["EE"] = self.provider.get_unlensed_Cl(ell_factor=False)[
                "ee"
            ][ell_slice]
        if "ϕϕ" in self.components:
            inputs["ϕϕ"] = self.provider.get_Cl(ell_factor=False)["pp"][
                ell_slice
            ]
        return float(self.muse_like.loglike(inputs))


__all__ = [
    "CandlSPTMarginalized",
    "Muse3GLikelihood",
    "SPT3G_D1_TNE_FAST_PARAMETERS",
]
