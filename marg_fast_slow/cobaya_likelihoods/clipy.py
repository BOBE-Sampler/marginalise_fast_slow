"""Cobaya likelihood for nuisance-marginalised Planck data via clipy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import math
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

try:
    from cobaya.input import get_default_info
    from cobaya.likelihoods.base_classes.planck_clik import (
        get_data_path,
        load_clipy,
    )
except ImportError as error:  # pragma: no cover - optional dependency guard
    raise ImportError(
        "ClipyPlanckMarginalized requires Cobaya and clipy-like."
    ) from error

from marg_fast_slow.cobaya_likelihoods.base import (
    JaxFastConditional,
    MarginalizedCobayaLikelihood,
    merge_nested_mapping,
    normal_confidence_bounds,
    parse_fast_parameters,
    resolve_normalization_mode,
)
from marg_fast_slow.types import FastProblem

PLANCK_2018_PLIK_TTTEEE_LOWL_LOWE = "planck_2018_plik_ttteee_lowl_lowe"

_COMPONENTS = {
    "highl": "planck_2018_highl_plik.TTTEEE",
    "lowT": "planck_2018_lowl.TT_clik",
    "lowE": "planck_2018_lowl.EE_clik",
}
_LENSING_COMPONENT = "planck_2018_lensing.clik"


def _uniform_param(reference: float, lo: float, hi: float) -> dict[str, Any]:
    return {
        "reference": reference,
        "bounds": (lo, hi),
        "prior": {"dist": "uniform", "min": lo, "max": hi},
    }


def _normal_param(loc: float, scale: float) -> dict[str, Any]:
    return {
        "reference": loc,
        "bounds": normal_confidence_bounds(loc, scale),
        "prior": {"dist": "norm", "loc": loc, "scale": scale},
    }


# Uniform bounds are the physical Cobaya priors. Normal-prior bounds are the
# finite box returned by Cobaya at confidence 0.9999995. The density inside the
# numerical box remains the ordinary, untruncated normal density.
_FAST_PARAMETERS = {
    "A_cib_217": _uniform_param(45.0, 0.0, 200.0),
    "xi_sz_cib": _uniform_param(0.55, 0.0, 1.0),
    "A_sz": _uniform_param(5.5, 0.0, 10.0),
    "ps_A_100_100": _uniform_param(250.0, 0.0, 400.0),
    "ps_A_143_143": _uniform_param(43.0, 0.0, 400.0),
    "ps_A_143_217": _uniform_param(42.0, 0.0, 400.0),
    "ps_A_217_217": _uniform_param(116.0, 0.0, 400.0),
    "ksz_norm": _uniform_param(2.7, 0.0, 10.0),
    "gal545_A_100": _normal_param(8.6, 2.0),
    "gal545_A_143": _normal_param(10.6, 2.0),
    "gal545_A_143_217": _normal_param(23.5, 8.5),
    "gal545_A_217": _normal_param(91.9, 20.0),
    "galf_TE_A_100": _normal_param(0.13, 0.042),
    "galf_TE_A_100_143": _normal_param(0.13, 0.036),
    "galf_TE_A_100_217": _normal_param(0.46, 0.09),
    "galf_TE_A_143": _normal_param(0.207, 0.072),
    "galf_TE_A_143_217": _normal_param(0.69, 0.09),
    "galf_TE_A_217": _normal_param(1.938, 0.54),
    "calib_100T": _normal_param(1.0002, 0.0007),
    "calib_217T": _normal_param(0.99805, 0.00065),
    "A_planck": _normal_param(1.0, 0.0025),
}

_FAST_LABELS = {
    "A_cib_217": r"A^\mathrm{CIB}_{217}",
    "xi_sz_cib": r"\xi^{\mathrm{tSZ}\times\mathrm{CIB}}",
    "A_sz": r"A^\mathrm{tSZ}_{143}",
    "ps_A_100_100": r"A^\mathrm{PS}_{100}",
    "ps_A_143_143": r"A^\mathrm{PS}_{143}",
    "ps_A_143_217": r"A^\mathrm{PS}_{\mathrm{143}\times\mathrm{217}}",
    "ps_A_217_217": r"A^\mathrm{PS}_{217}",
    "ksz_norm": r"A^\mathrm{kSZ}",
    "gal545_A_100": r"A^\mathrm{dustTT}_{100}",
    "gal545_A_143": r"A^\mathrm{dustTT}_{143}",
    "gal545_A_143_217": r"A^\mathrm{dustTT}_{\mathrm{143}\times\mathrm{217}}",
    "gal545_A_217": r"A^\mathrm{dustTT}_{217}",
    "galf_TE_A_100": r"A^\mathrm{dustTE}_{100}",
    "galf_TE_A_100_143": r"A^\mathrm{dustTE}_{\mathrm{100}\times\mathrm{143}}",
    "galf_TE_A_100_217": r"A^\mathrm{dustTE}_{\mathrm{100}\times\mathrm{217}}",
    "galf_TE_A_143": r"A^\mathrm{dustTE}_{143}",
    "galf_TE_A_143_217": r"A^\mathrm{dustTE}_{\mathrm{143}\times\mathrm{217}}",
    "galf_TE_A_217": r"A^\mathrm{dustTE}_{217}",
    "calib_100T": r"c_{100}",
    "calib_217T": r"c_{217}",
    "A_planck": r"y_\mathrm{cal}",
}

_FIXED_PARAMETERS = {
    "A_pol": 1.0,
    "calib_100P": 1.021,
    "calib_143P": 0.966,
    "calib_217P": 1.040,
    "cib_index": -1.3,
    "A_sbpx_100_100_TT": 1.0,
    "A_sbpx_143_143_TT": 1.0,
    "A_sbpx_143_217_TT": 1.0,
    "A_sbpx_217_217_TT": 1.0,
    "galf_TE_index": -2.4,
    "galf_EE_index": -2.4,
    "galf_EE_A_100": 0.055,
    "galf_EE_A_100_143": 0.040,
    "galf_EE_A_100_217": 0.094,
    "galf_EE_A_143": 0.086,
    "galf_EE_A_143_217": 0.21,
    "galf_EE_A_217": 0.70,
    "A_cnoise_e2e_100_100_EE": 1.0,
    "A_cnoise_e2e_143_143_EE": 1.0,
    "A_cnoise_e2e_217_217_EE": 1.0,
    "A_sbpx_100_100_EE": 1.0,
    "A_sbpx_100_143_EE": 1.0,
    "A_sbpx_100_217_EE": 1.0,
    "A_sbpx_143_143_EE": 1.0,
    "A_sbpx_143_217_EE": 1.0,
    "A_sbpx_217_217_EE": 1.0,
}

_JOINT_PRIORS = (
    {
        "name": "SZ",
        "parameters": ("ksz_norm", "A_sz"),
        "coefficients": (1.0, 1.6),
        "loc": 9.5,
        "scale": 3.0,
    },
)

_PRESETS = {
    PLANCK_2018_PLIK_TTTEEE_LOWL_LOWE: {
        "components": _COMPONENTS,
        "lensing_component": _LENSING_COMPONENT,
        "fast_parameters": _FAST_PARAMETERS,
        "fixed_parameters": _FIXED_PARAMETERS,
        "joint_priors": _JOINT_PRIORS,
    }
}

_CL_ORDER = ("tt", "ee", "bb", "te", "tb", "eb")
_LENSING_CL_ORDER = ("pp", *_CL_ORDER)


def _spectrum_order(lmax: Sequence[int]) -> tuple[str, ...]:
    if len(lmax) == len(_CL_ORDER):
        return _CL_ORDER
    if len(lmax) == len(_LENSING_CL_ORDER):
        return _LENSING_CL_ORDER
    raise ValueError(
        f"unsupported clipy lmax length {len(lmax)}; expected "
        f"{len(_CL_ORDER)} (CMB) or {len(_LENSING_CL_ORDER)} (lensing)"
    )


def _preset(name: str | None) -> dict[str, Any]:
    if name is None:
        return {
            "components": {},
            "lensing_component": _LENSING_COMPONENT,
            "fast_parameters": {},
            "fixed_parameters": {},
            "joint_priors": (),
        }
    key = str(name).strip().lower()
    try:
        return deepcopy(_PRESETS[key])
    except KeyError as error:
        raise ValueError(
            f"unknown clipy Planck preset {name!r}; choose from "
            f"{sorted(_PRESETS)}"
        ) from error


def _read_joint_priors(priors, fast_names: Sequence[str]):
    fast_names = tuple(fast_names)
    result = []
    for prior in priors:
        if not isinstance(prior, Mapping):
            raise TypeError("each joint prior must be a mapping")
        parameters = tuple(map(str, prior["parameters"]))
        coefficients = tuple(map(float, prior["coefficients"]))
        if len(parameters) != len(coefficients) or not parameters:
            raise ValueError(
                "joint-prior parameters and coefficients must match"
            )
        missing = set(parameters) - set(fast_names)
        if missing:
            raise ValueError(
                "joint prior references unknown fast parameters: "
                f"{sorted(missing)}"
            )
        scale = float(prior["scale"])
        loc = float(prior["loc"])
        if not np.isfinite(loc) or not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("joint normal prior has invalid loc or scale")
        result.append(
            {
                "name": str(prior.get("name", "joint_normal")),
                "indices": tuple(map(fast_names.index, parameters)),
                "parameters": parameters,
                "coefficients": coefficients,
                "loc": loc,
                "scale": scale,
            }
        )
    return tuple(result)


class ClipyPlanckMarginalized(MarginalizedCobayaLikelihood):
    """Marginalise Planck nuisance parameters inside a Cobaya likelihood."""

    preset: str | None = PLANCK_2018_PLIK_TTTEEE_LOWL_LOWE
    use_lensing: bool = False
    components: Mapping[str, str] | None = None
    component_files: Mapping[str, str] | None = None
    fast_parameters: Mapping[str, Any] | None = None
    fixed_parameters: Mapping[str, float] | None = None
    joint_priors: Sequence[Mapping[str, Any]] | None = None

    batch_size: int = 256
    normalization: str = "normalized"
    integrator: Any = {
        "method": "bounded_laplace_is",
        "options": {
            "n_residual_draws": 2_048,
            "max_candidate_multiplier": 2_000.0,
            "seed": 42,
            "use_common_randoms": True,
            "maxiter": 2_000,
            "maxcor": 10,
            "hessian_floor": 1.0e-4,
            "hessian_relative_floor": 1.0e-4,
            "ftol": 1.0e-12,
            "gtol": 1.0e-7,
        },
    }

    def initialize(self) -> None:
        if not isinstance(self.use_lensing, (bool, np.bool_)):
            raise TypeError("use_lensing must be a boolean")
        self.use_lensing = bool(self.use_lensing)

        settings = _preset(self.preset)
        components = merge_nested_mapping(
            settings["components"], self.components, "components"
        )
        if self.use_lensing:
            if "lensing" not in components:
                components["lensing"] = settings["lensing_component"]
            expected_components = {"highl", "lowT", "lowE", "lensing"}
        else:
            expected_components = {"highl", "lowT", "lowE"}
        if set(components) != expected_components:
            if not self.use_lensing and "lensing" in components:
                raise ValueError(
                    "components includes 'lensing' while use_lensing is "
                    "False; set use_lensing=True to enable Planck lensing"
                )
            raise ValueError(
                "components must contain exactly "
                + ", ".join(sorted(expected_components))
            )
        for short_name, component_name in components.items():
            if (
                not isinstance(component_name, str)
                or not component_name.strip()
            ):
                raise ValueError(
                    f"component {short_name!r} must be a non-empty Cobaya "
                    "likelihood name"
                )
        fast_settings = merge_nested_mapping(
            settings["fast_parameters"],
            self.fast_parameters,
            "fast_parameters",
        )
        fixed = merge_nested_mapping(
            settings["fixed_parameters"],
            self.fixed_parameters,
            "fixed_parameters",
        )
        joint_priors = (
            deepcopy(settings["joint_priors"])
            if self.joint_priors is None
            else deepcopy(self.joint_priors)
        )

        parsed = parse_fast_parameters(fast_settings, require_prior=True)
        self.fast_names = parsed["names"]
        self.fast_labels = tuple(
            _FAST_LABELS.get(name, name) for name in self.fast_names
        )
        self.fast_reference = jnp.asarray(parsed["reference"], dtype=float)
        self.fast_bounds = jnp.asarray(parsed["bounds"], dtype=float)
        self.fixed_parameters = {
            name: float(value) for name, value in fixed.items()
        }
        self._normal_indices = jnp.asarray(parsed["normal_indices"])
        self._normal_locs = jnp.asarray(parsed["normal_locs"], dtype=float)
        self._normal_scales = jnp.asarray(parsed["normal_scales"], dtype=float)
        self._joint_priors = _read_joint_priors(joint_priors, self.fast_names)

        mode = resolve_normalization_mode(self.normalization)
        independent_gaussian_log_normalization = float(
            np.sum(np.log(np.sqrt(2.0 * np.pi) * parsed["normal_scales"]))
        )
        joint_gaussian_log_normalization = float(
            sum(
                math.log(math.sqrt(2.0 * math.pi) * prior["scale"])
                for prior in self._joint_priors
            )
        )
        total_log_normalization = (
            parsed["uniform_log_volume"]
            + independent_gaussian_log_normalization
            + joint_gaussian_log_normalization
        )
        automatic_offset = (
            -total_log_normalization if mode == "normalized" else 0.0
        )
        self._prior_log_normalization = -total_log_normalization
        total_offset = automatic_offset + float(self.logz_offset)
        self.normalization_info = {
            "mode": mode,
            "uniform_prior_parameters": parsed["uniform_names"],
            "normal_prior_parameters": parsed["normal_names"],
            "joint_prior_blocks": tuple(
                {
                    "name": prior["name"],
                    "parameters": prior["parameters"],
                    "coefficients": prior["coefficients"],
                    "loc": prior["loc"],
                    "scale": prior["scale"],
                }
                for prior in self._joint_priors
            ),
            "uniform_log_volume": parsed["uniform_log_volume"],
            "independent_gaussian_log_normalization": (
                independent_gaussian_log_normalization
            ),
            "joint_gaussian_log_normalization": (
                joint_gaussian_log_normalization
            ),
            "total_log_normalization": total_log_normalization,
            "explicit_logz_offset": float(self.logz_offset),
            "normalization_offset": total_offset,
        }

        self.batch_size = int(self.batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._load_components(components)
        self._validate_nuisance_partition()
        self._build_fast_functions()
        self._initialize_marginalization(
            normalization_offset=total_offset,
            description="Planck",
        )

    def _load_components(self, components: Mapping[str, str]) -> None:
        install_path = (
            Path(self.packages_path) / "code" / "planck"
            if self.packages_path
            else None
        )
        clipy = load_clipy(
            install_path=str(install_path) if install_path else None,
            logger=self.log,
            default_global=True,
        )
        if not bool(getattr(clipy, "hasjax", False)):
            raise RuntimeError(
                "ClipyPlanckMarginalized requires clipy in JAX mode; ensure "
                "CLIPY_NOJAX is unset and do not load Cobaya's PlanckClik "
                "components in the same process"
            )

        file_overrides = dict(self.component_files or {})
        extra_files = set(file_overrides) - set(components)
        if extra_files:
            raise ValueError(
                "component_files contains unknown components: "
                f"{sorted(extra_files)}"
            )
        likelihoods = {}
        component_lmax = {}
        component_cl_order = {}
        component_single_row: dict[str, int | None] = {}
        requirements: dict[str, int] = {}
        resolved_files = {}
        for short_name, component_name in components.items():
            defaults = get_default_info(
                component_name, "likelihood", return_yaml=False
            )
            if short_name in file_overrides:
                filename = Path(file_overrides[short_name]).expanduser()
            else:
                clik_file = Path(defaults["clik_file"])
                if clik_file.is_absolute():
                    filename = clik_file
                else:
                    data_path = get_data_path(component_name)
                    filename = (
                        Path(defaults.get("path") or self.packages_path)
                        / "data"
                        / data_path
                        / clik_file
                    )
            filename = filename.resolve()
            if not filename.exists():
                raise FileNotFoundError(
                    f"Planck component {short_name!r} was not found: "
                    f"{filename}"
                )
            commands = defaults.get("commands")
            options = {"crop": commands} if commands else {}
            likelihood = clipy.clik(str(filename), **options)
            likelihoods[short_name] = likelihood
            resolved_files[short_name] = str(filename)
            lmax_array = np.asarray(likelihood.lmax, dtype=int)
            cl_order = _spectrum_order(lmax_array)
            lmax = int(np.max(lmax_array))
            if lmax < 0:
                raise ValueError(
                    f"Planck component {short_name!r} does not request any Cl "
                    "spectra"
                )
            component_lmax[short_name] = lmax
            component_cl_order[short_name] = cl_order
            # Guard against clipy treating a 2D (n_spectra, lmax+1) array as a
            # batch of 1D vectors when a single spectrum and no extra params
            # make parlen == lmax + 1.
            parlen = getattr(likelihood, "parlen", None)
            active_rows = np.flatnonzero(lmax_array >= 0)
            if (
                parlen is not None
                and int(np.asarray(parlen).item()) == lmax + 1
                and len(active_rows) == 1
            ):
                component_single_row[short_name] = int(active_rows[0])
            else:
                component_single_row[short_name] = None
            for spectrum, ell_max in zip(cl_order, lmax_array):
                ell_max = int(ell_max)
                if ell_max >= 0:
                    requirements[spectrum] = max(
                        requirements.get(spectrum, -1), ell_max
                    )

        has_lensing_spectra = any(
            cl_order == _LENSING_CL_ORDER
            for cl_order in component_cl_order.values()
        )
        self._theory_order = (
            _LENSING_CL_ORDER if has_lensing_spectra else _CL_ORDER
        )
        self._component_row_start = {
            name: len(self._theory_order) - len(cl_order)
            for name, cl_order in component_cl_order.items()
        }
        self._component_single_row = component_single_row
        self.components = dict(components)
        self.component_files = resolved_files
        self.clipy_likelihoods = likelihoods
        self._component_lmax = component_lmax
        self._requirements = {"Cl": requirements}
        self._data_lmax = max(component_lmax.values())

    def _validate_nuisance_partition(self) -> None:
        required = set().union(
            *(
                set(map(str, likelihood.extra_parameter_names))
                for likelihood in self.clipy_likelihoods.values()
            )
        )
        fast = set(self.fast_names)
        fixed = set(self.fixed_parameters)
        overlap = fast.intersection(fixed)
        missing = required - fast - fixed
        extra = (fast | fixed) - required
        if overlap or missing or extra:
            raise ValueError(
                "clipy nuisance partition is invalid; "
                f"overlap={sorted(overlap)}, missing={sorted(missing)}, "
                f"extra={sorted(extra)}"
            )
        for likelihood in self.clipy_likelihoods.values():
            if getattr(likelihood, "_prior", None):
                raise ValueError(
                    "clipy component already contains nuisance priors; the "
                    "composite likelihood must own all fast priors"
                )

    def get_requirements(self):
        """Request CMB theory spectra but no private nuisance parameters."""

        return deepcopy(self._requirements)

    def _build_fast_functions(self) -> None:
        component_specs = tuple(
            (
                likelihood,
                self._component_row_start[name],
                self._component_lmax[name],
                self._component_single_row[name],
            )
            for name, likelihood in self.clipy_likelihoods.items()
        )
        fast_names = self.fast_names
        fixed_items = tuple(self.fixed_parameters.items())
        normal_indices = self._normal_indices
        normal_locs = self._normal_locs
        normal_scales = self._normal_scales
        joint_priors = self._joint_priors

        def data_components(theory, fast):
            nuisance = {
                name: fast[index] for index, name in enumerate(fast_names)
            }
            nuisance.update(fixed_items)
            values = []
            for likelihood, row_start, lmax, single_row in component_specs:
                if single_row is not None:
                    cls = theory[row_start + single_row, : lmax + 1]
                else:
                    cls = theory[row_start:, : lmax + 1]
                values.append(
                    jnp.asarray(likelihood(cls, nuisance), dtype=float).reshape(
                        ()
                    )
                )
            return jnp.stack(values)

        def raw_fast_logprior(fast):
            values = fast[normal_indices]
            result = -0.5 * jnp.sum(
                ((values - normal_locs) / normal_scales) ** 2
            )
            for prior in joint_priors:
                value = jnp.dot(
                    jnp.asarray(prior["coefficients"]),
                    fast[jnp.asarray(prior["indices"])],
                )
                result = (
                    result
                    - 0.5 * ((value - prior["loc"]) / prior["scale"]) ** 2
                )
            return result

        def log_density(theory, fast):
            return jnp.sum(data_components(theory, fast)) + raw_fast_logprior(
                fast
            )

        self._data_components = self._jit(data_components)
        self._raw_fast_logprior = self._jit(raw_fast_logprior)
        self._conditional = JaxFastConditional(
            log_density,
            fast_reference=self.fast_reference,
            batch_size=self.batch_size,
            persistent_jit=bool(self.persistent_jit),
        )

    def _theory_cls(self):
        spectra = self.provider.get_Cl(ell_factor=False, units="FIRASmuK2")
        required = self._requirements["Cl"]
        rows = []
        for spectrum in self._theory_order:
            required_lmax = required.get(spectrum, -1)
            if required_lmax < 0:
                rows.append(jnp.zeros(self._data_lmax + 1, dtype=float))
                continue
            if spectrum not in spectra:
                if spectrum in ("tb", "eb"):
                    rows.append(jnp.zeros(self._data_lmax + 1, dtype=float))
                    continue
                raise ValueError(
                    "Cobaya theory provider did not return required spectrum "
                    f"{spectrum!r}"
                )
            values = np.asarray(spectra[spectrum], dtype=float)
            if len(values) < required_lmax + 1:
                raise ValueError(
                    f"Cobaya theory spectrum {spectrum!r} does not cover "
                    f"ell={required_lmax}"
                )
            row = np.zeros(self._data_lmax + 1, dtype=float)
            usable = min(len(values), self._data_lmax + 1)
            row[:usable] = values[:usable]
            rows.append(jnp.asarray(row, dtype=float))
        return jnp.stack(rows)

    def fast_logprior(self, fast, *, normalized: bool | None = None) -> float:
        """Return the private nuisance log-prior at a physical fast point."""

        if normalized is None:
            normalized = self.normalization_info["mode"] == "normalized"
        value = float(self._raw_fast_logprior(jnp.asarray(fast, dtype=float)))
        return value + (self._prior_log_normalization if normalized else 0.0)

    def component_loglikes(self, fast, *, theory=None) -> dict[str, float]:
        """Return data-only log likelihoods for each loaded Planck component."""

        if theory is None:
            theory = self._theory_cls()
        values = self._data_components(theory, jnp.asarray(fast, dtype=float))
        return {
            name: float(value)
            for name, value in zip(self.clipy_likelihoods, values)
        }

    def make_fast_problem(self) -> FastProblem:
        """Freeze theory spectra into the Planck nuisance conditional."""

        return self._conditional.bind(
            self._theory_cls(),
            names=self.fast_names,
            bounds=self.fast_bounds,
            reference=self.fast_reference,
            metadata={
                "derivative_source": "JAX clipy fast conditional",
                "normalization": self.normalization_info,
            },
        )


__all__ = [
    "ClipyPlanckMarginalized",
    "PLANCK_2018_PLIK_TTTEEE_LOWL_LOWE",
]
