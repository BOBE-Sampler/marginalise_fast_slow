"""Full SPT-3G D1 T&E fast model combined with the MUSE ϕϕ likelihood."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os

import jax
import jax.numpy as jnp
import numpy as np

from marg_fast_slow import FastProblem, gaussian_from_samples
from marg_fast_slow.utils import ensure_bounds

FIRAS_T_CMB_K = 2.7255


def build_primary_likelihood(*, feedback: bool = False):
    """Build the full multifrequency SPT-3G D1 T&E likelihood."""

    import candl
    import spt_candl_data

    return candl.Like(
        spt_candl_data.SPT3G_D1_TnE_multifreq,
        feedback=feedback,
    )


def build_muse_likelihood(components=("ϕϕ",)):
    """Build the released SPT-3G two-year MUSE likelihood."""

    try:
        import muse3glike
    except ImportError as error:
        raise ImportError(
            "Install the official MUSE likelihood with:\n"
            "python -m pip install 'muse3glike @ "
            "https://lambda.gsfc.nasa.gov/data/suborbital/SPT/"
            "muse_3g_like_march_2025.zip"
            "#subdirectory=muse_3g_like_march_2025'"
        ) from error
    return muse3glike.spt3g_2yr_delensed_ee_optimal_pp_muse(
        components=list(components)
    )


def resolve_logz_offset(config, primary_likelihood):
    """Return the clipy-style prior-normalization offset and diagnostics.

    candl stores bare Gaussian quadratic terms, while the fast integrator uses
    Lebesgue measure over its box. The automatic offset converts those factors
    to normalized Gaussian or uniform priors. It also converts the uniform BOBE
    tau-box measure plus candl's bare tau Gaussian into the released normalized
    Gaussian tau prior.
    """

    setting = str(config.LOGZ_OFFSET_SETTING).strip().lower()
    if setting in ("0", "0.0", "none", "off", "raw", "legacy"):
        return 0.0, {
            "mode": "raw",
            "log_fast_prior_volume": 0.0,
            "tau_measure_correction": 0.0,
        }
    if setting not in ("auto", "", "prior", "normalise", "normalize"):
        return float(setting), {
            "mode": "explicit",
            "log_fast_prior_volume": np.nan,
            "tau_measure_correction": np.nan,
        }

    fast_names = set(config.FAST)
    gaussian_fast_names: set[str] = set()
    log_fast_prior_volume = 0.0
    tau_log_normalization = None
    for prior in primary_likelihood.priors:
        names = tuple(prior.par_names)
        covariance = np.asarray(prior.prior_covariance, dtype=float)
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0:
            raise ValueError(f"non-positive candl prior covariance for {names}")
        log_normalization = 0.5 * (len(names) * np.log(2.0 * np.pi) + logdet)
        if set(names).issubset(fast_names):
            overlap = gaussian_fast_names.intersection(names)
            if overlap:
                raise ValueError(
                    f"overlapping candl fast-prior blocks: {sorted(overlap)}"
                )
            gaussian_fast_names.update(names)
            log_fast_prior_volume += log_normalization
        elif names == ("tau",):
            tau_log_normalization = log_normalization
        else:
            raise ValueError(f"unsupported candl prior block {names}")

    for name, bounds in zip(config.FAST, config.FAST_BOUNDS, strict=True):
        if name not in gaussian_fast_names:
            log_fast_prior_volume += np.log(float(bounds[1] - bounds[0]))
    if tau_log_normalization is None:
        raise ValueError(
            "candl tau prior is required for automatic normalization"
        )
    tau_index = config.SLOW.index("tau_reio")
    tau_width = float(np.diff(config.SLOW_BOUNDS[tau_index])[0])
    tau_measure_correction = np.log(tau_width) - tau_log_normalization
    offset = -log_fast_prior_volume + tau_measure_correction
    return float(offset), {
        "mode": "auto",
        "log_fast_prior_volume": float(log_fast_prior_volume),
        "tau_measure_correction": float(tau_measure_correction),
    }


@dataclass(frozen=True)
class TheorySpectra:
    """Spectra needed by the primary and MUSE likelihoods at one cosmology."""

    primary_dl: Mapping[str, jax.Array]
    muse_inputs: Mapping[str, np.ndarray]
    derived: Mapping[str, float]


class ClassTheoryProvider:
    """Compute primary CMB Dls and raw lensing-potential Cls with CLASS."""

    def __init__(self, extra_args, muse_likelihood) -> None:
        self.extra_args = dict(extra_args)
        self.muse_likelihood = muse_likelihood
        muse_ells = np.asarray(muse_likelihood.BPWF["ℓ"], dtype=int)
        if not np.array_equal(
            muse_ells, np.arange(muse_ells[0], muse_ells[-1] + 1)
        ):
            raise ValueError(
                "MUSE multipoles must form a contiguous integer range"
            )
        self.muse_ell_min = int(muse_ells[0])
        self.muse_ell_max = int(muse_ells[-1])
        self.class_lmax = int(self.extra_args["l_max_scalars"])
        if self.class_lmax < self.muse_ell_max:
            raise ValueError(
                "CLASS lmax does not cover the MUSE window functions"
            )

    @staticmethod
    def _cosmology_parameters(slow: Mapping[str, float]) -> dict[str, float]:
        required = (
            "omega_b",
            "omega_cdm",
            "theta_s_1e2",
            "logA",
            "n_s",
            "tau_reio",
        )
        missing = set(required) - set(slow)
        if missing:
            raise KeyError(
                f"CLASS slow parameters are missing: {sorted(missing)}"
            )
        parameters = {
            "omega_b": slow["omega_b"],
            "omega_cdm": slow["omega_cdm"],
            "100*theta_s": slow["theta_s_1e2"],
            "ln10^{10}A_s": slow["logA"],
            "n_s": slow["n_s"],
            "tau_reio": slow["tau_reio"],
        }
        if "Neff" in slow:
            parameters["N_ur"] = slow["Neff"] - 1.0
        else:
            parameters["N_ur"] = 2.0308
        if "YHe" in slow:
            parameters["YHe"] = slow["YHe"]
        return parameters

    def __call__(
        self,
        slow: Mapping[str, float],
        ell_high_cut: int,
        ell_low_cut: int,
    ) -> TheorySpectra:
        from classy import Class

        parameters = dict(self.extra_args)
        parameters.update(self._cosmology_parameters(slow))
        cosmology = Class()
        computed = False
        try:
            cosmology.set(parameters)
            cosmology.compute()
            computed = True
            class_cls = {
                name: np.asarray(values).copy()
                for name, values in cosmology.lensed_cl(self.class_lmax).items()
            }
            derived = cosmology.get_current_derived_parameters(["H0", "YHe"])
        finally:
            if computed:
                cosmology.struct_cleanup()
            cosmology.empty()

        if int(class_cls["ell"][-1]) < max(ell_high_cut, self.muse_ell_max):
            raise ValueError("CLASS returned an insufficient multipole range")

        primary_slice = slice(int(ell_low_cut), int(ell_high_cut) + 1)
        ells = class_cls["ell"][primary_slice]
        dl_factor = (
            (FIRAS_T_CMB_K * 1.0e6) ** 2 * ells * (ells + 1.0) / (2.0 * np.pi)
        )
        primary_dl = {
            "ell": jnp.asarray(ells),
            "TT": jnp.asarray(class_cls["tt"][primary_slice] * dl_factor),
            "TE": jnp.asarray(class_cls["te"][primary_slice] * dl_factor),
            "EE": jnp.asarray(class_cls["ee"][primary_slice] * dl_factor),
        }
        muse_slice = slice(self.muse_ell_min, self.muse_ell_max + 1)
        muse_inputs = {"ϕϕ": class_cls["pp"][muse_slice]}
        return TheorySpectra(
            primary_dl=primary_dl,
            muse_inputs=muse_inputs,
            derived={name: float(value) for name, value in derived.items()},
        )


def _reference_arrays(
    path: str | None,
    names: Sequence[str],
    source_names_by_target: Mapping[str, str] | None = None,
):
    if path is None or not os.path.isfile(path):
        return None
    source_names_by_target = dict(source_names_by_target or {})
    with np.load(path, allow_pickle=True) as data:
        if "samples" not in data or "all_params" not in data:
            raise KeyError(
                "SPT preconditioner must contain samples and all_params"
            )
        available = [str(name) for name in data["all_params"]]
        requested = [source_names_by_target.get(name, name) for name in names]
        missing = set(requested) - set(available)
        if missing:
            raise KeyError(
                f"parameters missing from SPT preconditioner: {sorted(missing)}"
            )
        columns = [available.index(name) for name in requested]
        samples = np.asarray(data["samples"][:, columns], dtype=float)
        weights = (
            np.asarray(data["weights"], dtype=float)
            if "weights" in data
            else np.ones(len(samples))
        )
    return samples, weights


def load_reference_samples(config):
    """Load the released SPT-lite + MUSE chain used for slow-space plots."""

    root = getattr(config, "REFERENCE_CHAIN_ROOT", None)
    if root is None or not os.path.isfile(f"{root}.1.txt"):
        return None

    from getdist import loadMCSamples

    samples = loadMCSamples(
        root,
        no_cache=True,
        settings={"ignore_rows": config.REFERENCE_IGNORE_ROWS},
    )
    available = set(samples.getParamNames().list())
    missing = set(config.SLOW) - available
    if missing:
        raise KeyError(
            f"parameters missing from SPT-lite chain: {sorted(missing)}"
        )
    for name, label in zip(config.SLOW, config.SLOW_LABELS, strict=True):
        samples.getParamNames().parWithName(name).label = label
    samples.label = config.REFERENCE_LABEL
    return samples


def load_preconditioner(config):
    """Load a nuisance optimizer covariance from the existing full chain."""

    path = getattr(config, "PRECONDITIONER_NPZ", None)
    slow_names = tuple(config.PRECONDITIONER_SLOW)
    names = slow_names + tuple(config.FAST)
    arrays = _reference_arrays(
        path,
        names,
        config.PRECONDITIONER_SOURCE_NAMES,
    )
    if arrays is None:
        print(
            "SPT nuisance preconditioner unavailable; using local-Hessian scaling"
        )
        return None
    samples, weights = arrays
    try:
        preconditioner = gaussian_from_samples(
            samples,
            weights,
            names,
            slow_names,
            config.FAST,
            bounds=config.PARAMETER_BOUNDS,
            labels=config.PARAMETER_LABELS,
        )
    except (KeyError, ValueError, np.linalg.LinAlgError) as error:
        print(
            f"SPT nuisance preconditioner is unusable ({error}); using local Hessian"
        )
        return None
    print(f"loaded SPT nuisance optimizer covariance from {path}")
    return preconditioner


class CandlSptMuseModel:
    """Freeze a cosmology into the bounded 43D primary-SPT nuisance space."""

    def __init__(
        self,
        primary_likelihood,
        muse_likelihood,
        theory,
        slow_names: Sequence[str],
        fast_names: Sequence[str],
        slow_bounds,
        fast_bounds,
        *,
        reference,
        preconditioner=None,
        slow_labels: Sequence[str] | None = None,
        fast_labels: Sequence[str] | None = None,
        batch_size: int = 64,
    ) -> None:
        self.primary_likelihood = primary_likelihood
        self.muse_likelihood = muse_likelihood
        self.theory = theory
        self.slow_names = tuple(slow_names)
        self.fast_names = tuple(fast_names)
        self.slow_labels = tuple(slow_labels or slow_names)
        self.fast_labels = tuple(fast_labels or fast_names)
        self.slow_bounds = ensure_bounds(slow_bounds, ndim=len(self.slow_names))
        self.fast_bounds = ensure_bounds(fast_bounds, ndim=len(self.fast_names))
        self.reference = jnp.asarray(reference, dtype=float)
        self.preconditioner = preconditioner
        self.batch_size = int(batch_size)

        expected_fast = tuple(primary_likelihood.required_nuisance_parameters)
        if self.fast_names != expected_fast:
            raise ValueError(
                "configured fast parameter order does not match candl:\n"
                f"configured={self.fast_names}\ncandl={expected_fast}"
            )
        if tuple(muse_likelihood.components) != ("ϕϕ",):
            raise ValueError("this example combines only the MUSE ϕϕ component")
        if self.reference.shape != (len(self.fast_names),):
            raise ValueError("reference must have shape (n_fast,)")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if preconditioner is not None:
            if tuple(preconditioner.fast_names) != self.fast_names:
                raise ValueError(
                    "preconditioner fast parameters do not match SPT"
                )
            missing = set(preconditioner.slow_names) - set(self.slow_names)
            if missing:
                raise ValueError(
                    "SPT model is missing preconditioner slow parameters: "
                    f"{sorted(missing)}"
                )
        self._build_fast_likelihood()

    def _build_fast_likelihood(self) -> None:
        likelihood = self.primary_likelihood
        fast_names = self.fast_names

        def log_density(theory, tau, muse_loglike, fast):
            parameters = {
                name: fast[index] for index, name in enumerate(fast_names)
            }
            parameters["tau"] = tau
            parameters["Dl"] = theory
            return likelihood.log_like(parameters) + muse_loglike

        self._log_density = jax.jit(log_density)
        self._value_and_gradient = jax.jit(
            jax.value_and_grad(log_density, argnums=3)
        )
        self._gradient = jax.jit(jax.grad(log_density, argnums=3))
        self._hessian = jax.jit(jax.hessian(log_density, argnums=3))
        self._batch_log_density = jax.jit(
            jax.vmap(log_density, in_axes=(None, None, None, 0))
        )

    def _slow_dict(self, slow_params) -> dict[str, float]:
        values = np.asarray(slow_params, dtype=float)
        if values.shape != (len(self.slow_names),):
            raise ValueError("slow_params must have shape (n_slow,)")
        return dict(zip(self.slow_names, map(float, values), strict=True))

    def _evaluate_batch(self, theory, tau, muse_loglike, points):
        points = jnp.asarray(points, dtype=float)
        values = []
        for start in range(0, len(points), self.batch_size):
            chunk = points[start : start + self.batch_size]
            n_chunk = len(chunk)
            if n_chunk < self.batch_size:
                padding = jnp.broadcast_to(
                    self.reference,
                    (self.batch_size - n_chunk, len(self.fast_names)),
                )
                chunk = jnp.concatenate((chunk, padding))
            values.append(
                self._batch_log_density(theory, tau, muse_loglike, chunk)[
                    :n_chunk
                ]
            )
        return (
            jnp.concatenate(values) if values else jnp.empty((0,), dtype=float)
        )

    def freeze(self, slow_params) -> FastProblem:
        slow_params = jnp.asarray(slow_params, dtype=float)
        slow = self._slow_dict(slow_params)
        spectra = self.theory(
            slow,
            self.primary_likelihood.ell_max,
            self.primary_likelihood.ell_min,
        )
        tau = jnp.asarray(slow["tau_reio"], dtype=float)
        muse_loglike = jnp.asarray(
            self.muse_likelihood.loglike(spectra.muse_inputs),
            dtype=float,
        )

        if self.preconditioner is None:
            reference = self.reference
            coordinate_scale = None
            optimizer_source = "local Hessian"
        else:
            reference, coordinate_scale = (
                self.preconditioner.optimizer_coordinates(
                    slow_params,
                    self.slow_names,
                    self.fast_bounds,
                )
            )
            optimizer_source = "full-SPT nuisance covariance"

        theory = spectra.primary_dl

        def log_density(fast):
            return self._log_density(theory, tau, muse_loglike, fast)

        def value_and_gradient(fast):
            return self._value_and_gradient(theory, tau, muse_loglike, fast)

        return FastProblem(
            names=self.fast_names,
            log_density=log_density,
            bounds=self.fast_bounds,
            reference=reference,
            coordinate_scale=coordinate_scale,
            batch_log_density=lambda points: self._evaluate_batch(
                theory, tau, muse_loglike, points
            ),
            value_and_gradient=value_and_gradient,
            gradient=lambda fast: self._gradient(
                theory, tau, muse_loglike, fast
            ),
            hessian=lambda fast: self._hessian(theory, tau, muse_loglike, fast),
            metadata={
                "slow_params": slow_params,
                "optimizer_source": optimizer_source,
                "derivative_source": "JAX candl fast conditional",
                "tau_prior_source": "candl primary likelihood",
                "muse_components": tuple(self.muse_likelihood.components),
                "muse_loglike": float(muse_loglike),
                "derived": spectra.derived,
            },
        )


def build_model(
    config, *, use_preconditioner: bool = True
) -> CandlSptMuseModel:
    """Build full SPT T&E + MUSE for one configured cosmological model."""

    primary = build_primary_likelihood()
    muse = build_muse_likelihood(config.MUSE_COMPONENTS)
    theory = ClassTheoryProvider(config.CLASS_EXTRA_ARGS, muse)
    return CandlSptMuseModel(
        primary,
        muse,
        theory,
        config.SLOW,
        config.FAST,
        config.SLOW_BOUNDS,
        config.FAST_BOUNDS,
        reference=config.FAST_REFERENCE,
        preconditioner=(
            load_preconditioner(config) if use_preconditioner else None
        ),
        slow_labels=config.SLOW_LABELS,
        fast_labels=config.FAST_LABELS,
        batch_size=config.FAST_BATCH_SIZE,
    )
