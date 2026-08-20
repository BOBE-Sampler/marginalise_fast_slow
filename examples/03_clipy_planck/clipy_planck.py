"""Planck plik TTTEEE plus low-ell fast-space model backed by clipy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from marg_fast_slow import FastProblem, load_gaussian_from_covmat
from marg_fast_slow.utils import ensure_bounds


def default_cosmo_to_camb(slow: Mapping[str, float], lmax: int):
    """Build CAMB parameters from the CosmoMC-style LCDM coordinates."""

    import camb

    pars = camb.CAMBparams()
    cosmology = {
        "ombh2": slow["omegabh2"],
        "omch2": slow["omegach2"],
        "tau": slow["tau"],
        "mnu": 0.06,
        "omk": 0.0,
    }
    if "theta" in slow:
        cosmology["cosmomc_theta"] = slow["theta"] / 100.0
    else:
        cosmology["H0"] = slow["H0"]
    pars.set_cosmology(**cosmology)
    pars.InitPower.set_params(As=1.0e-10 * np.exp(slow["logA"]), ns=slow["ns"])
    pars.set_for_lmax(int(lmax), lens_potential_accuracy=1)
    pars.WantTensors = False
    return pars


def load_reference_samples(config):
    """Return the configured reference chain with clipy parameter names."""

    from getdist import MCSamples, loadMCSamples

    source = loadMCSamples(
        config.REFERENCE_CHAIN_ROOT,
        no_cache=True,
        settings={"ignore_rows": config.REFERENCE_IGNORE_ROWS},
    )
    source_names = source.getParamNames().list()
    inverse_rename = {target: original for original, target in config.RENAME.items()}
    names = list(config.SLOW) + list(config.FAST)
    aliases = getattr(config, "REFERENCE_PARAMETER_ALIASES", {})

    def source_column(name: str) -> int:
        candidates = [name]
        candidates.extend(aliases.get(name, ()))
        if name in inverse_rename:
            candidates.append(inverse_rename[name])
        for candidate in candidates:
            if candidate in source_names:
                return source_names.index(candidate)
        raise ValueError(
            f"reference chain has no column for {name!r}; tried {candidates}"
        )

    columns = [source_column(name) for name in names]
    labels = list(config.SLOW_LABELS) + list(config.FAST_LABELS)
    ranges = {name: config.PARAMETER_BOUNDS[name] for name in names}
    return MCSamples(
        samples=source.samples[:, columns],
        weights=source.weights,
        names=names,
        labels=labels,
        ranges=ranges,
        label=getattr(
            config,
            "REFERENCE_LABEL",
            "Planck TTTEEE+lowT+lowE reference",
        ),
        sampler="mcmc",
    )


class ClipyPlanckModel:
    """Freeze a cosmology into the bounded 21D Planck nuisance space."""

    def __init__(
        self,
        clik_files: Mapping[str, str],
        slow_names: Sequence[str],
        fast_names: Sequence[str],
        slow_bounds,
        fast_bounds,
        *,
        fixed_nuisance: Mapping[str, float],
        extra_priors: Mapping,
        reference,
        finite_difference_scale,
        preconditioner=None,
        slow_labels: Sequence[str] | None = None,
        fast_labels: Sequence[str] | None = None,
        batch_size: int = 256,
        lmax_padding: int = 500,
        gradient_step_fraction: float = 0.02,
        hessian_step_fraction: float = 0.10,
    ) -> None:
        import clipy

        if not clik_files:
            raise ValueError("at least one clipy likelihood file is required")
        self.likelihoods = {
            name: clipy.clik(filename) for name, filename in clik_files.items()
        }
        if "highl" not in self.likelihoods:
            raise ValueError("clik_files must contain the highl likelihood")
        # Foreground and calibration priors belong to the joint likelihood and
        # must be counted once, not once per clik component.
        self.likelihoods["highl"].set_priors(extra_priors, std=True)
        # Retain the old attribute for callers that inspect the high-ell object.
        self.likelihood = self.likelihoods["highl"]
        self.slow_names = tuple(slow_names)
        self.fast_names = tuple(fast_names)
        self.slow_labels = tuple(slow_labels or slow_names)
        self.fast_labels = tuple(fast_labels or fast_names)
        self.slow_bounds = ensure_bounds(slow_bounds, ndim=len(self.slow_names))
        self.fast_bounds = ensure_bounds(fast_bounds, ndim=len(self.fast_names))
        self.reference = jnp.asarray(reference, dtype=float)
        self.finite_difference_scale = jnp.asarray(finite_difference_scale, dtype=float)
        self.preconditioner = preconditioner
        self.fixed_nuisance = dict(fixed_nuisance)
        self.batch_size = int(batch_size)
        self.gradient_step = (
            float(gradient_step_fraction) * self.finite_difference_scale
        )
        self.hessian_step = float(hessian_step_fraction) * self.finite_difference_scale
        expected_shape = (len(self.fast_names),)
        if self.reference.shape != expected_shape:
            raise ValueError("reference must have shape (n_fast,)")
        if self.finite_difference_scale.shape != expected_shape:
            raise ValueError("finite_difference_scale must have shape (n_fast,)")
        if not bool(jnp.all(self.finite_difference_scale > 0.0)):
            raise ValueError("finite_difference_scale must be positive")
        if preconditioner is not None:
            if tuple(preconditioner.fast_names) != self.fast_names:
                raise ValueError("preconditioner fast parameters do not match clipy")
            missing = set(preconditioner.slow_names) - set(self.slow_names)
            if missing:
                raise ValueError(
                    "clipy model is missing preconditioner slow parameters: "
                    f"{sorted(missing)}"
                )
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if gradient_step_fraction <= 0.0 or hessian_step_fraction <= 0.0:
            raise ValueError("finite-difference fractions must be positive")

        all_nuisance = set().union(
            *(
                set(likelihood.extra_parameter_names)
                for likelihood in self.likelihoods.values()
            )
        )
        missing = all_nuisance - set(self.fast_names) - set(self.fixed_nuisance)
        extra = set(self.fast_names) - all_nuisance
        if missing:
            raise ValueError(f"unassigned clipy nuisance parameters: {sorted(missing)}")
        if extra:
            raise ValueError(f"unknown clipy fast parameters: {sorted(extra)}")

        self._data_lmax = max(
            int(np.max(np.asarray(likelihood.lmax)))
            for likelihood in self.likelihoods.values()
        )
        self._camb_lmax = self._data_lmax + int(lmax_padding)
        self._theory_cache: dict[bytes, jax.Array] = {}
        self._fixed_items = tuple(self.fixed_nuisance.items())
        self._build_fast_likelihood()

    def _build_fast_likelihood(self) -> None:
        likelihoods = tuple(self.likelihoods.values())
        # The theory grid is built to the global lmax (dominated by plik). The
        # low-ell gibbs (lowT) and simall (lowE) backends read their spectrum
        # straight out of the grid but assume it is already trimmed to their own
        # lmax (cls[row, lmin:] * llp1), so each component must be handed a view
        # trimmed to its own lmax. plik's own lmax equals the global lmax, so it
        # still receives the full grid unchanged.
        component_lmax = tuple(
            int(np.max(np.asarray(likelihood.lmax))) for likelihood in likelihoods
        )
        fast_names = self.fast_names
        fixed_items = self._fixed_items

        def log_density(theory, fast):
            nuisance = {name: fast[index] for index, name in enumerate(fast_names)}
            nuisance.update(fixed_items)
            return jnp.sum(
                jnp.stack(
                    tuple(
                        likelihood(theory[:, : lmax + 1], nuisance)
                        for likelihood, lmax in zip(likelihoods, component_lmax)
                    )
                )
            )

        gradient = jax.jacfwd(log_density, argnums=1)
        self._log_density = jax.jit(log_density)
        self._gradient = jax.jit(gradient)
        self._hessian = jax.jit(jax.jacfwd(gradient, argnums=1))

        @jax.jit
        def value_and_gradient(theory, fast):
            return log_density(theory, fast), gradient(theory, fast)

        self._value_and_gradient = value_and_gradient
        self._batch_log_density = jax.jit(jax.vmap(log_density, in_axes=(None, 0)))

    def component_loglikes(self, slow_params, fast_params) -> dict[str, float]:
        """Evaluate each Planck component, including priors only on highl."""

        theory = self.theory_cls(slow_params)
        fast = np.asarray(fast_params, dtype=float)
        if fast.shape != (len(self.fast_names),):
            raise ValueError("fast_params must have shape (n_fast,)")
        nuisance = dict(zip(self.fast_names, fast, strict=True))
        nuisance.update(self.fixed_nuisance)
        return {
            name: float(
                likelihood(
                    theory[:, : int(np.max(np.asarray(likelihood.lmax))) + 1],
                    nuisance,
                )
            )
            for name, likelihood in self.likelihoods.items()
        }

    def _slow_dict(self, slow_params) -> dict[str, float]:
        values = np.asarray(slow_params, dtype=float)
        if values.shape != (len(self.slow_names),):
            raise ValueError("slow_params must have shape (n_slow,)")
        return dict(zip(self.slow_names, map(float, values), strict=True))

    def theory_cls(self, slow_params):
        """Return raw CMB spectra in clipy's six-spectrum layout."""

        import camb

        slow = self._slow_dict(slow_params)
        cache_key = np.round(np.fromiter(slow.values(), dtype=float), 12).tobytes()
        if cache_key in self._theory_cache:
            return self._theory_cache[cache_key]

        pars = default_cosmo_to_camb(slow, self._camb_lmax)
        results = camb.get_results(pars)
        spectra = results.get_cmb_power_spectra(pars, CMB_unit="muK", raw_cl=True)
        total = np.asarray(spectra["total"])
        theory = np.zeros((6, self._data_lmax + 1))
        final_ell = min(self._data_lmax, len(total) - 1)
        theory[0, : final_ell + 1] = total[: final_ell + 1, 0]
        theory[1, : final_ell + 1] = total[: final_ell + 1, 1]
        theory[2, : final_ell + 1] = total[: final_ell + 1, 2]
        theory[3, : final_ell + 1] = total[: final_ell + 1, 3]
        result = jnp.asarray(theory)
        self._theory_cache[cache_key] = result
        return result

    def _evaluate_batch(self, theory, points):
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
            values.append(self._batch_log_density(theory, chunk)[:n_chunk])
        return jnp.concatenate(values) if values else jnp.empty((0,), dtype=float)

    def _finite_difference_values_and_gradients(self, theory, centers):
        centers = jnp.atleast_2d(jnp.asarray(centers, dtype=float))
        dimension = len(self.fast_names)
        offsets = jnp.eye(dimension) * self.gradient_step
        plus = jnp.minimum(centers[:, None, :] + offsets, self.fast_bounds[:, 1])
        minus = jnp.maximum(centers[:, None, :] - offsets, self.fast_bounds[:, 0])
        points = jnp.concatenate(
            (centers, plus.reshape(-1, dimension), minus.reshape(-1, dimension))
        )
        values = self._evaluate_batch(theory, points)
        n_centers = len(centers)
        plus_values = values[n_centers : n_centers * (dimension + 1)].reshape(
            n_centers, dimension
        )
        minus_values = values[n_centers * (dimension + 1) :].reshape(
            n_centers, dimension
        )
        plus_step = jnp.diagonal(plus - centers[:, None, :], axis1=1, axis2=2)
        minus_step = jnp.diagonal(centers[:, None, :] - minus, axis1=1, axis2=2)
        gradients = (plus_values - minus_values) / (plus_step + minus_step)
        return values[:n_centers], gradients

    def _finite_difference_hessian(self, theory, fast):
        fast = jnp.asarray(fast, dtype=float)
        offsets = jnp.eye(len(self.fast_names)) * self.hessian_step
        plus = jnp.minimum(fast + offsets, self.fast_bounds[:, 1])
        minus = jnp.maximum(fast - offsets, self.fast_bounds[:, 0])
        _, gradients = self._finite_difference_values_and_gradients(
            theory,
            jnp.concatenate((plus, minus)),
        )
        dimension = len(self.fast_names)
        denominator = jnp.diagonal(plus - minus)
        hessian = (gradients[:dimension] - gradients[dimension:]) / denominator[:, None]
        return 0.5 * (hessian + hessian.T)

    def freeze(self, slow_params) -> FastProblem:
        slow_params = jnp.asarray(slow_params, dtype=float)
        theory = self.theory_cls(slow_params)
        if self.preconditioner is None:
            reference = self.reference
            coordinate_scale = None
            optimizer_source = "local Hessian"
        else:
            reference, coordinate_scale = self.preconditioner.optimizer_coordinates(
                slow_params,
                self.slow_names,
                self.fast_bounds,
            )
            optimizer_source = "LCDM covariance"

        def log_density(fast):
            return self._log_density(theory, fast)

        def value_and_gradient(fast):
            return self._value_and_gradient(theory, fast)

        return FastProblem(
            names=self.fast_names,
            log_density=log_density,
            bounds=self.fast_bounds,
            reference=reference,
            coordinate_scale=coordinate_scale,
            batch_log_density=lambda points: self._evaluate_batch(theory, points),
            value_and_gradient=value_and_gradient,
            gradient=lambda fast: self._gradient(theory, fast),
            hessian=lambda fast: self._hessian(theory, fast),
            metadata={
                "slow_params": slow_params,
                "optimizer_source": optimizer_source,
                "derivative_source": "JAX forward mode",
            },
        )


def load_preconditioner(config):
    """Load the configured LCDM Gaussian, or select local-Hessian fallback."""

    covmat = getattr(config, "PRECONDITIONER_COVMAT", None)
    chain_root = getattr(config, "PRECONDITIONER_CHAIN_ROOT", None)
    if not covmat or not chain_root or not os.path.isfile(covmat):
        print("clipy LCDM covariance unavailable; using local-Hessian scaling")
        return None
    try:
        preconditioner = load_gaussian_from_covmat(
            covmat,
            chain_root,
            config.SLOW,
            config.FAST,
            rename=config.RENAME,
            ignore_rows=config.REFERENCE_IGNORE_ROWS,
        )
    except (FileNotFoundError, OSError) as error:
        print(
            f"clipy LCDM covariance unavailable ({error}); "
            "using local-Hessian scaling"
        )
        return None
    print(f"loaded clipy LCDM optimizer covariance from {covmat}")
    return preconditioner


def build_model(config, *, use_preconditioner: bool = True) -> ClipyPlanckModel:
    """Build the configured clipy TTTEEE+lowT+lowE model."""

    return ClipyPlanckModel(
        config.CLIK_FILES,
        config.SLOW,
        config.FAST,
        config.SLOW_BOUNDS,
        config.FAST_BOUNDS,
        fixed_nuisance=config.FIXED_NUISANCE,
        extra_priors=config.EXTRA_PRIORS,
        reference=config.FAST_REFERENCE,
        finite_difference_scale=config.FAST_FINITE_DIFFERENCE_SCALE,
        preconditioner=load_preconditioner(config) if use_preconditioner else None,
        slow_labels=config.SLOW_LABELS,
        fast_labels=config.FAST_LABELS,
        batch_size=config.FAST_BATCH_SIZE,
        gradient_step_fraction=config.GRADIENT_STEP_FRACTION,
        hessian_step_fraction=config.HESSIAN_STEP_FRACTION,
    )
