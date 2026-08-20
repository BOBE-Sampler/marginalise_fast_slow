"""JAX fast-space model for NPIPE CamSpec TTTEEE foreground parameters."""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np

from marg_fast_slow import FastProblem, load_gaussian_from_covmat


FAST_NAMES = (
    "A_planck",
    "amp_143",
    "amp_217",
    "amp_143x217",
    "n_143",
    "n_217",
    "n_143x217",
    "calTE",
    "calEE",
)
GAUSSIAN_FAST_PRIORS = {
    "A_planck": (1.0, 0.0025),
    "calTE": (1.0, 0.01),
    "calEE": (1.0, 0.01),
}
POWERLAW_PIVOT = 1500.0


class JaxCamSpecModel:
    """Freeze a Cobaya cosmology into the nine-dimensional CamSpec fast space.

    This is specific to the NPIPE TTTEEE power-law residual model
    (``use_fg_residual_model=0``). At fixed cosmology, CAMB and DESI are
    evaluated once by Cobaya; only the CamSpec foreground, calibration and
    Gaussian fast-prior terms remain in the JAX callbacks.
    """

    def __init__(
        self,
        joint,
        likelihood_name: str,
        *,
        reference,
        preconditioner=None,
        batch_size: int = 256,
    ) -> None:
        self.joint = joint
        self.model = joint.model
        self.slow_names = tuple(joint.slow_names)
        self.fast_names = tuple(joint.fast_names)
        if self.fast_names != FAST_NAMES:
            raise ValueError(f"fast parameter order must be {FAST_NAMES}")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = int(batch_size)
        self.fast_bounds = jnp.asarray(joint.fast_bounds, dtype=float)
        self.slow_bounds = jnp.asarray(joint.slow_bounds, dtype=float)
        self.slow_labels = tuple(joint.slow_labels)
        self.reference = jnp.asarray(reference, dtype=float)
        if self.reference.shape != (len(self.fast_names),):
            raise ValueError("reference must have shape (n_fast,)")
        self.preconditioner = preconditioner
        if preconditioner is not None:
            if tuple(preconditioner.fast_names) != self.fast_names:
                raise ValueError("preconditioner fast parameters do not match CamSpec")
            missing = set(preconditioner.slow_names) - set(self.slow_names)
            if missing:
                raise ValueError(
                    "CamSpec model is missing preconditioner slow parameters: "
                    f"{sorted(missing)}"
                )

        self.likelihood = self.model.likelihood[likelihood_name]
        self._extract_likelihood_arrays()
        self._build_jax_functions()

    def _extract_likelihood_arrays(self) -> None:
        likelihood = self.likelihood
        covariance_inverse = np.asarray(likelihood.covinv)
        data = np.asarray(likelihood.data_vector)

        spectrum_type = {1: 0, 2: 0, 3: 0, 4: 1, 5: 2}
        foreground_channel = {1: 0, 2: 1, 3: 2, 4: 0, 5: 0}
        ells = []
        types = []
        channels = []
        for index in (1, 2, 3, 4, 5):
            segment_ells = np.asarray(list(likelihood.ell_ranges[index]), dtype=int)
            ells.append(segment_ells)
            types.append(np.full(len(segment_ells), spectrum_type[index]))
            channels.append(np.full(len(segment_ells), foreground_channel[index]))
        self._ells_numpy = np.concatenate(ells)
        self._types_numpy = np.concatenate(types)
        channels_numpy = np.concatenate(channels)
        if len(self._ells_numpy) != covariance_inverse.shape[0]:
            raise ValueError("CamSpec spectrum layout does not match its covariance")

        self._covariance_inverse = jnp.asarray(covariance_inverse)
        self._data = jnp.asarray(data)
        self._ells = jnp.asarray(self._ells_numpy)
        self._channels = jnp.asarray(channels_numpy)
        self._is_tt = jnp.asarray(self._types_numpy == 0, dtype=float)
        self._is_te = jnp.asarray(self._types_numpy == 1, dtype=float)
        self._is_ee = jnp.asarray(self._types_numpy == 2, dtype=float)

        normal_mask = [name in GAUSSIAN_FAST_PRIORS for name in self.fast_names]
        locations = [GAUSSIAN_FAST_PRIORS.get(name, (0.0, 1.0))[0] for name in self.fast_names]
        scales = [GAUSSIAN_FAST_PRIORS.get(name, (0.0, 1.0))[1] for name in self.fast_names]
        self._normal_mask = jnp.asarray(normal_mask)
        self._prior_locations = jnp.asarray(locations)
        self._prior_scales = jnp.asarray(scales)

    def _build_jax_functions(self) -> None:
        covariance_inverse = self._covariance_inverse
        data = self._data
        ells = self._ells
        channels = self._channels
        is_tt = self._is_tt
        is_te = self._is_te
        is_ee = self._is_ee
        normal_mask = self._normal_mask
        prior_locations = self._prior_locations
        prior_scales = self._prior_scales

        def log_density(theory, fast):
            a_planck = fast[0]
            amplitudes = fast[1:4]
            tilts = fast[4:7]
            cal_te = fast[7]
            cal_ee = fast[8]

            foreground = (
                is_tt
                * amplitudes[channels]
                * (ells / POWERLAW_PIVOT) ** tilts[channels]
            )
            calibration = a_planck**2 * (is_tt + is_te * cal_te + is_ee * cal_ee)
            residual = data - (theory + foreground) / calibration
            log_likelihood = -0.5 * residual @ covariance_inverse @ residual
            standardised = (fast - prior_locations) / prior_scales
            log_prior = jnp.sum(jnp.where(normal_mask, -0.5 * standardised**2, 0.0))
            return log_likelihood + log_prior

        self._log_density = jax.jit(log_density)
        self._value_and_gradient = jax.jit(jax.value_and_grad(log_density, argnums=1))
        self._gradient = jax.jit(jax.grad(log_density, argnums=1))
        self._hessian = jax.jit(jax.hessian(log_density, argnums=1))
        self._batch_log_density = jax.jit(jax.vmap(log_density, in_axes=(None, 0)))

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

    def _theory_vector(self):
        spectra = self.likelihood.provider.get_Cl(ell_factor=True)
        tt = spectra["tt"]
        te = spectra["te"]
        ee = spectra["ee"]
        return jnp.asarray(
            np.where(
                self._types_numpy == 0,
                tt[self._ells_numpy],
                np.where(
                    self._types_numpy == 1,
                    te[self._ells_numpy],
                    ee[self._ells_numpy],
                ),
            )
        )

    def freeze(self, slow_params) -> FastProblem:
        slow_params = np.asarray(slow_params, dtype=float)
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
        posterior = self.model.logposterior(
            self.joint.assemble(slow_params, reference)
        )
        baseline = float(posterior.logpost)
        if not np.isfinite(baseline):
            return FastProblem(
                names=self.fast_names,
                log_density=lambda fast: jnp.asarray(-jnp.inf),
                bounds=self.fast_bounds,
                reference=reference,
                coordinate_scale=coordinate_scale,
                batch_log_density=lambda points: jnp.full(len(points), -jnp.inf),
                gradient=lambda fast: jnp.zeros(len(self.fast_names)),
                hessian=lambda fast: jnp.zeros((len(self.fast_names), len(self.fast_names))),
                metadata={
                    "slow_params": slow_params,
                    "baseline": baseline,
                    "optimizer_source": optimizer_source,
                },
            )

        theory = self._theory_vector()
        offset = jnp.asarray(baseline) - self._log_density(theory, reference)

        def log_density(fast):
            return offset + self._log_density(theory, fast)

        def value_and_gradient(fast):
            value, gradient = self._value_and_gradient(theory, fast)
            return offset + value, gradient

        return FastProblem(
            names=self.fast_names,
            log_density=log_density,
            bounds=self.fast_bounds,
            reference=reference,
            coordinate_scale=coordinate_scale,
            batch_log_density=lambda points: offset + self._evaluate_batch(theory, points),
            value_and_gradient=value_and_gradient,
            gradient=lambda fast: self._gradient(theory, fast),
            hessian=lambda fast: self._hessian(theory, fast),
            metadata={
                "slow_params": slow_params,
                "baseline": baseline,
                "optimizer_source": optimizer_source,
            },
        )


def load_preconditioner(config):
    """Load the configured LCDM Gaussian, or select local-Hessian fallback."""

    covmat = getattr(config, "PRECONDITIONER_COVMAT", None)
    chain_root = getattr(config, "PRECONDITIONER_CHAIN_ROOT", None)
    if not covmat or not chain_root or not os.path.isfile(covmat):
        print("CamSpec LCDM covariance unavailable; using local-Hessian scaling")
        return None
    try:
        preconditioner = load_gaussian_from_covmat(
            covmat,
            chain_root,
            config.SLOW,
            config.FAST,
            ignore_rows=config.MCMC_IGNORE_ROWS,
        )
    except (FileNotFoundError, OSError) as error:
        print(f"CamSpec LCDM covariance unavailable ({error}); using local-Hessian scaling")
        return None
    print(f"loaded CamSpec LCDM optimizer covariance from {covmat}")
    return preconditioner


def build_model(joint, config, *, use_preconditioner: bool = True):
    return JaxCamSpecModel(
        joint,
        config.CAMSPEC_LIKELIHOOD,
        reference=config.FAST_REFERENCE,
        preconditioner=load_preconditioner(config) if use_preconditioner else None,
        batch_size=config.FAST_BATCH_SIZE,
    )
