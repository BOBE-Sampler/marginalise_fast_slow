"""SPT-3G D1 TTTEEE fast-space model backed by candl."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os

import jax
import jax.numpy as jnp
import numpy as np

from marg_fast_slow import FastProblem, gaussian_from_samples
from marg_fast_slow.utils import ensure_bounds


def build_likelihood(*, feedback: bool = False):
    """Build the SPT-3G D1 temperature and polarization likelihood."""

    import candl
    import spt_candl_data

    return candl.Like(spt_candl_data.SPT3G_D1_TnE, feedback=feedback)


def build_cosmopower_theory(emulator_files: Mapping[str, str]):
    """Build candl's JAX CosmoPower spectrum provider."""

    missing = [path for path in emulator_files.values() if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            "SPT CosmoPower emulator files are missing:\n  " + "\n  ".join(missing)
        )
    import candl.interface

    return candl.interface.get_CosmoPowerJAX_pars_to_theory_specs_func(
        dict(emulator_files)
    )


def build_camb_theory(likelihood, *, lens_potential_accuracy: int = 2, lmax_pad: int = 200):
    """Build a CAMB spectrum provider for optional emulator validation."""

    import camb
    import candl.interface

    parameters = camb.CAMBparams()
    parameters.set_for_lmax(
        int(likelihood.ell_max) + int(lmax_pad),
        lens_potential_accuracy=int(lens_potential_accuracy),
    )
    return candl.interface.get_CAMB_pars_to_theory_specs_func(parameters)


def _reference_arrays(path: str | None, names: Sequence[str]):
    if path is None or not os.path.isfile(path):
        return None
    with np.load(path, allow_pickle=True) as data:
        if "samples" not in data or "all_params" not in data:
            raise KeyError("SPT reference must contain 'samples' and 'all_params'")
        source_names = [str(name) for name in data["all_params"]]
        missing = set(names) - set(source_names)
        if missing:
            raise KeyError(f"parameters missing from SPT reference: {sorted(missing)}")
        columns = [source_names.index(name) for name in names]
        samples = np.asarray(data["samples"][:, columns], dtype=float)
        weights = (
            np.asarray(data["weights"], dtype=float)
            if "weights" in data
            else np.ones(len(samples))
        )
    return samples, weights


def load_reference_samples(config):
    """Load the optional full-joint NUTS reference as GetDist samples."""

    names = tuple(config.SLOW) + tuple(config.FAST)
    arrays = _reference_arrays(getattr(config, "REFERENCE_NPZ", None), names)
    if arrays is None:
        return None

    from getdist import MCSamples

    samples, weights = arrays
    return MCSamples(
        samples=samples,
        weights=weights,
        names=list(names),
        labels=[config.PARAMETER_LABELS[name] for name in names],
        ranges={name: config.PARAMETER_BOUNDS[name] for name in names},
        label="full-joint NUTS reference",
        sampler="mcmc",
    )


def load_preconditioner(config):
    """Load the full-joint LCDM Gaussian, or select local-Hessian scaling."""

    path = getattr(config, "PRECONDITIONER_NPZ", None)
    names = tuple(config.SLOW) + tuple(config.FAST)
    arrays = _reference_arrays(path, names)
    if arrays is None:
        print("SPT LCDM reference unavailable; using local-Hessian scaling")
        return None
    samples, weights = arrays
    try:
        preconditioner = gaussian_from_samples(
            samples,
            weights,
            names,
            config.SLOW,
            config.FAST,
            bounds=config.PARAMETER_BOUNDS,
            labels=config.PARAMETER_LABELS,
        )
    except (KeyError, ValueError, np.linalg.LinAlgError) as error:
        print(f"SPT LCDM reference is unusable ({error}); using local-Hessian scaling")
        return None
    print(f"loaded SPT LCDM optimizer covariance from {path}")
    return preconditioner


class CandlSptModel:
    """Freeze a cosmology into the bounded 43D SPT nuisance space."""

    def __init__(
        self,
        likelihood,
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
        self.likelihood = likelihood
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

        expected_fast = tuple(likelihood.required_nuisance_parameters)
        if self.fast_names != expected_fast:
            raise ValueError(
                "configured fast parameter order does not match candl:\n"
                f"configured={self.fast_names}\ncandl={expected_fast}"
            )
        if self.reference.shape != (len(self.fast_names),):
            raise ValueError("reference must have shape (n_fast,)")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if preconditioner is not None:
            if tuple(preconditioner.fast_names) != self.fast_names:
                raise ValueError("preconditioner fast parameters do not match SPT")
            missing = set(preconditioner.slow_names) - set(self.slow_names)
            if missing:
                raise ValueError(
                    "SPT model is missing preconditioner slow parameters: "
                    f"{sorted(missing)}"
                )
        self._build_fast_likelihood()

    def _build_fast_likelihood(self) -> None:
        likelihood = self.likelihood
        fast_names = self.fast_names

        def log_density(theory, tau, fast):
            parameters = {name: fast[index] for index, name in enumerate(fast_names)}
            parameters["tau"] = tau
            parameters["Dl"] = theory
            return likelihood.log_like(parameters)

        self._log_density = jax.jit(log_density)
        self._value_and_gradient = jax.jit(jax.value_and_grad(log_density, argnums=2))
        self._gradient = jax.jit(jax.grad(log_density, argnums=2))
        self._hessian = jax.jit(jax.hessian(log_density, argnums=2))
        self._batch_log_density = jax.jit(
            jax.vmap(log_density, in_axes=(None, None, 0))
        )

    def _slow_dict(self, slow_params) -> dict[str, float]:
        values = np.asarray(slow_params, dtype=float)
        if values.shape != (len(self.slow_names),):
            raise ValueError("slow_params must have shape (n_slow,)")
        return dict(zip(self.slow_names, map(float, values), strict=True))

    def _evaluate_batch(self, theory, tau, points):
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
            values.append(self._batch_log_density(theory, tau, chunk)[:n_chunk])
        return jnp.concatenate(values) if values else jnp.empty((0,), dtype=float)

    def freeze(self, slow_params) -> FastProblem:
        slow_params = jnp.asarray(slow_params, dtype=float)
        slow = self._slow_dict(slow_params)
        theory = self.theory(slow, self.likelihood.ell_max, self.likelihood.ell_min)
        tau = jnp.asarray(slow["tau"], dtype=float)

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
            return self._log_density(theory, tau, fast)

        def value_and_gradient(fast):
            return self._value_and_gradient(theory, tau, fast)

        return FastProblem(
            names=self.fast_names,
            log_density=log_density,
            bounds=self.fast_bounds,
            reference=reference,
            coordinate_scale=coordinate_scale,
            batch_log_density=lambda points: self._evaluate_batch(theory, tau, points),
            value_and_gradient=value_and_gradient,
            gradient=lambda fast: self._gradient(theory, tau, fast),
            hessian=lambda fast: self._hessian(theory, tau, fast),
            metadata={
                "slow_params": slow_params,
                "optimizer_source": optimizer_source,
                "derivative_source": "JAX",
                "tau_prior_source": "candl",
            },
        )


def build_model(config, *, use_preconditioner: bool = True) -> CandlSptModel:
    """Build the configured SPT-3G D1 model."""

    likelihood = build_likelihood()
    theory = build_cosmopower_theory(config.EMULATOR_FILES)
    return CandlSptModel(
        likelihood,
        theory,
        config.SLOW,
        config.FAST,
        config.SLOW_BOUNDS,
        config.FAST_BOUNDS,
        reference=config.FAST_REFERENCE,
        preconditioner=load_preconditioner(config) if use_preconditioner else None,
        slow_labels=config.SLOW_LABELS,
        fast_labels=config.FAST_LABELS,
        batch_size=config.FAST_BATCH_SIZE,
    )
