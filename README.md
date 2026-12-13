# marg_fast_slow

`marg_fast_slow` provides tools for numerically marginalising "fast" nuisance
parameters out of expensive likelihoods at each "slow" parameter point,
exposing a lower-dimensional slow-only marginal log-likelihood to samplers or
likelihood emulators such as [BOBE](https://github.com/BOBE-Sampler/BOBE).

The package is built around a small, framework-agnostic core API:

1. Freeze a slow parameter point into a `FastProblem` (using `JaxFastSlowModel`
   for generic Python/JAX models or `MarginalizedCobayaLikelihood` for native
   Cobaya likelihoods).
2. Integrate over the fast parameters with a `FastIntegrator`.
3. Evaluate the resulting slow-only log-likelihood via
   `MarginalizedLogLikelihood` (or directly inside Cobaya).
4. Optionally recover the joint slow+fast posterior in post-processing with
   `resample_joint_posterior`.

JAX is a core dependency (used for automatic differentiation and batched
evaluation, with 64-bit precision enabled on import). Integrations with BOBE,
Cobaya, and external Monte Carlo / nested samplers are optional.

## Installation

From this repository:

```bash
pip install -e .
```

Optional extras in `pyproject.toml`:

* `bobe`, `cobaya` — BOBE and Cobaya support (`pip install -e '.[bobe,cobaya]'`)
* `vegas`, `nautilus`, `nessai`, or `samplers` (all three) — optional external
  integrators (`pip install -e '.[samplers]'`)
* `dev` — test and lint tooling (`pip install -e '.[dev]'`)

## Minimal Example

```python
import numpy as np

from marg_fast_slow import (
    BoundedLaplaceISIntegrator,
    JaxFastSlowModel,
    MarginalizedLogLikelihood,
)


def log_density(slow, fast):
    # Example unnormalised log-posterior with 1 slow and 2 fast parameters
    s = slow[0]
    f0, f1 = fast[0], fast[1]
    return -0.5 * (s**2 + (f0 - 0.5 * s) ** 2 + (f1 + 0.2 * f0) ** 2 / 0.25)


model = JaxFastSlowModel(
    log_density,
    slow_names=["s"],
    fast_names=["f0", "f1"],
    fast_bounds={"f0": (-5.0, 5.0), "f1": (-5.0, 5.0)},
)
integrator = BoundedLaplaceISIntegrator(n_residual_draws=512, seed=0)
likelihood = MarginalizedLogLikelihood(model, integrator)

result = likelihood.evaluate(np.array([0.2]))  # or likelihood(slow) for a float
print(f"logZ = {result.logz:.4f} +/- {result.logz_err:.4f}")
```

## Integrators

### Bounded Laplace + Importance Sampling (default)

* **`BoundedLaplaceISIntegrator`** (`"bounded_laplace_is"`): Locates the
  conditional fast-space MAP with bounded L-BFGS-B (using automatic diagonal
  Hessian coordinate scaling by default), forms a local quadratic approximation
  from the mode gradient and Hessian, accounts for finite prior-box truncation
  via Monte Carlo box-probability estimation, and applies an importance-sampling
  correction from the truncated Gaussian proposal to handle non-Gaussianity.
  It reports `logz`, `logz_err`, effective sample size (ESS), and conditional
  samples/weights suitable for post-processing recovery.
* **`BoundedLaplaceIntegrator`** (`"bounded_laplace"`): The same bounded
  Laplace approximation without the importance-sampling correction.

### Other Integrators

* **Quadrature (built-in)**: `GridIntegrator` (`"grid"`, supporting
  `gauss_legendre` and `midpoint` rules) and `GaussHermiteIntegrator`
  (`"gauss_hermite"`) for low-dimensional fast spaces.
* **External samplers** (for strongly non-Gaussian or multimodal fast
  conditionals, installed via their optional extras):
  * `VegasIntegrator` (`"vegas"`) — adaptive Monte Carlo integration via
    [`vegas`](https://github.com/gplepage/vegas).
  * `NautilusIntegrator` (`"nautilus"`) — importance nested sampling via
    [`nautilus-sampler`](https://github.com/johannesulf/nautilus).
  * `NessaiIntegrator` (`"nessai"`) — normalizing-flow nested sampling via
    [`nessai`](https://github.com/mj-will/nessai).

All integrators share the `FastIntegrator` interface and can be constructed
directly in Python or via `build_integrator` using either a registered name or
a custom import path (e.g. `"my_pkg.my_mod:MyIntegrator"`).

## Cosmology Examples

See [`examples/README.md`](examples/README.md) for the Planck 2018 and
CMB-SPA + DESI DR2 Cobaya/BOBE examples, runner scripts, and likelihood
references.
