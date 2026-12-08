# marg_fast_slow

(Currently in development)

`marg_fast_slow` provides reusable utilities for marginalising fast nuisance
parameters from cosmological likelihoods.  The package is designed around a
small core API:

1. freeze a slow point into a `FastProblem`;
2. pass that problem to a `FastIntegrator`;
3. return a slow-only marginal log-likelihood.

JAX is a core dependency and is used for differentiation and vectorised
evaluation where possible.  BOBE and Cobaya integrations are optional.

Likelihood examples use a conditional Gaussian from an LCDM reference covariance
as their default optimizer preconditioner when one is configured. The target
likelihood is always optimized and its local Hessian defines the final Laplace
proposal. Missing reference data selects local-Hessian optimizer scaling.

## Installation

From this repository:

```bash
pip install -e .
```

With the optional BOBE and Cobaya adapters:

```bash
pip install -e '.[bobe,cobaya]'
```

For the native SPT Cobaya likelihood:

```bash
pip install -e '.[bobe,cobaya,spt]'
```

For the native Clipy Planck Cobaya likelihood:

```bash
pip install -e '.[bobe,cobaya,clipy]'
```

For development:

```bash
pip install -e '.[dev]'
```

## Minimal Usage

```python
import numpy as np

from marg_fast_slow import BoundedLaplaceISIntegrator, GaussianCovModel
from marg_fast_slow.likelihoods import MarginalizedLogLikelihood

model = GaussianCovModel(
    mean=np.zeros(3),
    covariance=np.eye(3),
    param_names=["s", "f0", "f1"],
    slow_names=["s"],
    fast_names=["f0", "f1"],
)

likelihood = MarginalizedLogLikelihood(
    model,
    BoundedLaplaceISIntegrator(n_residual_draws=2048),
)
logz = likelihood(np.array([0.2]))
```

## Laplace integrators

The public API exposes two methods:

- `BoundedLaplaceIntegrator` (factory name `bounded_laplace`) optimizes the fast
  parameters, constructs a local Gaussian from the Hessian at the mode, and
  evaluates the corresponding Laplace integral.
- `BoundedLaplaceISIntegrator` (factory name `bounded_laplace_is`) starts from
  the same quadratic approximation and applies an importance-sampling
  correction using evaluations of the true target. It uses 256 residual draws
  by default, configured with `n_residual_draws`.

Both methods integrate either over all fast-parameter space when
`FastProblem.bounds=None`, or over a fully finite box. For a finite box, the
Laplace value includes the Gaussian probability mass inside the bounds. The IS
method samples its Gaussian proposal within the same bounds and includes the
proposal's box normalization in the importance weights. Bounds therefore
specify the integration support in the fast parameters' physical coordinates.

`MarginalResult.mode` contains the optimized fast point and
`MarginalResult.covariance` contains the fitted curvature covariance. IS
results also provide `MarginalResult.proposal_covariance`, which records the
covariance used to draw proposal samples after applying `proposal_std_scale`.
Diagnostics report the Gaussian box probability, Monte Carlo uncertainty,
effective sample size, target-evaluation count, timings, and proposal details.

Numerical or sampling failures raise `IntegrationFailure` with a machine-readable
reason and diagnostic context. The likelihood wrappers record that information
and propagate the exception to their caller.

## Examples

- `examples/01_lcdm_lite`: Planck-lite LCDM with one fast calibration parameter.
- `examples/02_camspec_desi`: high-l CamSpec TTTEEE + DESI with JAX fast marginalisation.
- `examples/03_clipy_planck`: Planck plik TTTEEE+lowT+lowE with 21D clipy nuisance marginalisation.
- `examples/04_spt_candl`: full SPT-3G D1 T&E + MUSE ϕϕ for LCDM and LCDM+Neff+YHe, with 43D candl nuisance marginalisation.

The SPT directory provides native Cobaya YAMLs for LCDM and LCDM+Neff+YHe.
Each YAML places the 43-dimensional nuisance integrator inside the likelihood
block and can be passed directly to either `cobaya-run` or the directory's
YAML-driven BOBE runner.

The Clipy directory provides native Cobaya YAMLs for LCDM and five extensions.
Each combines high-l plik, Commander lowT, and SimAll lowE; its likelihood block
owns all 21 Planck nuisance parameters and their normalized Cobaya priors. Any
of the YAMLs can be passed directly to Cobaya or to the directory's single BOBE
runner. Its post-processing script recovers the private nuisance posterior from
a saved BOBE slow chain using the same YAML.

Each example README lists only the external packages and data needed by that
example.

## TODOS

- add extended-model results
