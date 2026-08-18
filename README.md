# marg_fast_slow

`marg_fast_slow` provides reusable utilities for marginalising fast nuisance
parameters from cosmological likelihoods.  The package is designed around a
small core API:

1. freeze a slow point into a `FastProblem`;
2. pass that problem to a `FastIntegrator`;
3. return a slow-only marginal log-likelihood.

JAX is a core dependency and is used for differentiation and vectorised
evaluation where possible.  BOBE and Cobaya integrations are optional.

## Installation

From this repository:

```bash
pip install -e .
```

With the optional BOBE and Cobaya adapters:

```bash
pip install -e '.[bobe,cobaya]'
```

For development:

```bash
pip install -e '.[dev]'
```

## Minimal Usage

```python
import numpy as np

from marg_fast_slow import GaussianCovModel, LaplaceISIntegrator
from marg_fast_slow.likelihoods import MarginalizedLogLikelihood

model = GaussianCovModel(
    mean=np.zeros(3),
    covariance=np.eye(3),
    param_names=["s", "f0", "f1"],
    slow_names=["s"],
    fast_names=["f0", "f1"],
)

likelihood = MarginalizedLogLikelihood(model, LaplaceISIntegrator(n_draws=2048))
logz = likelihood(np.array([0.2]))
```

## Examples

- `examples/01_lcdm_lite`: Planck-lite LCDM with one fast calibration parameter.
- `examples/02_actlite_nrun`: ACTlite Gaussian covariance approximation.
- `examples/03_camspec_desi`: CamSpec/DESI JAX likelihood example.
- `examples/04_clipy_planck`: clipy Planck likelihood example.
- `examples/05_spt_candl`: SPT/candl example.
- `examples/06_cpl`: CPL dark-energy extension.

Each example README lists only the external packages and data needed by that
example.
