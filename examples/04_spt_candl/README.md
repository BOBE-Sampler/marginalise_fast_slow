# Example 04: SPT-3G D1 TTTEEE with candl

This example evaluates the SPT-3G D1 temperature and polarization likelihood
with candl. CosmoPowerJAX computes the spectra at each six-dimensional LCDM
point, after which 43 foreground, calibration, beam, and leakage parameters are
marginalised. BOBE therefore runs only in the six-dimensional slow space.

The likelihood is JAX differentiable in all fast parameters. Native JAX
gradients and Hessians are used by the shared Laplace and Laplace-IS
integrators. This extends the dimensional sequence from 9D CamSpec and 21D
clipy to a 43D fast conditional.

candl includes the SPT Gaussian nuisance priors and the
`tau = 0.051 +/- 0.006` prior in `log_like`. The tau value is passed into the
frozen fast likelihood, so this prior is already part of the marginalised slow
likelihood and must not be added again in BOBE.

## Requirements

Install the main package with the BOBE integration, then install these
example-specific packages separately:

- BOBE
- candl
- spt-candl-data
- CosmoPowerJAX
- GetDist
- Matplotlib

CAMB is needed only for the optional emulator comparison. VEGAS and
Nautilus require `vegas` and `nautilus-sampler`, respectively, if those
integrators are selected.

## Inputs

The production calculation needs these SPT-trained CosmoPowerJAX files:

```text
cosmopower_models/cmb_spt_TT_NN.npz
cosmopower_models/cmb_spt_TE_PCAplusNN.npz
cosmopower_models/cmb_spt_EE_NN.npz
```

`config.py` first looks for them inside this example and then at the existing
prototype directory `marginalise_fast_slow/spt/cosmopower_models`. Edit
`EMULATOR_DIRECTORIES` for another machine. The SPT likelihood data are loaded
from the `spt_candl_data` package.

An optional full-joint NUTS reference is expected at:

```text
chains/nuts_reference.npz
```

It must contain `samples` and `all_params` arrays. The existing prototype NUTS
result is used as a local fallback. When available, this sample provides both
the posterior comparison and the default LCDM Gaussian optimizer
preconditioner. Set `REFERENCE_NPZ = None` to disable plotting the reference,
and set `PRECONDITIONER_NPZ = None` independently to test the local-Hessian
optimizer fallback.

At every slow point, the Gaussian is conditioned on the six LCDM parameters.
Its conditional nuisance mean and widths initialize and scale the optimizer;
the converged target likelihood and its local JAX Hessian still define the
actual Laplace or Laplace-IS approximation.

## Validate

From this directory, run:

```bash
python validate.py
```

This checks scalar against chunked-batch candl evaluations, native JAX
derivatives, bounded MAP optimization, Hessian quality, and the Laplace-IS
importance ESS at the configured reference cosmology. The first call includes
JAX and CosmoPower compilation overhead.

To compare the CosmoPower and CAMB likelihood values at the same nuisance
points, run:

```bash
python validate.py --camb
```

For an expensive independent 43D evidence calculation, install Nautilus and
run:

```bash
python validate.py --nautilus
```

Nautilus at 43 dimensions is intended as a sparse reference check rather than
the production estimator.

## Run BOBE

```bash
python run_marg.py
```

BOBE writes its GetDist chain and metadata under `results/`. The script always
writes a six-parameter triangle plot and overlays the full-joint NUTS projection
when `REFERENCE_NPZ` exists. Select another shared integrator by editing
`INTEGRATOR` in `config.py`.

The default uses common random numbers in Laplace-IS so the numerical correction
varies smoothly over neighboring cosmologies. Before a long run, inspect the
validation ESS, in-box fraction, optimizer convergence, and agreement with
Nautilus at a few representative points. VEGAS and Nautilus costs grow sharply
in this 43D space.

## Recover nuisance parameters

Set `RUN_FAST_RESAMPLING = True` to run recovery after BOBE, or process an
existing BOBE chain directly with:

```bash
python resample_fast.py
```

The recovery stage draws weighted fast proposals at selected slow posterior
points and writes a weighted 49D GetDist chain. It also writes a fast-only
triangle and a complete slow-plus-fast triangle, with the NUTS reference when
available. The saved chain and fast-only plot retain all importance proposals;
the joint plot uses approximately one conditional draw per selected slow draw
so GetDist does not mistake thousands of proposals at one cosmology for
independent slow samples.

Fast resampling is substantially more expensive than the slow-only plot.
Increase `N_RESAMPLED_SLOW` to improve slow-fast contour smoothness. Increase
the proposal count when conditional ESS is poor. Low ESS fractions warn by
default, while `MIN_CONDITIONAL_ESS` remains the absolute hard floor.
