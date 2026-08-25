# Example 03: Planck TTTEEE+lowT+lowE with clipy

This example uses clipy to jointly evaluate the Planck 2018 high-ell plik
TTTEEE, Commander lowT, and SimAll lowE likelihoods. CAMB spectra are computed
once at each six-dimensional LCDM point, then 21 foreground and calibration
parameters are marginalised. BOBE samples only the six slow cosmological
parameters. All three components share `A_planck`; its Gaussian prior is
applied once by the composite likelihood.

This is a higher-dimensional continuation of the CamSpec example. Its default
Laplace-IS calculation can load the matching Cobaya LCDM covariance,
conditions it at every slow point, and uses the conditional mean and marginal
nuisance widths to precondition the optimizer. Native forward-mode JAX provides
the gradient and dense Hessian. The actual local Hessian at the converged MAP,
rather than the PLA covariance, defines the final Laplace-IS proposal.

Set `PRECONDITIONER_COVMAT = None`, or run without the matching reference
covariance, to initialize from `FAST_REFERENCE` and derive optimizer scales
from the local Hessian. SimAll lowE supplies the reionization constraint, so no
external Gaussian tau prior is applied.

## Requirements

Install the main package with its BOBE integration, then install these
example-specific packages separately:

- CAMB
- clipy
- GetDist
- Matplotlib

The optional package-level Cobaya integration is not used. VEGAS or Nautilus
can be selected in `config.py` after installing the corresponding
example-specific package.

## Inputs

`config.py` searches `COBAYA_PACKAGE_ROOTS` for all three inputs:

```text
data/planck_2018/baseline/plc_3.0/hi_l/plik/plik_rd12_HM_v22b_TTTEEE.clik
data/planck_2018/baseline/plc_3.0/low_l/commander/commander_dx12_v3_2_29.clik
data/planck_2018/baseline/plc_3.0/low_l/simall/simall_100x143_offlike5_EE_Aplanck_B.clik
```

Edit the static root list for another machine. The bundled Planck LCDM
reference chain is used for plotting and is expected under:

```text
chains/base/plikHM_TTTEEE_lowl_lowE/base_plikHM_TTTEEE_lowl_lowE.*.txt
chains/base/plikHM_TTTEEE_lowl_lowE/base_plikHM_TTTEEE_lowl_lowE.paramnames
```

The bundled optimizer preconditioner is expected at:

```text
chains/base/plikHM_TTTEEE_lowl_lowE/dist/base_plikHM_TTTEEE_lowl_lowE.covmat
```

It is optional: absence selects the local-Hessian fallback.

## Validate

From this directory, run:

```bash
python validate.py
```

This checks every likelihood component, their composite sum, scalar and
chunked-batch evaluations, JAX optimization, the local Hessian-derived
proposal, and the Laplace-IS ESS at the configured reference cosmology. The
first call includes CAMB and JAX compilation overhead. Check that the optimizer
succeeds, the log integral is finite, and ESS/N is adequate before launching
BOBE.

For an independent, expensive 21D nested-sampling comparison, install Nautilus
and run:

```bash
python validate.py --nautilus
```

Both the covariance-preconditioned path and the local-Hessian fallback should
be compared with Nautilus at representative slow points before a long
production run.

To compare optimizer convergence using local curvature and the LCDM
reference-chain conditional Gaussian, run:

```bash
python benchmark_preconditioner.py --n-points 6
```

The default attempts native forward-mode JAX gradients and Hessians and
compares them with batched finite differences at the first point. SimAll is a
table likelihood and is piecewise constant in calibration; high-ell plik and
the single `A_planck` prior provide the calibration curvature. Reverse-mode and
forced finite-difference runs are available with `--derivatives reverse` and
`--derivatives finite-difference`. Add `--strict-jax` when a failed native
derivative check should stop the run.

## Run BOBE

```bash
python run_marg.py
```

BOBE writes its GetDist chain and metadata under `results/`. The script also
writes a slow-parameter triangle plot against the matching Cobaya chain. Select
another integrator by editing `INTEGRATOR` in `config.py`.

## Recover nuisance parameters

Set `RUN_FAST_RESAMPLING = True` to recover fast parameters after BOBE, or run
only the post-processing stage from an existing chain:

```bash
python resample_fast.py
```

Recovery writes a weighted GetDist chain containing all selected slow
cosmological parameters and 21 fast parameters, a fast-only comparison, and a
complete joint comparison against the reference chain. The full chain and
fast-only plot retain all importance proposals. The joint plot uses one
conditional draw per resampled slow point so GetDist smoothing reflects the
number of independent slow locations.

The additional `Clipy_Planck_omegak.yaml`, `Clipy_Planck_nnu_mnu.yaml`, and
`Clipy_Planck_nrun_nrunrun.yaml` configurations match the extended-model
reference chains bundled under `chains/base_omegak/`, `chains/base_nnu_mnu/`,
and `chains/base_nrun_nrunrun/`. They use only the same three Planck likelihood
components through Clipy; no external BAO likelihood is included. Select a
model through `MARG_MODEL` when running any of the analysis scripts:

```bash
MARG_MODEL=omegak python run_marg.py
MARG_MODEL=nnu_mnu python run_marg.py
MARG_MODEL=nrun_nrunrun python run_marg.py
```

The default 256 slow points and 16,384 proposals per conditional make recovery
substantially more expensive than the slow-only plot. Increase
`N_RESAMPLED_SLOW` to improve slow-fast contour smoothness; increasing only the
proposal count primarily improves conditional fast-space ESS.
