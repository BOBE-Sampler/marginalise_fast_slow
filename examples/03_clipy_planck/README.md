# Example 03: Planck plik TTTEEE with clipy

This example uses clipy to evaluate the Planck 2018 high-ell plik TTTEEE
likelihood. CAMB spectra are computed once at each six-dimensional LCDM point,
then 21 foreground and calibration parameters are marginalised. BOBE samples
only the six slow cosmological parameters.

This is a higher-dimensional continuation of the CamSpec example. Its default
Laplace-IS calculation loads the Planck Legacy Archive (PLA) LCDM covariance,
conditions it at every slow point, and uses the conditional mean and marginal
nuisance widths to precondition the optimizer. Native forward-mode JAX provides
the gradient and dense Hessian. The actual local Hessian at the converged MAP,
rather than the PLA covariance, defines the final Laplace-IS proposal.

Set `PRECONDITIONER_COVMAT = None`, or run without that file, to initialize from
`FAST_REFERENCE` and derive optimizer scales from the local Hessian. The PLA
chain remains the posterior-comparison reference as well as the source of the
preconditioner mean.

This is the high-ell TTTEEE likelihood alone. It has no low-ell likelihood and
no external tau prior, matching the supplied PLA high-ell-only chain.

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

`config.py` searches `COBAYA_PACKAGE_ROOTS` for:

```text
data/planck_2018/baseline/plc_3.0/hi_l/plik/plik_rd12_HM_v22b_TTTEEE.clik
```

Edit the static root list for another machine. The plotting reference is
expected under:

```text
chains/reference_plikHM_TTTEEE/base_plikHM_TTTEEE_*.txt
chains/reference_plikHM_TTTEEE/base_plikHM_TTTEEE.paramnames
```

The default optimizer preconditioner is expected at:

```text
chains/reference_plikHM_TTTEEE/dist/base_plikHM_TTTEEE.covmat
```

It is optional: absence selects the local-Hessian fallback.

## Validate

From this directory, run:

```bash
python validate.py
```

This checks scalar and chunked-batch evaluations, JAX optimization, the local
Hessian-derived proposal, and the Laplace-IS ESS at the
configured reference cosmology. The first call includes CAMB and JAX
compilation overhead. Check that the optimizer succeeds, the log integral is
finite, and ESS/N is adequate before launching BOBE.

For an independent, expensive 21D nested-sampling comparison, install Nautilus
and run:

```bash
python validate.py --nautilus
```

The old covariance-preconditioned prototype agreed with Nautilus to roughly
0.1 nat. Both the default covariance-preconditioned path and the local-Hessian
fallback should be judged against the same standard at representative slow
points before a long production run.

To compare optimizer convergence using local curvature and the LCDM
reference-chain conditional Gaussian, run:

```bash
python benchmark_preconditioner.py --n-points 6
```

The default attempts native forward-mode JAX gradients and Hessians, compares
them with the existing batched finite differences at the first point, and falls
back if they are non-finite. Reverse-mode and forced finite-difference runs are
available with `--derivatives reverse` and `--derivatives finite-difference`.
Add `--strict-jax` when a failed native derivative check should stop the run.

## Run BOBE

```bash
python run_marg.py
```

BOBE writes its GetDist chain and metadata under `results/`. The script also
writes a slow-parameter triangle plot against the PLA chain. Select another
integrator by editing `INTEGRATOR` in `config.py`.

## Recover nuisance parameters

Set `RUN_FAST_RESAMPLING = True` to recover fast parameters after BOBE, or run
only the post-processing stage from an existing chain:

```bash
python resample_fast.py
```

Recovery writes a weighted GetDist chain containing all six slow and 21 fast
parameters, a fast-only comparison, and a complete joint comparison against
the renamed PLA chain. The full chain and fast-only plot retain all importance
proposals. The joint plot uses one conditional draw per resampled slow point so
GetDist smoothing reflects the number of independent slow locations.

The default 256 slow points and 16,384 proposals per conditional make recovery
substantially more expensive than the slow-only plot. Increase
`N_RESAMPLED_SLOW` to improve slow-fast contour smoothness; increasing only the
proposal count primarily improves conditional fast-space ESS.
