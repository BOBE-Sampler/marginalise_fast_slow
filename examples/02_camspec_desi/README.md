# High-l CamSpec TTTEEE + DESI

This example runs BOBE over the six LCDM parameters after marginalising the
nine CamSpec foreground and calibration parameters. The likelihood contains
NPIPE CamSpec TTTEEE and DESI DR2 BAO only. Since low-l polarization is not
included, the YAML applies the Gaussian prior
`tau = 0.0544 +/- 0.0073`.

## Requirements

- BOBE and Cobaya
- CAMB
- NPIPE CamSpec likelihood data
- DESI DR2 BAO likelihood data
- GetDist and Matplotlib

The default bounded Laplace-IS integrator needs no additional package. Selecting
`VegasIntegrator` or `NautilusIntegrator` requires the example-local `vegas` or
`nautilus-sampler` package respectively.

## Configuration

Edit `config.py` to set paths and the fast-space integrator. The default is:

```python
INTEGRATOR = BoundedLaplaceISIntegrator(
    n_residual_draws=4096,
    seed=42,
    maxiter=2000,
    ftol=1e-13,
    gtol=1e-10,
)
```

Any integrator that accepts finite bounds can be assigned to `INTEGRATOR`, for
example:

```python
INTEGRATOR = VegasIntegrator(
    n_evals=2000,
    n_iterations=8,
    warmup_iterations=8,
    whiten=True,
    span=4.0,
)
```

The output name includes `INTEGRATOR.method`, preventing a Laplace-IS run from
resuming a VEGAS run accidentally.

### Optimizer preconditioner

The LCDM reference chain and its `.covmat` file provide the default fast-space
optimizer preconditioner. At every slow point, the joint Gaussian is conditioned
on the shared LCDM parameters; its conditional mean initializes the optimizer
and its marginal nuisance widths set the coordinate scales. The actual local
Hessian is still evaluated at the converged MAP for Laplace and Laplace-IS.

Set `PRECONDITIONER_COVMAT = None`, or run without that file, to use local-Hessian
scaling instead. `PRECONDITIONER_CHAIN_ROOT` is independent of
`MCMC_CHAIN_ROOT`, so plotting the MCMC reference can be disabled without also
disabling preconditioning.

### Fast-parameter resampling

Run the standalone recovery stage after BOBE finishes:

```bash
python resample_fast.py
```

It loads `results/{NAME}`, selects `N_RESAMPLED_SLOW` cosmologies from the
weighted BOBE posterior, and samples their conditional fast posteriors. Every
proposal produced by `RESAMPLING_INTEGRATOR` is retained with its normalized
conditional importance weight, so the resulting GetDist chain is weighted
rather than conditionally resampled.

`RESAMPLING_INTEGRATOR` is independent of `INTEGRATOR`. It must return weighted
conditional samples, so `BoundedLaplaceISIntegrator` is the default and
`NautilusIntegrator` is also supported. Common random numbers are disabled for
this stage because the final posterior draws should use independent random
streams. Conditionals below `WARN_CONDITIONAL_ESS_FRACTION` emit a warning and
are retained in the weighted chain by default. `MIN_CONDITIONAL_ESS` is an
absolute hard floor for conditionals represented by too few effective samples,
and `LOW_ESS_ACTION` can be set to `"raise"` or `"ignore"` when stricter or quieter
behaviour is needed.

`MCMC_CHAIN_ROOT` points to the bundled GetDist chain root
`chains/Camspec_DESI_fast_slow`, so the slow and recovered-fast triangle plots
include the matching reference. Set it to `None` for BOBE-only plots.

The recovery writes the weighted paired chain, a fast-parameter comparison PDF,
and a triangle containing all slow and fast parameters. The joint triangle uses
one conditional fast draw for each selected slow draw so GetDist smoothing is
set by the number of independent slow locations. The saved chain and fast-only
plot retain all weighted proposals.

## Reference MCMC

`Camspec_DESI_fast_slow.yaml` also contains a Cobaya MCMC sampler configured for
fast/slow dragging. On the Swansea SLURM system, submit the six-chain MPI run
with:

```bash
sbatch run_mcmc.sh
```

The chain root is `chains/Camspec_DESI_fast_slow`, which is already configured in
`config.py` as:

```python
MCMC_CHAIN_ROOT = os.path.join(HERE, "chains", "Camspec_DESI_fast_slow")
```

The shell script activates the cluster environment at
`/scratch/s.ameek.malhotra/ptagw/`.

## Run

From this directory, in an environment containing the likelihood data:

```bash
python run_marg.py
```

BOBE writes its chain and run metadata under `results/`. The script also writes
a PDF triangle plot there. The first likelihood evaluation compiles the JAX
CamSpec functions and is therefore slower than subsequent evaluations.

## Validate the JAX likelihood

The standalone validation script compares the reconstructed JAX log posterior
with Cobaya at five nearby nuisance points:

```bash
python validate.py
```

It also checks that scalar and chunked-batch JAX evaluations agree. The script
prints all differences and exits with an error when the maximum JAX-Cobaya
difference exceeds `1e-3`. It requires the real CamSpec and DESI data, but is
not part of the automated test suite.

To compare cold optimizer convergence using local curvature against the LCDM
reference-chain conditional Gaussian, run:

```bash
python benchmark_preconditioner.py --n-points 8
```

The benchmark uses the same bounded L-BFGS-B solver and tolerances for every
method. It reports Hessian preparation time separately from optimizer time and
compares the final log density so that convergence to different modes is not
mistaken for a speed improvement.
