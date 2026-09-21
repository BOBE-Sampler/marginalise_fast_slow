# Example 03: Planck TTTEEE+lowT+lowE with Clipy

This example defines the Planck analysis as a native Cobaya model. CAMB
computes the CMB spectra at each sampled cosmology, while
`ClipyPlanckMarginalized` jointly evaluates Planck 2018 high-ell plik TTTEEE,
Commander lowT, and SimAll lowE and integrates over their 21 foreground and
calibration parameters. Cobaya and BOBE therefore see only the slow
cosmological parameters.

The same YAML files can be run directly by Cobaya or supplied to the single
BOBE runner. Each file contains its cosmological model, priors, initialization
distributions, CAMB settings, and fast-integrator configuration.

## Files

| File | Cosmological model |
|---|---|
| `Clipy_Planck_LCDM_marginalized.yaml` | six-parameter LCDM |
| `Clipy_Planck_omegak_marginalized.yaml` | LCDM + `omk` |
| `Clipy_Planck_nnu_mnu_marginalized.yaml` | LCDM + `nnu` + `mnu` |
| `Clipy_Planck_nnu_nrun_marginalized.yaml` | LCDM + `nnu` + `nrun` |
| `Clipy_Planck_nnu_yhe_marginalized.yaml` | LCDM + `nnu` + `YHe` |
| `Clipy_Planck_nrun_nrunrun_marginalized.yaml` | LCDM + `nrun` + `nrunrun` |
| `run_bobe.py` | runs BOBE from any of the six YAMLs |
| `run_bobe_covariance_rotation.py` | runs the selected extended models with an LCDM-informed GP-kernel rotation |
| `plot.ipynb` | compares a saved slow posterior with its Planck chain |
| `plot_rotation.ipynb` | compares objective-evaluation counts across rotation strategies and seeds |
| `resample_fast.py` | recovers the conditional nuisance posterior |

## Likelihood structure

The marginalized likelihood is selected inside each YAML:

```yaml
likelihood:
  marg_fast_slow.cobaya_likelihoods.ClipyPlanckMarginalized:
    preset: planck_2018_plik_ttteee_lowl_lowe
    normalization: normalized
```

The preset owns and loads the three Clipy components, defines the 21 private
nuisance parameters and 26 fixed nuisance values, and applies the standard
Planck nuisance priors exactly once. In particular, the shared `A_planck`
Gaussian is not repeated for lowT and lowE, and the joint SZ prior is

```text
ksz_norm + 1.6 A_sz ~ Normal(9.5, 3^2).
```

`normalization: normalized` includes the constants of the eight bounded
uniform priors, thirteen independent Gaussian priors, and the joint SZ
Gaussian. This places evidence values on the ordinary Cobaya convention with
no post-processing offset. `normalization: raw` is available for diagnostic
comparisons only.

The nuisance parameters do not appear in the top-level `params` block. Values
from the preset can be overridden inside `fast_parameters`, and a fully
explicit setup can use `preset: null` together with complete component, fast,
fixed, and joint-prior definitions.

## Fast integration

Every YAML configures the fast integral in the likelihood block:

```yaml
    batch_size: 256
    integrator:
      method: bounded_laplace_is
      options:
        n_residual_draws: 2048
        max_candidate_multiplier: 2000.0
        box_probability_draws: 131072
        seed: 42
        residual_seed: 42
        use_common_randoms: true
        maxiter: 2000
        maxcor: 10
        hessian_floor: 1.0e-4
        hessian_relative_floor: 1.0e-4
        ftol: 1.0e-12
        gtol: 1.0e-7
```

At each cosmology, bounded L-BFGS-B starts from the physical nuisance reference
in the Planck preset. The optimizer coordinates are scaled from the local
diagonal Hessian at that point. The Hessian at the fitted mode defines the
truncated Gaussian proposal, and residual importance sampling corrects the
Laplace approximation. There is no chain covariance or stored preconditioner.
Set `coordinate_scale: false` in the integrator options to disable automatic
coordinate scaling.

Clipy supplies native JAX values, gradients, Hessians, and batched evaluations.
Fixed seeds and common random numbers make repeated likelihood evaluations
deterministic and independent of evaluation order.

## Integrator diagnostics

Diagnostic recording is disabled by default. Enable it in the marginalized
likelihood block with either a path or an options mapping:

```yaml
likelihood:
  marg_fast_slow.cobaya_likelihoods.ClipyPlanckMarginalized:
    diagnostics:
      path: results/clipy_integrator_diagnostics.jsonl
      overwrite: true
```

One JSON record is appended for every successful or failed likelihood
evaluation. It contains the sampled slow point, the marginal log likelihood,
the integrator's scalar diagnostics, and the fitted fast mode when available.
`slow_point_evaluation_seconds` measures the complete marginalized-likelihood
call, while `fast_integration_seconds` isolates the fast-space integral and
`fast_problem_setup_seconds` measures cached-theory retrieval and construction
of the conditional problem. CAMB is evaluated earlier in Cobaya's component
pipeline, so its runtime is reported by Cobaya's top-level `timing: true`
rather than by these likelihood-local fields.

Set `overwrite: false` to append to an existing JSONL file. A bare path is also
accepted (`diagnostics: results/diagnostics.jsonl`), and `diagnostics: false`
explicitly disables recording.

The supplied LCDM YAML enables recording at
`results/Clipy_Planck_LCDM_marginalized_integrator_diagnostics.jsonl`.

## Slow parameters and references

Each sampled cosmological parameter has its scientific prior under `prior` and
a separate Gaussian initialization distribution under `ref`. For every model,
the `ref.loc` values are the weighted marginal means of that model's matching
released Planck chain after discarding the first 30 percent. The `ref.scale`
values are half the corresponding marginal standard deviations, giving tighter
initialization distributions while preserving their centers. Thus an extended
model uses its own reference distribution, including for the six shared LCDM
parameters.

In the three `nnu` models, every sampled parameter prior spans eight reference
standard deviations on either side of that model's own `ref.loc`. Physical
lower bounds are retained where needed, so the `mnu` prior starts at zero.

These reference distributions affect initialization only; they are not added
to the posterior. Their numbers are stored in the YAML, so reference-chain
files are not required to evaluate a likelihood. BOBE uses them for the
Cobaya-drawn initial points requested by `--n-cobaya-init`.

## Installation and Planck data

From the package repository root:

```bash
pip install -e '.[bobe,cobaya,clipy]'
```

The plotting and recovery tools additionally need GetDist and Matplotlib.
The likelihood resolves Clipy and the three Planck data files through Cobaya's
configured `packages_path`:

```text
data/planck_2018/baseline/plc_3.0/hi_l/plik/plik_rd12_HM_v22b_TTTEEE.clik
data/planck_2018/baseline/plc_3.0/low_l/commander/commander_dx12_v3_2_29.clik
data/planck_2018/baseline/plc_3.0/low_l/simall/simall_100x143_offlike5_EE_Aplanck_B.clik
```

## Run with Cobaya

Run any YAML directly, for example:

```bash
cobaya-run Clipy_Planck_LCDM_marginalized.yaml
cobaya-run Clipy_Planck_nnu_mnu_marginalized.yaml
```

Cobaya uses the YAML's `sampler` and `output` blocks.

## Run with BOBE

Pass the same YAML to the one runner:

```bash
python run_bobe.py Clipy_Planck_LCDM_marginalized.yaml
python run_bobe.py Clipy_Planck_nnu_mnu_marginalized.yaml
```

By default the GetDist result root is `results/<YAML stem>`. The runner accepts
`--output-dir`, `--name`, `--resume`, `--seed`, `--n-cobaya-init`,
`--n-sobol-init`, `--min-evals`, and `--max-evals`. BOBE does not use the YAML's
Cobaya `sampler` or `output` blocks.

### LCDM covariance rotation

To run the `nrun+nrunrun` or `Neff+mnu` analysis with an adaptive GP-kernel
rotation, pass its YAML to the runner in the `cosmo` conda environment:

```bash
conda run -n cosmo python run_bobe_covariance_rotation.py \
  Clipy_Planck_nrun_nrunrun_marginalized.yaml
conda run -n cosmo python run_bobe_covariance_rotation.py \
  Clipy_Planck_nnu_mnu_marginalized.yaml
```

The script computes the weighted physical-space covariance from
`results/Clipy_Planck_LCDM_marginalized`, matching columns by parameter name
rather than assuming chain order. BOBE converts that initial six-dimensional
covariance separately to each model's unit-hypercube coordinates. Once
`min_evals` has been reached and the acquisition value crosses the update
threshold, the first update learns a covariance over all sampled dimensions,
including the extension parameters.
Later updates also require the configured iteration gap, an improved
acquisition value, and a symmetric-Gaussian-KL change. Outputs are written
below `results/adaptive_kernel_rotation/`, so they do not replace either the
original or earlier static-rotation runs.

The adaptive controls are `--rotation-acq-threshold` (otherwise BOBE's
dimension-based default), `--rotation-update-step`,
`--rotation-max-updates`, and `--rotation-kl-threshold`. Setting
`--rotation-max-updates 0` retains only the initial static rotation.

To omit the LCDM covariance and start from an identity kernel transform, pass
`--no-initial-covariance`. The first accepted adaptive update then learns the
covariance of all sampled parameters. Standalone outputs use the separate
`results/adaptive_kernel_rotation_no_initial_covariance/` directory by default.

Inspect a setup without starting the likelihood with `--dry-run`, and continue
an existing checkpoint with `--resume`. For example:

```bash
conda run -n cosmo python run_bobe_covariance_rotation.py \
  Clipy_Planck_nnu_mnu_marginalized.yaml --dry-run
```

### Extended-model seed comparison

Pass any extended-model YAML to run a paired comparison with the script's fixed
BOBE seeds. For example:

```bash
./run_rotation_seed_comparison.sh \
  Clipy_Planck_nrun_nrunrun_marginalized.yaml
./run_rotation_seed_comparison.sh \
  Clipy_Planck_nnu_mnu_marginalized.yaml
```

For every seed the script runs the original kernel, a static LCDM rotation,
an adaptive rotation initialized from LCDM, and an adaptive rotation initialized
from identity. All four use the same initialization counts, convergence settings,
evaluation limit, and BOBE random seed. The static case uses
`--rotation-max-updates 0`, so it shares the adaptive implementation and differs
only by disabling rotation updates. Results are kept under `original/`,
`rotation/`, `adaptive_kernel_rotation/`, and
`adaptive_kernel_rotation_no_initial_covariance/` within
`results/<model>_seed_comparison/`. Individual logs and one tab-separated
manifest are written alongside them.

For `nrun_nrunrun`, a fifth static run uses the full eight-dimensional weighted
covariance from `results/Clipy_Planck_nrun_nrunrun_marginalized`. Its results
are stored under `rotation_lcdm_nrun_nrunrun/`, and the manifest contains all
five methods. Other extended models retain the four compatible methods.

The YAML filename determines both the comparison directory and every BOBE run
name. For example, `Clipy_Planck_nnu_mnu_marginalized.yaml` writes below
`results/nnu_mnu_seed_comparison/` using roots such as
`Clipy_Planck_nnu_mnu_seed_11`; it cannot overwrite the `nrun_nrunrun` study.
To plot a study, open `plot_rotation.ipynb`, set `MODEL` in its configuration
cell to the corresponding model key (for example, `"nnu_mnu"`), and rerun the
notebook. Methods without results are omitted, and output PDFs are saved inside
that model's seed-comparison directory.

The script refuses to overwrite existing checkpoints. After an interruption,
continue incomplete runs by passing the same YAML with `--resume`:

```bash
./run_rotation_seed_comparison.sh \
  Clipy_Planck_nnu_mnu_marginalized.yaml --resume
```

## Plot slow posteriors

Open `plot.ipynb` from this directory or the package repository root and set
`MODEL` to `lcdm`, `omegak`, `nnu_mnu`, `nnu_nrun`, `nnu_yhe`, or
`nrun_nrunrun`. The notebook reads `results/<YAML stem>`, loads the corresponding
released chain with 30 percent burn-in, verifies that every requested slow
parameter exists, and plots all sampled slow parameters. It writes
`<result>_vs_reference.pdf` beside the BOBE chain.

After nuisance recovery, the final notebook cells also compare the recovered
chain with the same reference. They write fast-only and full joint PDFs named
`<result>_recovered_fast_vs_reference.pdf` and
`<result>_recovered_joint_vs_reference.pdf` in the results directory. The
joint plot uses a 256-draw unweighted systematic resample so GetDist smooths
the repeated slow-parameter coordinates correctly.

If BOBE was run with a custom output directory or name, update `BOBE_ROOT` or
the relevant `MODELS` entry in the notebook.

## Recover nuisance parameters

Run recovery from the same YAML used for BOBE:

```bash
python resample_fast.py Clipy_Planck_LCDM_marginalized.yaml
```

The default input is `results/<YAML stem>`. Recovery systematically resamples
256 slow points, rebuilds the Cobaya model with a 512-draw bounded-Laplace
importance sampler, and evaluates one fast conditional per unique slow point.
It writes only the weighted slow+nuisance GetDist chain. Reference comparisons
and all plotting are handled by `plot.ipynb`.

Use `--bobe-root` and `--output-root` for custom result names, `--n-slow` and
`--n-fast` to control the recovery size.

## Python info dictionaries

`ClipyPlanckMarginalized` can also be used in a Python Cobaya info dictionary.
The settings have the same structure as the YAML likelihood blocks. Python
callers may supply either the serializable integrator mapping or an already
constructed `FastIntegrator` instance.
