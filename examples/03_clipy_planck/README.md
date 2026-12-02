# Example 03: Planck TTTEEE+lowT+lowE with Clipy

This example defines the Planck analysis as a native Cobaya model. CAMB
computes the CMB spectra at each sampled cosmology, while
`ClipyPlanckMarginalized` jointly evaluates Planck 2018 high-ell plik TTTEEE,
Commander lowT, and SimAll lowE and integrates over their 21 foreground and
calibration parameters. Cobaya and BOBE therefore see only the slow
cosmological parameters.

The same YAML files can be run directly by Cobaya or supplied to the single
BOBE runner. Each file contains its cosmological model, priors, initialization
distributions and CAMB settings; the likelihood supplies its fast-integrator
default.

## Files

| File | Cosmological model |
|---|---|
| `Clipy_Planck_LCDM_marginalized.yaml` | six-parameter LCDM |
| `Clipy_Planck_omegak_marginalized.yaml` | LCDM + `omk` |
| `Clipy_Planck_nrun_nrunrun_marginalized.yaml` | LCDM + `nrun` + `nrunrun` |
| `Clipy_Planck_nrun_r_marginalized.yaml` | LCDM + `nrun` + `r` |
| `run_bobe.py` | runs BOBE from any model YAML |
| `run_all_seeds.sh` | runs its selected YAMLs at five BOBE seeds |
| `run_rotation_comparison.py` | compares four kernel-rotation methods for any extended model |
| `summarize_rotation_comparison.py` | tabulates and plots a rotation comparison |
| `plot.ipynb` | compares a saved slow posterior with its Planck chain |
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

`ClipyPlanckMarginalized` defaults to the tuned `bounded_laplace_is`
configuration, so the YAMLs omit a duplicate integrator block. An explicit
`integrator` mapping replaces that class default rather than merging with it;
include any tuned options you want to retain when overriding it.

At each cosmology, bounded L-BFGS-B starts from the physical nuisance reference
in the Planck preset. The optimizer coordinates are scaled from the local
diagonal Hessian at that point. The Hessian at the fitted mode defines the
truncated Gaussian proposal, and residual importance sampling corrects the
Laplace approximation. There is no chain covariance or stored preconditioner.
An explicit integrator override can set `coordinate_scale: false` to disable
automatic coordinate scaling.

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
released Planck chain. The `ref.scale`
values are half the corresponding marginal standard deviations, giving tighter
initialization distributions while preserving their centers. Thus an extended
model uses its own reference distribution, including for the six shared LCDM
parameters.

The sampled cosmological priors are uniform intervals centered on reference
chain means with a half-width of ten marginal standard deviations. To keep
the common LCDM prior identical for model comparison, all eight YAMLs use the
LCDM reference chain's mean and standard deviation for their shared
parameters. Each extended parameter uses its own model's reference chain.
The YAML statistics use the complete reference chains; the plotting notebook
discards the first 30 percent of each chain. Intervals
are clipped to the corresponding PLA hard bounds where necessary, so they
are narrower than the original PLA priors:

| Parameter | Prior |
|---|---|
| `ombh2` | `[0.02087179, 0.02384771]` |
| `omch2` | `[0.10653889, 0.13386158]` |
| `theta_MC_100` | `[1.03780816, 1.04399899]` |
| `tau` | `[0.01, 0.13319369]` |
| `ns` | `[0.92117631, 1.00853858]` |
| `logA` | `[2.88560764, 3.20386280]` |

The extended-parameter bounds are specified in each YAML. The physical or PLA
lower bound are still kept e.g.`r` at zero.


These reference distributions affect initialization only; they are not added
to the posterior. Their numbers are stored in the YAML, so reference-chain
files are not required to evaluate a likelihood. BOBE uses them for the
Cobaya-drawn initial points requested by `--n-cobaya-init`.

The `nrun_r` model follows the PLA `base_nrun_r` tensor convention: both
primordial pivots are 0.05 Mpc^-1, `r` is non-negative, and CAMB's default
`nt=None` applies inflation consistency to the tensor tilt and running. Its
`r` prior is clipped at zero and extends to ten reference standard deviations
above the mean. The chosen joint bounds retain all weighted samples in the
released `base_nrun_r` TTTEEE+lowT+lowE chain.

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
```

Cobaya uses the YAML's `sampler` and `output` blocks.

## Run with BOBE

Pass the same YAML to the one runner:

```bash
python run_bobe.py Clipy_Planck_LCDM_marginalized.yaml
```

By default the GetDist result root is `results/<YAML stem>`. The runner accepts
`--output-dir`, `--name`, `--resume`, `--seed`, `--n-cobaya-init`,
`--n-sobol-init`, `--min-evals`, and `--max-evals`. BOBE does not use the YAML's
Cobaya `sampler` or `output` blocks.

To run the models selected in the script at seeds 11, 23, 42, 71, and 101,
activate the `cosmo` environment and run:

```bash
bash run_all_seeds.sh --dry-run
bash run_all_seeds.sh
```

The runs execute serially. Each has a separate result root under
`results/all_seed_runs/<model>/` and a separate log under
`results/all_seed_runs/logs/`. Existing results are never overwritten by
default; use `--resume` to continue checkpoints. The script passes each seed
to BOBE but leaves the likelihood's fixed fast-integrator seeds unchanged, and uses
the regular `run_bobe.py` settings, including its SVM classifier.

## Kernel-rotation comparison

`run_rotation_comparison.py` runs any extended-model YAML at ten BOBE seeds with
four GP kernel treatments:

| Method | Kernel |
|---|---|
| `no_rotation` | plain kernel |
| `static_lcdm` | fixed rotation from the LCDM posterior covariance |
| `adaptive_no_initial` | identity start, rotation updated from the BOBE posterior |
| `adaptive_lcdm` | LCDM covariance start, then updated |

The base parameters are the sampled parameters of
`Clipy_Planck_LCDM_marginalized.yaml`; every other sampled parameter of the
extended YAML is treated as an extension, so a new model only needs a YAML in
the usual style. The two LCDM-initialized methods need a finished LCDM BOBE run
for the covariance (default `--lcdm-root results/Clipy_Planck_LCDM_marginalized`):

```bash
python run_bobe.py Clipy_Planck_LCDM_marginalized.yaml
python run_rotation_comparison.py Clipy_Planck_nrun_nrunrun_marginalized.yaml --dry-run
python run_rotation_comparison.py Clipy_Planck_nrun_nrunrun_marginalized.yaml
```

Results go to `results/<model>_rotation_comparison/<method>/seed_<N>/`, where
`<model>` is the YAML stem without `Clipy_Planck_` and `_marginalized`.
`--clf-type ellipsoid` or `nn` selects BOBE's classifier and writes to
`results/<model>_rotation_comparison_<clf>/` instead. Each run is a separate
subprocess; existing runs are never overwritten, and `--resume` continues
unconverged or interrupted ones (raising `--max-evals` is allowed on resume).
Other options: `--seeds`, `--methods`, `--max-evals` (default 750),
`--lcdm-yaml`, `--output-dir` and the `--rotation-*` controls.

Summarize a comparison and plot the objective evaluations of converged runs:

```bash
python summarize_rotation_comparison.py nrun_nrunrun --eval-plot
python summarize_rotation_comparison.py nrun_nrunrun --eval-plot --all-seeds
```

This writes `comparison.csv` for every run and
`<model>_kernel_rotation_objective_evaluations.pdf`, then prints a table of the
mean, median, minimum and maximum evaluations per method. The plot and table use
the first five seeds unless `--all-seeds` is given; runs that did not converge
are listed rather than plotted. Pass `--clf-type` to summarize a non-SVM study.

## Plot cosmological posteriors

Open `plot.ipynb` from this directory or the package repository root and set
`MODEL` to `lcdm`, `omegak`,`nrun_nrunrun`, or `nrun_r`. 
The notebook reads `results/<YAML stem>`, loads the corresponding
released chain with 30 percent burn-in, verifies that every requested
cosmological parameter exists, and plots those parameters only. It writes
`<result>_vs_reference.pdf` beside the BOBE chain.

Before loading the selected chains, the notebook prints a per-model summary
table with mean and median runtime, objective-evaluation count, logZ, and logZ
uncertainty. It uses only `*_seed_*_summary.json` files in each model's
`results/all_seed_runs/<model>/` directory, omitting models with no seed
summaries; the table shows the number of summaries in each row.

If BOBE was run with a custom output directory or name, update `BOBE_ROOT` or
the relevant `MODELS` entry in the notebook.

## Recover nuisance parameters

Run recovery from the same YAML used for BOBE:

```bash
python resample_fast.py Clipy_Planck_LCDM_marginalized.yaml [bobe_root]
```

The default input is `results/<YAML stem>`. Recovery systematically resamples
256 slow points, rebuilds the Cobaya model with `ClipyPlanckMarginalized`'s
tuned `bounded_laplace_is` settings (with 512 draws per slow point and
independent random streams), evaluates one fast conditional per unique slow
point, and systematically resamples the weighted joint candidates down to
`--n-slow` unweighted slow+nuisance draws in the output GetDist chain. The
plotting notebook compares both the cosmological parameters and the recovered
nuisance/joint parameters against the Planck reference chains.

Pass the BOBE chain root as the second positional argument (or via
`--bobe-root`) and use `--output-root` for custom output locations, and
`--n-slow` and `--n-fast` to control the recovery size.

## Python info dictionaries

`ClipyPlanckMarginalized` can also be used in a Python Cobaya info dictionary.
The settings have the same structure as the YAML likelihood blocks. Python
callers may supply either the serializable integrator mapping or an already
constructed `FastIntegrator` instance.
