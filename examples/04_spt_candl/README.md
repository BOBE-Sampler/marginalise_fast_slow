# Example 04: marginalised SPT-3G D1 T&E + MUSE

This example defines the SPT analysis as a native Cobaya model. Cobaya samples
only the cosmological parameters, while `CandlSPTMarginalized` integrates the
43 nuisance parameters of the SPT-3G D1 multifrequency TT/TE/EE likelihood at
each cosmological point. The SPT-3G two-year MUSE lensing likelihood is a
second, ordinary Cobaya likelihood in the same model.

The same YAML file can be evaluated by Cobaya or supplied to BOBE. It contains
the theory calculation, cosmological parameters and priors, both likelihood
blocks; the marginalized likelihood supplies its fast-integrator default.

## Files

| File | Purpose |
|---|---|
| [`SPT_D1_TnE_MUSE_marginalized.yaml`](SPT_D1_TnE_MUSE_marginalized.yaml) | Six-parameter LCDM model |
| [`SPT_D1_TnE_MUSE_BAODR2_marginalized.yaml`](SPT_D1_TnE_MUSE_BAODR2_marginalized.yaml) | Six-parameter LCDM model with DESI DR2 BAO |
| [`SPT_D1_TnE_MUSE_PACT_BAODR2_marginalized.yaml`](SPT_D1_TnE_MUSE_PACT_BAODR2_marginalized.yaml) | LCDM CMB-SPA + DESI DR2 BAO, with the full multifrequency SPT likelihood |
| [`SPT_D1_TnE_MUSE_PACT_BAODR2_w0wa_marginalized.yaml`](SPT_D1_TnE_MUSE_PACT_BAODR2_w0wa_marginalized.yaml) | w0wa CMB-SPA + DESI DR2 BAO, with the full multifrequency SPT likelihood |
| [`SPT_D1_TnE_MUSE_nnu_yhe_marginalized.yaml`](SPT_D1_TnE_MUSE_nnu_yhe_marginalized.yaml) | Eight-parameter LCDM + `Neff` + `YHe` model |
| [`SPT_D1_TnE_MUSE_BAODR2_me_omk_marginalized.yaml`](SPT_D1_TnE_MUSE_BAODR2_me_omk_marginalized.yaml) | Eight-parameter LCDM + `varying_me` + `Omega_k` model with DESI DR2 BAO |
| [`run_bobe.py`](run_bobe.py) | Runs BOBE from any of the Cobaya YAMLs |
| [`run_rotation_comparison.py`](run_rotation_comparison.py) | Runs the four w0wa CMB-SPA + DESI kernel-rotation methods over matched seeds |
| [`summarize_rotation_comparison.py`](summarize_rotation_comparison.py) | Produces the comparison CSV and optional posterior/efficiency plots |
| [`plot.ipynb`](plot.ipynb) | Compares a saved BOBE posterior with the corresponding released reference chain |
| [`compare_act_planck_integrators.py`](compare_act_planck_integrators.py) | Compares joint ACT/Planck quadrature and Nautilus at one cosmology |

The CMB-SPA + DESI YAML adds Planck low-ell TT, cut Planck Plik-lite TT/TE/EE,
ACT DR6 CMB-only TT/TE/EE, and the joint ACT DR6 + Planck PR4 lensing
likelihood to the full SPT + MUSE + DESI model. It uses the corrected reference
combination's multipole cuts and ties Planck's `A_planck` calibration to
ACT's `A_act`, with one Gaussian calibration prior. MUSE is loaded directly through
the released `muse3glike.cobaya` adapter, while the SPT multifrequency nuisance
parameters remain inside `CandlSPTMarginalized`.

The LCDM and w0wa CMB-SPA YAMLs use Gaussian `ref` distributions centered at
the weighted means of their respective corrected reference chains, with widths
equal to half the weighted standard deviations after 30% burn-in. These `ref`
distributions initialize sampling. Both models use the same flat prior boxes
for their five shared LCDM parameters other than tau, centered on the LCDM
reference-chain means with a half-width of 7.5 LCDM standard deviations. Tau
keeps the reference Gaussian prior directly, with no hard box. The w0wa parameter
boxes retain the released hard bounds because their nominal ten-sigma ranges
would exceed those bounds. The current YAML does not impose a separate joint
`w0_fld + wa_fld <= 0` prior.

These additional YAMLs require `act_dr6_cmbonly`, `act_dr6_lenslike`, and their
dependencies in the Python environment. The `actplanck_baseline` lensing
variant already includes Planck PR4 lensing, so no separate Planck lensing
likelihood is needed. Their reference chains used the SPT-lite likelihood;
replacing that with the full nuisance-marginalised SPT likelihood is an
intentional difference.

## w0wa CMB-SPA + DESI rotation comparison

`run_rotation_comparison.py` compares four GP-kernel configurations using
`SPT_D1_TnE_MUSE_PACT_BAODR2_w0wa_marginalized.yaml`:

| Method | Initial rotation | Adaptive dimensions |
|---|---|---|
| `no_rotation` | None | None |
| `static_lcdm` | Six shared LCDM parameters | None |
| `adaptive_no_initial` | Identity | All eight sampled parameters |
| `adaptive_lcdm` | Six shared LCDM parameters | All eight sampled parameters |

The covariance loader and rotation configuration follow the Clipy example on
the `cov-rotation` branch, adapted to CLASS parameter names. The default source
is the weighted BOBE export
`results/SPT_D1_TnE_MUSE_PACT_BAODR2_marginalized.{txt,paramnames}`. Override it
with `--lcdm-root ROOT`. This input must already represent posterior samples;
the loader does not remove MCMC burn-in. It reorders columns by parameter name,
validates positive definiteness, and passes physical-unit covariance to BOBE.
Both LCDM-initialized methods use exactly the same six-dimensional covariance;
`w0_fld` and `wa_fld` start unrotated. No separate joint w0/wa prior is added.

Run these commands from this example directory, using the `cosmo` environment:

```bash
# Validate all 20 runs without writing outputs or evaluating likelihoods.
conda run --no-capture-output -n cosmo python run_rotation_comparison.py --dry-run

# Run five seeds (11, 23, 42, 71, 101), each with all four methods.
conda run --no-capture-output -n cosmo python run_rotation_comparison.py

# Resume interrupted runs and skip runs whose summaries record convergence.
conda run --no-capture-output -n cosmo python run_rotation_comparison.py --resume

# Build CSV and PDF comparisons from all runs recorded in the manifest.
conda run --no-capture-output -n cosmo python summarize_rotation_comparison.py --plots
```

All methods share 8 Cobaya-reference and 16 Sobol initial points, 50–500
evaluation limits, `logz_threshold=0.5`, and the existing SPT runner's GP,
classifier, acquisition and posterior-sampling settings. Adaptive defaults are
`update_step=2`, `max_updates=5`, and `kl_threshold=0.1`. BOBE also gates updates
on its acquisition threshold, minimum evaluations and posterior change; the
interval does not guarantee an update every two iterations. Set
`--rotation-acq-threshold` to override BOBE's dimension-dependent default.
The initial likelihood evaluations are still present with `adaptive_no_initial`.

Use `--methods`, `--seeds`, and the options shown by `--help` to select a subset
or change common settings. For an inexpensive plumbing check, use a separate
output directory and reduced sampling settings (this is not an inference run):

```bash
conda run --no-capture-output -n cosmo python run_rotation_comparison.py \
  --output-dir results/w0wa_rotation_smoke --seeds 11 \
  --n-cobaya-init 2 --n-sobol-init 2 --min-evals 4 --max-evals 5 \
  --batch-size 1 --num-hmc-warmup 16 --num-hmc-samples 64 \
  --mc-points-size 32 --num-chains 1
```

Each run executes sequentially in a fresh process of the launching Python
interpreter. The launcher is for local execution, not an MPI/Slurm array entry
point. Set `XLA_FLAGS` before launching if you want to limit JAX host devices.
One-chain runs default to one host device, as required by the current BOBE
NUTS implementation; an explicit incompatible device setting is rejected.
The installed BOBE always generates at least two Sobol points, so the launcher
requires `--n-sobol-init >= 2` to keep the requested counts explicit.
Results default to `results/w0wa_spa_bao_rotation_comparison/METHOD/seed_SEED/`:
each directory contains `config.json`, `model.yaml`, `run.log`, `status.json`,
separate integrator diagnostics, and BOBE's checkpoint, summary and chain files.
The model copy changes only output destinations, preserving the input YAML's
priors and likelihood settings. Diagnostics append on resume.

The manifest records selected runs. `config.json` includes the original YAML
hash, runner hash, covariance source hashes, effective sample count, covariance
matrix, parameter order and common settings. Existing runs are protected from
overwrite. Resume requires an identical configuration; use a different output
directory for changed settings. A failed attempt without a checkpoint can be
retried with `--resume`. Runs with checkpoints resume BOBE's saved state; they
may continue to their evaluation limit without converging. A failed run stops
the launch sequence, while the CSV still lists failed and pending runs.

`comparison.csv` is refreshed after execution, including on failure. It reports
convergence status, objective evaluations, BOBE runtime, last subprocess attempt
duration, logZ/error, and accepted kernel-rotation updates. With `--plots`, the
summary script produces `metrics.pdf` and per-seed full-posterior and w0–wa
overlays. Unconverged runs remain explicitly labeled; seeds are never pooled
into one posterior. This compares methods against each other, not against the
released SPT-lite reference chain.

## Likelihood structure

### Joint ACT/Planck calibration component

`ACTPlanckJointMarginalized` combines ACT DR6 CMB-only, cut Planck
Plik-lite, and Planck low-ell TT with the shared `A_act = A_planck`
calibration. Its private fast parameters are `A_act` and `P_act`. It defaults
to the generic `GridIntegrator` with deterministic 64-by-256 quadrature,
placing the `A_act` nodes at quantiles of the Gaussian calibration prior.
The integrator can be
overridden through its `integrator` option. The current CMB-SPA YAMLs still
use this joint component; the former separate native likelihood blocks are
commented out in those YAMLs.

### Primary SPT likelihood

The `CandlSPTMarginalized` block loads
`spt_candl_data.SPT3G_D1_TnE_multifreq`. It requests the required CMB spectra
from Cobaya's CLASS provider and uses candl's JAX likelihood, gradients, and
Hessian to construct the conditional density in the 43 nuisance parameters.
Those nuisance parameters are private to the likelihood and therefore do not
appear in the top-level Cobaya `params` block.

The packaged `spt3g_d1_tne` fast-parameter preset supplies, in candl's required
order, the name, integration bounds, and optimization reference point for each
nuisance parameter:

```yaml
likelihood:
  marg_fast_slow.cobaya_likelihoods.CandlSPTMarginalized:
    data_set_file: spt_candl_data.SPT3G_D1_TnE_multifreq
    fast_parameter_preset: spt3g_d1_tne
```

Values can be changed without redefining the full preset by adding partial
overrides under `fast_parameters`:

```yaml
    fast_parameters:
      TT_tSZ_Amp:
        reference: 1.0
        min: 0.0
        max: 50.0
```

With `fast_parameter_preset: null`, `fast_parameters` must give a reference
and finite bounds for every nuisance parameter required by the selected candl
data set.

The candl `tau` prior is removed from the inner likelihood with
`external_prior_parameters: [tau]`. Cobaya applies the normalized Gaussian
`tau` prior from the top-level parameter block once, as part of the slow
posterior.

With `normalization: normalized`, the returned marginal likelihood includes
the normalization constants for the candl Gaussian nuisance priors and for
the bounded uniform nuisance priors. `normalization: raw` leaves those
constants out. `logz_offset` can add an explicit constant to either result.

### MUSE lensing likelihood

The YAMLs load `muse3glike.cobaya.spt3g_2yr_delensed_ee_optimal_pp_muse`
directly and select only its `ϕϕ` component, as in the reference analysis.
MUSE has no parameter in the 43-dimensional candl nuisance space. Cobaya
evaluates it as a separate likelihood term alongside marginalised SPT.

### Theory and sampled parameters

CLASS supplies lensed TT/TE/EE spectra to candl and the lensing-potential
spectrum to MUSE. Both YAMLs sample `omegabh2`, `omegach2`, `theta_s_100`,
`logA`, `ns`, and `tau`; `As` is derived from `logA`.

The `nnu_yhe` YAML also samples `YHe` and `Neff`. It keeps one massive neutrino
with mass 0.06 eV and maps the sampled total effective species coordinate to
CLASS using `N_ur = Neff - 1`.

The `me_omk` YAML instead samples `varying_me` and `Omega_k`, enables CLASS's
instantaneous varying-fundamental-constants treatment with transition redshift
50, and adds the Cobaya `bao.desi_dr2` likelihood. Its reference is the released
SPT-lite + MUSE + DESI DR2 chain.

## Fast integration

`CandlSPTMarginalized` defaults to the tuned `bounded_laplace_is`
configuration, so the YAMLs omit a duplicate integrator block. An explicit
`integrator` mapping replaces that class default rather than merging with it;
include any tuned options you want to retain when overriding it.

At each cosmological point, bounded L-BFGS-B starts at the preset fast
reference point and finds the conditional nuisance mode. By default,
`coordinate_scale: true` rescales the optimizer coordinates using the local
diagonal Hessian at that reference point. There is no stored preconditioner
matrix; `maxcor` is the L-BFGS memory size. An explicit integrator override
can set `coordinate_scale: false` to disable the automatic scaling.

The Hessian at the fitted mode defines a Gaussian Laplace proposal, truncated
to the nuisance bounds. `bounded_laplace_is` then applies an importance-sampling
residual correction. The fixed seeds and common random numbers make repeated
evaluations at the same cosmological point deterministic. Each likelihood
evaluation starts from the configured fast reference rather than reusing an
optimizer state from a preceding cosmological point.

An explicit integrator override is read by the serializable integrator
factory, which also supports other registered methods.

## Integrator diagnostics

Diagnostic recording is disabled by default. It can be enabled in the
`CandlSPTMarginalized` block:

```yaml
likelihood:
  marg_fast_slow.cobaya_likelihoods.CandlSPTMarginalized:
    diagnostics:
      path: results/spt_integrator_diagnostics.jsonl
      overwrite: true
```

Each JSON line records the sampled slow point, marginal result, scalar
integrator diagnostics, fitted fast mode when available, and three timing
fields. `slow_point_evaluation_seconds` measures the complete marginalized
likelihood call, `fast_integration_seconds` isolates the fast-space integral,
and `fast_problem_setup_seconds` covers cached-theory retrieval and conditional
problem construction. CLASS runs earlier in Cobaya's component pipeline and is
timed separately by the YAML's top-level `timing: true` setting.

Set `overwrite: false` to append instead. A bare path is accepted as shorthand,
and `diagnostics: false` disables recording.

The supplied LCDM YAML enables recording at
`results/SPT_D1_TnE_MUSE_marginalized_integrator_diagnostics.jsonl`.

## Slow reference distributions

Each sampled cosmological parameter has a Gaussian Cobaya `ref` distribution.
Its `loc` is the weighted marginal mean after discarding the first 30% of the
corresponding released chain. Its `scale` is half the marginal standard
deviation, narrowing initialization while keeping the same center:

- LCDM: `chains/LCDM/S1920lite_MPP_No_OLE/CLASS.*.txt`
- LCDM + DESI DR2: `chains/LCDM/S1920lite_MPP_BAODR2_No_OLE/CLASS.*.txt`
- LCDM + `Neff` + `YHe`:
  `chains/Neff_Yp/S1920lite_MPP_No_OLE/CLASS.*.txt`
- LCDM + `varying_me` + `Omega_k` + DESI DR2:
  `chains/Me_Omk/S1920lite_MPP_BAODR2_No_OLE/CLASS.*.txt`

These `ref` entries control initialization only. They are independent
one-dimensional distributions, not scientific priors and not a correlated
fit to the joint posterior. The scientific priors remain under each
parameter's `prior` entry. Their numerical values are stored directly in the
YAMLs, so the reference chains are not needed to evaluate either model.

Cobaya uses these distributions when finding or drawing an initial point.
BOBE uses them for the `n_cobaya_init` initial design points requested by
`run_bobe.py`.

## Installation

From the package repository root, install the dependencies needed by the
Cobaya model:

```bash
pip install -e '.[cobaya,spt]'
```

To run BOBE as well:

```bash
pip install -e '.[bobe,cobaya,spt]'
```

The `spt` extra installs candl, the SPT candl data package, and CLASS.
The MUSE likelihood used by these examples is installed separately from its
release archive:

```bash
pip install 'muse3glike @ https://lambda.gsfc.nasa.gov/data/suborbital/SPT/muse_3g_like_march_2025.zip#subdirectory=muse_3g_like_march_2025'
```

The plotting notebook additionally requires GetDist and Matplotlib:

```bash
pip install getdist matplotlib
```

## Run with Cobaya

From this directory, either model can be run directly:

```bash
cobaya-run SPT_D1_TnE_MUSE_marginalized.yaml
cobaya-run SPT_D1_TnE_MUSE_BAODR2_marginalized.yaml
cobaya-run SPT_D1_TnE_MUSE_PACT_BAODR2_marginalized.yaml
cobaya-run SPT_D1_TnE_MUSE_PACT_BAODR2_w0wa_marginalized.yaml
cobaya-run SPT_D1_TnE_MUSE_nnu_yhe_marginalized.yaml
cobaya-run SPT_D1_TnE_MUSE_BAODR2_me_omk_marginalized.yaml
```

For these runs, Cobaya reads the `sampler` block and writes to the path in the
YAML `output` field.

## Run with BOBE

Pass either YAML to the single runner:

```bash
python run_bobe.py SPT_D1_TnE_MUSE_marginalized.yaml
python run_bobe.py SPT_D1_TnE_MUSE_BAODR2_marginalized.yaml
python run_bobe.py SPT_D1_TnE_MUSE_PACT_BAODR2_marginalized.yaml
python run_bobe.py SPT_D1_TnE_MUSE_PACT_BAODR2_w0wa_marginalized.yaml
python run_bobe.py SPT_D1_TnE_MUSE_nnu_yhe_marginalized.yaml
python run_bobe.py SPT_D1_TnE_MUSE_BAODR2_me_omk_marginalized.yaml
```

`run_bobe.py` passes the YAML path to `BOBE(loglikelihood=...)`. The sampled
parameters, priors, reference distributions, CLASS configuration, and
likelihoods all come from that YAML; the Python script contains the BOBE
optimization and posterior-sampling settings.

By default, results are written under `results/`, and the run name is the YAML
filename without its extension. For example, the LCDM run uses
`results/SPT_D1_TnE_MUSE_marginalized`. The available runner controls are:

```text
--output-dir PATH
--name NAME
--resume
--seed INTEGER
--n-cobaya-init INTEGER
--n-sobol-init INTEGER
--min-evals INTEGER
--max-evals INTEGER
```

Use `python run_bobe.py --help` for defaults. BOBE does not use the YAML
`sampler` or `output` blocks.

## Plot the result

Open `plot.ipynb` from either this directory or the package repository root.
Set `MODEL` to `"lcdm"`, `"lcdm_bao"`, `"lcdm_spa_bao"`, `"w0wa_spa_bao"`,
`"nnu_yhe"`, or `"me_omk_bao"`. The notebook loads the BOBE chain from `results/<YAML stem>`
and compares it with the matching released MCMC chain, discarding 30% of the
latter as burn-in. Every comparison plots cosmological parameters only,
including `lcdm_spa_bao`, regardless of which nuisance parameters the chains
contain. It saves the triangle plot beside the BOBE
result as `<run name>_vs_reference.pdf`.

If BOBE was run with `--output-dir` or `--name`, update `BOBE_ROOT` or the
corresponding `MODELS[MODEL]["result"]` entry in the notebook before plotting.

## Python info dictionaries

The two likelihood classes can also be used in a Python Cobaya info
dictionary. Their settings have the same structure as the YAML blocks. A
constructed `FastIntegrator` instance may be supplied as `integrator` in
Python; YAML inputs use a method name and serializable options.
