# Example 04: marginalised SPT-3G D1 T&E + MUSE

This example defines the SPT analysis as a native Cobaya model. Cobaya samples
only the cosmological parameters, while `CandlSPTMarginalized` integrates the
43 nuisance parameters of the SPT-3G D1 multifrequency TT/TE/EE likelihood at
each cosmological point. The SPT-3G two-year MUSE lensing likelihood is a
second, ordinary Cobaya likelihood in the same model.

The same YAML file can be evaluated by Cobaya or supplied to BOBE. It contains
the theory calculation, cosmological parameters and priors, both likelihood
blocks, and the fast-integrator settings.

## Files

| File | Purpose |
|---|---|
| [`SPT_D1_TnE_MUSE_marginalized.yaml`](SPT_D1_TnE_MUSE_marginalized.yaml) | Six-parameter LCDM model |
| [`SPT_D1_TnE_MUSE_BAODR2_marginalized.yaml`](SPT_D1_TnE_MUSE_BAODR2_marginalized.yaml) | Six-parameter LCDM model with DESI DR2 BAO |
| [`SPT_D1_TnE_MUSE_nnu_yhe_marginalized.yaml`](SPT_D1_TnE_MUSE_nnu_yhe_marginalized.yaml) | Eight-parameter LCDM + `Neff` + `YHe` model |
| [`SPT_D1_TnE_MUSE_BAODR2_me_omk_marginalized.yaml`](SPT_D1_TnE_MUSE_BAODR2_me_omk_marginalized.yaml) | Eight-parameter LCDM + `varying_me` + `Omega_k` model with DESI DR2 BAO |
| [`run_bobe.py`](run_bobe.py) | Runs BOBE from any of the Cobaya YAMLs |
| [`plot.ipynb`](plot.ipynb) | Compares a saved BOBE posterior with the corresponding released reference chain |

## Likelihood structure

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

`Muse3GLikelihood` wraps the released `muse3glike` likelihood and returns a
Python scalar compatible with Cobaya. The YAMLs select only its `ϕϕ`
component. Because MUSE has no parameter in the 43-dimensional candl nuisance
space, its log likelihood is evaluated as a separate Cobaya term and added to
the marginalised primary-SPT result.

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

The integrator is configured entirely inside the marginalized likelihood
block:

```yaml
    batch_size: 512
    integrator:
      method: bounded_laplace_is
      options:
        n_residual_draws: 2048
        box_probability_draws: 131072
        seed: 42
        residual_seed: 42
        use_common_randoms: true
        maxiter: 2000
        maxcor: 43
        hessian_floor: 1.0e-4
        hessian_relative_floor: 1.0e-4
        ftol: 1.0e-9
        gtol: 1.0e-8
```

At each cosmological point, bounded L-BFGS-B starts at the preset fast
reference point and finds the conditional nuisance mode. By default,
`coordinate_scale: true` rescales the optimizer coordinates using the local
diagonal Hessian at that reference point. There is no stored preconditioner
matrix; `maxcor` is the L-BFGS memory size. Set `coordinate_scale: false` in
the integrator options to disable the automatic scaling.

The Hessian at the fitted mode defines a Gaussian Laplace proposal, truncated
to the nuisance bounds. `bounded_laplace_is` then applies an importance-sampling
residual correction. The fixed seeds and common random numbers make repeated
evaluations at the same cosmological point deterministic. Each likelihood
evaluation starts from the configured fast reference rather than reusing an
optimizer state from a preceding cosmological point.

The integrator method and its `options` are read by the serializable
integrator factory. Other registered methods can be selected in the same
block, although the supplied settings are tuned for `bounded_laplace_is`.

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

The `spt` extra installs candl, the SPT candl data package, CLASS, and the
released MUSE likelihood. The plotting notebook additionally requires
GetDist and Matplotlib:

```bash
pip install getdist matplotlib
```

## Run with Cobaya

From this directory, either model can be run directly:

```bash
cobaya-run SPT_D1_TnE_MUSE_marginalized.yaml
cobaya-run SPT_D1_TnE_MUSE_BAODR2_marginalized.yaml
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
Set `MODEL` to `"lcdm"`, `"lcdm_bao"`, `"nnu_yhe"`, or `"me_omk"`. The notebook loads the BOBE chain from
`results/<YAML stem>` and compares it with the matching released MCMC chain,
discarding 30% of the latter as burn-in. It saves the triangle plot beside the
BOBE result as `<run name>_vs_reference.pdf`.

If BOBE was run with `--output-dir` or `--name`, update `BOBE_ROOT` or the
corresponding `MODELS[MODEL]["result"]` entry in the notebook before plotting.

## Python info dictionaries

The two likelihood classes can also be used in a Python Cobaya info
dictionary. Their settings have the same structure as the YAML blocks. A
constructed `FastIntegrator` instance may be supplied as `integrator` in
Python; YAML inputs use a method name and serializable options.
