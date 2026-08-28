# Example 04: full SPT-3G D1 T&E + MUSE

This directory contains two fast/slow examples using the SPT-3G D1 data
combination called `D1` in arXiv:2506.20707v2:

| `MARG_MODEL` | slow space | fast space |
|---|---:|---:|
| `lcdm` | 6 LCDM parameters | 43 primary T&E nuisance parameters |
| `nnu_yhe` | LCDM + Neff + YHe (8 parameters) | the same 43 nuisance parameters |

Both examples combine:

- the full multifrequency primary TT/TE/EE likelihood exposed by
  `spt_candl_data.SPT3G_D1_TnE_multifreq`; and
- only the `ϕϕ` component of the SPT-3G two-year MUSE likelihood.

MUSE's own systematics are already analytically marginalized by the released
likelihood. Its contribution depends only on the slow cosmology. The explicit
fast conditional is therefore exactly the 43-dimensional candl nuisance
space. candl supplies the nuisance Gaussian priors and the
`tau = 0.051 +/- 0.006` prior; no second tau prior is added.

## Theory and parameterization

CLASS computes lensed TT/TE/EE spectra for candl and the raw lensing-potential
`C_L^phiphi` spectrum for MUSE. The accuracy settings and massive-neutrino
convention follow the released SPT chain YAML files. Both examples sample
`100 theta_s`, as those chains do. In the extended model the public `Neff`
coordinate is translated to CLASS with `N_ur = Neff - 1`, matching the
reference-chain definition, and `YHe` is passed directly.

The finite BOBE boxes are capped at 12 one-dimensional posterior standard
deviations, measured from the corresponding SPT-lite reference chain after the
configured 30% burn-in. This avoids asking BOBE to explore the deliberately
broad Cobaya top-hat priors in the release. The YHe and Neff bounds are already
narrower than this cap and retain the released priors exactly:
`0.1 < YHe < 0.5` and `2 < Neff < 6`.

## Requirements

Install this package with BOBE plus the SPT-specific dependencies:

```bash
pip install -e '.[bobe,spt]'
```

The `spt` extra uses candl, `spt-candl-data`, CLASS, GetDist, and the official
NASA LAMBDA MUSE archive. To install MUSE separately:

```bash
pip install 'muse3glike @ https://lambda.gsfc.nasa.gov/data/suborbital/SPT/muse_3g_like_march_2025.zip#subdirectory=muse_3g_like_march_2025'
```

The old CosmoPower files are no longer used: the extended model and MUSE need
spectra outside those LCDM-only TT/TE/EE emulators.

## Reference chains

The downloaded released chains are expected at:

```text
chains/LCDM/S1920lite_MPP_No_OLE/CLASS.*.txt
chains/Neff_Yp/S1920lite_MPP_No_OLE/CLASS.*.txt
```

They use SPT-lite + MUSE, whereas the examples use full multifrequency SPT +
MUSE. Plotting projects both results onto the configured cosmological slow
space. It intentionally does not compare the full nuisance posterior because
the lite chains contain only their two calibration parameters.

An existing full-primary LCDM NUTS sample is used only as a numerical
preconditioner for the 43-dimensional nuisance optimizer. It is not plotted as
a scientific reference. If it is absent, the integrator falls back to local
Hessian scaling.

## Validate

Run the cheaper theory/likelihood/derivative checks for each model first:

```bash
MARG_MODEL=lcdm python validate.py --skip-integral
MARG_MODEL=nnu_yhe python validate.py --skip-integral
```

Omit `--skip-integral` to include the configured 43D Laplace-IS calculation.
Add `--nautilus` for a much more expensive independent nested-sampling check.
The validation reports the standalone MUSE log likelihood, CLASS-derived H0
and YHe, scalar/batch agreement, candl fast derivatives, and reference-chain
availability.

Profile a reference slow point separately from any BOBE checkpoint with:

```bash
MARG_MODEL=lcdm python benchmark_speed.py
MARG_MODEL=nnu_yhe python benchmark_speed.py
```

The first integral includes JAX compilation and the second reports steady-state
optimizer, box-probability, residual-correction, and estimated total timings.
Use `--residual-draws 512` to measure the optional speed/Monte-Carlo-error
tradeoff without changing the configured run or its name. Production remains at
2,048 residual draws by default.

## Run BOBE

```bash
MARG_MODEL=lcdm python run_marg.py
MARG_MODEL=nnu_yhe python run_marg.py
```

As in the clipy example, `lcdm` is the default, so plain `python run_marg.py`
runs LCDM. `neff_yhe` remains accepted as an alias for `nnu_yhe`.

Select the fast integrator with `MARG_INTEGRATOR`. The default is the
boundary-aware residual importance sampler:

```bash
MARG_INTEGRATOR=bounded_laplace_is python run_marg.py
MARG_INTEGRATOR=bounded_laplace python run_marg.py
MARG_INTEGRATOR=laplace_is python run_marg.py
```

Each model/integrator pair gets a distinct name in the shared `results/`
directory. Every evaluation is recorded in
`<name>_integrator_diagnostics.jsonl`, and the slow triangle is overlaid with
the selected SPT-lite + MUSE reference. New diagnostic records include separate
`model_freeze_seconds` and `fast_integration_seconds` fields.

BOBE can also be seeded with bounded draws from a weighted Gaussian fit to the
selected reference chain, using the same interface as the clipy run:

```bash
MARG_MODEL=nnu_yhe python run_marg.py \
  --reference-init-points 8 --reference-init-seed 42
```

The default `MARG_LOGZ_OFFSET=auto` normalizes the internal candl Gaussian
fast priors, uniform fast priors, and the candl tau prior. Set
`MARG_LOGZ_OFFSET=raw` for the unnormalized fast integral, or provide a numeric
constant explicitly. A CLASS call at release accuracy is substantially slower
than the old LCDM emulator call, so these are production-scale runs.

## Recover primary-SPT nuisance parameters

After a BOBE run, reconstruct weighted full-space samples with:

```bash
MARG_MODEL=lcdm python resample_fast.py
MARG_MODEL=nnu_yhe python resample_fast.py
```

The recovered fast and joint plots contain the full-SPT result alone. A
separate slow plot compares it with the appropriate lite reference chain.
