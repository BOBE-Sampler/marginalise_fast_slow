# Example 01: LCDM Planck-lite

This example runs BOBE over LCDM plus a free `A_planck` calibration parameter,
then compares its cosmological posterior with an MCMC reference chain.

Required external packages for this example:

- BOBE
- Cobaya
- GetDist
- Matplotlib
- the Planck-lite likelihood and the local LCDM YAML used by the original run

The bundled `LCDM_lite.yaml` is used by default. The Planck likelihood data
must be available through the Cobaya packages path.

Set `MCMC_CHAIN_ROOT` in `config.py` to the GetDist root of the matching MCMC
chain to create the comparison plot. Leave it as `None` to run BOBE without
that plot. The burn-in fraction is configured by `MCMC_IGNORE_ROWS`.

Commands:

```bash
python run_full.py
```

Expected outputs are written under `examples/01_lcdm_lite/results/`.  The full
run writes the standard BOBE GetDist chain and a cosmology plot. The reference
chain is included in that plot when `MCMC_CHAIN_ROOT` is set.

Runtime depends on the Cobaya/Planck-lite setup and BOBE settings.  The
reference chain must use the same slow-parameter names as `config.py`.
