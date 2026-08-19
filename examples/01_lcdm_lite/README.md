# Example 01: LCDM Planck-lite

This example runs BOBE on the slow LCDM cosmology parameters while numerically
marginalising the fast `A_planck` calibration parameter at each evaluation.

Required external packages for this example:

- BOBE
- Cobaya
- GetDist
- Matplotlib
- the Planck-lite likelihood and the local LCDM YAML used by the original run

The bundled `LCDM_lite.yaml` is used by default. The Planck likelihood data
must be available through the Cobaya packages path.

Set `MCMC_CHAIN_ROOT` in `config.py` to the GetDist root of the matching MCMC
chain to include it in the comparison plot. Leave it as `None` for a BOBE-only
plot. The burn-in fraction is configured by `MCMC_IGNORE_ROWS`.

Commands:

```bash
python run_marg.py
```

Expected outputs are written under `examples/01_lcdm_lite/results/`. The run
writes the standard BOBE GetDist chain and a cosmology plot. The reference chain
is included in that plot when `MCMC_CHAIN_ROOT` is set.

Runtime depends on the Cobaya/Planck-lite setup and BOBE settings.  The
reference chain must use the same slow-parameter names as `config.py`.
