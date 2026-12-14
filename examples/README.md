# Cosmology Examples

Cobaya models with fast nuisance parameters marginalised inside the
likelihood components at each slow point, leaving only the slow cosmological parameters in the marginal likelihood.

The scripts produce the results in our associated paper [arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX).

To simply use the likelihoods in your own pipeline, you will need to install cobaya and the required likelihood packages.
Refer to [Cobaya](https://cobaya.readthedocs.io/) and the individual likelihood repositories listed under [References](#references). For running the examples, you need to install the required theory codes and BOBE in addition to the likelihood packages.

> **Note:** When using the external CMB likelihoods (`clipy` / `candl`), `jax > 0.10` may run into compatibility issues; `marg_fast_slow` itself has no such JAX version restriction.

## Scripts

* [`run_bobe.py`](run_bobe.py) — run BOBE from any marginalized Cobaya YAML.
* [`run_rotation.py`](run_rotation.py) — run a BOBE kernel-rotation experiment for an extended model.
* [`resample_fast.py`](resample_fast.py) — recover conditional fast nuisance parameters from a slow-only BOBE chain.

```bash

# Run with BOBE (outputs default to <yaml-dir>/results/)
python examples/run_bobe.py examples/CMB_Planck/Clipy_Planck_LCDM_marginalized.yaml
python examples/run_bobe.py examples/CMB_SPA_DESI/SPT_D1_TnE_MUSE_PACT_BAODR2_marginalized.yaml --clf svm

# Run a kernel-rotation experiment (requires a baseline LCDM run)
python examples/run_rotation.py \
  examples/CMB_Planck/Clipy_Planck_nrun_nrunrun_marginalized.yaml \
  --lcdm-yaml Clipy_Planck_LCDM_marginalized.yaml

# Recover conditional nuisance parameters
python examples/resample_fast.py examples/CMB_Planck/Clipy_Planck_LCDM_marginalized.yaml
```

## `CMB_Planck/` — Planck 2018 TTTEEE + lowT + lowE

* **Models**: LCDM (`Clipy_Planck_LCDM_marginalized.yaml`), $+\Omega_k$ (`Clipy_Planck_omegak_marginalized.yaml`), $+n_\mathrm{run}+n_\mathrm{run,run}$ (`Clipy_Planck_nrun_nrunrun_marginalized.yaml`), $+n_\mathrm{run}+r$ (`Clipy_Planck_nrun_r_marginalized.yaml`), plus [`plot.ipynb`](CMB_Planck/plot.ipynb).
* **Theory**: `camb` (CAMB).
* **Likelihood**: `marg_fast_slow.cobaya_likelihoods.ClipyPlanckMarginalized` (`preset: planck_2018_plik_ttteee_lowl_lowe`) — Planck 2018 high-$\ell$ Plik TTTEEE, Commander low-$\ell$ TT, and SimAll low-$\ell$ EE via `clipy`, marginalising all 21 foreground and calibration nuisance parameters with `bounded_laplace_is`.

## `CMB_SPA_DESI/` — CMB-SPA + DESI DR2

* **Models**: LCDM (`SPT_D1_TnE_MUSE_PACT_BAODR2_marginalized.yaml`) and $w_0 w_a$CDM (`SPT_D1_TnE_MUSE_PACT_BAODR2_w0wa_marginalized.yaml`), plus [`plot.ipynb`](CMB_SPA_DESI/plot.ipynb).
* **Theory**: `classy` (CLASS).
* **Likelihoods**:
  1. **SPT-3G D1 T&E multifrequency** — `marg_fast_slow.cobaya_likelihoods.CandlSPTMarginalized` (`spt_candl_data.SPT3G_D1_TnE_multifreq`, `preset: spt3g_d1_tne`), marginalising all 43 nuisance parameters via `candl` with `bounded_laplace_is`.
  2. **SPT-3G 2-year MUSE lensing ($\phi\phi$)** — `muse3glike.cobaya.spt3g_2yr_delensed_ee_optimal_pp_muse`.
  3. **Joint ACT DR6 + Planck primary CMB** — `marg_fast_slow.cobaya_likelihoods.ACTPlanckJointMarginalized`, combining ACT DR6 CMB-only TT/TE/EE (`act_dr6_cmbonly`), cut Planck 2018 Plik-lite TT/TE/EE, and Planck 2018 low-$\ell$ TT, marginalising (`A_act`, `P_act`) with 2D quadrature (`GridIntegrator`).
  4. **ACT DR6 + Planck PR4 CMB lensing** — `act_dr6_lenslike.ACTDR6LensLike` (`variant: actplanck_baseline`).
  5. **DESI DR2 BAO** — `bao.desi_dr2` (in Cobaya).

## References

* **BOBE**: Cohen, Hamann & Malhotra (2026), [arXiv:2601.11150](https://arxiv.org/abs/2601.11150); code: [github.com/BOBE-Sampler/BOBE](https://github.com/BOBE-Sampler/BOBE).
* **Planck 2018 primary CMB**: Planck Collaboration V (2020), [arXiv:1907.12875](https://arxiv.org/abs/1907.12875); `clipy`: [github.com/benabed/clipy](https://github.com/benabed/clipy); reference chains: [Planck Legacy Archive](https://wiki.cosmos.esa.int/planck-legacy-archive/index.php/Cosmological_Parameters).
* **SPT-3G D1 T&E**: Camphuis et al. (2026), [arXiv:2506.20707](https://arxiv.org/abs/2506.20707); data: [github.com/SouthPoleTelescope/spt_candl_data](https://github.com/SouthPoleTelescope/spt_candl_data); reference chains: [NASA LAMBDA SPT-3G D1](https://lambda.gsfc.nasa.gov/product/spt/spt3g_d1_bandp_liklyhood_get.html).
* **`candl`**: Balkenhol et al. (2024), [arXiv:2401.13433](https://arxiv.org/abs/2401.13433); code: [github.com/Lbalkenhol/candl](https://github.com/Lbalkenhol/candl).
* **SPT-3G MUSE lensing**: Ge et al. (2025), [arXiv:2411.06000](https://arxiv.org/abs/2411.06000); `muse3glike`: [NASA LAMBDA SPT-3G v2 likelihoods](https://lambda.gsfc.nasa.gov/product/spt/spt_prod_v2_likelihood_ov.cfm).
* **ACT DR6 primary CMB**: Louis et al. (2025), [arXiv:2503.14452](https://arxiv.org/abs/2503.14452); `act_dr6_cmbonly`: [github.com/ACTCollaboration/DR6-ACT-lite](https://github.com/ACTCollaboration/DR6-ACT-lite).
* **ACT DR6 + Planck PR4 lensing**: Qu et al. (2024), [arXiv:2304.05202](https://arxiv.org/abs/2304.05202); Madhavacheril et al. (2024), [arXiv:2304.05203](https://arxiv.org/abs/2304.05203); Carron, Mirmelstein & Lewis (2022), [arXiv:2206.07773](https://arxiv.org/abs/2206.07773); `act_dr6_lenslike`: [github.com/ACTCollaboration/act_dr6_lenslike](https://github.com/ACTCollaboration/act_dr6_lenslike).
* **DESI DR2 BAO**: DESI Collaboration (2025), [arXiv:2503.14738](https://arxiv.org/abs/2503.14738) (via Cobaya).
* **Theory & sampling**: Cobaya — Torrado & Lewis (2021), [arXiv:2005.05290](https://arxiv.org/abs/2005.05290) ([github.com/CobayaSampler/cobaya](https://github.com/CobayaSampler/cobaya)); CAMB — Lewis, Challinor & Lasenby (2000), [astro-ph/9911177](https://arxiv.org/abs/astro-ph/9911177) ([github.com/cmbant/CAMB](https://github.com/cmbant/CAMB)); CLASS — Lesgourgues (2011), [arXiv:1104.2932](https://arxiv.org/abs/1104.2932), Blas, Lesgourgues & Tram (2011), [arXiv:1104.2933](https://arxiv.org/abs/1104.2933) ([github.com/lesgourg/class_public](https://github.com/lesgourg/class_public)).
