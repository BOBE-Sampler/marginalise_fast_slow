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

## w0wa Planck-lite + DESI DR2 rotation comparison

The new rotation test uses `w0wa_lite_DESIDR2.yaml`: Planck 2018 native
TTTEEE-lite, low-T, low-E and lensing, plus `bao.desi_dr2.desi_bao_all`.
`LCDM_lite_DESIDR2.yaml` is the matching LCDM reference with `w=-1`, `wa=0`.
Both use CAMB PPF, flat geometry, `mnu=0.06`, and the six LCDM parameter
bounds from `LCDM_lite.yaml`. The w0wa test adds `w` (CAMB's name for w0)
in `[-1.4, -0.4]` and `wa` in `[-2, 0.5]`. These are deliberately bounded
tests using the example's cosmology ranges. No separate `w + wa <= 0` prior
is added; CAMB can still reject invalid theory points.

These direct-YAML runs fix `A_planck=1`, as specified in `LCDM_lite.yaml`.
They do not use `run_marg.py`'s fast-parameter integration. `logA` is marked
`drop: true` and supplies CAMB's `As` through the existing exponential mapping.
The original example YAML and runner remain separate.

Run the commands below from this example directory in the `cosmo` environment:

```bash
conda activate cosmo

# Use the existing results/Planck_lite_LCDM reference automatically.
python run_rotation_comparison.py --dry-run
python run_rotation_comparison.py

# Resume unfinished runs and skip converged ones.
python run_rotation_comparison.py --resume
```

The launcher compares the following methods for each seed `11, 23, 42, 71, 101`:

| Method | Initial kernel rotation | Posterior updates |
| --- | --- | --- |
| `no_rotation` | None | Disabled |
| `static_lcdm` | Six-dimensional LCDM covariance | Disabled |
| `adaptive_no_initial` | Identity | All eight sampled dimensions |
| `adaptive_lcdm` | Six-dimensional LCDM covariance | All eight sampled dimensions |

All methods share 8 Cobaya reference points, 16 Sobol points, evaluation limits
50–750, acquisition `wipstd`, batch size 5, ellipsoid classification, GP noise `1e-4`,
lengthscale bounds `[0.01, 4]`, and evidence threshold `0.5`. HMC uses 1024
warmup steps, 4096 samples and 4 chains; Monte Carlo uses 512 points.
Adaptive rotations use update step 2, at most 10 updates, and KL threshold `0.1`.
Updates are also subject to BOBE's acquisition and posterior-sample checks.
Final nested sampling is disabled (`do_final_ns=False`); unavailable evidence
values remain empty in the comparison table.

`run_bobe_covariance_rotation.py` runs one method directly, following this
branch's existing CLI examples. `run_rotation_comparison.py` invokes it in a
fresh subprocess for each method/seed, sequentially, using the same Python
interpreter. There is no `--worker-config` option. `XLA_FLAGS` is explicitly
set to `--xla_force_host_platform_device_count=4` near the top of the runner,
before importing BOBE/JAX. If changing to one HMC chain, also change this
device count to 1 to satisfy BOBE's one-chain NUTS requirement. The comparison
launcher is intended for local sequential runs, without `mpirun`.

The default LCDM source is the existing converged BOBE export at
`results/Planck_lite_LCDM` (`.txt`, `.paramnames`, and `_summary.json`).
The loader estimates its weighted population covariance, selects the six LCDM
columns by name, and passes it to BOBE in physical coordinates. The w0 and wa
coordinates remain unrotated until an adaptive update learns them. Changing
`--output-dir` does not relocate this reference. No additional LCDM run is
required to launch the default 20-run comparison.

The existing `run_marg.py` configuration produces this reference using
Planck-only data with `A_planck` marginalised. The w0wa target instead uses
Planck-lite + DESI DR2 with `A_planck=1`. This reference supplies only the
initial kernel geometry; all four methods evaluate the same target likelihood
and priors. For an LCDM reference matching the target data and calibration
treatment, the optional direct run is:

```bash
python run_bobe_covariance_rotation.py --model lcdm --method no_rotation --seed 42
python run_rotation_comparison.py --lcdm-root results/rotation_comparison/lcdm/no_rotation/seed_42/Planck_lite_DESIDR2_lcdm_seed_42
```

To use an existing reference instead, pass either `--lcdm-root ROOT` (a converged
BOBE `.txt`/`.paramnames` export with `_summary.json`) or `--lcdm-covmat FILE`
(a positive-definite physical covariance with a Cobaya `# parameter names`
header). References must use the same physical parameter conventions; a
different data combination supplies different initial geometry. Both options
are accepted by the single-run and comparison scripts.
Identity-start methods do not require an LCDM reference:

```bash
python run_bobe_covariance_rotation.py --method adaptive_no_initial --seed 42
python run_rotation_comparison.py --methods no_rotation adaptive_no_initial --seeds 42 --dry-run
```

Use the comparison script's `--help` for launcher options and the single-run
script's `--help` for shared BOBE controls. The launcher forwards those controls:

```bash
python run_rotation_comparison.py --seeds 42 --max-evals 1000 --clf-type svm --output-dir results/rotation_1000_svm
```

Outputs are isolated under
`results/rotation_comparison/{model}/{method}/seed_{seed}/`, with an audit
`config.json`, BOBE checkpoint, posterior export and summary. The launcher adds
`run.log` per run and `comparison.csv` at the comparison root. The CSV includes
convergence, objective evaluations, runtime, evidence and kernel-rotation update
counts; unconverged and incomplete runs remain identifiable. Refresh it after
individual runs with `python run_rotation_comparison.py --summarize-only`.
Existing outputs require `--resume`, which checks settings and covariance
provenance. Use a separate output directory when changing comparison settings.

### Objective-evaluation plot

Generate the w0wa counterpart of the Clipy kernel-rotation seed-comparison plot:

```bash
python plot_rotation_comparison.py
```

This reads the BOBE summaries directly and writes
`results/rotation_comparison/w0wa_kernel_rotation_objective_evaluations.pdf`.
The four methods use the same colors and layout as the Clipy reference:
pale circles for individual seeds, a cross for the median, and a diamond for
the mean. The script prints the included seeds, counts, medians and means.
All plot text is rendered through LaTeX (`text.usetex=True`), so a working
LaTeX installation must be available on `PATH`.

Only converged summaries with valid objective-evaluation counts enter the
statistics. The default uses every available converged seed for each method,
as in the Clipy plot. Missing and unconverged runs are reported; methods with
no converged runs keep their labeled position in the plot. Rerun the script
as the comparison progresses. To restrict it to seeds converged for all four
methods, or to a particular results directory:

```bash
python plot_rotation_comparison.py --matched-seeds
python plot_rotation_comparison.py --results-dir results/rotation_1000_svm --seeds 11 23 42
```

`--output /path/to/figure.pdf` overrides the destination. If no eligible
converged results exist, the script exits without writing a plot.
