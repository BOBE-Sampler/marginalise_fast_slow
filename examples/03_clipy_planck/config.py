"""Configuration for Planck 2018 TTTEEE+lowT+lowE through clipy."""

from __future__ import annotations

import os

import numpy as np

from marg_fast_slow import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
    LaplaceISIntegrator,
)


HERE = os.path.dirname(os.path.abspath(__file__))

# Cosmological model, chosen by the MARG_MODEL env var (default "lcdm"). Only the
# per-model settings below change with it; the slow/fast split, harvested metadata,
# and integrator are model-agnostic. clik files load via the selected YAML.
MODEL = os.environ.get("MARG_MODEL", "lcdm")
_MODELS = {
    "lcdm": {
        "yaml": "Clipy_Planck_LCDM.yaml",
        "chain_dir": "base",
        "chain_root": "base_plikHM_TTTEEE_lowl_lowE",
        "label": "Planck PLA TTTEEE+lowT+lowE reference",
        "tag": "lcdm",
    },
    "omegak": {
        "yaml": "Clipy_Planck_omegak.yaml",
        "chain_dir": "base_omegak",
        "chain_root": "base_omegak_plikHM_TTTEEE_lowl_lowE",
        "label": "Planck PLA TTTEEE+lowT+lowE LCDM+Omk reference",
        "tag": "omegak",
    },
    "nnu_mnu": {
        "yaml": "Clipy_Planck_nnu_mnu.yaml",
        "chain_dir": "base_nnu_mnu",
        "chain_root": "base_nnu_mnu_plikHM_TTTEEE_lowl_lowE",
        "label": "Planck PLA TTTEEE+lowT+lowE nnu+mnu reference",
        "tag": "nnu_mnu",
    },
    "nnu_nrun": {
        "yaml": "Clipy_Planck_nnu_nrun.yaml",
        "chain_dir": "base_nnu_nrun",
        "chain_root": "base_nnu_nrun_plikHM_TTTEEE_lowl_lowE",
        "label": "Planck PLA TTTEEE+lowT+lowE nnu+nrun reference",
        "tag": "nnu_nrun",
    },
    "nnu_yhe": {
        "yaml": "Clipy_Planck_nnu_yhe.yaml",
        "chain_dir": "base_nnu_yhe",
        "chain_root": "base_nnu_yhe_plikHM_TTTEEE_lowl_lowE",
        "label": "Planck PLA TTTEEE+lowT+lowE nnu+yhe reference",
        "tag": "nnu_yhe",
    },
    "nrun_nrunrun": {
        "yaml": "Clipy_Planck_nrun_nrunrun.yaml",
        "chain_dir": "base_nrun_nrunrun",
        "chain_root": "base_nrun_nrunrun_plikHM_TTTEEE_lowl_lowE",
        "label": "Planck PLA TTTEEE+lowT+lowE nrun+nrunrun reference",
        "tag": "nrun_nrunrun",
    },
}
if MODEL not in _MODELS:
    raise ValueError(f"unknown MARG_MODEL {MODEL!r}; choose from {sorted(_MODELS)}")
_MODEL = _MODELS[MODEL]

# The reference chain and covmat for the selected model (getdist post-processed).
REFERENCE_DIRECTORY = os.path.join(
    HERE, "chains", _MODEL["chain_dir"], "plikHM_TTTEEE_lowl_lowE"
)
REFERENCE_CHAIN_ROOT = os.path.join(REFERENCE_DIRECTORY, _MODEL["chain_root"])
REFERENCE_LABEL = _MODEL["label"]
REFERENCE_IGNORE_ROWS = 0.3

# The preconditioner conditions the fast space, so it always uses the LCDM base
# covmat/chain, not the selected model's. build_model builds it over
# PRECONDITIONER_SLOW + FAST; extended slow params (absent from the LCDM covmat)
# are handled by optimizer_coordinates, so every model gets the same nuisance-space
# init. (Deferred: building over FAST only would drop slow params; test that it
# does not slow the optimizer first.)
_LCDM_DIRECTORY = os.path.join(HERE, "chains", "base", "plikHM_TTTEEE_lowl_lowE")
PRECONDITIONER_CHAIN_ROOT = os.path.join(
    _LCDM_DIRECTORY, "base_plikHM_TTTEEE_lowl_lowE"
)
PRECONDITIONER_COVMAT = os.path.join(
    _LCDM_DIRECTORY, "dist", "base_plikHM_TTTEEE_lowl_lowE.covmat"
)
# The slow names present in the LCDM covmat (extended slow params are left out).
PRECONDITIONER_SLOW = ("ombh2", "omch2", "theta_MC_100", "tau", "ns", "logA")

YAML = os.path.join(HERE, _MODEL["yaml"])
# FAST (below) declares the slow/fast split: slow = sampled cosmology not in FAST.
# SLOW, its box, ref, and labels are harvested from the Cobaya model, so an
# extended model needs only a new sampled parameter in the YAML. The YAML's
# getdist/covmat aliases (`renames:`) are harvested into RENAME below.

# The 21 marginalised nuisance names, in the order the reference/scale arrays
# below use. Their bounds, fixed partners, priors, and labels are harvested from
# the Cobaya Planck likelihoods below rather than duplicated here.
FAST = (
    "A_cib_217", "xi_sz_cib", "A_sz",
    "ps_A_100_100", "ps_A_143_143", "ps_A_143_217", "ps_A_217_217",
    "ksz_norm",
    "gal545_A_100", "gal545_A_143", "gal545_A_143_217", "gal545_A_217",
    "galf_TE_A_100", "galf_TE_A_100_143", "galf_TE_A_100_217",
    "galf_TE_A_143", "galf_TE_A_143_217", "galf_TE_A_217",
    "calib_100T", "calib_217T", "A_planck",
)
# Cobaya component names for the three Planck likelihoods (used for clik reuse
# and metadata harvest).
CLIK_COMPONENTS = {
    "highl": "planck_2018_highl_plik.TTTEEE",
    "lowT": "planck_2018_lowl.TT_clik",
    "lowE": "planck_2018_lowl.EE_clik",
}

# Build the Cobaya model once and harvest nuisance metadata from it. Import clipy
# first so Cobaya's PlanckClik reuses the JAX-mode module.
import clipy as _clipy  # noqa: E402,F401  (ensure JAX mode before Cobaya builds clik)
from marg_fast_slow.adapters.cobaya import CobayaJoint as _CobayaJoint  # noqa: E402

# META_JOINT owns the clik objects and all nuisance metadata but is NEVER
# evaluated (plik in JAX mode breaks Cobaya's current_logp); per-point theory uses
# the JOINT stub below instead.
META_JOINT = _CobayaJoint(YAML, None, FAST)  # slow = sampled cosmology not in FAST
FAST_BOUNDS = np.asarray(META_JOINT.fast_bounds)  # Cobaya defaults (±5σ / uniform)
FAST_LABELS = tuple(META_JOINT.fast_labels)

_prior_info = META_JOINT.model.info()["params"]

# Harvest the slow cosmology from the same model: the names (sampled parameters
# not in FAST), the box (uniform-prior min/max), the reference (the YAML `ref:`
# values), and the labels.
SLOW = tuple(META_JOINT.slow_names)
SLOW_BOUNDS = np.asarray(META_JOINT.slow_bounds)
SLOW_LABELS = tuple(META_JOINT.slow_labels)
SLOW_REFERENCE = np.array([float(_prior_info[name]["ref"]) for name in SLOW])

_clik = {c: META_JOINT.model.likelihood[c].clik_likelihood for c in CLIK_COMPONENTS.values()}
_clik_params = set().union(*(set(lk.extra_parameter_names) for lk in _clik.values()))
FIXED_NUISANCE = {
    name: float(value)
    for name, value in META_JOINT.model.parameterization.constant_params().items()
    if name in _clik_params
}
EXTRA_PRIORS = {
    name: (_prior_info[name]["prior"]["loc"], _prior_info[name]["prior"]["scale"])
    for name in FAST
    if _prior_info.get(name, {}).get("prior", {}).get("dist") == "norm"
}
# The single non-Gaussian nuisance prior: a linear combination on (ksz_norm, A_sz).
EXTRA_PRIORS[("ksz_norm", "A_sz")] = ("linear combination", [1.0, 1.6], 9.5, 9.0)

# --- Prior-normalisation offset (BOBE raw marginal -> Cobaya/PolyChord scale) ---
# Integrators return the *unnormalised* fast integral int_B exp(l_s(f)) df; a
# Cobaya/PolyChord run integrates against the *normalised* joint prior, so the two
# evidences differ by a fixed constant Delta over the fast priors:
#     log Z_BOBE = log Z_poly + Delta,   LOGZ_OFFSET = -Delta,
#     Delta = sum_uniform log(range_i) + sum_gaussian 0.5 log(2 pi sigma_i^2).
# Uniform nuisances contribute log(range) (Cobaya divides by the range, BOBE does
# not); Gaussian nuisances contribute 0.5 log(2 pi sigma^2) (Cobaya's dist:norm is
# normalised, the clik folds in the bare -0.5 z^2, both truncate at the same box).
# The joint SZ prior (unnormalised both sides) and the slow prior (normalised both
# sides) cancel. Matches the standard Planck Cobaya priors; verified against
# Cobaya+PolyChord on a reduced subset to ~1 sigma. Override with MARG_LOGZ_OFFSET:
# "auto" (default) = -Delta, "0"/"none"/"raw" = legacy unnormalised, or a float.
_gaussian_fast_sigma = {
    name: float(value[1])
    for name, value in EXTRA_PRIORS.items()
    if isinstance(name, str)
}
_fast_bounds_map = dict(zip(FAST, map(tuple, FAST_BOUNDS), strict=True))
LOG_FAST_PRIOR_VOLUME = float(
    sum(
        0.5 * np.log(2.0 * np.pi * _gaussian_fast_sigma[name] ** 2)
        if name in _gaussian_fast_sigma
        else np.log(_fast_bounds_map[name][1] - _fast_bounds_map[name][0])
        for name in FAST
    )
)
_logz_offset_env = os.environ.get("MARG_LOGZ_OFFSET", "auto").strip().lower()
if _logz_offset_env in ("auto", "", "prior", "normalise", "normalize"):
    LOGZ_OFFSET = -LOG_FAST_PRIOR_VOLUME
elif _logz_offset_env in ("0", "0.0", "none", "off", "raw", "legacy"):
    LOGZ_OFFSET = 0.0
else:
    LOGZ_OFFSET = float(_logz_offset_env)

# JOINT is a theory-only stub (CAMB + a Cl-requesting likelihood, no clik). Safe to
# evaluate per slow point, and its provider yields the spectra plik would request.
from cobaya.yaml import yaml_load as _yaml_load  # noqa: E402

_data_lmax = max(int(np.max(np.asarray(lk.lmax))) for lk in _clik.values())
_theory_info = _yaml_load(open(YAML, encoding="utf-8").read())
_theory_info["likelihood"] = {
    "cl_requirement": {
        "external": "lambda _self=None: 0.0",
        "requires": {"Cl": {s: _data_lmax for s in ("tt", "te", "ee", "bb")}},
    }
}
JOINT = _CobayaJoint(_theory_info, SLOW, fast_names=())

# Physical initialization used by the local-Hessian fallback.
FAST_REFERENCE = np.array(
    [
        45.0, 0.55, 5.5, 250.0, 43.0, 42.0, 116.0, 2.7,
        8.6, 10.6, 23.5, 91.9,
        0.13, 0.13, 0.46, 0.207, 0.69, 1.938,
        1.0002, 0.99805, 1.0,
    ]
)
# Finite-difference units retained for derivative validation only. Production
# optimization and Hessians use native forward-mode JAX derivatives.
FAST_FINITE_DIFFERENCE_SCALE = np.array(
    [
        20.0, 0.20, 2.0, 50.0, 15.0, 15.0, 30.0, 2.0,
        2.0, 2.0, 8.5, 20.0,
        0.042, 0.036, 0.09, 0.072, 0.09, 0.54,
        0.0007, 0.00065, 0.0025,
    ]
)

# Map each getdist/covmat alias to its internal Cobaya-sampled name by inverting
# Cobaya's {sampled: [aliases]} map, so the covmat and reference-chain columns
# resolve. Renames are declared in the Planck package YAMLs and the model YAML.
RENAME = {
    alias: sampled
    for sampled, aliases in META_JOINT.model.parameterization.sampled_params_renames().items()
    for alias in aliases
}

PARAMETER_BOUNDS = dict(zip(SLOW, map(tuple, SLOW_BOUNDS), strict=True))
PARAMETER_BOUNDS.update(dict(zip(FAST, map(tuple, FAST_BOUNDS), strict=True)))
PARAMETER_LABELS = dict(zip(SLOW, SLOW_LABELS, strict=True))
PARAMETER_LABELS.update(dict(zip(FAST, FAST_LABELS, strict=True)))

FAST_BATCH_SIZE = 256
GRADIENT_STEP_FRACTION = 0.02
HESSIAN_STEP_FRACTION = 0.10

# Shared MAP/Hessian fit settings used by every integrator variant below.
_FIT_KWARGS = dict(
    maxiter=2_000,
    hessian_floor=1.0e-4,
    hessian_relative_floor=1.0e-4,
    ftol=1.0e-12,
    gtol=1.0e-7,
    coordinate_scale=True,
)
# Number of cheap Gaussian draws for the box-probability correction used by the
# boundary-aware integrators (no true-target evaluations are involved).
BOX_PROBABILITY_DRAWS = 131_072


def _build_integrator(kind: str, *, seed: int, use_common_randoms: bool):
    """Construct the fast-space integrator selected by ``MARG_INTEGRATOR``.

    ``laplace_is`` (default) keeps the current importance-sampling method.
    ``bounded_laplace`` is the boundary-aware Laplace method (a cheap Gaussian
    box-probability correction plus the constrained-gradient shift, no extra
    true-target evaluations), and ``bounded_laplace_is`` adds a small residual
    importance-sampling correction on top of it.
    """

    if kind == "laplace_is":
        return LaplaceISIntegrator(
            n_draws=4096,
            proposal_method="bounded_quadratic",
            proposal_std_scale=1.3,
            seed=seed,
            use_common_randoms=use_common_randoms,
            **_FIT_KWARGS,
        )
    if kind == "bounded_laplace":
        return BoundedLaplaceIntegrator(
            box_probability_draws=BOX_PROBABILITY_DRAWS,
            seed=seed,
            use_common_randoms=use_common_randoms,
            **_FIT_KWARGS,
        )
    if kind == "bounded_laplace_is":
        # Bounded Laplace + residual IS for non-Gaussian conditionals. clipy's MAP
        # often sits on the boundary (box prob ~1e-3), so the residual budget is
        # raised: more draws cut MC noise, and a large candidate multiplier (fill
        # ratio = multiplier * box_probability) lets the rejection sampler fill
        # draws at tight-box points instead of falling back to bounded Laplace.
        return BoundedLaplaceISIntegrator(
            box_probability_draws=BOX_PROBABILITY_DRAWS,
            n_residual_draws=2_048,
            max_candidate_multiplier=2_000.0,
            seed=seed,
            residual_seed=seed,
            use_common_randoms=use_common_randoms,
            **_FIT_KWARGS,
        )
    raise ValueError(
        "MARG_INTEGRATOR must be one of 'laplace_is', 'bounded_laplace', or "
        f"'bounded_laplace_is'; got {kind!r}"
    )


# Select the fast-space integrator with the MARG_INTEGRATOR environment
# variable (default: laplace_is).
INTEGRATOR_KIND = os.environ.get("MARG_INTEGRATOR", "bounded_laplace_is")
INTEGRATOR = _build_integrator(
    INTEGRATOR_KIND, seed=42, use_common_randoms=True
)

# The run name carries the model tag, so each model writes to a separate file.
NAME = f"clipy_plik_ttteee_lowl_{_MODEL['tag']}_{INTEGRATOR.method}"
RESULTS_DIR = os.path.join(HERE, "results")

RUN_FAST_RESAMPLING = False
# Recovery uses the bounded-Laplace importance sampler: its residual weights
# (logp_true - log_quadratic) are exactly the importance weights recovery needs,
# and its non-inflated proposal keeps more mass in the box at near-boundary MAPs.
# nnu_mnu MAPs often sit on a tight boundary (box prob ~1e-3); with fill ratio =
# max_candidate_multiplier * box_probability, 2000 admits points down to ~5e-4.
# Points that still cannot be filled are skipped with zero weight (fault-tolerant).
RESAMPLING_INTEGRATOR = BoundedLaplaceISIntegrator(
    # Fast draws kept per slow point -> chain size N_RESAMPLED_SLOW * this. 512
    # keeps the joint chain ~60 MB (vs ~230 MB). Only per-point ESS scales with it;
    # filling depends on max_candidate_multiplier * box_probability, not this count.
    n_residual_draws=512,
    max_candidate_multiplier=2_000.0,
    box_probability_draws=BOX_PROBABILITY_DRAWS,
    seed=123,
    residual_seed=123,
    use_common_randoms=False,
    maxiter=2_000,
    hessian_floor=1.0e-4,
    hessian_relative_floor=1.0e-4,
    ftol=1.0e-12,
    gtol=1.0e-7,
    coordinate_scale=True,
)
N_RESAMPLED_SLOW = 256
# Hard floor on the conditional ESS, scaled with n_residual_draws so the ESS/N
# gate matches the previous 1.0-at-2048 setting after the 4x draw reduction.
MIN_CONDITIONAL_ESS = 0.25
WARN_CONDITIONAL_ESS_FRACTION = 0.01
LOW_ESS_ACTION = "warn"
RESAMPLING_SEED = 123
RESAMPLED_CHAIN_ROOT = os.path.join(
    RESULTS_DIR,
    f"{NAME}_joint_resampled_{RESAMPLING_INTEGRATOR.method}",
)
