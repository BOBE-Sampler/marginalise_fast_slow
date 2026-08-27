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

# Select the cosmological model with the MARG_MODEL environment variable.
# "lcdm" (default), "omegak", "nnu_mnu", "nnu_nrun", "nnu_yhe", or
# "nrun_nrunrun". Only the model-specific settings below change with it (YAML,
# reference chain, run name).
# The slow/fast split, harvested metadata, and integrator stay model-agnostic.
# The clik files load through the Planck likelihoods in the selected YAML, so no
# clik paths are resolved here.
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

# The preconditioner conditions the nuisance (fast) space, so it stays on the
# LCDM base covmat and chain for every model, not the selected model's chain.
# build_model builds it over PRECONDITIONER_SLOW + FAST (the LCDM slow names),
# because the LCDM covmat has none of the extra slow params; optimizer_coordinates
# then ignores the extra slow params. This gives every extended model the same
# nuisance-space initialization regardless of its additional cosmology.
# Future option (deferred, needs testing): build the preconditioner over the FAST
# block only (marginal nuisance start). It then needs no slow parameters at all,
# so every model shares one path. Test first that it does not slow the optimizer.
_LCDM_DIRECTORY = os.path.join(HERE, "chains", "base", "plikHM_TTTEEE_lowl_lowE")
PRECONDITIONER_CHAIN_ROOT = os.path.join(
    _LCDM_DIRECTORY, "base_plikHM_TTTEEE_lowl_lowE"
)
PRECONDITIONER_COVMAT = os.path.join(
    _LCDM_DIRECTORY, "dist", "base_plikHM_TTTEEE_lowl_lowE.covmat"
)
# The slow names present in the LCDM covmat. build_model builds the preconditioner
# over these plus FAST, so extended slow params (omk, nnu/mnu, nnu/nrun,
# nnu/YHe, nrun/nrunrun) are left out and handled by optimizer_coordinates.
PRECONDITIONER_SLOW = ("ombh2", "omch2", "theta_MC_100", "tau", "ns", "logA")

YAML = os.path.join(HERE, _MODEL["yaml"])
# FAST alone (below) declares the slow/fast split. The slow parameters are the
# sampled cosmological parameters that are not in FAST. The code below harvests
# SLOW, its box (prior min/max), its ref, and its labels from the Cobaya model.
# Thus an extended model needs only a new sampled parameter (prior/ref/latex) in
# the YAML. The YAML declares the getdist/covmat aliases (omegabh2, omegach2,
# theta) as `renames:`. The code harvests them into RENAME below, so the
# reference chain and the covmat resolve without a hand-kept namespace map.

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

# Build the Cobaya model once and harvest the nuisance metadata it already
# defines. clipy is imported first so Cobaya's PlanckClik reuses the JAX-mode
# module. JOINT is reused by build_model; the model does not rebuild it.
import clipy as _clipy  # noqa: E402,F401  (ensure JAX mode before Cobaya builds clik)
from marg_fast_slow.adapters.cobaya import CobayaJoint as _CobayaJoint  # noqa: E402

# META_JOINT is the full plik model: it owns the clik objects and defines all
# nuisance metadata, but it is NEVER evaluated. Evaluating plik in JAX mode
# breaks Cobaya's current_logp (it indexes clipy's 0-d array), which is why the
# per-point theory uses the separate stub model (JOINT) below.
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

# JOINT is a theory-only stub sharing the same cosmology: CAMB + a Cl-requesting
# likelihood, no clik. Its logposterior runs only CAMB, so it is safe to
# evaluate per slow point (no JAX-clik indexing crash) and its provider yields
# the same spectra plik would request.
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

# Map each getdist/covmat name to its internal (Cobaya-sampled) name. Cobaya
# already knows these renames. The 21 nuisances declare them in the Planck
# package YAMLs. The 3 slow cosmology parameters declare them in
# Clipy_Planck_LCDM.yaml (ombh2->omegabh2, omch2->omegach2, theta_MC_100->theta).
# This code inverts Cobaya's {sampled: [aliases]} map, so the covmat columns and
# the reference-chain columns resolve.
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
        # Bounded Laplace plus a residual importance-sampling correction for
        # non-Gaussian fast conditionals. On the real clipy conditional the
        # truncated-proposal ESS is only a few percent and the MAP often sits on
        # the boundary (box probability ~1e-3), so the residual budget is raised:
        # more draws lower the residual Monte-Carlo noise, and a larger candidate
        # multiplier lets the rejection sampler fill those draws at tight-box
        # points (fill ratio = multiplier * box_probability) instead of falling
        # back to the plain bounded-Laplace value.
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
# Recovery uses the bounded-Laplace importance sampler: it draws from the
# non-inflated bounded-quadratic proposal (scale 1.0), which keeps more mass
# inside the box at near-boundary MAPs than the old inflated laplace_is proposal,
# and its residual weights (logp_true - log_quadratic) are exactly the importance
# weights recovery needs. The nnu_mnu conditionals often place the MAP on a tight
# boundary (box probability ~1e-3); the fill ratio is
# max_candidate_multiplier * box_probability, so 2000 admits points down to
# ~5e-4. Any point that still cannot be filled is skipped with zero weight by the
# fault-tolerant resampler rather than aborting the whole recovery.
RESAMPLING_INTEGRATOR = BoundedLaplaceISIntegrator(
    # Fast draws retained per slow point. This sets the recovered-chain size
    # (N_RESAMPLED_SLOW * n_residual_draws rows); 512 keeps the joint chain near
    # ~60 MB instead of ~230 MB. Filling is unaffected (it depends on
    # max_candidate_multiplier * box_probability, not the draw count); only the
    # per-point ESS scales with this number.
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
# Hard degeneracy floor on the conditional ESS. Scaled with n_residual_draws so
# the effective ESS/N gate matches the previous 1.0-at-2048 setting: reducing the
# draw count 4x would otherwise newly trip this floor at points that were fine.
MIN_CONDITIONAL_ESS = 0.25
WARN_CONDITIONAL_ESS_FRACTION = 0.01
LOW_ESS_ACTION = "warn"
RESAMPLING_SEED = 123
RESAMPLED_CHAIN_ROOT = os.path.join(
    RESULTS_DIR,
    f"{NAME}_joint_resampled_{RESAMPLING_INTEGRATOR.method}",
)
