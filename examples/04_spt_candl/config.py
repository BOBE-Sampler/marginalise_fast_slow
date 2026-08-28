"""Configuration for full SPT-3G D1 T&E + MUSE ϕϕ runs."""

from __future__ import annotations

import os

import numpy as np

from marg_fast_slow import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
    LaplaceISIntegrator,
)

HERE = os.path.dirname(os.path.abspath(__file__))
LEGACY_EXAMPLE = os.path.abspath(
    os.path.join(HERE, "..", "..", "..", "..", "spt")
)

# Match the clipy example convention: choose the cosmological model with
# MARG_MODEL. ``neff_yhe`` is retained as an alias for ``nnu_yhe``.
_MODEL_ALIASES = {"neff_yhe": "nnu_yhe"}
_MODEL_ENV = os.environ.get("MARG_MODEL", "lcdm")
MODEL = _MODEL_ALIASES.get(_MODEL_ENV, _MODEL_ENV)
# Numerical BOBE boxes are no wider than 12 marginal posterior standard
# deviations measured from each model's released SPT-lite reference chain.
# Released physical prior limits are retained when they are already narrower.
_MODELS = {
    "lcdm": {
        "title": "LCDM",
        "slow": (
            "omega_b",
            "omega_cdm",
            "theta_s_1e2",
            "logA",
            "n_s",
            "tau_reio",
        ),
        "labels": (
            r"\Omega_b h^2",
            r"\Omega_c h^2",
            r"100\theta_s",
            r"\ln(10^{10} A_s)",
            r"n_s",
            r"\tau",
        ),
        "bounds": (
            (0.0210, 0.0235),
            (0.112, 0.130),
            (1.0385, 1.0455),
            (2.97, 3.14),
            (0.88, 1.02),
            (0.02, 0.09),
        ),
        "reference": (
            0.02221735,
            0.12090689,
            1.04169928,
            3.05471951,
            0.94944479,
            0.05073505,
        ),
        "chain_model": "LCDM",
        "tag": "lcdm",
    },
    "nnu_yhe": {
        "title": "LCDM + Neff + YHe",
        "slow": (
            "omega_b",
            "omega_cdm",
            "theta_s_1e2",
            "logA",
            "n_s",
            "tau_reio",
            "YHe",
            "Neff",
        ),
        "labels": (
            r"\Omega_b h^2",
            r"\Omega_c h^2",
            r"100\theta_s",
            r"\ln(10^{10} A_s)",
            r"n_s",
            r"\tau",
            r"Y_p",
            r"N_{\rm eff}",
        ),
        "bounds": (
            (0.0207, 0.0240),
            (0.080, 0.168),
            (1.0350, 1.0495),
            (2.945, 3.165),
            (0.85, 1.10),
            (0.02, 0.09),
            (0.10, 0.50),
            (2.00, 6.00),
        ),
        "reference": (
            0.02236544,
            0.12004108,
            1.04212890,
            3.05585628,
            0.96211908,
            0.05088278,
            0.26855451,
            2.96736854,
        ),
        "chain_model": "Neff_Yp",
        "tag": "nnu_yhe",
    },
}
if MODEL not in _MODELS:
    raise ValueError(
        f"unknown MARG_MODEL {MODEL!r}; choose from {sorted(_MODELS)}"
    )
_MODEL = _MODELS[MODEL]
MODEL_TITLE = _MODEL["title"]
SLOW = tuple(_MODEL["slow"])
SLOW_LABELS = tuple(_MODEL["labels"])
SLOW_BOUNDS = np.asarray(_MODEL["bounds"], dtype=float)
SLOW_REFERENCE = np.asarray(_MODEL["reference"], dtype=float)
REFERENCE_CHAIN_ROOT = os.path.join(
    HERE,
    "chains",
    _MODEL["chain_model"],
    "S1920lite_MPP_No_OLE",
    "CLASS",
)
REFERENCE_IGNORE_ROWS = 0.3
REFERENCE_LABEL = "SPT-lite + MUSE reference"

FAST = (
    "EE_PolGalDust_Alpha",
    "EE_PolGalDust_Amp",
    "EE_PolGalDust_Beta",
    "Ecal_ext150",
    "Ecal_rel220",
    "Ecal_rel90",
    "Kappa",
    "T2P2_150",
    "T2P2_220",
    "T2P2_90",
    "TE_PolGalDust_Alpha",
    "TE_PolGalDust_Amp",
    "TE_PolGalDust_Beta",
    "TT_CIBClustering_Alpha",
    "TT_CIB_150x150",
    "TT_CIB_150x220",
    "TT_CIB_220x220",
    "TT_GalCirrus_Alpha",
    "TT_GalCirrus_Amp",
    "TT_GalCirrus_Beta",
    "TT_Poisson_150x150",
    "TT_Poisson_150x220",
    "TT_Poisson_220x220",
    "TT_Poisson_90x150",
    "TT_Poisson_90x220",
    "TT_Poisson_90x90",
    "TT_kSZ_Amp",
    "TT_tSZ_Amp",
    "Tcal_ext150",
    "Tcal_rel220",
    "Tcal_rel90",
    "beta_1",
    "beta_2",
    "beta_3",
    "beta_4",
    "beta_5",
    "beta_6",
    "beta_7",
    "beta_8",
    "beta_9",
    "beta_pol_150",
    "beta_pol_220",
    "beta_pol_90",
)

FAST_REFERENCE_BY_NAME = {
    "EE_PolGalDust_Alpha": -2.4168015133765848,
    "EE_PolGalDust_Amp": 0.05699852696787985,
    "EE_PolGalDust_Beta": 1.5081006277777447,
    "Ecal_ext150": 1.0096200923085388,
    "Ecal_rel220": 0.9956889292218284,
    "Ecal_rel90": 0.9986226815717356,
    "Kappa": 4.877458809121052e-06,
    "T2P2_150": -0.014640193719050228,
    "T2P2_220": -0.02843082802353394,
    "T2P2_90": -0.006901264844123428,
    "TE_PolGalDust_Alpha": -2.4336574063512777,
    "TE_PolGalDust_Amp": 0.10359042604110852,
    "TE_PolGalDust_Beta": 1.5116017911414021,
    "TT_CIBClustering_Alpha": 0.514063166365708,
    "TT_CIB_150x150": 1.8755978848053552,
    "TT_CIB_150x220": 7.504893191091496,
    "TT_CIB_220x220": 35.42066847355289,
    "TT_GalCirrus_Alpha": -2.530208854730539,
    "TT_GalCirrus_Amp": 1.985474379353584,
    "TT_GalCirrus_Beta": 1.480057747327629,
    "TT_Poisson_150x150": 11.872619988472335,
    "TT_Poisson_150x220": 32.07434864862036,
    "TT_Poisson_220x220": 95.02467452315211,
    "TT_Poisson_90x150": 8.61952796282032,
    "TT_Poisson_90x220": 16.63736541350286,
    "TT_Poisson_90x90": 10.697261369590473,
    "TT_kSZ_Amp": 2.3025333954649527,
    "TT_tSZ_Amp": 0.939226633133669,
    "Tcal_ext150": 1.0002829087744192,
    "Tcal_rel220": 1.0086625222429995,
    "Tcal_rel90": 1.0002057473508388,
    "beta_1": -0.45016583748734634,
    "beta_2": -0.6286753829117221,
    "beta_3": 0.48764987966697554,
    "beta_4": -0.8644823173092157,
    "beta_5": -0.037168925950716754,
    "beta_6": -1.1023662943162276,
    "beta_7": 0.12926663836645239,
    "beta_8": -0.3697908684339112,
    "beta_9": 0.21868843569596694,
    "beta_pol_150": 0.6158363026993121,
    "beta_pol_220": 0.6149421853281525,
    "beta_pol_90": 0.48319396965451367,
}
FAST_REFERENCE = np.array([FAST_REFERENCE_BY_NAME[name] for name in FAST])

FAST_BOUNDS_BY_NAME = {
    "EE_PolGalDust_Alpha": (-5.0, -1.0),
    "EE_PolGalDust_Amp": (0.0, 10.0),
    "EE_PolGalDust_Beta": (1.0, 2.0),
    "Ecal_ext150": (0.8, 1.2),
    "Ecal_rel220": (0.8, 1.2),
    "Ecal_rel90": (0.8, 1.2),
    "Kappa": (-0.05, 0.05),
    "T2P2_150": (-1.0, 1.0),
    "T2P2_220": (-1.0, 1.0),
    "T2P2_90": (-1.0, 1.0),
    "TE_PolGalDust_Alpha": (-5.0, -1.0),
    "TE_PolGalDust_Amp": (0.0, 10.0),
    "TE_PolGalDust_Beta": (1.0, 2.0),
    "TT_CIBClustering_Alpha": (0.0, 2.0),
    "TT_CIB_150x150": (0.0, 200.0),
    "TT_CIB_150x220": (0.0, 200.0),
    "TT_CIB_220x220": (0.0, 200.0),
    "TT_GalCirrus_Alpha": (-5.0, -1.0),
    "TT_GalCirrus_Amp": (0.0, 50.0),
    "TT_GalCirrus_Beta": (1.0, 2.0),
    "TT_Poisson_150x150": (0.0, 200.0),
    "TT_Poisson_150x220": (0.0, 200.0),
    "TT_Poisson_220x220": (0.0, 200.0),
    "TT_Poisson_90x150": (0.0, 200.0),
    "TT_Poisson_90x220": (0.0, 200.0),
    "TT_Poisson_90x90": (0.0, 200.0),
    "TT_kSZ_Amp": (0.0, 50.0),
    "TT_tSZ_Amp": (0.0, 50.0),
    "Tcal_ext150": (0.8, 1.2),
    "Tcal_rel220": (0.8, 1.2),
    "Tcal_rel90": (0.8, 1.2),
    "beta_1": (-5.0, 5.0),
    "beta_2": (-5.0, 5.0),
    "beta_3": (-5.0, 5.0),
    "beta_4": (-5.0, 5.0),
    "beta_5": (-5.0, 5.0),
    "beta_6": (-5.0, 5.0),
    "beta_7": (-5.0, 5.0),
    "beta_8": (-5.0, 5.0),
    "beta_9": (-5.0, 5.0),
    "beta_pol_150": (0.0, 1.0),
    "beta_pol_220": (0.0, 1.0),
    "beta_pol_90": (0.0, 1.0),
}
FAST_BOUNDS = np.array([FAST_BOUNDS_BY_NAME[name] for name in FAST])

FAST_LABELS_BY_NAME = {
    "EE_PolGalDust_Alpha": r"\alpha^{EE}_{\rm dust}",
    "EE_PolGalDust_Amp": r"A^{EE}_{\rm dust}",
    "EE_PolGalDust_Beta": r"\beta^{EE}_{\rm dust}",
    "Ecal_ext150": r"E_{\rm cal}^{150}",
    "Ecal_rel220": r"E_{\rm cal}^{220/150}",
    "Ecal_rel90": r"E_{\rm cal}^{90/150}",
    "Kappa": r"\kappa",
    "T2P2_150": r"\epsilon_{T\rightarrow P}^{150}",
    "T2P2_220": r"\epsilon_{T\rightarrow P}^{220}",
    "T2P2_90": r"\epsilon_{T\rightarrow P}^{90}",
    "TE_PolGalDust_Alpha": r"\alpha^{TE}_{\rm dust}",
    "TE_PolGalDust_Amp": r"A^{TE}_{\rm dust}",
    "TE_PolGalDust_Beta": r"\beta^{TE}_{\rm dust}",
    "TT_CIBClustering_Alpha": r"\alpha_{\rm CIB}",
    "TT_CIB_150x150": r"A_{\rm CIB}^{150\times150}",
    "TT_CIB_150x220": r"A_{\rm CIB}^{150\times220}",
    "TT_CIB_220x220": r"A_{\rm CIB}^{220\times220}",
    "TT_GalCirrus_Alpha": r"\alpha_{\rm cirrus}",
    "TT_GalCirrus_Amp": r"A_{\rm cirrus}",
    "TT_GalCirrus_Beta": r"\beta_{\rm cirrus}",
    "TT_Poisson_150x150": r"A_{\rm PS}^{150\times150}",
    "TT_Poisson_150x220": r"A_{\rm PS}^{150\times220}",
    "TT_Poisson_220x220": r"A_{\rm PS}^{220\times220}",
    "TT_Poisson_90x150": r"A_{\rm PS}^{90\times150}",
    "TT_Poisson_90x220": r"A_{\rm PS}^{90\times220}",
    "TT_Poisson_90x90": r"A_{\rm PS}^{90\times90}",
    "TT_kSZ_Amp": r"A_{\rm kSZ}",
    "TT_tSZ_Amp": r"A_{\rm tSZ}",
    "Tcal_ext150": r"T_{\rm cal}^{150}",
    "Tcal_rel220": r"T_{\rm cal}^{220/150}",
    "Tcal_rel90": r"T_{\rm cal}^{90/150}",
    "beta_pol_150": r"\beta_{\rm pol}^{150}",
    "beta_pol_220": r"\beta_{\rm pol}^{220}",
    "beta_pol_90": r"\beta_{\rm pol}^{90}",
}
FAST_LABELS = tuple(
    FAST_LABELS_BY_NAME.get(name, name.replace("_", r"\_")) for name in FAST
)

# The existing full-joint LCDM chain is used only to precondition the nuisance
# optimizer. Scientific comparisons use the released SPT-lite + MUSE chains.
PRECONDITIONER_NPZ_CANDIDATES = (
    os.path.join(HERE, "chains", "nuts_reference.npz"),
    os.path.join(LEGACY_EXAMPLE, "results", "bobe_spt", "nuts_reference.npz"),
)
PRECONDITIONER_NPZ = next(
    (path for path in PRECONDITIONER_NPZ_CANDIDATES if os.path.isfile(path)),
    PRECONDITIONER_NPZ_CANDIDATES[0],
)

PRECONDITIONER_SLOW = (
    "omega_b",
    "omega_cdm",
    "logA",
    "n_s",
    "tau_reio",
)
PRECONDITIONER_SOURCE_NAMES = {
    "omega_b": "ombh2",
    "omega_cdm": "omch2",
    "n_s": "ns",
    "tau_reio": "tau",
}

# A 512-point candl batch is the fastest steady-state size measured on the
# reference Apple CPU. Larger batches increase memory pressure without helping.
FAST_BATCH_SIZE = 512
MUSE_COMPONENTS = ("ϕϕ",)
CLASS_LMAX = 6000
CLASS_EXTRA_ARGS = {
    "output": "tCl,pCl,lCl",
    "non linear": "halofit",
    "lensing": "yes",
    "l_max_scalars": CLASS_LMAX,
    "compute damping scale": "yes",
    "N_ncdm": 1,
    "m_ncdm": 0.06,
    "deg_ncdm": 1,
    "accurate_lensing": 1,
    "delta_l_max": 1800,
    "hyper_flat_approximation_nu": 7000.0,
    "hyper_sampling_flat": 32.0,
    "l_linstep": 20,
    "l_logstep": 1.025,
    "l_max_g": 40,
    "l_max_ncdm": 30,
    "l_max_pol_g": 60,
    "l_max_ur": 35,
    "l_switch_limber": 30.0,
    "perturbations_sampling_stepsize": 0.05,
    "radiation_streaming_approximation": 2,
    "radiation_streaming_trigger_tau_over_tau_k": 240.0,
    "start_large_k_at_tau_h_over_tau_k": 0.05,
    "start_small_k_at_tau_c_over_tau_h": 0.0004,
    "start_sources_at_tau_c_over_tau_h": 0.006,
    "tight_coupling_trigger_tau_c_over_tau_h": 0.005,
    "tight_coupling_trigger_tau_c_over_tau_k": 0.008,
    "tol_ncdm_synchronous": 1.0e-6,
    "transfer_neglect_delta_k_S_e": 0.17,
    "transfer_neglect_delta_k_S_t0": 0.17,
    "transfer_neglect_delta_k_S_t1": 0.05,
    "transfer_neglect_delta_k_S_t2": 0.17,
    "ur_fluid_approximation": 2,
    "ur_fluid_trigger_tau_over_tau_k": 130.0,
}

PARAMETER_BOUNDS = dict(zip(SLOW, map(tuple, SLOW_BOUNDS), strict=True))
PARAMETER_BOUNDS.update(FAST_BOUNDS_BY_NAME)
PARAMETER_LABELS = dict(zip(SLOW, SLOW_LABELS, strict=True))
PARAMETER_LABELS.update(dict(zip(FAST, FAST_LABELS, strict=True)))

_FIT_KWARGS = dict(
    maxiter=2_000,
    # The 43D SPT conditional benefits substantially from retaining a full-rank
    # L-BFGS history. This changes optimizer work, not the target or tolerance.
    maxcor=len(FAST),
    hessian_floor=1.0e-4,
    hessian_relative_floor=1.0e-4,
    ftol=1.0e-9,
    gtol=1.0e-8,
    coordinate_scale=True,
)
BOX_PROBABILITY_DRAWS = 131_072


def _build_integrator(kind: str, *, seed: int, use_common_randoms: bool):
    """Construct the fast integrator selected by MARG_INTEGRATOR."""

    if kind == "laplace_is":
        return LaplaceISIntegrator(
            n_draws=8_000,
            proposal_method="bounded_quadratic",
            proposal_std_scale=1.2,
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
        "MARG_INTEGRATOR must be 'laplace_is', 'bounded_laplace', or "
        f"'bounded_laplace_is'; got {kind!r}"
    )


INTEGRATOR_KIND = os.environ.get("MARG_INTEGRATOR", "bounded_laplace_is")
INTEGRATOR = _build_integrator(
    INTEGRATOR_KIND,
    seed=42,
    use_common_randoms=True,
)
NAME = f"spt_d1_tne_muse_{_MODEL['tag']}_{INTEGRATOR.method}"
RESULTS_DIR = os.path.join(HERE, "results")

# Resolved after candl exposes its Gaussian prior blocks. "auto" normalizes
# fast priors and the candl tau prior; "raw" keeps the unnormalized integral.
LOGZ_OFFSET_SETTING = os.environ.get("MARG_LOGZ_OFFSET", "auto")

RUN_FAST_RESAMPLING = False
RESAMPLING_INTEGRATOR = BoundedLaplaceISIntegrator(
    n_residual_draws=512,
    max_candidate_multiplier=2_000.0,
    box_probability_draws=BOX_PROBABILITY_DRAWS,
    seed=123,
    residual_seed=123,
    use_common_randoms=False,
    **_FIT_KWARGS,
)
N_RESAMPLED_SLOW = 256
MIN_CONDITIONAL_ESS = 0.25
WARN_CONDITIONAL_ESS_FRACTION = 0.01
LOW_ESS_ACTION = "warn"
RESAMPLING_SEED = 123
RESAMPLED_CHAIN_ROOT = os.path.join(
    RESULTS_DIR,
    f"{NAME}_joint_resampled_{RESAMPLING_INTEGRATOR.method}",
)
