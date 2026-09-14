"""Configuration for full SPT-3G D1 T&E + MUSE ϕϕ runs."""

from __future__ import annotations

import os

import numpy as np

from marg_fast_slow import (
    BoundedLaplaceISIntegrator,
    BoundedLaplaceIntegrator,
)

HERE = os.path.dirname(os.path.abspath(__file__))

# Choose the cosmological model with MARG_MODEL.
MODEL = os.environ.get("MARG_MODEL", "lcdm")
# Numerical BOBE boxes extend at most five marginal posterior standard
# deviations on either side of the mean measured from each model's released
# SPT-lite reference chain. Released physical prior limits are retained when
# they are already narrower.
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
            (0.0211393600859, 0.0232953387515),
            (0.113010460857, 0.128803311223),
            (1.03876523876, 1.04463332329),
            (2.98196832356, 3.12747070206),
            (0.887091003542, 1.01179857022),
            (0.021043227872, 0.0804268793107),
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
            (0.0209892044588, 0.0237416685375),
            (0.0833458559383, 0.156736303234),
            (1.03603537201, 1.04822243222),
            (2.96247154829, 3.14924100787),
            (0.857103782287, 1.06713437624),
            (0.0207704830524, 0.0809950760539),
            (0.10, 0.442861297716),
            (2.00, 5.63786463119),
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

# name, reference point, lower bound, upper bound, plotting label
# fmt: off
_FAST_PARAMETERS = (
    ("EE_PolGalDust_Alpha", -2.4168015133765848, -5.0, -1.0, r"\alpha^{EE}_{\rm dust}"),
    ("EE_PolGalDust_Amp", 0.05699852696787985, 0.0, 10.0, r"A^{EE}_{\rm dust}"),
    ("EE_PolGalDust_Beta", 1.5081006277777447, 1.0, 2.0, r"\beta^{EE}_{\rm dust}"),
    ("Ecal_ext150", 1.0096200923085388, 0.8, 1.2, r"E_{\rm cal}^{150}"),
    ("Ecal_rel220", 0.9956889292218284, 0.8, 1.2, r"E_{\rm cal}^{220/150}"),
    ("Ecal_rel90", 0.9986226815717356, 0.8, 1.2, r"E_{\rm cal}^{90/150}"),
    ("Kappa", 4.877458809121052e-06, -0.05, 0.05, r"\kappa"),
    ("T2P2_150", -0.014640193719050228, -1.0, 1.0, r"\epsilon_{T\rightarrow P}^{150}"),
    ("T2P2_220", -0.02843082802353394, -1.0, 1.0, r"\epsilon_{T\rightarrow P}^{220}"),
    ("T2P2_90", -0.006901264844123428, -1.0, 1.0, r"\epsilon_{T\rightarrow P}^{90}"),
    ("TE_PolGalDust_Alpha", -2.4336574063512777, -5.0, -1.0, r"\alpha^{TE}_{\rm dust}"),
    ("TE_PolGalDust_Amp", 0.10359042604110852, 0.0, 10.0, r"A^{TE}_{\rm dust}"),
    ("TE_PolGalDust_Beta", 1.5116017911414021, 1.0, 2.0, r"\beta^{TE}_{\rm dust}"),
    ("TT_CIBClustering_Alpha", 0.514063166365708, 0.0, 2.0, r"\alpha_{\rm CIB}"),
    ("TT_CIB_150x150", 1.8755978848053552, 0.0, 200.0, r"A_{\rm CIB}^{150\times150}"),
    ("TT_CIB_150x220", 7.504893191091496, 0.0, 200.0, r"A_{\rm CIB}^{150\times220}"),
    ("TT_CIB_220x220", 35.42066847355289, 0.0, 200.0, r"A_{\rm CIB}^{220\times220}"),
    ("TT_GalCirrus_Alpha", -2.530208854730539, -5.0, -1.0, r"\alpha_{\rm cirrus}"),
    ("TT_GalCirrus_Amp", 1.985474379353584, 0.0, 50.0, r"A_{\rm cirrus}"),
    ("TT_GalCirrus_Beta", 1.480057747327629, 1.0, 2.0, r"\beta_{\rm cirrus}"),
    ("TT_Poisson_150x150", 11.872619988472335, 0.0, 200.0, r"A_{\rm PS}^{150\times150}"),
    ("TT_Poisson_150x220", 32.07434864862036, 0.0, 200.0, r"A_{\rm PS}^{150\times220}"),
    ("TT_Poisson_220x220", 95.02467452315211, 0.0, 200.0, r"A_{\rm PS}^{220\times220}"),
    ("TT_Poisson_90x150", 8.61952796282032, 0.0, 200.0, r"A_{\rm PS}^{90\times150}"),
    ("TT_Poisson_90x220", 16.63736541350286, 0.0, 200.0, r"A_{\rm PS}^{90\times220}"),
    ("TT_Poisson_90x90", 10.697261369590473, 0.0, 200.0, r"A_{\rm PS}^{90\times90}"),
    ("TT_kSZ_Amp", 2.3025333954649527, 0.0, 50.0, r"A_{\rm kSZ}"),
    ("TT_tSZ_Amp", 0.939226633133669, 0.0, 50.0, r"A_{\rm tSZ}"),
    ("Tcal_ext150", 1.0002829087744192, 0.8, 1.2, r"T_{\rm cal}^{150}"),
    ("Tcal_rel220", 1.0086625222429995, 0.8, 1.2, r"T_{\rm cal}^{220/150}"),
    ("Tcal_rel90", 1.0002057473508388, 0.8, 1.2, r"T_{\rm cal}^{90/150}"),
    ("beta_1", -0.45016583748734634, -5.0, 5.0, None),
    ("beta_2", -0.6286753829117221, -5.0, 5.0, None),
    ("beta_3", 0.48764987966697554, -5.0, 5.0, None),
    ("beta_4", -0.8644823173092157, -5.0, 5.0, None),
    ("beta_5", -0.037168925950716754, -5.0, 5.0, None),
    ("beta_6", -1.1023662943162276, -5.0, 5.0, None),
    ("beta_7", 0.12926663836645239, -5.0, 5.0, None),
    ("beta_8", -0.3697908684339112, -5.0, 5.0, None),
    ("beta_9", 0.21868843569596694, -5.0, 5.0, None),
    ("beta_pol_150", 0.6158363026993121, 0.0, 1.0, r"\beta_{\rm pol}^{150}"),
    ("beta_pol_220", 0.6149421853281525, 0.0, 1.0, r"\beta_{\rm pol}^{220}"),
    ("beta_pol_90", 0.48319396965451367, 0.0, 1.0, r"\beta_{\rm pol}^{90}"),
)
# fmt: on

FAST = tuple(name for name, _, _, _, _ in _FAST_PARAMETERS)
FAST_REFERENCE = np.array(
    [reference for _, reference, _, _, _ in _FAST_PARAMETERS]
)
FAST_BOUNDS = np.array(
    [(lower, upper) for _, _, lower, upper, _ in _FAST_PARAMETERS]
)
FAST_LABELS = tuple(
    label if label is not None else name.replace("_", r"\_")
    for name, _, _, _, label in _FAST_PARAMETERS
)

# The existing full-joint LCDM chain is used only to precondition the nuisance
# optimizer. Scientific comparisons use the released SPT-lite + MUSE chains.
PRECONDITIONER_NPZ = None #os.path.join(HERE, "chains", "nuts_reference.npz")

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
PARAMETER_BOUNDS.update(
    (name, (lower, upper))
    for name, _, lower, upper, _ in _FAST_PARAMETERS
)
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
)


def _build_integrator(kind: str, *, seed: int):
    """Construct the fast integrator selected by MARG_INTEGRATOR."""

    if kind == "bounded_laplace":
        return BoundedLaplaceIntegrator(
            seed=seed,
            **_FIT_KWARGS,
        )
    if kind == "bounded_laplace_is":
        return BoundedLaplaceISIntegrator(
            n_residual_draws=2_048,
            max_candidate_multiplier=2_000.0,
            seed=seed,
            residual_seed=seed,
            **_FIT_KWARGS,
        )
    raise ValueError(
        "MARG_INTEGRATOR must be 'bounded_laplace' or "
        f"'bounded_laplace_is'; got {kind!r}"
    )


INTEGRATOR_KIND = os.environ.get("MARG_INTEGRATOR", "bounded_laplace_is")
INTEGRATOR = _build_integrator(INTEGRATOR_KIND, seed=42)
# Distinguish runs where the nuisance optimizer preconditioner has been
# explicitly disabled, while preserving the existing name when it is enabled.
_PRECONDITIONER_SUFFIX = "" if PRECONDITIONER_NPZ else "_no_preconditioner"
NAME = (
    f"spt_d1_tne_muse_{_MODEL['tag']}_{INTEGRATOR.method}"
    f"{_PRECONDITIONER_SUFFIX}"
)
RESULTS_DIR = os.path.join(HERE, "results")

# Resolved after candl exposes its Gaussian prior blocks. "auto" normalizes
# fast priors and the candl tau prior; "raw" keeps the unnormalized integral.
LOGZ_OFFSET_SETTING = os.environ.get("MARG_LOGZ_OFFSET", "auto")

RESAMPLING_INTEGRATOR = BoundedLaplaceISIntegrator(
    n_residual_draws=512,
    max_candidate_multiplier=2_000.0,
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
