"""Configuration for SPT-3G D1 TTTEEE nuisance marginalisation."""

from __future__ import annotations

import os

import numpy as np

from marg_fast_slow import LaplaceISIntegrator


HERE = os.path.dirname(os.path.abspath(__file__))
LEGACY_EXAMPLE = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "spt"))

# Put the three emulator files in the first directory for a self-contained
# checkout. The second entry lets the existing local prototype run unchanged.
EMULATOR_DIRECTORIES = (
    os.path.join(HERE, "cosmopower_models"),
    os.path.join(LEGACY_EXAMPLE, "cosmopower_models"),
)


def resolve_emulator_directory() -> str:
    for directory in EMULATOR_DIRECTORIES:
        if all(
            os.path.isfile(os.path.join(directory, filename))
            for filename in (
                "cmb_spt_TT_NN.npz",
                "cmb_spt_TE_PCAplusNN.npz",
                "cmb_spt_EE_NN.npz",
            )
        ):
            return directory
    return EMULATOR_DIRECTORIES[0]


EMULATOR_DIRECTORY = resolve_emulator_directory()
EMULATOR_FILES = {
    "TT": os.path.join(EMULATOR_DIRECTORY, "cmb_spt_TT_NN.npz"),
    "TE": os.path.join(EMULATOR_DIRECTORY, "cmb_spt_TE_PCAplusNN.npz"),
    "EE": os.path.join(EMULATOR_DIRECTORY, "cmb_spt_EE_NN.npz"),
}

SLOW = ("H0", "ombh2", "omch2", "logA", "ns", "tau")
SLOW_LABELS = (
    r"H_0",
    r"\Omega_b h^2",
    r"\Omega_c h^2",
    r"\ln(10^{10} A_s)",
    r"n_s",
    r"\tau",
)
SLOW_BOUNDS = np.array(
    [
        [60.0, 75.0],
        [0.0205, 0.0240],
        [0.100, 0.140],
        [2.90, 3.20],
        [0.88, 1.02],
        [0.02, 0.10],
    ]
)
SLOW_REFERENCE = np.array(
    [
        67.3,
        0.022205552241797096,
        0.12215852992670449,
        3.0563293664848805,
        0.948760147539579,
        0.051,
    ]
)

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

PARAMETER_BOUNDS = dict(zip(SLOW, map(tuple, SLOW_BOUNDS), strict=True))
PARAMETER_BOUNDS.update(FAST_BOUNDS_BY_NAME)
PARAMETER_LABELS = dict(zip(SLOW, SLOW_LABELS, strict=True))
PARAMETER_LABELS.update(dict(zip(FAST, FAST_LABELS, strict=True)))

# The full 49D NUTS reference can be placed under chains/. The existing
# prototype result is used locally when present.
REFERENCE_NPZ_CANDIDATES = (
    os.path.join(HERE, "chains", "nuts_reference.npz"),
    os.path.join(LEGACY_EXAMPLE, "results", "bobe_spt", "nuts_reference.npz"),
)
REFERENCE_NPZ = next(
    (path for path in REFERENCE_NPZ_CANDIDATES if os.path.isfile(path)),
    REFERENCE_NPZ_CANDIDATES[0],
)
PRECONDITIONER_NPZ = REFERENCE_NPZ

FAST_BATCH_SIZE = 64
INTEGRATOR = LaplaceISIntegrator(
    n_draws=8_000,
    covariance_scale=1.2**2,
    seed=42,
    use_common_randoms=True,
    maxiter=2_000,
    hessian_floor=1.0e-4,
    ftol=1.0e-9,
    gtol=1.0e-8,
    coordinate_scale=True,
)

NAME = f"candl_spt_ttteee_lcdm_{INTEGRATOR.method}"
RESULTS_DIR = os.path.join(HERE, "results")

RUN_FAST_RESAMPLING = False
RESAMPLING_INTEGRATOR = LaplaceISIntegrator(
    n_draws=6_000,
    covariance_scale=1.2**2,
    seed=123,
    use_common_randoms=False,
    maxiter=2_000,
    hessian_floor=1.0e-4,
    ftol=1.0e-9,
    gtol=1.0e-8,
    coordinate_scale=True,
)
N_RESAMPLED_SLOW = 256
MIN_CONDITIONAL_ESS = 1.0
WARN_CONDITIONAL_ESS_FRACTION = 0.001
LOW_ESS_ACTION = "warn"
RESAMPLING_SEED = 123
RESAMPLED_CHAIN_ROOT = os.path.join(
    RESULTS_DIR,
    f"{NAME}_joint_resampled_{RESAMPLING_INTEGRATOR.method}",
)
