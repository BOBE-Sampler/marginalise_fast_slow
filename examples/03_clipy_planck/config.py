"""Configuration for Planck 2018 TTTEEE+lowT+lowE through clipy."""

from __future__ import annotations

import os

import numpy as np

from marg_fast_slow import LaplaceISIntegrator


HERE = os.path.dirname(os.path.abspath(__file__))

PLANCK_DATA_ROOT = os.path.join("data", "planck_2018", "baseline", "plc_3.0")
CLIK_RELATIVE_PATHS = {
    "highl": os.path.join(
        PLANCK_DATA_ROOT,
        "hi_l",
        "plik",
        "plik_rd12_HM_v22b_TTTEEE.clik",
    ),
    "lowT": os.path.join(
        PLANCK_DATA_ROOT,
        "low_l",
        "commander",
        "commander_dx12_v3_2_29.clik",
    ),
    "lowE": os.path.join(
        PLANCK_DATA_ROOT,
        "low_l",
        "simall",
        "simall_100x143_offlike5_EE_Aplanck_B.clik",
    ),
}
def resolve_clik_files() -> dict[str, str]:
    """Locate the Planck clik files under Cobaya's packages path.

    ``clipy.clik`` loads them directly, so we need absolute paths.
    ``resolve_packages_path()`` is the same root Cobaya uses to find this data
    when running from a YAML (``COBAYA_PACKAGES_PATH`` or its config file), so
    no machine-specific path is baked into the package.
    """
    from cobaya.tools import resolve_packages_path

    root = resolve_packages_path()
    if not root:
        raise FileNotFoundError(
            "Cobaya packages path is not configured; set COBAYA_PACKAGES_PATH "
            "or run `cobaya-install`."
        )
    return {
        name: os.path.join(root, relative_path)
        for name, relative_path in CLIK_RELATIVE_PATHS.items()
    }


CLIK_FILES = resolve_clik_files()
REFERENCE_DIRECTORY = os.path.join(
    HERE,
    "chains",
    "base",
    "plikHM_TTTEEE_lowl_lowE",
)
REFERENCE_CHAIN_ROOT = os.path.join(
    REFERENCE_DIRECTORY,
    "base_plikHM_TTTEEE_lowl_lowE",
)
REFERENCE_LABEL = "Planck PLA TTTEEE+lowT+lowE reference"
REFERENCE_PARAMETER_ALIASES = {
    "omegabh2": ("ombh2",),
    "omegach2": ("omch2",),
    "theta": ("theta_MC_100",),
}
REFERENCE_IGNORE_ROWS = 0.3
PRECONDITIONER_CHAIN_ROOT = REFERENCE_CHAIN_ROOT
PRECONDITIONER_COVMAT = os.path.join(
    REFERENCE_DIRECTORY,
    "dist",
    "base_plikHM_TTTEEE_lowl_lowE.covmat",
)

YAML = os.path.join(HERE, "Clipy_Planck_LCDM.yaml")
SLOW = ("omegabh2", "omegach2", "theta", "tau", "ns", "logA")
# Cobaya-namespace slow names for the theory YAML, positionally aligned with
# SLOW (omegabh2->ombh2, omegach2->omch2, theta->theta_MC_100). Cobaya maps
# these to CAMB (theta_MC_100->cosmomc_theta, logA->As).
SLOW_COBAYA = ("ombh2", "omch2", "theta_MC_100", "tau", "ns", "logA")
SLOW_LABELS = (
    r"\Omega_b h^2",
    r"\Omega_c h^2",
    r"100\theta_{MC}",
    r"\tau",
    "n_s",
    r"\ln(10^{10} A_s)",
)
SLOW_BOUNDS = np.array(
    [
        [0.0213, 0.0238],
        [0.107, 0.130],
        [1.0388, 1.0434],
        [0.01, 0.30],
        [0.935, 1.005],
        [2.92, 3.42],
    ]
)
SLOW_REFERENCE = np.array(
    [0.02235975, 0.12020024, 1.04090357, 0.05444509, 0.96485744, 3.04473522]
)

FAST_BOUNDS_BY_NAME = {
    "A_cib_217": (0.0, 200.0),
    "xi_sz_cib": (0.0, 1.0),
    "A_sz": (0.0, 10.0),
    "ps_A_100_100": (0.0, 400.0),
    "ps_A_143_143": (0.0, 400.0),
    "ps_A_143_217": (0.0, 400.0),
    "ps_A_217_217": (0.0, 400.0),
    "ksz_norm": (0.0, 10.0),
    "gal545_A_100": (0.0, 50.0),
    "gal545_A_143": (0.0, 50.0),
    "gal545_A_143_217": (0.0, 100.0),
    "gal545_A_217": (0.0, 400.0),
    "galf_TE_A_100": (0.0, 10.0),
    "galf_TE_A_100_143": (0.0, 10.0),
    "galf_TE_A_100_217": (0.0, 10.0),
    "galf_TE_A_143": (0.0, 10.0),
    "galf_TE_A_143_217": (0.0, 10.0),
    "galf_TE_A_217": (0.0, 10.0),
    "calib_100T": (0.0, 3.0),
    "calib_217T": (0.0, 3.0),
    "A_planck": (0.9, 1.1),
}
FAST = tuple(FAST_BOUNDS_BY_NAME)
FAST_LABELS = tuple(name.replace("_", r"\_") for name in FAST)
FAST_BOUNDS = np.asarray([FAST_BOUNDS_BY_NAME[name] for name in FAST])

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

FIXED_NUISANCE = {
    "cib_index": -1.3,
    "galf_EE_A_100": 0.055,
    "galf_EE_A_100_143": 0.040,
    "galf_EE_A_100_217": 0.094,
    "galf_EE_A_143": 0.086,
    "galf_EE_A_143_217": 0.21,
    "galf_EE_A_217": 0.70,
    "galf_EE_index": -2.4,
    "galf_TE_index": -2.4,
    "A_cnoise_e2e_100_100_EE": 1.0,
    "A_cnoise_e2e_143_143_EE": 1.0,
    "A_cnoise_e2e_217_217_EE": 1.0,
    "A_sbpx_100_100_TT": 1.0,
    "A_sbpx_143_143_TT": 1.0,
    "A_sbpx_143_217_TT": 1.0,
    "A_sbpx_217_217_TT": 1.0,
    "A_sbpx_100_100_EE": 1.0,
    "A_sbpx_100_143_EE": 1.0,
    "A_sbpx_100_217_EE": 1.0,
    "A_sbpx_143_143_EE": 1.0,
    "A_sbpx_143_217_EE": 1.0,
    "A_sbpx_217_217_EE": 1.0,
    "calib_100P": 1.021,
    "calib_143P": 0.966,
    "calib_217P": 1.040,
    "A_pol": 1.0,
}
EXTRA_PRIORS = {
    "gal545_A_100": (8.6, 2.0),
    "gal545_A_143": (10.6, 2.0),
    "gal545_A_143_217": (23.5, 8.5),
    "gal545_A_217": (91.9, 20.0),
    "galf_TE_A_100": (0.13, 0.042),
    "galf_TE_A_100_143": (0.13, 0.036),
    "galf_TE_A_100_217": (0.46, 0.09),
    "galf_TE_A_143": (0.207, 0.072),
    "galf_TE_A_143_217": (0.69, 0.09),
    "galf_TE_A_217": (1.938, 0.54),
    "calib_100T": (1.0002, 0.0007),
    "calib_217T": (0.99805, 0.00065),
    "A_planck": (1.0, 0.0025),
    ("ksz_norm", "A_sz"): ("linear combination", [1.0, 1.6], 9.5, 9.0),
}
RENAME = {
    "ombh2": "omegabh2",
    "omch2": "omegach2",
    "theta_MC_100": "theta",
    "acib217": "A_cib_217",
    "xi": "xi_sz_cib",
    "asz143": "A_sz",
    "aps100": "ps_A_100_100",
    "aps143": "ps_A_143_143",
    "aps143217": "ps_A_143_217",
    "aps217": "ps_A_217_217",
    "aksz": "ksz_norm",
    "kgal100": "gal545_A_100",
    "kgal143": "gal545_A_143",
    "kgal143217": "gal545_A_143_217",
    "kgal217": "gal545_A_217",
    "galfTE100": "galf_TE_A_100",
    "galfTE100143": "galf_TE_A_100_143",
    "galfTE100217": "galf_TE_A_100_217",
    "galfTE143": "galf_TE_A_143",
    "galfTE143217": "galf_TE_A_143_217",
    "galfTE217": "galf_TE_A_217",
    "cal0": "calib_100T",
    "cal2": "calib_217T",
    "calPlanck": "A_planck",
}

PARAMETER_BOUNDS = dict(zip(SLOW, map(tuple, SLOW_BOUNDS), strict=True))
PARAMETER_BOUNDS.update(FAST_BOUNDS_BY_NAME)
PARAMETER_LABELS = dict(zip(SLOW, SLOW_LABELS, strict=True))
PARAMETER_LABELS.update(dict(zip(FAST, FAST_LABELS, strict=True)))

FAST_BATCH_SIZE = 256
GRADIENT_STEP_FRACTION = 0.02
HESSIAN_STEP_FRACTION = 0.10
INTEGRATOR = LaplaceISIntegrator(
    n_draws=4096,
    covariance_scale=1.3**2,
    seed=42,
    use_common_randoms=True,
    maxiter=2_000,
    hessian_floor=1.0e-4,
    ftol=1.0e-12,
    gtol=1.0e-7,
    coordinate_scale=True,
)

NAME = f"clipy_plik_ttteee_lowl_lcdm_{INTEGRATOR.method}"
RESULTS_DIR = os.path.join(HERE, "results")

RUN_FAST_RESAMPLING = False
RESAMPLING_INTEGRATOR = LaplaceISIntegrator(
    n_draws=2048,
    covariance_scale=1.3**2,
    seed=123,
    use_common_randoms=False,
    maxiter=2_000,
    hessian_floor=1.0e-4,
    ftol=1.0e-12,
    gtol=1.0e-7,
    coordinate_scale=True,
)
N_RESAMPLED_SLOW = 256
MIN_CONDITIONAL_ESS = 1.0
WARN_CONDITIONAL_ESS_FRACTION = 0.01
LOW_ESS_ACTION = "warn"
RESAMPLING_SEED = 123
RESAMPLED_CHAIN_ROOT = os.path.join(
    RESULTS_DIR,
    f"{NAME}_joint_resampled_{RESAMPLING_INTEGRATOR.method}",
)
