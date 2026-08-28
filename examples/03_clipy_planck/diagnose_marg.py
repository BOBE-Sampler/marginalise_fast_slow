"""Pinpoint why the marginalised clipy likelihood returns -1e100 everywhere.

Run:  python diagnose_marg.py
"""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc

import config as cfg
from clipy_planck import build_model


def banner(msg):
    print("\n" + "=" * 8 + " " + msg + " " + "=" * 8)


def main() -> None:
    model = build_model(cfg)

    # ---- 1. Per-component log-likelihood at the reference slow point --------
    # Route through model.component_loglikes so we exercise the SAME per-lmax
    # trimming the real pipeline uses, not a raw clik call with the full grid.
    banner("component log-likelihoods at SLOW_REFERENCE (fast=FAST_REFERENCE)")
    fast_ref = np.asarray(cfg.FAST_REFERENCE, dtype=float)
    try:
        components = model.component_loglikes(cfg.SLOW_REFERENCE, fast_ref)
        for name, val in components.items():
            print(f"  {name:6s}: {val:.6f}   finite={np.isfinite(val)}")
    except Exception as exc:  # noqa: BLE001 - we WANT the hidden error
        print(f"  RAISED {type(exc).__name__}: {exc}")

    # ---- 2. Full marginal integral at the reference slow point -------------
    banner("marginal integral at SLOW_REFERENCE")
    try:
        problem = model.freeze(cfg.SLOW_REFERENCE)
        res = cfg.INTEGRATOR.integrate(problem)
        print(f"  logz = {res.logz}")
        for k in (
            "optimizer_success",
            "n_residual_finite_weights",
            "residual_ess",
            "box_probability",
            "hessian_regularized_min_eigenvalue",
            "proposal_cholesky_jitter",
        ):
            if k in res.diagnostics:
                print(f"    {k} = {res.diagnostics[k]}")
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()

    # ---- 3. Marginal at the 8 Sobol-ish corners BOBE would probe -----------
    banner("marginal logz at random points across the SLOW box")
    lo, hi = cfg.SLOW_BOUNDS[:, 0], cfg.SLOW_BOUNDS[:, 1]
    pts = qmc.Sobol(len(lo), scramble=True, seed=0).random(8)
    pts = lo + pts * (hi - lo)
    for i, x in enumerate(pts):
        try:
            problem = model.freeze(x)
            logz = float(cfg.INTEGRATOR.integrate(problem).logz)
            print(f"  pt{i}: logz={logz:.4f}  finite={np.isfinite(logz)}  x={np.round(x,4)}")
        except Exception as exc:  # noqa: BLE001
            print(f"  pt{i}: RAISED {type(exc).__name__}: {exc}  x={np.round(x,4)}")


if __name__ == "__main__":
    main()
