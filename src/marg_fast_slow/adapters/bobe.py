"""Optional BOBE adapter."""

from __future__ import annotations

import numpy as np

from marg_fast_slow.likelihoods import MarginalizedLogLikelihood


def _require_bobe():
    try:
        from BOBE import Likelihood
    except ImportError as exc:
        raise ImportError(
            "Install the optional BOBE integration with `pip install .[bobe]`."
        ) from exc
    return Likelihood


def build_bobe_marginal_likelihood(
    model,
    integrator,
    *,
    param_list=None,
    param_labels=None,
    param_bounds=None,
    name: str = "marginalized",
    minus_inf: float = -1e100,
    keep_state: bool = True,
    diagnostic_recorder=None,
    logz_offset: float = 0.0,
):
    """Return a BOBE ``Likelihood`` wrapping a marginalised fast/slow model.

    ``logz_offset`` is added to every marginal log-likelihood; pass
    ``-log V_fast`` (the log fast-prior volume) to prior-normalise the marginal
    so BOBE's evidence matches a Cobaya/PolyChord run over the full space.
    """

    Likelihood = _require_bobe()
    marginal = MarginalizedLogLikelihood(
        model,
        integrator,
        keep_state=keep_state,
        diagnostic_recorder=diagnostic_recorder,
        logz_offset=logz_offset,
    )
    names = list(param_list or getattr(model, "slow_names"))
    labels = list(param_labels or getattr(model, "slow_labels", names))
    bounds = np.asarray(
        param_bounds
        if param_bounds is not None
        else getattr(model, "slow_bounds")
    )
    if bounds.shape == (len(names), 2):
        bounds = bounds.T
    return Likelihood(
        loglikelihood=lambda x: marginal(x),
        param_list=names,
        param_labels=labels,
        param_bounds=bounds,
        name=name,
        minus_inf=minus_inf,
    )


def build_bobe_gaussian_joint_likelihood(
    model,
    *,
    name: str = "gaussian_joint",
    minus_inf: float = -1e100,
):
    """Return a BOBE ``Likelihood`` for a full GaussianCovModel joint."""

    Likelihood = _require_bobe()
    bounds = np.asarray(model.joint_bounds)
    if bounds.shape == (len(model.joint_names), 2):
        bounds = bounds.T
    return Likelihood(
        loglikelihood=lambda theta: model.logpost_joint_ordered(theta),
        param_list=list(model.joint_names),
        param_labels=list(model.joint_labels),
        param_bounds=bounds,
        name=name,
        minus_inf=minus_inf,
    )
