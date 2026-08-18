"""Shared configuration for the LCDM Planck-lite example."""

from __future__ import annotations

import os


HERE = os.path.dirname(os.path.abspath(__file__))
YAML = os.path.join(HERE, "LCDM_lite.yaml")
SLOW = ("omch2", "ombh2", "H0", "logA", "ns", "tau")
FAST = ("A_planck",)
DROP = FAST
NAME = "Planck_lite_LCDM"
RESULTS_DIR = os.path.join(HERE, "results")
MCMC_CHAIN_ROOT = None
MCMC_IGNORE_ROWS = 0.3
