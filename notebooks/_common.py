"""Shared notebook setup: portfolio size switches to a small run when SCL_FAST=1 (used in CI)."""

import os

from specialty_claims_lab.core.config import SyntheticConfig
from specialty_claims_lab.core.logging import configure_logging

configure_logging("WARNING")
FAST = os.environ.get("SCL_FAST") == "1"
CFG = SyntheticConfig(n_policies=8_000 if FAST else 40_000, seed=20240101)
