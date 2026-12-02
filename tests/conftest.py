from __future__ import annotations

import pandas as pd
import pytest

from specialty_claims_lab.core.config import SyntheticConfig
from specialty_claims_lab.synthetic import generate_portfolio


@pytest.fixture(scope="session")
def small_cfg() -> SyntheticConfig:
    return SyntheticConfig(seed=7, n_policies=12_000, n_handlers=40, n_coverholders=12)


@pytest.fixture(scope="session")
def portfolio(small_cfg):
    return generate_portfolio(small_cfg)


@pytest.fixture(scope="session")
def valuation(small_cfg) -> pd.Timestamp:
    return pd.Timestamp(small_cfg.valuation_date)
