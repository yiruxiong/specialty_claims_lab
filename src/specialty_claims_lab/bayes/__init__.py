"""Bayesian partial pooling: closed-form empirical Bayes baseline + optional PyMC hierarchical model."""

from specialty_claims_lab.bayes.hierarchical import (
    empirical_bayes_lognormal,
    fit_pymc_hierarchical_severity,
)

__all__ = ["empirical_bayes_lognormal", "fit_pymc_hierarchical_severity"]
