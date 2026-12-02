"""Severity modelling: parametric fits, extreme-value tails, splicing, layer pricing, credibility."""

from specialty_claims_lab.severity.credibility import buhlmann_straub
from specialty_claims_lab.severity.fitting import SplicedSeverity, fit_candidates, fit_gpd_tail

__all__ = ["SplicedSeverity", "buhlmann_straub", "fit_candidates", "fit_gpd_tail"]
