"""Config-driven, reproducible experiments (one per analytical module)."""

from specialty_claims_lab.experiments.registry import EXPERIMENTS
from specialty_claims_lab.experiments.runner import ExperimentConfig, run_experiment

__all__ = ["EXPERIMENTS", "ExperimentConfig", "run_experiment"]
