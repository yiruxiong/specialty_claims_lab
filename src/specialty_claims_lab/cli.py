"""Command-line interface: ``scl generate``, ``scl run``, ``scl list``."""

from __future__ import annotations

import argparse
import json
import sys

import yaml

from specialty_claims_lab.core.config import SyntheticConfig
from specialty_claims_lab.core.logging import configure_logging


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scl", description="specialty-claims-lab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="Generate a synthetic portfolio to Parquet")
    g.add_argument("--out", default="data/synthetic")
    g.add_argument("--config", help="YAML file with SyntheticConfig fields")
    g.add_argument("--n-policies", type=int)
    g.add_argument("--seed", type=int)
    r = sub.add_parser("run", help="Run an experiment from a YAML config")
    r.add_argument("config")
    r.add_argument("--no-write", action="store_true")
    sub.add_parser("list", help="List registered experiments")
    ap.add_argument("--log-level", default="INFO")
    a = ap.parse_args(argv)
    configure_logging(a.log_level)

    if a.cmd == "list":
        from specialty_claims_lab.experiments import EXPERIMENTS

        print("\n".join(sorted(EXPERIMENTS)))
    elif a.cmd == "generate":
        from specialty_claims_lab.data import save_tables, validate_portfolio
        from specialty_claims_lab.synthetic import generate_portfolio

        raw: dict = {}
        if a.config:
            with open(a.config, encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
        raw = dict(raw.get("synthetic", raw))
        if a.n_policies:
            raw["n_policies"] = a.n_policies
        if a.seed is not None:
            raw["seed"] = a.seed
        p = generate_portfolio(SyntheticConfig.model_validate(raw))
        validate_portfolio(p.tables())
        save_tables(p.tables(), a.out)
    elif a.cmd == "run":
        from specialty_claims_lab.core.config import load_config
        from specialty_claims_lab.experiments import ExperimentConfig, run_experiment

        cfg = load_config(a.config, model=ExperimentConfig)
        metrics, _ = run_experiment(cfg, write=not a.no_write)
        print(json.dumps(metrics, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
