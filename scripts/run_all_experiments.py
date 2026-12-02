"""Run every experiment config and write a Markdown results snapshot (docs/results_snapshot.md).

Usage:  python scripts/run_all_experiments.py [--configs configs/experiments] [--out docs/results_snapshot.md]
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from specialty_claims_lab.core.config import load_config
from specialty_claims_lab.core.logging import configure_logging
from specialty_claims_lab.experiments import ExperimentConfig, run_experiment
from specialty_claims_lab.synthetic import generate_portfolio


def _fmt(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".4g") if hasattr(df, "to_markdown") else df.to_string()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="configs/experiments")
    ap.add_argument("--out", default="docs/results_snapshot.md")
    a = ap.parse_args()
    configure_logging("WARNING")
    cache: dict[str, object] = {}
    parts = [f"# Results snapshot\n\nGenerated {date.today()} by `scripts/run_all_experiments.py` on **synthetic data**. "
             "Numbers describe the simulator, not any real portfolio. Re-run the script to refresh.\n"]
    for f in sorted(Path(a.configs).glob("*.yaml")):
        cfg = load_config(f, model=ExperimentConfig)
        key = cfg.synthetic.model_dump_json()
        if key not in cache:
            cache[key] = generate_portfolio(cfg.synthetic)
        metrics, tables = run_experiment(cfg, portfolio=cache[key], write=False)  # type: ignore[arg-type]
        parts.append(f"## `{cfg.name}`\n\n{cfg.description}\n\n**Metrics**\n")
        parts.append("\n".join(f"- `{k}`: {v:,.4g}" if isinstance(v, float) else f"- `{k}`: {v}" for k, v in metrics.items()))
        main_table = next(iter(tables))
        if len(tables[main_table]) <= 30:
            parts.append(f"\n**{main_table}**\n\n{_fmt(tables[main_table])}\n")
    Path(a.out).write_text("\n".join(parts) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
