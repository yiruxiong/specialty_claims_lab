import json

import pytest

from specialty_claims_lab.bayes import empirical_bayes_lognormal
from specialty_claims_lab.cli import main
from specialty_claims_lab.core.config import SyntheticConfig
from specialty_claims_lab.experiments import EXPERIMENTS, ExperimentConfig, run_experiment

FAST = {
    "reinsurance_retention": {"n_sim_years": 2000},
    "llm_briefs": {"n_claims": 5},
    "reserving_individual": {"n_snapshots": 2},
}


@pytest.mark.parametrize("name", sorted(EXPERIMENTS))
def test_every_experiment_runs(name, portfolio):
    metrics, tables = EXPERIMENTS[name](portfolio, FAST.get(name, {}))
    assert metrics and all(len(t) > 0 for t in tables.values())


def test_runner_writes_outputs(tmp_path, portfolio):
    cfg = ExperimentConfig(name="t", experiment="portfolio_eda", runs_dir=tmp_path)
    run_experiment(cfg, portfolio=portfolio)
    out = next(tmp_path.iterdir())
    assert {"config.yaml", "metrics.json", "environment.json", "tables"} <= {p.name for p in out.iterdir()}
    assert json.loads((out / "metrics.json").read_text())["n"] > 0


def test_cli(tmp_path, capsys):
    assert main(["list"]) == 0
    assert "causal_counsel" in capsys.readouterr().out
    assert main(["generate", "--out", str(tmp_path / "d"), "--n-policies", "800", "--seed", "1"]) == 0
    assert (tmp_path / "d" / "claims.parquet").exists()


def test_empirical_bayes_shrinks(portfolio):
    eb = empirical_bayes_lognormal(portfolio.claims, "line", "incurred_to_date")
    assert eb["Z"].between(0, 1).all()
    dev_raw = (eb["raw_mean_log"] - eb["mu0"]).abs()
    dev_eb = (eb["eb_mean_log"] - eb["mu0"]).abs()
    assert (dev_eb <= dev_raw + 1e-9).all()


def test_pymc_model_optional(portfolio):
    pytest.importorskip("pymc")
    from specialty_claims_lab.bayes import fit_pymc_hierarchical_severity

    idata = fit_pymc_hierarchical_severity(
        portfolio.claims, "line", "incurred_to_date", draws=200, tune=200, chains=1
    )
    assert "mu_g" in idata.posterior


def test_unknown_experiment_rejected():
    with pytest.raises(KeyError):
        run_experiment(
            ExperimentConfig(name="x", experiment="nope", synthetic=SyntheticConfig(n_policies=100)),
            write=False,
        )
