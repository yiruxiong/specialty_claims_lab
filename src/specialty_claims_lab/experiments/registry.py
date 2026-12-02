"""Experiment definitions. Each takes (portfolio, params) and returns (metrics, tables).

Each experiment compares a baseline with one or more alternatives and, where possible, scores
them against the simulation ground truth.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from specialty_claims_lab.synthetic.generator import SyntheticPortfolio

Result = tuple[dict[str, Any], dict[str, pd.DataFrame]]
EXPERIMENTS: dict[str, Callable[[SyntheticPortfolio, dict[str, Any]], Result]] = {}


def register(name: str) -> Callable:
    def deco(fn: Callable[[SyntheticPortfolio, dict[str, Any]], Result]) -> Callable:
        EXPERIMENTS[name] = fn
        return fn

    return deco


def _val(p: SyntheticPortfolio) -> pd.Timestamp:
    return pd.Timestamp(p.config.valuation_date)


@register("portfolio_eda")
def portfolio_eda(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from specialty_claims_lab.eda import (
        heavy_tail_summary,
        portfolio_summary,
        reporting_lag_summary,
    )

    summ = portfolio_summary(p.policies, p.claims)
    x = (p.claims["incurred_to_date"] / p.claims["line_share"]).to_numpy()
    tails = pd.DataFrame(
        [
            {"line": ln, **heavy_tail_summary((g["incurred_to_date"] / g["line_share"]).to_numpy())}
            for ln, g in p.claims.groupby("line")
            if (g["incurred_to_date"] > 0).sum() >= 30
        ]
    )
    metrics: dict[str, Any] = dict(heavy_tail_summary(x))
    return metrics, {
        "summary_by_line": summ,
        "tails_by_line": tails,
        "reporting_lag": reporting_lag_summary(p.claims),
    }


@register("severity_tail")
def severity_tail(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from specialty_claims_lab.severity import SplicedSeverity, fit_candidates

    line = params.get("line")
    c = p.claims if line is None else p.claims[p.claims["line"] == line]
    c = c[(c["status"] == "closed") & (c["incurred_to_date"] > 0)]
    x = (c["incurred_to_date"] / c["line_share"]).to_numpy()
    fits = fit_candidates(x)
    sp = SplicedSeverity(x, threshold_quantile=params.get("threshold_quantile", 0.9))
    layers = params.get("layers", [[1e6, 4e6], [5e6, 5e6], [10e6, 15e6]])
    rows = []
    for att, lim in layers:
        emp = float(np.mean(np.minimum(np.maximum(x - att, 0), lim)))
        rows.append(
            {
                "layer": f"{lim / 1e6:g}m xs {att / 1e6:g}m",
                "empirical_el": emp,
                "spliced_gpd_el": sp.layer_expected(att, lim),
                "n_exceed_att": int((x > att).sum()),
            }
        )
    m = {
        "n": len(x),
        "best_family_aic": fits["family"].iloc[0],
        "gpd_xi": sp.gpd.xi,
        "gpd_threshold": sp.u,
        "var_99_5": sp.gpd.tail_quantile(0.995),
    }
    return m, {"family_fits": fits, "layer_pricing": pd.DataFrame(rows)}


@register("pricing_frequency")
def pricing_frequency(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from specialty_claims_lab.evaluation import gini, poisson_deviance
    from specialty_claims_lab.pricing import (
        build_policy_frame,
        fit_frequency_glm,
        fit_gbm_frequency,
    )

    df = build_policy_frame(p.policies, p.claims, large_cap=params.get("large_cap", 5e6))
    split = params.get("holdout_from_uw_year", 2022)
    tr, te = df[df["uw_year"] < split], df[df["uw_year"] >= split]
    base = np.full(len(te), tr["n_claims"].sum() / tr["exposure"].sum())
    glm = fit_frequency_glm(tr).predict(te, te["exposure"])
    gbm = fit_gbm_frequency(tr).predict(te)
    rows = [
        {
            "model": n,
            "poisson_deviance": poisson_deviance(te["n_claims"], s),
            "gini": gini(te["n_claims"], s),
            "ae": float(te["n_claims"].sum() / s.sum()),
        }
        for n, s in [("flat", base), ("glm", glm), ("gbm", gbm)]
    ]
    res = pd.DataFrame(rows)
    out: dict[str, Any] = {f"{r['model']}_gini": r["gini"] for r in rows}
    out["n_test"] = len(te)
    return out, {"holdout": res}


@register("large_loss_triage")
def large_loss_triage(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from sklearn.model_selection import train_test_split

    from specialty_claims_lab.large_loss import LargeLossTriage, build_triage_frame
    from specialty_claims_lab.large_loss.triage import evaluate_scores

    thr = params.get("threshold_100", 1e6)
    df = build_triage_frame(p.claims, p.notes, _val(p), threshold_100=thr)
    m = df[df["mature"]]
    tr, te = train_test_split(m, test_size=0.3, random_state=0, stratify=m["is_large"])
    rows = [
        {
            "model": "rule_initial_reserve",
            **evaluate_scores(te["is_large"].to_numpy(), te["initial_100"].to_numpy()),
        }
    ]
    for mt in ("logistic", "gbm"):
        for txt in (False, True):
            s = LargeLossTriage(mt, use_text=txt).fit(tr).predict_proba(te)
            rows.append(
                {"model": f"{mt}{'+text' if txt else ''}", **evaluate_scores(te["is_large"].to_numpy(), s)}
            )
    res = pd.DataFrame(rows)
    return {"best_pr_auc": float(res["pr_auc"].max()), "base_rate": float(te["is_large"].mean())}, {
        "comparison": res
    }


@register("settlement_survival")
def settlement_survival(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from specialty_claims_lab.survival import (
        build_settlement_frame,
        fit_cox,
        kaplan_meier,
        naive_closed_median,
    )
    from specialty_claims_lab.survival.settlement import km_median

    sf = build_settlement_frame(p.claims, _val(p))
    t = p.claims_truth[p.claims_truth["reported"]].set_index("claim_id")
    sf["true_duration"] = sf["claim_id"].map((t["settle_date"] - t["report_date"]).dt.days)
    rows = []
    for ln, g in sf.groupby("line"):
        rows.append(
            {
                "line": ln,
                "n": len(g),
                "pct_censored": 1 - g["event"].mean(),
                "naive_closed_median": naive_closed_median(g),
                "km_median": km_median(kaplan_meier(g["duration_days"], g["event"])),
                "true_median": float(g["true_duration"].median()),
            }
        )
    sf["litigated_f"] = sf["litigated"].astype(float)
    sf["coverage_issue_f"] = sf["coverage_issue"].astype(float)
    cox = fit_cox(sf, ["litigated_f", "coverage_issue_f", "log_initial"])
    hr = pd.DataFrame(
        {
            "covariate": ["litigated", "coverage_issue", "log_initial"],
            "hazard_ratio": np.exp(cox.params),
            "p_value": cox.pvalues,
        }
    )
    res = pd.DataFrame(rows)
    return {
        "mean_abs_err_naive": float((res["naive_closed_median"] - res["true_median"]).abs().mean()),
        "mean_abs_err_km": float((res["km_median"] - res["true_median"]).abs().mean()),
    }, {"medians": res, "cox": hr}


@register("reserving_aggregate")
def reserving_aggregate(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from specialty_claims_lab.reserving import (
        bornhuetter_ferguson,
        build_triangle,
        cape_cod,
        chain_ladder,
        earned_premium_by_year,
        mack_chain_ladder,
    )

    v = _val(p)
    lines = params.get("lines")
    claims = p.claims if not lines else p.claims[p.claims["line"].isin(lines)]
    pols = p.policies if not lines else p.policies[p.policies["line"].isin(lines)]
    # Accident years after the last underwriting year have run-off (partial) exposure only;
    # their early development is not comparable, so they are excluded by default.
    max_ay = params.get("max_accident_year", p.config.last_uw_year)
    claims = claims[claims["accident_year"] <= max_ay]
    tri = build_triangle(p.transactions, claims, v, "incurred")
    tri_paid = build_triangle(p.transactions, claims, v, "paid")
    tri, tri_paid = (
        tri.loc[:max_ay].iloc[:, : max_ay - tri.index[0] + 1],
        tri_paid.loc[:max_ay].iloc[:, : max_ay - tri.index[0] + 1],
    )
    ep = earned_premium_by_year(pols, list(tri.index))
    truth = p.claims_truth[
        p.claims_truth["claim_id"].isin(claims["claim_id"])
        | (~p.claims_truth["reported"] & p.claims_truth["policy_id"].isin(pols["policy_id"]))
    ]
    truth_ay = truth.groupby("accident_year")["ultimate_our"].sum().reindex(tri.index)
    res = {
        "chain_ladder": chain_ladder(tri),
        "chain_ladder_paid": chain_ladder(tri_paid),
        "bf": bornhuetter_ferguson(tri, ep, params.get("prior_elr", 0.65)),
        "cape_cod": cape_cod(tri, ep),
    }
    mack = mack_chain_ladder(tri)
    comp = pd.DataFrame({"truth": truth_ay, "latest": res["chain_ladder"].table["latest"]})
    for k, r in res.items():
        comp[k] = r.table["ultimate"]
    comp["mack_se"] = mack.table["mack_se"]
    true_res = float((comp["truth"] - comp["latest"]).sum())
    m = {"true_reserve": true_res, "mack_total_se": mack.table.attrs["total_se"]}
    for k in res:
        reserve = float(
            (comp[k] - comp["latest"]).sum()
        )  # vs incurred, so paid & incurred methods are comparable
        m[f"{k}_reserve_vs_incurred"] = reserve
        m[f"{k}_ultimate_error_pct"] = float((comp[k].sum() - comp["truth"].sum()) / comp["truth"].sum())
    return m, {"triangle": tri.reset_index(), "by_origin": comp.reset_index()}


@register("reserving_individual")
def reserving_individual(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from specialty_claims_lab.reserving import (
        IndividualReserver,
        factor_baseline,
        snapshot_frame,
        training_frame,
    )

    h = params.get("horizon_years", 2)
    v = _val(p)
    back = v - pd.DateOffset(years=h)  # out-of-time backtest: pretend valuation is V-h, score at V
    tr = training_frame(p.claims, p.transactions, back, h, params.get("n_snapshots", 3))
    te = snapshot_frame(p.claims, p.transactions, back, v)
    preds = {
        "case_incurred": te["incurred_t"].to_numpy(),
        "factor_baseline": factor_baseline(tr, te),
        "gbm_individual": IndividualReserver().fit(tr).predict(te),
    }
    actual = te["incurred_h"].to_numpy()
    rows = []
    for k, pr in preds.items():
        rows.append(
            {
                "method": k,
                "aggregate_pred": pr.sum(),
                "aggregate_actual": actual.sum(),
                "aggregate_error_pct": (pr.sum() - actual.sum()) / actual.sum(),
                "rmse_log": float(np.sqrt(np.mean((np.log1p(pr) - np.log1p(actual)) ** 2))),
                "mae": float(np.mean(np.abs(pr - actual))),
            }
        )
    res = pd.DataFrame(rows)
    return {f"{r['method']}_rmse_log": r["rmse_log"] for r in rows} | {
        "n_open_claims": len(te),
        "n_train": len(tr),
    }, {"backtest": res}


@register("causal_counsel")
def causal_counsel(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from specialty_claims_lab.causal import (
        aipw,
        balance_table,
        build_counsel_frame,
        ipw,
        naive_difference,
        regression_adjustment,
        true_ate,
    )

    df = build_counsel_frame(p.claims, p.handlers, p.claims_truth, outcome=params.get("outcome", "truth"))
    ests = [
        naive_difference(df),
        regression_adjustment(df),
        ipw(df),
        aipw(df, learner="linear"),
        aipw(df, learner="gbm"),
    ]
    truth = true_ate(df)
    res = pd.DataFrame(
        [
            {
                "method": e.method,
                "ate": e.ate,
                "se": e.se,
                "ci_low": e.ci95[0],
                "ci_high": e.ci95[1],
                "bias": e.ate - truth,
                "covers_truth": e.ci95[0] <= truth <= e.ci95[1],
            }
            for e in ests
        ]
    )
    return {"true_ate": truth, "n": len(df), "treated_share": float(df["D"].mean())}, {
        "estimates": res,
        "balance": balance_table(df),
    }


@register("handler_allocation")
def handler_allocation(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from specialty_claims_lab.optimisation import (
        allocate_greedy,
        allocate_milp,
        allocation_cost_matrix,
    )
    from specialty_claims_lab.optimisation.allocation import assignment_cost
    from specialty_claims_lab.synthetic.generator import TEAM_FOR_LINE

    rng = np.random.default_rng(params.get("seed", 0))
    n = params.get("n_new_claims", 150)
    nc = p.claims.sample(n, random_state=int(rng.integers(1_000_000))).copy()
    nc["complexity"] = np.log10(nc["initial_reserve"]) / 2 + nc["litigated"] + 0.5 * nc["coverage_issue"]
    workload = 1 + nc["litigated"].to_numpy() * 1.0
    h = p.handlers
    spare = np.full(len(h), params.get("spare_per_handler", 10.0))
    cost = allocation_cost_matrix(nc, h, TEAM_FOR_LINE)
    # naive baseline: random handler within the line's team, ignoring capacity
    rr = np.array([rng.choice(np.where(h["team"] == TEAM_FOR_LINE[ln])[0]) for ln in nc["line"]])
    g = allocate_greedy(cost, workload, spare, nc["complexity"].to_numpy())
    m = allocate_milp(cost, workload, spare)
    res = pd.DataFrame(
        [
            {
                "method": k,
                "expected_cost": assignment_cost(cost, a),
                "max_handler_load": float(np.bincount(a, weights=workload, minlength=len(h)).max()),
                "capacity_breaches": int((np.bincount(a, weights=workload, minlength=len(h)) > spare).sum()),
            }
            for k, a in [("random_in_team", rr), ("greedy", g), ("milp", m)]
        ]
    )
    return {r["method"]: r["expected_cost"] for _, r in res.iterrows()}, {"allocation": res}


@register("reinsurance_retention")
def reinsurance_retention(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from specialty_claims_lab.optimisation import evaluate_retentions, simulate_annual_losses
    from specialty_claims_lab.severity import SplicedSeverity

    c = p.claims[
        (p.claims["incurred_to_date"] > 0) & p.claims["line"].isin(params.get("lines", ["ENG", "MHL", "CON"]))
    ]
    x = c["incurred_to_date"].to_numpy()  # our share, per risk
    years = c["accident_year"].nunique()
    q = min(params.get("threshold_quantile", 0.9), 1 - 25 / max(len(x), 50))  # keep >= ~25 exceedances
    sev = SplicedSeverity(x, q)
    rng = np.random.default_rng(params.get("seed", 0))
    n_years = params.get("n_sim_years", 20_000)
    sims = simulate_annual_losses(len(x) / years, sev.rvs, n_years, rng)
    res = evaluate_retentions(
        sims,
        n_years,
        params.get("retentions", [2.5e5, 5e5, 1e6, 2e6, 4e6, 8e6]),
        limit=params.get("limit"),
        loading=params.get("loading", 0.3),
        vol_load=params.get("vol_load", 0.1),
        coc=params.get("cost_of_capital", 0.10),
    )
    best = res.loc[res["optimal"]].iloc[0]
    return {
        "optimal_retention": float(best["retention"]),
        "gross_objective": float(res.iloc[0]["objective"]),
        "optimal_objective": float(best["objective"]),
    }, {"frontier": res}


@register("da_oversight")
def da_oversight(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from scipy.stats import spearmanr

    from specialty_claims_lab.data import ClaimsWarehouse
    from specialty_claims_lab.operations import (
        coverholder_monitoring,
        cycle_time_by_line,
        handler_workload,
    )

    wh = ClaimsWarehouse.from_frames(p.tables())
    cm = coverholder_monitoring(wh, alpha=params.get("alpha", 0.05)).merge(
        p.coverholders[["coverholder_id", "true_quality"]]
    )
    rho_freq = spearmanr(cm["ae_frequency"], cm["true_quality"]).statistic
    rho_lr = spearmanr(cm["incurred_lr"], cm["true_quality"]).statistic
    flagged = cm[cm["flag"] == "high"]
    m = {
        "spearman_ae_freq_vs_truth": float(rho_freq),
        "spearman_raw_lr_vs_truth": float(rho_lr),
        "n_flagged_high": len(flagged),
        "flagged_mean_true_quality": float(flagged["true_quality"].mean()) if len(flagged) else float("nan"),
    }
    return m, {"coverholders": cm, "cycle_times": cycle_time_by_line(wh), "workload": handler_workload(wh)}


@register("document_intelligence")
def document_intelligence(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from sklearn.metrics import precision_score, recall_score

    from specialty_claims_lab.documents import (
        CauseClassifier,
        ClauseRetriever,
        extract_claim_facts,
        keyword_baseline,
    )
    from specialty_claims_lab.domain.lines import LINE_CATALOGUE

    f = extract_claim_facts(p.notes).merge(p.claims[["claim_id", "litigated", "coverage_issue"]])
    ext = pd.DataFrame(
        [
            {
                "flag": "litigation",
                "precision": precision_score(f["litigated"], f["txt_litigation"]),
                "recall": recall_score(f["litigated"], f["txt_litigation"]),
            },
            {
                "flag": "coverage_reservation",
                "precision": precision_score(f["coverage_issue"], f["txt_coverage_reservation"]),
                "recall": recall_score(f["coverage_issue"], f["txt_coverage_reservation"]),
            },
        ]
    )
    fn = (
        p.notes[p.notes["note_type"] == "fnol"]
        .merge(p.claims[["claim_id", "line", "cause_coded"]])
        .merge(p.claims_truth[["claim_id", "cause_true", "coverage_clause_id"]])
    )
    tr = fn[fn["cause_coded"] != "unknown"].sample(frac=0.7, random_state=0)
    te = fn.drop(tr.index)
    clf = CauseClassifier().fit(tr["text"], tr["cause_coded"])
    kw = keyword_baseline(te["text"], te["line"], {k: v.causes for k, v in LINE_CATALOGUE.items()})
    cls = pd.DataFrame(
        [
            {"method": "structured_code", "accuracy": float((te["cause_coded"] == te["cause_true"]).mean())},
            {"method": "keyword_rules", "accuracy": float((kw == te["cause_true"]).mean())},
            {
                "method": "tfidf_logreg",
                "accuracy": float((clf.predict(te["text"]) == te["cause_true"]).mean()),
            },
        ]
    )
    # clause retrieval: does the retriever surface the clause that the coverage issue concerns?
    from specialty_claims_lab.synthetic.wordings import clauses_for_line

    ret = ClauseRetriever(p.clauses)
    q = fn[fn["coverage_clause_id"].notna()]
    allowed = [clauses_for_line(p.clauses, ln)["clause_id"].tolist() for ln in q["line"]]
    k = params.get("k", 3)
    hit = (
        ret.hit_rate(q["text"].tolist(), q["coverage_clause_id"].tolist(), allowed, k=k)
        if len(q)
        else float("nan")
    )
    return {
        "retrieval_hit_rate_at_k": hit,
        "retrieval_k": k,
        "n_retrieval_queries": len(q),
        "cause_acc_tfidf": float(cls["accuracy"].iloc[2]),
    }, {"extraction": ext, "cause": cls}


@register("llm_briefs")
def llm_briefs(p: SyntheticPortfolio, params: dict[str, Any]) -> Result:
    from specialty_claims_lab.llm import ClaimBriefPipeline, MockLLMClient
    from specialty_claims_lab.llm.base import LLMClient

    backend = params.get("backend", "mock")
    llm: LLMClient
    if backend == "anthropic":
        from specialty_claims_lab.llm.anthropic_client import AnthropicClient

        llm = AnthropicClient(model=params.get("model", "claude-opus-5-5"))
    else:
        llm = MockLLMClient(inject_hallucination=params.get("inject_hallucination", False))
    pipe = ClaimBriefPipeline(llm, p.claims, p.notes, p.clauses, p.policy_clauses)
    ids = p.claims.sample(min(params.get("n_claims", 25), len(p.claims)), random_state=0)["claim_id"]
    rows = []
    for cid in ids:
        brief, rep = pipe.run(cid)
        rows.append(
            {
                "claim_id": cid,
                "passed": rep.passed,
                "issues": "; ".join(rep.issues),
                "litigation_status": brief.litigation_status if brief else None,
                "complexity": brief.complexity if brief else None,
            }
        )
    res = pd.DataFrame(rows)
    return {"backend": backend, "guardrail_pass_rate": float(res["passed"].mean())}, {"briefs": res}
