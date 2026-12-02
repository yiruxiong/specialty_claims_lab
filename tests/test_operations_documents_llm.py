import numpy as np

from specialty_claims_lab.data import ClaimsWarehouse, load_tables, save_tables
from specialty_claims_lab.documents import (
    CauseClassifier,
    ClauseRetriever,
    extract_claim_facts,
    extract_note_facts,
)
from specialty_claims_lab.llm import ClaimBrief, ClaimBriefPipeline, LLMClient, MockLLMClient
from specialty_claims_lab.llm.decision_support import redact
from specialty_claims_lab.operations import (
    coverholder_monitoring,
    cycle_time_by_line,
    handler_workload,
    littles_law_check,
)


def test_warehouse_roundtrip(portfolio, tmp_path):
    save_tables({"claims": portfolio.claims, "handlers": portfolio.handlers}, tmp_path)
    assert set(load_tables(tmp_path)) == {"claims", "handlers"}
    wh = ClaimsWarehouse(tmp_path)
    assert wh.sql("select count(*) n from claims")["n"].iloc[0] == len(portfolio.claims)


def test_operations_kpis(portfolio):
    wh = ClaimsWarehouse.from_frames(portfolio.tables())
    assert len(cycle_time_by_line(wh)) > 0
    assert (handler_workload(wh)["utilisation"] >= 0).all()
    cm = coverholder_monitoring(wh)
    assert set(cm["flag"]) <= {"high", "low", "in_control"}
    assert np.isclose(cm["expected_claims"].sum(), cm["claims"].sum(), rtol=1e-6)
    ll = littles_law_check(wh, "2019-01-01", "2020-01-01")
    assert ll["L_avg_inventory"] > 0


def test_extraction_rules():
    f = extract_note_facts(
        "Proceedings issued in the High Court. Reserve increased to GBP 1,250,000 re clause PI-401."
    )
    assert (
        f["litigation"]
        and f["reserve_mention"]
        and f["amounts"] == [1_250_000.0]
        and f["clause_ids"] == ["PI-401"]
    )
    assert not extract_note_facts("Diary for 30 days.")["litigation"]


def test_claim_facts_align_with_flags(portfolio):
    f = extract_claim_facts(portfolio.notes).merge(portfolio.claims[["claim_id", "coverage_issue"]])
    agree = (f["txt_coverage_reservation"] == f["coverage_issue"]).mean()
    assert agree > 0.95


def test_cause_classifier_beats_chance(portfolio):
    fn = portfolio.notes[portfolio.notes["note_type"] == "fnol"].merge(
        portfolio.claims_truth[["claim_id", "cause_true"]]
    )
    tr = fn.sample(frac=0.7, random_state=0)
    te = fn.drop(tr.index)
    acc = (CauseClassifier().fit(tr["text"], tr["cause_true"]).predict(te["text"]) == te["cause_true"]).mean()
    assert acc > 0.7


def test_retriever(portfolio):
    r = ClauseRetriever(portfolio.clauses)
    assert r.search("ransomware extortion payment", 1)["clause_id"].iloc[0] == "CYB-602"


def test_llm_pipeline_and_guardrails(portfolio):
    assert isinstance(MockLLMClient(), LLMClient)
    ids = portfolio.claims[portfolio.claims["coverage_issue"]]["claim_id"].head(5)
    good = ClaimBriefPipeline(
        MockLLMClient(), portfolio.claims, portfolio.notes, portfolio.clauses, portfolio.policy_clauses
    )
    for cid in ids:
        brief, rep = good.run(cid)
        assert isinstance(brief, ClaimBrief) and rep.passed, rep.issues
    bad = ClaimBriefPipeline(
        MockLLMClient(inject_hallucination=True),
        portfolio.claims,
        portfolio.notes,
        portfolio.clauses,
        portfolio.policy_clauses,
    )
    _, rep = bad.run(ids.iloc[0])
    assert (
        not rep.passed
        and not rep.citations_grounded
        and not rep.amounts_grounded
        and not rep.no_determinations
    )


def test_redaction():
    assert (
        redact("email a.b@x.co.uk or call +44 20 7946 0000, EC3M 7HA")
        == "email [EMAIL] or call [PHONE], [POSTCODE]"
    )
