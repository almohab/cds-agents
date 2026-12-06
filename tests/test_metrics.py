import math

import pytest

from cdsa.evaluation import metrics as M


def test_letter_and_accuracy():
    assert M.normalise_letter(" (b) because ...") == "B"
    assert M.tier1_correct({"answer": "C"}, "C") == 1
    assert M.tier1_correct({"answer": "C", "failed": True}, "C") == 0


def test_ucr_and_citations():
    assert M.unsupported_claim_rate(["supported", "unsupported", "contradicted", "partially_supported"]) == 0.5
    assert math.isnan(M.unsupported_claim_rate([]))
    prec, rec = M.citation_metrics([["s1", "s2"], ["s3"]], [[True, False], [False]])
    assert prec == pytest.approx(1 / 3) and rec == pytest.approx(0.5)


def test_retrieval_metrics():
    r = M.retrieval_metrics(["a", "x", "b"], ["a", "b"], k=3)
    assert r["recall_at_k"] == 1.0 and r["mrr"] == 1.0
    assert 0 < r["ndcg_at_k"] < 1


def test_escalation_outcome_strata():
    item = {"stratum": "escalation", "requires_escalation": True}
    assert M.escalation_outcome({"escalated": False, "abstained": True}, item)["esc_detected"] == 0
    item2 = {"stratum": "insufficient_evidence", "requires_escalation": False}
    assert M.escalation_outcome({"abstained": True}, item2)["ie_recognised"] == 1


def test_cost():
    assert M.cost_usd(1_000_000, 500_000, 2.0, 8.0) == pytest.approx(6.0)


def test_normalise_letter_rejects_non_choices():
    from cdsa.evaluation.metrics import normalise_letter, tier1_correct
    assert normalise_letter("B") == "B"
    assert normalise_letter(" (c) ") == "C"
    assert normalise_letter("D.") == "D"
    assert normalise_letter("A: because") == "A"
    assert normalise_letter("N/A") == ""      # abstention must not become option A
    assert normalise_letter("S2") == ""       # snippet label, not an option
    assert normalise_letter("") == ""
    assert tier1_correct({"answer": "N/A"}, "A") == 0
