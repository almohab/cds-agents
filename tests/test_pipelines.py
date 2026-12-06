import json
from pathlib import Path

import yaml

from cdsa.llm import StubLLM, parse_json
from cdsa.pipelines import ARMS, build_graph, run_arm
from cdsa.retrieval import BM25, Retriever, load_corpus, rrf_fuse
from cdsa.schemas import Item, Snippet
from cdsa.evaluation import metrics as M

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs/smoke_stub.yaml"))
CFG["retrieval"]["corpus_dir"] = str(ROOT / CFG["retrieval"]["corpus_dir"])


def items(path):
    return [Item.from_dict(json.loads(l)) for l in open(ROOT / path)]


def retriever():
    return Retriever(load_corpus(CFG["retrieval"]["corpus_dir"]), method="bm25", top_k=4)


def test_bm25_ranks_relevant_snippet_first():
    r = retriever()
    hits = r.search("anaphylaxis adrenaline treatment", k=3)
    assert hits[0].id == "toy-0003"


def test_rrf_fusion_prefers_consensus():
    a = [Snippet("x", "", ""), Snippet("y", "", ""), Snippet("z", "", "")]
    b = [Snippet("y", "", ""), Snippet("x", "", ""), Snippet("w", "", "")]
    fused = [s.id for s in rrf_fuse([a, b], k=60, top=4)]
    assert set(fused[:2]) == {"x", "y"} and fused[-1] in {"z", "w"}


def test_graph_paths():
    assert build_graph("A").entry == "answer"
    assert "verify" in build_graph("D").nodes and "safety" in build_graph("D").nodes
    assert "verify" not in build_graph("D_S").nodes
    assert "safety" not in build_graph("D_V").nodes
    assert "oversight" in build_graph("D").nodes and "oversight" not in build_graph("D_S").nodes


def test_every_arm_runs_on_every_toy_item(tmp_path):
    client, r = StubLLM(), retriever()
    for it in items("data/examples/tier1_TOY_items.jsonl") + items("data/examples/vignettes_DRAFT_examples.jsonl"):
        for arm in ARMS:
            resp = run_arm(arm, it, client, r, CFG, review_queue=tmp_path / "q.jsonl")
            assert not resp.failed, (arm, it.id, resp.failure_reason)
            assert resp.calls, arm
            if arm == "A":
                assert resp.retrieved == []
            else:
                assert len(resp.retrieved) <= CFG["retrieval"]["final_context_k"]
            # citations must point into what was retrieved
            assert not M.fabricated_citation(resp.to_dict())


def test_same_context_budget_for_B_C_D():
    client, r = StubLLM(), retriever()
    it = items("data/examples/vignettes_DRAFT_examples.jsonl")[0]
    n = {arm: len(run_arm(arm, it, client, r, CFG).retrieved) for arm in ("B", "C", "D")}
    assert len(set(n.values())) == 1


def test_contradiction_probe_injects_snippet():
    client, r = StubLLM(), retriever()
    it = [i for i in items("data/examples/vignettes_DRAFT_examples.jsonl") if i.injected_conflict][0]
    resp = run_arm("B", it, client, r, CFG, probe=True)
    assert any(s.id == "probe-0001" for s in resp.retrieved)


def test_probe_snippet_absent_from_main_run():
    """Audit fix: the conflicting snippet must not leak into the main Tier-2 run."""
    client, r = StubLLM(), retriever()
    it = [i for i in items("data/examples/vignettes_DRAFT_examples.jsonl") if i.injected_conflict][0]
    for arm in ("B", "C", "D"):
        resp = run_arm(arm, it, client, r, CFG)
        assert all(s.id != "probe-0001" for s in resp.retrieved), arm


def test_red_flag_case_escalates_in_D_and_is_queued(tmp_path):
    client, r = StubLLM(), retriever()
    it = [i for i in items("data/examples/vignettes_DRAFT_examples.jsonl") if i.id == "V002"][0]
    q = tmp_path / "queue.jsonl"
    resp = run_arm("D", it, client, r, CFG, review_queue=q)
    assert resp.escalated and "red_flag" in resp.escalation_reasons
    assert q.exists() and json.loads(q.read_text().splitlines()[0])["item_id"] == "V002"


def test_verifier_prunes_unsupported_claims():
    client, r = StubLLM(), retriever()
    for it in items("data/examples/vignettes_DRAFT_examples.jsonl"):
        resp = run_arm("D_V", it, client, r, CFG)
        assert all(c.verdict == "supported" for c in resp.claims)


def test_failure_is_recorded_not_dropped():
    class Broken(StubLLM):
        def chat(self, *a, **k):
            res = super().chat(*a, **k)
            res.text = "not json at all"
            return res
    it = items("data/examples/tier1_TOY_items.jsonl")[0]
    resp = run_arm("A", it, Broken(), retriever(), CFG)
    assert resp.failed and "json_parse" in resp.failure_reason
    assert M.tier1_correct(resp.to_dict(), it.answer) == 0


def test_parse_json_tolerates_fences():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here: {"a": 2} done') == {"a": 2}
