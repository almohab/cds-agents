"""Tests for changes made after the simulated peer review."""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import run_all  # noqa: E402

from cdsa.llm import StubLLM  # noqa: E402
from cdsa.pipelines import run_arm  # noqa: E402
from cdsa.retrieval import Retriever, load_corpus  # noqa: E402
from cdsa.schemas import Item  # noqa: E402


def test_majority_vote_with_prespecified_tie_break(tmp_path):
    rows = [  # item 1: B,B,C -> B ; item 2: tie C/D, repeat 0 says D -> D ; item 3: all failed
        ("q1", 0, "B", False), ("q1", 1, "B", False), ("q1", 2, "C", False),
        ("q2", 0, "D", False), ("q2", 1, "C", False),
        ("q3", 0, "", True), ("q3", 1, "", True)]
    with open(tmp_path / "B.tier1.jsonl", "w") as f:
        for i, rep, ans, failed in rows:
            f.write(json.dumps({"item_id": i, "repeat": rep, "answer": ans, "failed": failed,
                                "prompt_tokens": 10, "completion_tokens": 5, "latency_s": 1.0}) + "\n")
    out = run_all.load_self_consistency(tmp_path)
    assert out["q1"]["answer"] == "B" and out["q1"]["prompt_tokens"] == 30
    assert out["q2"]["answer"] == "D"
    assert out["q3"]["failed"] and out["q3"]["answer"] == ""


def test_separate_verifier_client_is_used():
    cfg = yaml.safe_load(open(ROOT / "configs/smoke_stub.yaml"))
    cfg["retrieval"]["corpus_dir"] = str(ROOT / cfg["retrieval"]["corpus_dir"])
    r = Retriever(load_corpus(cfg["retrieval"]["corpus_dir"]), method="bm25", top_k=4)
    seen = []

    class Spy(StubLLM):
        def chat(self, system, user, **k):
            seen.append(system.split("\n")[0])
            return super().chat(system, user, **k)

    it = Item.from_dict(json.loads(open(ROOT / "data/examples/vignettes_DRAFT_examples.jsonl").readline()))
    run_arm("D_V", it, StubLLM(), r, cfg, verifier_client=Spy())
    assert seen and all(s == "ROLE: verifier" for s in seen)


def test_contradiction_probe_analysis(tmp_path):
    """Audit fix: probe runs are analysed separately from the main run."""
    import subprocess
    cfg = "configs/smoke_stub.yaml"
    out = tmp_path / "probe"
    subprocess.run([sys.executable, "-m", "cdsa.runner", "--config", cfg, "--tier", "2", "--contradiction",
                    "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
    logs = [json.loads(l) for l in open(out / "B.tier2.jsonl")]
    assert logs and all(any(s["id"] == "probe-0001" for s in r["retrieved"]) for r in logs)
    res = {"_tables": {}}
    run_all.analyse_contradiction(out, None, None, 200, 0, res)
    arms = {r["arm"] for r in res["contradiction"]["summary"]}
    assert {"B", "C", "D_V", "D_S", "D"} <= arms
