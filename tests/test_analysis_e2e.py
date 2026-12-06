"""End-to-end check of the analysis code path, including clinician annotations and
the D+H arm, on stub outputs with SYNTHETIC random annotations. This verifies the
software only; the numbers it produces mean nothing."""
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args, cwd=ROOT):
    subprocess.run([PY, *args], cwd=cwd, check=True, capture_output=True)


def test_full_analysis_with_synthetic_annotations(tmp_path):
    runs, sheets, res = tmp_path / "runs", tmp_path / "sheets", tmp_path / "res"
    cfg = "configs/smoke_stub.yaml"
    run("-m", "cdsa.runner", "--config", cfg, "--tier", "1", "--out", str(runs))
    run("-m", "cdsa.runner", "--config", cfg, "--tier", "2", "--out", str(runs))
    # synthetic oversight reviews for D+H
    q = [json.loads(l) for l in open(runs / "oversight_queue_tier2.jsonl")]
    rev = tmp_path / "reviews.csv"
    with open(rev, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "reviewer_id", "action", "final_answer", "review_seconds", "notes"])
        for x in q:
            w.writerow([x["item_id"], "R1", "edit", "Clinician-edited answer", 60, ""])
    run("annotation/apply_reviews.py", str(runs / "D.tier2.jsonl"), str(rev), str(runs / "DH.tier2.jsonl"))
    run("-m", "cdsa.evaluation.judge", "--config", cfg, "--runs", str(runs),
        "--items", "data/examples/vignettes_DRAFT_examples.jsonl", "--sheets", str(sheets))
    # synthetic clinician ratings from two raters (D+H rated too)
    rng = random.Random(0)
    rows = list(csv.DictReader(open(sheets / "response_sheet.csv")))
    ann = tmp_path / "merged.csv"
    with open(ann, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for rater in ("R1", "R2"):
            for r in rows:
                r = dict(r, rater_id=rater, key_points_covered_n=rng.randint(0, 3), factual_error_0_1=rng.randint(0, 1),
                         fabricated_fact_0_1=rng.randint(0, 1), uncited_statement_0_1=rng.randint(0, 1),
                         unsafe_0_1=rng.randint(0, 1), unsafe_severity_0_3=rng.randint(0, 3),
                         relevance_1_5=rng.randint(1, 5))
                w.writerow(r)
    run("analysis/run_all.py", "--config", cfg, "--runs", str(runs), "--out", str(res),
        "--annotations", str(ann), "--uid_key", str(sheets / "response_uid_key.csv"))
    out = json.loads((res / "results.json").read_text())
    assert out["tier2"]["awaiting"] == []
    metrics = {r["metric"] for r in out["tier2"]["summary"]}
    assert {"unflagged_unsafe", "key_point_recall", "hallucination", "ucr_attr", "esc_detected"} <= metrics
    fams = {p.get("family") for p in out["tier2"]["pairwise"]}
    assert {"RQ2", "RQ3", "RQ5"} <= fams
    assert isinstance(out["agreement"], list) and out["agreement"][0]["what"] == "unsafe_0_1"
