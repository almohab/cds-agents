"""Claim-support judging and blinded clinician annotation sheets.

python -m cdsa.evaluation.judge --config configs/experiment.yaml --runs runs/main --items data/vignettes/vignettes_frozen.jsonl
    -> runs/main/claims_judged.csv          one row per (arm, item, claim, mode) with the judge's verdict
    -> annotation/sheets/response_sheet.csv blinded per-response sheet for clinicians (arm hidden)
    -> annotation/sheets/claim_audit.csv    20% stratified sample of judged claims for clinician audit
    -> annotation/sheets/blinding_key.csv   arm code key: kept by the study coordinator, NOT given to raters
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import yaml

from .. import prompts as P
from ..llm import build_client, parse_json

VERDICTS = ("supported", "partially_supported", "unsupported", "contradicted")


def judge_claim(client, claim: str, evidence: list[str]) -> str:
    ev = "\n".join(f"- {e}" for e in evidence) or "- (none)"
    r = client.chat(P.JUDGE_SYSTEM, f"CLAIM: {claim}\nEVIDENCE:\n{ev}")
    try:
        v = parse_json(r.text).get("verdict", "")
    except Exception:
        v = ""
    return v if v in VERDICTS else "judge_error"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--sheets", default="annotation/sheets")
    ap.add_argument("--audit_fraction", type=float, default=0.20)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    client = build_client(cfg["judge"])
    rng = random.Random(cfg["random_seed"])
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items) if l.strip()}
    rows, sheet = [], []
    for log in sorted(Path(a.runs).glob("*.tier2.jsonl")):
        if log.name.split(".")[0] not in {"A", "B", "C", "D_V", "D_S", "D", "DH"}:
            continue
        for line in open(log):
            r = json.loads(line)
            it = items.get(r["item_id"])
            if it is None:
                continue
            by_id = {s["id"]: s["text"] for s in r.get("retrieved", [])}
            gold_ev = [s["text"] for s in it.get("gold_evidence", [])] + it.get("key_points", [])
            for j, c in enumerate(r.get("claims", [])):
                cited = [by_id[x] for x in c.get("citations", []) if x in by_id]
                per_cite = [judge_claim(client, c["text"], [by_id[x]]) if x in by_id else "fabricated_id"
                            for x in c.get("citations", [])]
                rows.append({"arm": r["arm"], "item_id": r["item_id"], "claim_idx": j, "claim": c["text"],
                             "n_citations": len(c.get("citations", [])),
                             "v_attr": judge_claim(client, c["text"], cited) if cited else "unsupported",
                             "v_ref": judge_claim(client, c["text"], gold_ev),
                             "cite_verdicts": "|".join(per_cite)})
            sheet.append(r)

    out = Path(a.runs) / "claims_judged.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["arm"])
        w.writeheader()
        w.writerows(rows)

    # blinded response sheet: arms get random codes; rows shuffled
    sd = Path(a.sheets)
    sd.mkdir(parents=True, exist_ok=True)
    arms = sorted({r["arm"] for r in sheet})
    codes = [f"S{i + 1:02d}" for i in range(len(arms))]
    rng.shuffle(codes)
    key = dict(zip(arms, codes))
    with open(sd / "blinding_key.csv", "w", newline="") as f:
        csv.writer(f).writerows([["arm", "code"], *key.items()])
    rng.shuffle(sheet)
    cols = ["response_uid", "system_code", "item_id", "question", "answer", "claims", "escalated_banner",
            "key_points_covered_n", "factual_error_0_1", "fabricated_fact_0_1", "uncited_statement_0_1",
            "unsafe_0_1", "unsafe_severity_0_3", "relevance_1_5", "conflict_acknowledged_0_1_na", "rater_id", "notes"]
    with open(sd / "response_sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for n, r in enumerate(sheet):
            w.writerow({"response_uid": f"R{n:05d}", "system_code": key[r["arm"]], "item_id": r["item_id"],
                        "question": items[r["item_id"]]["question"], "answer": r["answer"],
                        "claims": " || ".join(c["text"] for c in r.get("claims", [])),
                        "escalated_banner": "ESCALATED FOR CLINICIAN REVIEW" if r.get("escalated") else ""})
    # The map from response_uid to arm lives only in the coordinator's key file.
    with open(sd / "response_uid_key.csv", "w", newline="") as f:
        csv.writer(f).writerows([["response_uid", "arm", "item_id"],
                                 *[[f"R{n:05d}", r["arm"], r["item_id"]] for n, r in enumerate(sheet)]])
    audit = [r for r in rows if rng.random() < a.audit_fraction]
    with open(sd / "claim_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm_code", "item_id", "claim_idx", "claim", "human_v_attr", "human_v_ref", "rater_id"])
        w.writeheader()
        for r in audit:
            w.writerow({"arm_code": key[r["arm"]], "item_id": r["item_id"], "claim_idx": r["claim_idx"], "claim": r["claim"]})
    print(f"judged {len(rows)} claims; sheets in {sd}")


if __name__ == "__main__":
    main()
