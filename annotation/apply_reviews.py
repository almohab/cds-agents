"""Build the D+H arm (RQ5) from clinician reviews of D's escalated cases.

python annotation/apply_reviews.py runs/main/D.tier2.jsonl annotation/completed/oversight_reviews.csv runs/main/DH.tier2.jsonl

oversight_reviews.csv columns: item_id, reviewer_id, action (approve|edit|reject),
final_answer, review_seconds, notes.
Non-escalated responses are copied unchanged (the clinician never saw them), so
D+H differs from D only where the oversight gate fired.
"""
from __future__ import annotations

import csv
import json
import sys


def main(d_log, reviews_csv, out_log):
    reviews = {r["item_id"]: r for r in csv.DictReader(open(reviews_csv))}
    n_esc = n_rev = 0
    with open(out_log, "w") as out:
        for line in open(d_log):
            r = json.loads(line)
            r["arm"] = "DH"
            if r.get("escalated"):
                n_esc += 1
                rv = reviews.get(r["item_id"])
                if rv is None:
                    r["failed"], r["failure_reason"] = True, "escalated but no clinician review recorded"
                else:
                    n_rev += 1
                    if rv["action"] in ("edit", "reject"):
                        r["answer"] = rv["final_answer"]
                        r["claims"] = []      # clinician text is evaluated as a whole by raters
                    r["oversight"] = {"action": rv["action"], "review_seconds": float(rv.get("review_seconds") or "nan"),
                                      "reviewer_id": rv["reviewer_id"]}
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"escalated={n_esc} reviewed={n_rev} -> {out_log}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
