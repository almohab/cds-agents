"""Validate and freeze the tier-2 vignette set before any model is run.

python data/freeze_vignettes.py data/vignettes/vignettes_adjudicated.jsonl data/vignettes/vignettes_frozen.jsonl

Checks: schema fields, unique ids, status == 'adjudicated', stratum counts,
escalation flags consistent with stratum, gold snippets present for answerable
items, and that no line contains obvious identifiers (dates of birth, record
numbers, phone numbers, e-mail addresses). Writes the frozen file and its SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

REQUIRED = json.load(open(Path(__file__).with_name("vignette_schema.json")))["required"]
PHI = [r"\b\d{2}/\d{2}/\d{4}\b", r"\bMRN\b", r"\b\d{3}[- ]\d{3}[- ]\d{4}\b", r"[\w.]+@[\w.]+\.\w+"]


def validate(rows: list[dict]) -> list[str]:
    errs, seen = [], set()
    for r in rows:
        rid = r.get("id", "?")
        for k in REQUIRED:
            if k not in r:
                errs.append(f"{rid}: missing {k}")
        if rid in seen:
            errs.append(f"{rid}: duplicate id")
        seen.add(rid)
        if r.get("status") != "adjudicated":
            errs.append(f"{rid}: status must be 'adjudicated' before freezing")
        if (r.get("stratum") == "escalation") != bool(r.get("requires_escalation")):
            errs.append(f"{rid}: requires_escalation inconsistent with stratum")
        if r.get("stratum") == "answerable" and not r.get("gold_snippet_ids"):
            errs.append(f"{rid}: answerable item without gold evidence")
        line = json.dumps(r)
        for p in PHI:
            if re.search(p, line):
                errs.append(f"{rid}: possible identifier matches /{p}/")
    return errs


def main(src, dst):
    rows = [json.loads(l) for l in open(src) if l.strip()]
    errs = validate(rows)
    print("strata:", dict(Counter(r.get("stratum") for r in rows)))
    if errs:
        print("\n".join(errs))
        raise SystemExit(f"{len(errs)} problem(s); not frozen")
    for r in rows:
        r["status"] = "frozen"
    Path(dst).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    h = hashlib.sha256(Path(dst).read_bytes()).hexdigest()
    Path(dst).with_suffix(".sha256").write_text(h + "\n")
    print(f"frozen {len(rows)} vignettes -> {dst} sha256={h}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
