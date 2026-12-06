"""Build the public data deposit (for Zenodo) from the raw run folders.

The raw run logs hold the full text of the retrieved textbook snippets, which the
authors may not redistribute. This script keeps every per-question field except
that text: each retrieved snippet is reduced to its id, textbook title, source
and retrieval score. It also adds `correct` (answer == MIRAGE key) so the deposit
can be analysed without the benchmark file, and copies run manifests and the
analysis tables unchanged.

Usage:
    python scripts/make_data_deposit.py --runs runs_phase1_kaggle \
        --results results_phase1_kaggle --items data/tier1_items.jsonl --out deposit
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

KEEP_SNIPPET = ("id", "title", "source", "score")


def scrub(rec: dict, key: dict) -> dict:
    rec = dict(rec)
    rec["retrieved"] = [{k: s.get(k) for k in KEEP_SNIPPET} for s in rec.get("retrieved") or []]
    gold = key.get(rec.get("item_id"))
    rec["correct"] = None if gold is None or rec.get("failed") else rec.get("answer") == gold
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder with main/, sc/, consistency/ run logs")
    ap.add_argument("--results", required=True, help="analysis output folder (CSV/JSON tables)")
    ap.add_argument("--items", required=True, help="frozen tier-1 item file (for the answer key)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    key = {}
    for line in open(a.items, encoding="utf-8"):
        it = json.loads(line)
        key[it["id"]] = it.get("answer")
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for log in sorted(runs.rglob("*.tier1.jsonl")):
        dest = out / "runs" / log.relative_to(runs)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(log, encoding="utf-8") as f, open(dest, "w", encoding="utf-8") as g:
            for line in f:
                if line.strip():
                    g.write(json.dumps(scrub(json.loads(line), key), ensure_ascii=False) + "\n")
                    n += 1
    for man in sorted(runs.rglob("manifest.tier1.json")):
        dest = out / "runs" / man.relative_to(runs)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(man, dest)
    res = Path(a.results)
    for f in sorted(res.rglob("*")):
        if f.is_file() and f.suffix.lower() in (".csv", ".json", ".png", ".md", ".txt"):
            dest = out / "results" / f.relative_to(res)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}"
            for p in sorted(out.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"{n} per-question records written to {out}; snippet text removed")


if __name__ == "__main__":
    main()
