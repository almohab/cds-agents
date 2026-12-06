"""Fill a manuscript template from the analysis outputs (no value is typed by hand).

    python analysis/fill_manuscript.py --results results_phase1_full --template T.md --out M.md

Every {{key}} in the template is replaced by a value computed from
t1_accuracy.csv, t1_pairwise.csv, consistency.csv, results.json and phase1_run_info.json.
The script stops with an error if any key is missing, so no placeholder can survive silently.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

ARMS = ["A", "B", "C", "D_V", "D_S", "D", "B_SC5"]


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}"


def num(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def pval(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def keys_from(results: Path) -> dict:
    k = {}
    acc = pd.read_csv(results / "t1_accuracy.csv").set_index("arm")
    for a in ARMS:
        if a not in acc.index:
            continue
        r = acc.loc[a]
        t = a.replace("_", "")
        k[f"n_{t}"] = str(int(r["n"]))
        k[f"k_{t}"] = str(int(r["correct"]))
        k[f"acc_{t}"] = pct(r["accuracy"])
        k[f"ci_{t}"] = f"{pct(r['ci_lo'])}–{pct(r['ci_hi'])}"
        k[f"fail_{t}"] = str(int(r["failed_calls"]))
        k[f"abst_{t}"] = str(int(r["abstained"]))
        if "escalated" in r and not pd.isna(r["escalated"]):
            k[f"esc_{t}"] = f"{int(r['escalated'])} ({pct(r['escalated'] / r['n'])})"
            k[f"escwrong_{t}"] = pct(r.get("escalated_among_wrong"))
            k[f"escright_{t}"] = pct(r.get("escalated_among_right"))
            k[f"accne_{t}"] = pct(r.get("acc_not_escalated"))
            k[f"nne_{t}"] = str(int(r.get("n_not_escalated", 0)))
        k[f"brier_{t}"] = num(r["brier"], 3)
        k[f"ece_{t}"] = num(r["ece"], 3)
        k[f"auroc_{t}"] = num(r["auroc"], 2)
        k[f"conf_{t}"] = str(int(r["confidence_reported"]))
        k[f"lat_{t}"] = num(r["median_latency_s"], 1)
        k[f"latiqr_{t}"] = f"{num(r['latency_q25'], 1)}–{num(r['latency_q75'], 1)}"
        k[f"tok_{t}"] = f"{r['median_tokens']:,.0f}"
        k[f"calls_{t}"] = num(r["median_calls"], 0)
    pw = pd.read_csv(results / "t1_pairwise.csv")
    for _, r in pw.iterrows():
        comp = r["comparison"]                    # e.g. "C vs A"
        t = re.sub(r"[^A-Za-z0-9]", "", comp.replace(" vs ", "_vs_").replace("_vs_", "v"))
        metric = r.get("metric") if isinstance(r.get("metric"), str) else "acc"
        if metric == "acc":
            k[f"d_{t}"] = f"{100 * r['diff']:+.1f}"
            k[f"dci_{t}"] = f"{100 * r['diff_ci_lo']:+.1f} to {100 * r['diff_ci_hi']:+.1f}"
            k[f"bc_{t}"] = f"{int(r['c'])} / {int(r['b'])}" if not pd.isna(r.get("b")) else "n/a"
            k[f"p_{t}"] = pval(r["p_exact"])
            k[f"pm_{t}"] = pval(r.get("p_midp"))
            k[f"ph_{t}"] = pval(r.get("p_holm")) if not pd.isna(r.get("p_holm", float("nan"))) else "—"
        else:
            m = "lat" if metric == "latency_s" else "tok"
            d = 1 if m == "lat" else 0
            k[f"{m}d_{t}"] = f"{r['mean_diff']:+.{d}f}"
            k[f"{m}dci_{t}"] = f"{r['diff_ci_lo']:+.{d}f} to {r['diff_ci_hi']:+.{d}f}"
            k[f"{m}p_{t}"] = pval(r["p_wilcoxon"])
    cons = results / "consistency.csv"
    if cons.exists():
        c = pd.read_csv(cons).set_index("arm")
        for a in c.index:
            t = a.replace("_", "")
            k[f"modal_{t}"] = pct(c.loc[a, "modal_agreement"])
            k[f"kappa_{t}"] = num(c.loc[a, "fleiss_kappa"], 2)
            k[f"consn_{t}"] = str(int(c.loc[a, "n_items"]))
            k[f"consr_{t}"] = str(int(c.loc[a, "repeats"]))
    res = json.loads((results / "results.json").read_text())
    q = res.get("tier1", {}).get("cochran_q", {})
    if isinstance(q, dict):
        k["cochranq"] = num(float(q.get("Q", q.get("statistic", float("nan")))), 1)
        k["cochranp"] = pval(float(q.get("p", q.get("p_value", float("nan")))))
        k["cochrandf"] = str(q.get("df", "n/a"))
    info = results / "phase1_run_info.json"
    if info.exists():
        j = json.loads(info.read_text())
        k["run_hours"] = num(float(j.get("hours", float("nan"))), 1)
        k["run_complete"] = "complete" if j.get("complete") else "INCOMPLETE"
    for key in list(k):
        if key.split("_")[0] in ("d", "dci", "latd", "latdci", "tokd", "tokdci"):
            k[key] = k[key].replace("-", "\u2212")
    return k


def fill(template: str, keys: dict, allow_missing: bool = False) -> str:
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", template)) - set(keys))
    if missing and allow_missing:
        keys = dict(keys, **{m: "pending" for m in missing})
        print(f"{len(missing)} values marked pending")
    elif missing:
        raise SystemExit(f"missing values for: {', '.join(missing)}")
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: keys[m.group(1)], template)
    return out.replace("= <", "< ")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump_keys", action="store_true")
    ap.add_argument("--allow_missing", action="store_true", help="interim draft only: missing values become 'pending'")
    a = ap.parse_args(argv)
    keys = keys_from(Path(a.results))
    if a.dump_keys:
        print(json.dumps(keys, indent=1))
    Path(a.out).write_text(fill(Path(a.template).read_text(encoding="utf-8"), keys, a.allow_missing), encoding="utf-8")
    print(f"filled {a.out} ({len(keys)} values)")


if __name__ == "__main__":
    main()
