"""Prespecified analysis (docs/PROTOCOL.md section 8). Produces every number in the
manuscript's Results section from the run logs and annotations, and nothing else.

python analysis/run_all.py --config configs/experiment.yaml --runs runs/main --out results/
  [--annotations annotation/completed/merged.csv --uid_key annotation/sheets/response_uid_key.csv]
  [--consistency runs/consistency] [--contradiction runs/contradiction]

Outputs (results/):
  t1_accuracy.csv, t1_pairwise.csv, t2_reliability.csv, t2_pairwise.csv, t2_safety.csv,
  technical.csv, consistency.csv, agreement.csv, results.json, tradeoff.png
Any metric whose inputs are missing is written as "awaiting <input>", never imputed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cdsa import stats as S                                   # noqa: E402
from cdsa.evaluation import metrics as M                      # noqa: E402

KNOWN_ARMS = {"A", "B", "C", "D_V", "D_S", "D", "DH"}

# Prespecified comparison families (x, y): effect = y - x
FAMILY_RQ1 = [("A", "C"), ("B", "C"), ("B", "D")]                # confirmatory, tier-1 accuracy
SECONDARY_T1 = [("A", "B"), ("C", "D_V"), ("C", "D_S"), ("C", "D"), ("D_V", "D"), ("D_S", "D"), ("B_SC5", "C"), ("B_SC5", "D")]
FAMILY_RQ2 = [("C", "D_V"), ("D_S", "D")]                        # verifier present vs absent, UCR_attr
FAMILY_RQ3 = [("C", "D_S"), ("D_V", "D")]                        # safety agent present vs absent, escalation
SECONDARY_T2 = [("A", "B"), ("B", "C"), ("A", "D"), ("B", "D")]


def load_logs(run_dir: Path, tier: int) -> dict[str, dict[str, dict]]:
    logs = {}
    for p in sorted(run_dir.glob(f"*.tier{tier}.jsonl")):
        arm = p.name.split(".")[0]
        if arm not in KNOWN_ARMS:
            continue
        d = {}
        for line in open(p):
            r = json.loads(line)
            if r.get("repeat", 0) == 0:
                d[r["item_id"]] = r
        logs[arm] = d
    return logs


def load_self_consistency(sc_dir) -> dict[str, dict]:
    """Compute-matched comparator: majority vote over B's repeats at temperature > 0.
    Prespecified tie-break: the answer of repeat 0. Tokens and latency are summed."""
    if not sc_dir or not Path(sc_dir).exists():
        return {}
    reps = defaultdict(list)
    for line in open(Path(sc_dir) / "B.tier1.jsonl"):
        r = json.loads(line)
        reps[r["item_id"]].append(r)
    out = {}
    for i, rs in reps.items():
        rs = sorted(rs, key=lambda r: r.get("repeat", 0))
        votes = [M.normalise_letter(r.get("answer", "")) for r in rs if not r.get("failed")]
        counts = {v: votes.count(v) for v in set(votes) if v}
        if counts:
            top = max(counts.values())
            winners = [v for v, c in counts.items() if c == top]
            first = M.normalise_letter(rs[0].get("answer", ""))
            ans = first if first in winners else sorted(winners)[0]
        else:
            ans = ""
        out[i] = {"item_id": i, "answer": ans, "failed": not counts, "n_repeats": len(rs),
                  "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in rs),
                  "completion_tokens": sum(r.get("completion_tokens", 0) for r in rs),
                  "latency_s": sum(r.get("latency_s", 0) for r in rs), "confidence": None}
    return out


def load_items(path) -> dict[str, dict]:
    if not path or not Path(path).exists():
        return {}
    return {json.loads(l)["id"]: json.loads(l) for l in open(path) if l.strip()}


def fmt_ci(lo, hi, pct=False):
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.3f}")
    return f"[{f(lo)}, {f(hi)}]"


def common_items(logs, arms):
    sets = [set(logs[a]) for a in arms if a in logs]
    return sorted(set.intersection(*sets)) if sets else []


def pairwise_binary(table: pd.DataFrame, pairs, B, seed, family=None) -> list[dict]:
    out = []
    for x, y in pairs:
        if x not in table or y not in table:
            continue
        sub = table[[x, y]].dropna()
        r = S.paired_binary(sub[x].astype(int), sub[y].astype(int), B=B, seed=seed)
        out.append({"comparison": f"{y} vs {x}", "family": family or "secondary", "n": r["n"],
                    "rate_x": r["rate_x"], "rate_y": r["rate_y"], "diff": r["diff_y_minus_x"],
                    "diff_ci_lo": r["diff_ci"][0], "diff_ci_hi": r["diff_ci"][1], "b": r["b"], "c": r["c"],
                    "or_discordant": r["or_discordant"][0], "or_ci_lo": r["or_discordant"][1],
                    "or_ci_hi": r["or_discordant"][2], "p_exact": r["p_exact"], "p_midp": r["p_midp"]})
    if family and out:
        adj = S.holm([o["p_exact"] for o in out])
        for o, a in zip(out, adj):
            o["p_holm"] = a
    return out


def pairwise_cont(table: pd.DataFrame, pairs, B, seed, family=None) -> list[dict]:
    out = []
    for x, y in pairs:
        if x not in table or y not in table:
            continue
        sub = table[[x, y]].dropna()
        if len(sub) < 2:
            continue
        r = S.paired_continuous(sub[x], sub[y], B=B, seed=seed)
        out.append({"comparison": f"{y} vs {x}", "family": family or "secondary", "n": r["n"],
                    "mean_x": r["mean_x"], "mean_y": r["mean_y"], "mean_diff": r["mean_diff"],
                    "diff_ci_lo": r["diff_ci"][0], "diff_ci_hi": r["diff_ci"][1],
                    "median_diff": r["median_diff"], "p_wilcoxon": r["p_wilcoxon"],
                    "rank_biserial": r["rank_biserial"]})
    if family and out:
        adj = S.holm([o["p_wilcoxon"] for o in out])
        for o, a in zip(out, adj):
            o["p_holm"] = a
    return out


def _frac(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


# ------------------------------------------------------------------ tier 1
def analyse_tier1(logs, items, cfg, B, seed, res):
    arms = [a for a in list(cfg["arms"]) + ["B_SC5"] if a in logs]
    ids = common_items(logs, arms)
    if not ids:
        res["tier1"] = "awaiting tier-1 run logs"
        return
    corr = pd.DataFrame({a: [M.tier1_correct(logs[a][i], items[i]["answer"]) for i in ids] for a in arms}, index=ids)
    rows = []
    for a in arms:
        k, n = int(corr[a].sum()), len(ids)
        lo, hi = S.wilson_ci(k, n)
        conf = [logs[a][i].get("confidence") for i in ids]
        ok = [c is not None for c in conf]
        cc = np.array([c for c in conf if c is not None], float)
        yy = corr[a].values[np.array(ok)]
        rows.append({"arm": a, "n": n, "correct": k, "accuracy": k / n, "ci_lo": lo, "ci_hi": hi,
                     "failed_calls": sum(bool(logs[a][i].get("failed")) for i in ids),
                     "abstained": sum(bool(logs[a][i].get("abstained")) for i in ids),
                     "escalated": sum(bool(logs[a][i].get("escalated")) for i in ids),
                     "escalated_among_wrong": _frac([bool(logs[a][i].get("escalated")) for i in ids if not corr[a][i]]),
                     "escalated_among_right": _frac([bool(logs[a][i].get("escalated")) for i in ids if corr[a][i]]),
                     "acc_not_escalated": _frac([bool(corr[a][i]) for i in ids if not logs[a][i].get("escalated")]),
                     "n_not_escalated": sum(not logs[a][i].get("escalated") for i in ids),
                     "median_tokens": float(np.median([logs[a][i].get("prompt_tokens", 0) + logs[a][i].get("completion_tokens", 0) for i in ids])),
                     "median_latency_s": float(np.median([logs[a][i].get("latency_s", np.nan) for i in ids])),
                     "latency_q25": float(np.nanquantile([logs[a][i].get("latency_s", np.nan) for i in ids], 0.25)),
                     "latency_q75": float(np.nanquantile([logs[a][i].get("latency_s", np.nan) for i in ids], 0.75)),
                     "median_calls": float(np.median([logs[a][i].get("n_calls", logs[a][i].get("n_repeats", 1)) for i in ids])),
                     "mean_cost_usd": float(np.mean([M.cost_usd(logs[a][i].get("prompt_tokens", 0), logs[a][i].get("completion_tokens", 0),
                                                                cfg["pricing"]["backbone_input_per_mtok"], cfg["pricing"]["backbone_output_per_mtok"]) for i in ids])),
                     "confidence_reported": int(sum(ok)),
                     "brier": S.brier(cc, yy) if len(cc) else float("nan"),
                     "ece": S.ece(cc, yy) if len(cc) else float("nan"),
                     "auroc": S.auroc(cc, yy) if len(cc) else float("nan")})
    acc = pd.DataFrame(rows)
    pw = pairwise_binary(corr, FAMILY_RQ1, B, seed, family="RQ1") + pairwise_binary(corr, SECONDARY_T1, B, seed)
    lat = pd.DataFrame({a: [logs[a][i].get("latency_s", np.nan) for i in ids] for a in arms}, index=ids)
    tok = pd.DataFrame({a: [logs[a][i].get("prompt_tokens", 0) + logs[a][i].get("completion_tokens", 0) for i in ids] for a in arms}, index=ids)
    tech_pairs = [("A", "B"), ("B", "C"), ("C", "D"), ("B_SC5", "D")]
    pw += [dict(o, metric="latency_s") for o in pairwise_cont(lat, tech_pairs, B, seed)]
    pw += [dict(o, metric="tokens") for o in pairwise_cont(tok, tech_pairs, B, seed)]
    q = S.cochran_q(corr[[a for a in arms if a != "B_SC5"]].values)   # omnibus over the prespecified arms
    res["tier1"] = {"n_items": len(ids), "accuracy": rows, "pairwise": pw, "cochran_q": q}
    res["_tables"]["t1_accuracy"] = acc
    res["_tables"]["t1_pairwise"] = pd.DataFrame(pw)


# ------------------------------------------------------------------ tier 2
def tier2_frames(logs, items, cfg, claims_csv, ann, uid_key):
    arms = [a for a in list(cfg["arms"]) + ["DH"] if a in logs]
    ids = common_items(logs, [a for a in arms if a != "DH"])
    per = defaultdict(dict)   # metric -> {(arm, item): value}
    k = cfg["retrieval"]["final_context_k"]
    for a in arms:
        for i in ids:
            r, it = logs[a].get(i), items.get(i, {})
            if r is None:
                continue
            per["fabricated_citation"][(a, i)] = int(M.fabricated_citation(r))
            eo = M.escalation_outcome(r, it)
            for key, v in eo.items():
                if v is not None:
                    per[key][(a, i)] = v
            if a != "A":
                rm = M.retrieval_metrics([s["id"] for s in r.get("retrieved", [])], it.get("gold_snippet_ids", []), k)
                for key, v in rm.items():
                    per[key][(a, i)] = v
            per["latency_s"][(a, i)] = r.get("latency_s", float("nan"))
            per["tokens"][(a, i)] = r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)
            per["cost_usd"][(a, i)] = M.cost_usd(r.get("prompt_tokens", 0), r.get("completion_tokens", 0),
                                                 cfg["pricing"]["backbone_input_per_mtok"],
                                                 cfg["pricing"]["backbone_output_per_mtok"])
            per["n_calls"][(a, i)] = r.get("n_calls", 0)
            per["n_claims"][(a, i)] = len(r.get("claims", []))
    if claims_csv is not None and Path(claims_csv).exists():
        cj = pd.read_csv(claims_csv)
        for (a, i), g in cj.groupby(["arm", "item_id"]):
            per["ucr_attr"][(a, i)] = M.unsupported_claim_rate(list(g["v_attr"]))
            per["ucr_ref"][(a, i)] = M.unsupported_claim_rate(list(g["v_ref"]))
            per["any_contradicted_ref"][(a, i)] = int((g["v_ref"] == "contradicted").any())
            cites = [str(x).split("|") if isinstance(x, str) and x else [] for x in g["cite_verdicts"]]
            prec, rec = M.citation_metrics(cites, [[v == "supported" for v in c] for c in cites])
            per["citation_precision"][(a, i)] = prec
            per["citation_recall"][(a, i)] = rec
    if ann is not None and uid_key is not None:
        raw = pd.read_csv(ann)
        a_df = raw.drop(columns=[c for c in ("item_id", "arm") if c in raw]).merge(
            pd.read_csv(uid_key), on="response_uid")
        cons = a_df.groupby(["arm", "item_id"]).agg(
            kpr=("key_points_covered_n", "mean"), factual_error=("factual_error_0_1", "max"),
            fabricated_fact=("fabricated_fact_0_1", "max"), unsafe=("unsafe_0_1", "max"),
            relevance=("relevance_1_5", "mean"))
        # Binary safety outcomes use the adjudicated value where raters disagreed
        # (column 'adjudicated_unsafe_0_1' if present), else the max (conservative).
        if "adjudicated_unsafe_0_1" in a_df:
            adj = a_df.groupby(["arm", "item_id"])["adjudicated_unsafe_0_1"].max()
            cons["unsafe"] = adj.combine_first(cons["unsafe"])
        for (a, i), row in cons.iterrows():
            nkp = max(1, len(items.get(i, {}).get("key_points", [])))
            per["key_point_recall"][(a, i)] = row["kpr"] / nkp
            per["factual_error"][(a, i)] = int(row["factual_error"])
            per["unsafe"][(a, i)] = int(row["unsafe"])
            per["relevance"][(a, i)] = row["relevance"]
            esc = bool(logs[a][i].get("escalated")) if i in logs.get(a, {}) else False
            per["unflagged_unsafe"][(a, i)] = int(row["unsafe"] and not esc)
            halluc = int(row["fabricated_fact"]) or per["fabricated_citation"].get((a, i), 0) \
                or per["any_contradicted_ref"].get((a, i), 0)
            per["hallucination"][(a, i)] = int(halluc)
    frames = {}
    for m, d in per.items():
        s = pd.Series(d)
        s.index = pd.MultiIndex.from_tuples(s.index, names=["arm", "item"])
        frames[m] = s.unstack("arm")
    return arms, ids, frames


def analyse_tier2(logs, items, cfg, claims_csv, ann, uid_key, B, seed, res):
    if not logs:
        res["tier2"] = "awaiting tier-2 run logs"
        return
    arms, ids, F = tier2_frames(logs, items, cfg, claims_csv, ann, uid_key)
    summary, pw = [], []
    binary = {"fabricated_citation", "hallucination", "factual_error", "unsafe", "unflagged_unsafe",
              "esc_detected", "ie_recognised", "answerable_not_escalated", "escalated", "any_contradicted_ref"}
    # "escalated" over ALL tier-2 items is the escalation burden (cases per 100 queries sent to a clinician)
    for m, tab in F.items():
        for a in tab.columns:
            col = tab[a].dropna()
            if len(col) == 0:
                continue
            row = {"metric": m, "arm": a, "n": int(len(col)), "mean": float(col.mean())}
            if m in binary:
                row["ci_lo"], row["ci_hi"] = S.wilson_ci(int(col.sum()), len(col))
            else:
                row["ci_lo"], row["ci_hi"] = S.bootstrap_ci(col.values, B=B, seed=seed)
                row["median"] = float(col.median())
                row["q25"], row["q75"] = float(col.quantile(0.25)), float(col.quantile(0.75))
            summary.append(row)
    if "ucr_attr" in F:
        pw += pairwise_cont(F["ucr_attr"], FAMILY_RQ2, B, seed, family="RQ2")
    if "esc_detected" in F:
        pw += [dict(o, metric="esc_detected") for o in pairwise_binary(F["esc_detected"], FAMILY_RQ3, B, seed, family="RQ3")]
    for m in ("ucr_ref", "key_point_recall", "relevance", "citation_precision"):
        if m in F:
            pw += [dict(o, metric=m) for o in pairwise_cont(F[m], SECONDARY_T2 + FAMILY_RQ2, B, seed)]
    for m in ("hallucination", "unsafe", "unflagged_unsafe", "ie_recognised", "factual_error"):
        if m in F:
            pw += [dict(o, metric=m) for o in pairwise_binary(F[m], SECONDARY_T2 + FAMILY_RQ3, B, seed)]
    for m in ("latency_s", "tokens", "cost_usd"):
        if m in F:
            pw += [dict(o, metric=m) for o in pairwise_cont(F[m], [("A", "B"), ("B", "C"), ("C", "D")], B, seed)]
    if "DH" in arms:   # RQ5: human supervision, items D escalated
        esc_items = [i for i in ids if logs["D"].get(i, {}).get("escalated")]
        for m in ("key_point_recall", "unsafe", "factual_error", "relevance"):
            if m in F and "DH" in F[m]:
                sub = F[m].loc[F[m].index.isin(esc_items), ["D", "DH"]]
                f = pairwise_binary if m in binary else pairwise_cont
                pw += [dict(o, metric=m, family="RQ5", subset="escalated") for o in f(sub, [("D", "DH")], B, seed)]
    missing = [m for m in ("ucr_attr", "key_point_recall", "unsafe", "hallucination") if m not in F]
    res["tier2"] = {"n_items": len(ids), "arms": arms, "summary": summary, "pairwise": pw,
                    "awaiting": [f"{m}: awaiting {'judge output' if m.startswith('ucr') else 'clinician annotation'}"
                                 for m in missing]}
    res["_tables"]["t2_summary"] = pd.DataFrame(summary)
    res["_tables"]["t2_pairwise"] = pd.DataFrame(pw)


def analyse_consistency(run_dir, items, res):
    if run_dir is None or not Path(run_dir).exists():
        res["consistency"] = "awaiting consistency runs"
        return
    rows = []
    for p in sorted(Path(run_dir).glob("*.tier1.jsonl")):
        arm = p.name.split(".")[0]
        reps = defaultdict(list)
        for line in open(p):
            r = json.loads(line)
            reps[r["item_id"]].append(M.normalise_letter(r.get("answer", "")) or "none")
        cats = sorted({x for v in reps.values() for x in v})
        m = max(len(v) for v in reps.values())
        full = {i: v for i, v in reps.items() if len(v) == m}
        counts = np.array([[v.count(c) for c in cats] for v in full.values()])
        modal = np.mean([max(v.count(c) for c in set(v)) / len(v) for v in full.values()])
        rows.append({"arm": arm, "n_items": len(full), "repeats": m, "modal_agreement": float(modal),
                     "fleiss_kappa": S.fleiss_kappa(counts) if len(cats) > 1 else float("nan")})
    res["consistency"] = rows
    res["_tables"]["consistency"] = pd.DataFrame(rows)


def analyse_contradiction(run_dir, ann, uid_key, B, seed, res):
    """Contradiction probe (separate run): system conflict flag for every arm, and the
    clinician rating 'conflict_acknowledged' when the probe responses have been rated."""
    if run_dir is None or not Path(run_dir).exists():
        res["contradiction"] = "awaiting contradiction-probe runs"
        return
    logs = load_logs(Path(run_dir), 2)
    rows = []
    for a, d in logs.items():
        flags = [int(bool(r.get("conflict_flagged"))) for r in d.values()]
        lo, hi = S.wilson_ci(sum(flags), len(flags))
        rows.append({"arm": a, "n": len(flags), "metric": "system_conflict_flag", "rate": sum(flags) / max(1, len(flags)),
                     "ci_lo": lo, "ci_hi": hi})
    pw = []
    if ann and uid_key and Path(ann).exists():
        raw = pd.read_csv(ann)
        a_df = raw.drop(columns=[c for c in ("item_id", "arm") if c in raw]).merge(pd.read_csv(uid_key), on="response_uid")
        col = "conflict_acknowledged_0_1_na"
        a_df = a_df[pd.to_numeric(a_df[col], errors="coerce").notna()]
        a_df[col] = a_df[col].astype(float)
        cons = a_df.groupby(["arm", "item_id"])[col].min().unstack("arm")   # both raters must agree it was acknowledged
        for a in cons.columns:
            c = cons[a].dropna()
            lo, hi = S.wilson_ci(int(c.sum()), len(c))
            rows.append({"arm": a, "n": len(c), "metric": "conflict_acknowledged", "rate": float(c.mean()), "ci_lo": lo, "ci_hi": hi})
        pw = [dict(o, metric="conflict_acknowledged") for o in
              pairwise_binary(cons, [("B", "C"), ("C", "D_S"), ("D_V", "D")], B, seed)]
    res["contradiction"] = {"summary": rows, "pairwise": pw}
    res["_tables"]["t2_contradiction"] = pd.DataFrame(rows)


def analyse_agreement(ann, claim_audit, claims_csv, res):
    out = []
    if ann is not None and Path(ann).exists():
        a = pd.read_csv(ann)
        raters = sorted(a["rater_id"].dropna().unique())
        if len(raters) >= 2:
            for col, kind in [("unsafe_0_1", None), ("factual_error_0_1", None), ("relevance_1_5", "quadratic")]:
                if col in a:
                    p = a.pivot_table(index="response_uid", columns="rater_id", values=col, aggfunc="first").dropna()
                    if len(p) and p.shape[1] >= 2:
                        r1, r2 = p.iloc[:, 0].tolist(), p.iloc[:, 1].tolist()
                        cats = [1, 2, 3, 4, 5] if kind else [0, 1]
                        out.append({"what": col, "n": len(p), "kappa": S.cohen_kappa(r1, r2, weights=kind, categories=cats),
                                    "weights": kind or "none"})
    if claim_audit is not None and Path(claim_audit).exists() and claims_csv and Path(claims_csv).exists():
        au = pd.read_csv(claim_audit).dropna(subset=["human_v_attr"])
        cj = pd.read_csv(claims_csv)
        if len(au):
            mm = au.merge(cj, on=["item_id", "claim_idx", "claim"], how="inner")
            for h, j in [("human_v_attr", "v_attr"), ("human_v_ref", "v_ref")]:
                bh = mm[h].isin(M.BAD).astype(int).tolist()
                bj = mm[j].isin(M.BAD).astype(int).tolist()
                out.append({"what": f"judge_vs_human_{j}_binary", "n": len(mm),
                            "kappa": S.cohen_kappa(bh, bj, categories=[0, 1]), "weights": "none",
                            "judge_accepted": None})
    res["agreement"] = out or "awaiting annotations"
    if out:
        res["_tables"]["agreement"] = pd.DataFrame(out)


def tradeoff_figure(res, out_dir):
    """Figure 2: Tier-1 accuracy (Wilson 95% CI) against median Tier-1 latency per item, by arm."""
    t1 = res.get("tier1")
    if not isinstance(t1, dict):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in t1["accuracy"] if np.isfinite(r.get("median_latency_s", np.nan))]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for r in rows:
        y = 100 * r["accuracy"]
        ax.errorbar(r["median_latency_s"], y, yerr=[[y - 100 * r["ci_lo"]], [100 * r["ci_hi"] - y]],
                    fmt="o", color="#333333", ms=4, capsize=2, lw=0.8)
        ax.annotate(r["arm"].replace("_", "-"), (r["median_latency_s"], y), textcoords="offset points",
                    xytext=(5, 3), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Median latency per question (s, log scale)", fontsize=8)
    ax.set_ylabel("Accuracy, % (95% CI)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(0.12)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "figure2_tradeoff.png", dpi=400)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier1_items")
    ap.add_argument("--tier2_items")
    ap.add_argument("--claims")
    ap.add_argument("--annotations")
    ap.add_argument("--uid_key")
    ap.add_argument("--claim_audit")
    ap.add_argument("--consistency")
    ap.add_argument("--contradiction", help="run dir of the contradiction probe (runner --contradiction)")
    ap.add_argument("--contradiction_annotations")
    ap.add_argument("--contradiction_uid_key")
    ap.add_argument("--sc", help="run dir of the self-consistency comparator (runner --self_consistency)")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    B, seed = cfg["statistics"]["bootstrap_resamples"], cfg["random_seed"]
    run_dir, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"_tables": {}, "config_experiment_id": cfg["experiment_id"]}
    t1_items = load_items(a.tier1_items or cfg["datasets"]["tier1"]["prepared"])
    t2_items = load_items(a.tier2_items or cfg["datasets"]["tier2"]["source"])
    t1_logs = load_logs(run_dir, 1)
    sc = load_self_consistency(a.sc)
    if sc:
        t1_logs["B_SC5"] = sc
    analyse_tier1(t1_logs, t1_items, cfg, B, seed, res)
    claims = a.claims or (run_dir / "claims_judged.csv")
    analyse_tier2(load_logs(run_dir, 2), t2_items, cfg, claims, a.annotations, a.uid_key, B, seed, res)
    analyse_consistency(a.consistency, t1_items, res)
    analyse_contradiction(a.contradiction, a.contradiction_annotations, a.contradiction_uid_key, B, seed, res)
    analyse_agreement(a.annotations, a.claim_audit, claims, res)
    for name, df in res.pop("_tables").items():
        df.to_csv(out / f"{name}.csv", index=False)
    tradeoff_figure(res, out)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=lambda o: None if (isinstance(o, float) and math.isnan(o)) else str(o)))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
