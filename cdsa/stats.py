"""Prespecified statistical procedures (docs/PROTOCOL.md section 8).

All comparisons are paired: every arm answers the same items, so the item is the
unit of analysis and of resampling.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import stats as sps


# ------------------------------------------------------------ paired binary
def mcnemar(b: int, c: int) -> dict:
    """McNemar test from the discordant counts.
    b = items correct under X but not Y; c = items correct under Y but not X.
    exact: two-sided binomial test of b ~ Bin(b+c, 0.5) (McNemar 1947).
    mid-p: exact p minus the point probability of the observed b (Fagerland et al. 2013).
    """
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_exact": 1.0, "p_midp": 1.0, "chi2_cc": 0.0}
    k = min(b, c)
    p_exact = min(1.0, 2 * sps.binom.cdf(k, n, 0.5))
    p_midp = min(1.0, 2 * (sps.binom.cdf(k, n, 0.5) - 0.5 * sps.binom.pmf(k, n, 0.5)))
    chi2_cc = (abs(b - c) - 1) ** 2 / n
    return {"b": b, "c": c, "p_exact": float(p_exact), "p_midp": float(p_midp), "chi2_cc": float(chi2_cc)}


def paired_binary(x: Sequence[int], y: Sequence[int], B: int = 10000, seed: int = 0,
                  ci: float = 0.95) -> dict:
    """Compare two arms' per-item binary outcomes (1 = success)."""
    x, y = np.asarray(x, int), np.asarray(y, int)
    assert x.shape == y.shape
    b = int(((x == 1) & (y == 0)).sum())
    c = int(((x == 0) & (y == 1)).sum())
    res = mcnemar(b, c)
    diff = float(y.mean() - x.mean())
    lo, hi = bootstrap_paired_ci(x, y, lambda a, d: d.mean() - a.mean(), B=B, seed=seed, ci=ci)
    # odds ratio of discordant pairs c/b with exact (Clopper-Pearson) CI on c/(b+c)
    n = b + c
    if n > 0 and b > 0 and c > 0:
        alpha = 1 - ci
        pl = sps.beta.ppf(alpha / 2, c, b + 1)
        pu = sps.beta.ppf(1 - alpha / 2, c + 1, b)
        or_ = (c / b, pl / (1 - pl), pu / (1 - pu))
    else:
        or_ = (float("nan"),) * 3
    return {"n": int(len(x)), "rate_x": float(x.mean()), "rate_y": float(y.mean()), "diff_y_minus_x": diff,
            "diff_ci": (lo, hi), "or_discordant": or_, **res}


def cochran_q(M: np.ndarray) -> dict:
    """Cochran's Q omnibus test for k related binary samples; M is n_items x k (0/1)."""
    M = np.asarray(M, int)
    n, k = M.shape
    col, row = M.sum(0), M.sum(1)
    N = M.sum()
    denom = k * N - (row ** 2).sum()
    if denom == 0:
        return {"Q": 0.0, "df": k - 1, "p": 1.0}
    Q = (k - 1) * (k * (col ** 2).sum() - N ** 2) / denom
    return {"Q": float(Q), "df": k - 1, "p": float(sps.chi2.sf(Q, k - 1))}


# ------------------------------------------------------------ multiplicity
def holm(pvals: Sequence[float]) -> list[float]:
    """Holm (1979) step-down adjusted p-values, in the input order."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


# ------------------------------------------------------------ bootstrap
def bootstrap_paired_ci(x, y, stat: Callable[[np.ndarray, np.ndarray], float], B: int = 10000,
                        seed: int = 0, ci: float = 0.95) -> tuple[float, float]:
    """Percentile CI from resampling items with replacement, keeping pairs intact
    (a cluster bootstrap with the item as cluster; Field & Welsh 2007)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(B, n))
    vals = np.array([stat(x[i], y[i]) for i in idx])
    a = (1 - ci) / 2
    return float(np.nanquantile(vals, a)), float(np.nanquantile(vals, 1 - a))


def bootstrap_ci(x, stat: Callable[[np.ndarray], float] = np.mean, B: int = 10000, seed: int = 0,
                 ci: float = 0.95) -> tuple[float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    vals = np.array([stat(x[i]) for i in idx])
    a = (1 - ci) / 2
    return float(np.nanquantile(vals, a)), float(np.nanquantile(vals, 1 - a))


# ------------------------------------------------------------ paired continuous
def paired_continuous(x, y, B: int = 10000, seed: int = 0, ci: float = 0.95) -> dict:
    """Wilcoxon signed-rank test, median and mean paired difference (y - x) with
    bootstrap CI, and the matched-pairs rank-biserial correlation."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    d = y - x
    nz = d[d != 0]
    if len(nz) == 0:
        p, rbc = 1.0, 0.0
    else:
        p = float(sps.wilcoxon(x, y, zero_method="wilcox").pvalue)
        r = sps.rankdata(np.abs(nz))
        rbc = float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum())
    lo, hi = bootstrap_paired_ci(x, y, lambda a, b: float(np.mean(b - a)), B=B, seed=seed, ci=ci)
    return {"n": int(len(d)), "mean_x": float(x.mean()) if len(x) else float("nan"),
            "mean_y": float(y.mean()) if len(y) else float("nan"),
            "mean_diff": float(d.mean()) if len(d) else float("nan"),
            "median_diff": float(np.median(d)) if len(d) else float("nan"),
            "diff_ci": (lo, hi), "p_wilcoxon": p, "rank_biserial": rbc}


# ------------------------------------------------------------ agreement
def cohen_kappa(a: Sequence, b: Sequence, weights: Optional[str] = None,
                categories: Optional[Sequence] = None) -> float:
    """Cohen's kappa (1960); weights None | 'linear' | 'quadratic' for ordinal scales."""
    cats = list(categories) if categories is not None else sorted(set(a) | set(b))
    k = len(cats)
    pos = {c: i for i, c in enumerate(cats)}
    O = np.zeros((k, k))
    for u, v in zip(a, b):
        O[pos[u], pos[v]] += 1
    n = O.sum()
    if n == 0 or k < 2:
        return float("nan")
    E = np.outer(O.sum(1), O.sum(0)) / n
    i, j = np.indices((k, k))
    if weights is None:
        W = (i != j).astype(float)
    elif weights == "linear":
        W = np.abs(i - j) / (k - 1)
    else:
        W = ((i - j) / (k - 1)) ** 2
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


def fleiss_kappa(counts: np.ndarray) -> float:
    """Fleiss' kappa; counts is n_items x n_categories, each row summing to the
    number of ratings per item (used for agreement across repeated runs)."""
    counts = np.asarray(counts, float)
    n_items, _ = counts.shape
    m = counts.sum(1)[0]
    p_j = counts.sum(0) / (n_items * m)
    P_i = ((counts ** 2).sum(1) - m) / (m * (m - 1))
    Pbar, Pe = P_i.mean(), (p_j ** 2).sum()
    return float((Pbar - Pe) / (1 - Pe)) if Pe < 1 else float("nan")


# ------------------------------------------------------------ calibration
def brier(conf, correct) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    return float(np.mean((conf - correct) ** 2))


def ece(conf, correct, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins:
    ECE = sum_b (|B_b| / n) * |acc(B_b) - conf(B_b)|."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def auroc(score, label) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic."""
    score, label = np.asarray(score, float), np.asarray(label, int)
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u = sps.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def wilson_ci(k: int, n: int, ci: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = sps.norm.ppf(1 - (1 - ci) / 2)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (centre - half, centre + half)
