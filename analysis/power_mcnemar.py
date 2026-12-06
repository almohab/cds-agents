"""Sample-size justification by EXACT power of the two-sided exact McNemar test.

Paired binary outcome (correct / incorrect) for arms X and Y on the same n items.
Let p_b = P(X right, Y wrong), p_c = P(X wrong, Y right).
Effect Δ = p_c - p_b (accuracy gain of Y); discordance ψ = p_b + p_c.
D ~ Bin(n, ψ) discordant items; given D, b ~ Bin(D, p_b/ψ).
The exact test rejects when min(b, D-b) <= k*(D), the largest k with
2·F(k; D, 1/2) <= α. Power = Σ_D P(D) · P(reject | D), computed exactly
(no simulation), and checked against Monte Carlo in check_mc().

Also: power of the Wilcoxon signed-rank test approximated by the paired t-test
with the asymptotic relative efficiency 3/π (worst case is lower; see protocol).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def critical_k(D: int, alpha: float) -> int:
    """Largest k with two-sided exact p-value 2·F(k; D, .5) <= alpha; -1 if none."""
    if D == 0:
        return -1
    ks = np.arange(0, D // 2 + 1)
    p = 2 * sps.binom.cdf(ks, D, 0.5)
    ok = ks[p <= alpha]
    return int(ok.max()) if len(ok) else -1


def power_exact(n: int, delta: float, psi: float, alpha: float) -> float:
    if not (0 < psi <= 1 and abs(delta) < psi):
        return float("nan")
    pb = (psi - delta) / 2
    pi = pb / psi
    D = np.arange(0, n + 1)
    pD = sps.binom.pmf(D, n, psi)
    rej = np.zeros(n + 1)
    for d in D:
        k = critical_k(int(d), alpha)
        if k >= 0:
            rej[d] = sps.binom.cdf(k, d, pi) + sps.binom.sf(d - k - 1, d, pi)
    return float((pD * rej).sum())


def n_required(delta: float, psi: float, alpha: float, target: float = 0.80, n_max: int = 5000) -> int:
    lo = 10
    if power_exact(n_max, delta, psi, alpha) < target:
        return -1
    hi = n_max
    while hi - lo > 1:               # power is not strictly monotone in n (discreteness):
        mid = (lo + hi) // 2         # report the smallest n from which power stays >= target
        if power_exact(mid, delta, psi, alpha) >= target:
            hi = mid
        else:
            lo = mid
    n = hi
    while n < n_max and min(power_exact(m, delta, psi, alpha) for m in range(n, min(n + 25, n_max))) < target:
        n += 1
    return n


def connor_n(delta: float, psi: float, alpha: float, power: float = 0.80) -> float:
    """Connor (1987) normal-approximation sample size, for comparison."""
    za, zb = sps.norm.ppf(1 - alpha / 2), sps.norm.ppf(power)
    return (za * np.sqrt(psi) + zb * np.sqrt(psi - delta ** 2)) ** 2 / delta ** 2


def check_mc(n: int, delta: float, psi: float, alpha: float, reps: int = 20000, seed: int = 1) -> float:
    rng = np.random.default_rng(seed)
    pb = (psi - delta) / 2
    pc = pb + delta
    draws = rng.multinomial(n, [pb, pc, 1 - psi], size=reps)
    b, c = draws[:, 0], draws[:, 1]
    D = b + c
    p = np.minimum(1.0, 2 * sps.binom.cdf(np.minimum(b, c), np.maximum(D, 1), 0.5))
    p[D == 0] = 1.0
    return float((p <= alpha).mean())


def wilcoxon_power_via_t(n: int, dz: float, alpha: float) -> float:
    """Approximate power for a paired location shift of dz SDs; Wilcoxon ARE vs t = 3/π."""
    n_eff = n * 3 / np.pi
    df = n_eff - 1
    nc = dz * np.sqrt(n_eff)
    tcrit = sps.t.ppf(1 - alpha / 2, df)
    return float(sps.nct.sf(tcrit, df, nc) + sps.nct.cdf(-tcrit, df, nc))
