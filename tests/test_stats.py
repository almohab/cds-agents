import math

import numpy as np
import pytest
from scipy import stats as sps

from cdsa import stats as S


def test_mcnemar_exact_matches_binomtest():
    for b, c in [(3, 12), (10, 10), (0, 5), (25, 14)]:
        r = S.mcnemar(b, c)
        ref = sps.binomtest(min(b, c), b + c, 0.5).pvalue
        assert r["p_exact"] == pytest.approx(ref, rel=1e-12)
        assert r["p_midp"] <= r["p_exact"] + 1e-12


def test_mcnemar_midp_known_value():
    # Fagerland et al. 2013 mid-p: 2*(P(X<=k) - 0.5 P(X=k)), X ~ Bin(n, .5)
    b, c = 2, 9
    k, n = 2, 11
    expect = 2 * (sps.binom.cdf(k, n, .5) - 0.5 * sps.binom.pmf(k, n, .5))
    assert S.mcnemar(b, c)["p_midp"] == pytest.approx(expect)
    assert S.mcnemar(5, 5)["p_midp"] == pytest.approx(1.0)


def test_holm_hand_computed():
    adj = S.holm([0.01, 0.04, 0.03])
    # sorted: .01*3=.03, .03*2=.06, max(.06,.04*1)=.06
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_cochran_q_reduces_to_mcnemar_chi2_without_cc():
    rng = np.random.default_rng(1)
    M = rng.integers(0, 2, size=(200, 2))
    b = int(((M[:, 0] == 1) & (M[:, 1] == 0)).sum())
    c = int(((M[:, 0] == 0) & (M[:, 1] == 1)).sum())
    q = S.cochran_q(M)["Q"]
    assert q == pytest.approx((b - c) ** 2 / (b + c))


def test_paired_binary_and_bootstrap():
    x = [1] * 60 + [0] * 40
    y = [1] * 50 + [0] * 10 + [1] * 30 + [0] * 10
    r = S.paired_binary(x, y, B=2000, seed=3)
    assert r["b"] == 10 and r["c"] == 30
    assert r["diff_y_minus_x"] == pytest.approx(0.20)
    lo, hi = r["diff_ci"]
    assert lo < 0.20 < hi
    assert r["or_discordant"][0] == pytest.approx(3.0)


def test_cohen_kappa_known():
    # 2x2 with po = .7, pe = .5 -> kappa .4
    a = [1] * 35 + [0] * 15 + [1] * 15 + [0] * 35
    b = [1] * 35 + [1] * 15 + [0] * 15 + [0] * 35
    assert S.cohen_kappa(a, b) == pytest.approx(0.4)
    assert S.cohen_kappa([1, 2, 3], [1, 2, 3], weights="quadratic", categories=[1, 2, 3]) == pytest.approx(1.0)


def test_fleiss_perfect_agreement():
    counts = np.array([[3, 0], [0, 3], [3, 0], [0, 3]])
    assert S.fleiss_kappa(counts) == pytest.approx(1.0)


def test_calibration_metrics():
    conf = np.array([0.9, 0.8, 0.2, 0.1])
    y = np.array([1, 1, 0, 0])
    assert S.auroc(conf, y) == pytest.approx(1.0)
    assert S.brier(conf, y) == pytest.approx(np.mean([0.01, 0.04, 0.04, 0.01]))
    assert 0 <= S.ece(conf, y) <= 1


def test_wilson():
    lo, hi = S.wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)


def test_paired_continuous_direction():
    x = np.linspace(0, 1, 40)
    y = x + 0.1
    r = S.paired_continuous(x, y, B=1000)
    assert r["mean_diff"] == pytest.approx(0.1)
    assert r["rank_biserial"] == pytest.approx(1.0)
    assert r["p_wilcoxon"] < 0.001
