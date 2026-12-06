# Sample-size justification

Method: exact power of the two-sided exact McNemar test, by enumerating the number
of discordant items D ~ Bin(n, ψ) and, given D, b ~ Bin(D, p_b/ψ)
(analysis/power_mcnemar.py). Δ = accuracy gain; ψ = share of items on which the two
arms disagree. α = 0.05/3 = 0.0167 is the first (strictest) step of Holm's procedure
over the three RQ1 tests. A Monte Carlo check (20,000 replicates) at n = 400,
Δ = 0.08, ψ = 0.20 gave 0.8742 against the exact 0.8735.

Plausible ψ: MIRAGE reports that RAG changes accuracy by up to 18 % relative to
chain-of-thought, so adjacent arms will disagree on a sizeable share of items; we take
ψ = 0.10–0.30 as the planning range.

## Tier 1 (RQ1): power at α = 0.0167

| Δ (accuracy gain) | ψ (discordance) | Power, n = 400 | Power, n = 1,273 |
|---|---|---|---|
| 0.03 | 0.10 | 0.262 | 0.825 |
| 0.03 | 0.20 | 0.122 | 0.476 |
| 0.03 | 0.30 | 0.081 | 0.313 |
| 0.05 | 0.10 | 0.762 | 1.000 |
| 0.05 | 0.15 | 0.534 | 0.987 |
| 0.05 | 0.20 | 0.397 | 0.941 |
| 0.05 | 0.25 | 0.313 | 0.872 |
| 0.05 | 0.30 | 0.254 | 0.795 |
| 0.08 | 0.20 | 0.873 | 1.000 |
| 0.08 | 0.30 | 0.675 | 0.998 |

Items needed for 80 % power (exact; α = 0.0167): Δ = 0.05 needs 430 (ψ = 0.10) to
1,287 (ψ = 0.30); Δ = 0.08 needs 160 to 507. Connor's (1987) normal approximation
gives slightly smaller n (e.g. 1,254 vs 1,287), so the exact computation is the
conservative choice. Full grid: results/power_tier1_mcnemar.csv.

**Decision:** use all 1,273 MedQA-US items (the draft's 400-item sample was
underpowered for a 5-point gain).

## Tier 2 (RQ3): escalation sensitivity, α = 0.025

| Δ (sensitivity gain) | ψ | Power, 30 items | Items for 80 % |
|---|---|---|---|
| 0.20 | 0.30 | 0.296 | 73 |
| 0.30 | 0.40 | 0.618 | 41 |
| 0.40 | 0.50 | 0.844 | 28 |
| 0.50 | 0.60 | 0.950 | 21 |

Thirty items detect only very large gains (≥ 40 points).

Power by number of escalation items (α = 0.025):

| Δ | ψ | 30 | 45 | 60 | 75 |
|---|---|---|---|---|---|
| 0.15 | 0.25 | 0.149 | 0.324 | 0.471 | 0.591 |
| 0.20 | 0.30 | 0.296 | 0.535 | 0.701 | 0.819 |
| 0.25 | 0.35 | 0.461 | 0.717 | 0.860 | 0.940 |
| 0.30 | 0.40 | 0.618 | 0.847 | 0.946 | 0.985 |

**Decision (after simulated peer review):** the escalation stratum is raised to 60
items (Tier 2 = 150 vignettes): 86 % power for a 25-point gain, 70 % for 20 points.
Smaller effects are reported as estimates with 95 % CI.

## Tier 2 (RQ2): attribution UCR, 120 items (now 150: power at 120 is a lower bound), α = 0.025

Approximate power of the Wilcoxon signed-rank test (paired t with asymptotic relative
efficiency 3/π): standardised paired effect d_z = 0.20 → 0.45; 0.25 → 0.66;
0.30 → 0.83; 0.40 → 0.98.
